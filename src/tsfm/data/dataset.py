from __future__ import annotations

import glob
import os
import random
import shutil
from typing import Sequence
import numpy as np
import torch


def stage_shards_to_local_ssd(
    source_dirs: Sequence[str],
    local_cache_root: str | None = None,
) -> list[str]:
    """
    Copy `.pt` shards from network-mounted Google Drive (`/content/drive/...`) to fast local SSD
    so `torch.load(..., mmap=True)` achieves NVMe speed instead of FUSE latency.
    """
    if not local_cache_root:
        return list(source_dirs)

    staged_dirs: list[str] = []
    for src_d in source_dirs:
        abs_src = os.path.abspath(src_d)
        pool_name = os.path.basename(abs_src.rstrip("/"))
        dst_d = os.path.join(local_cache_root, pool_name)
        if abs_src == os.path.abspath(dst_d):
            staged_dirs.append(abs_src)
            continue

        os.makedirs(dst_d, exist_ok=True)
        shard_files = sorted(glob.glob(os.path.join(abs_src, "shard_*.pt")))
        copied = 0
        for sf in shard_files:
            bn = os.path.basename(sf)
            dst_f = os.path.join(dst_d, bn)
            src_sz = os.path.getsize(sf)
            if not (os.path.exists(dst_f) and os.path.getsize(dst_f) == src_sz):
                tmp_f = dst_f + ".tmp"
                shutil.copyfile(sf, tmp_f)
                os.replace(tmp_f, dst_f)
                copied += 1
        if copied > 0:
            print(f"[SSD Cache] Staged {copied}/{len(shard_files)} shards -> {dst_d}", flush=True)
        staged_dirs.append(dst_d)
    return staged_dirs


def split_train_val_files(shard_dirs: Sequence[str], split: str = "train", val_ratio: float = 0.05) -> list[str]:
    """Deterministic shard-level train/val split per pool directory (prevents window overlap leakage)."""
    selected: list[str] = []
    for d in shard_dirs:
        files = sorted(glob.glob(os.path.join(d, "shard_*.pt")))
        if not files:
            continue
        if len(files) == 1:
            # Single-shard smoke test fallback: allow train & val to share the shard; row-split handled downstream
            selected.extend(files)
        else:
            n_val = max(1, int(round(len(files) * val_ratio)))
            selected.extend(files[:-n_val] if split == "train" else files[-n_val:])
    if not selected:
        raise FileNotFoundError(f"No shard_*.pt found across {shard_dirs} for split='{split}'")
    return selected


class TimeH2OMMapDataset(torch.utils.data.Dataset):
    """
    Zero-copy mmap Dataset for TimeH2O Stage 1 (`univariate`) & Stage 2 (`covariate` adapter):
      - Supports optional `real_shard_dirs` with on-the-fly `TSMixup` (Dirichlet convex combination)
        and curriculum mixing ratio updates (`set_real_mix_probs`) for Stage 1 -> Stage 2 annealing!
      - Maps stored distractor role `3` randomly to observable role `1 (known_future)` or `2 (past_only)`
        so the model must learn attention-based noise rejection rather than relying on a role label.
    """

    def __init__(
        self,
        shard_dirs: Sequence[str],
        stage: str = "univariate",
        window_len: int = 2048,
        split: str = "train",
        val_ratio: float = 0.05,
        real_shard_dirs: Sequence[str] | None = None,
        tsmixup_prob: float = 0.0,
        real_raw_prob: float = 0.0,
        ctx_len: int | None = None,
        pred_len: int | None = None,
        flip_aug: bool = False,
    ) -> None:
        if stage not in ("univariate", "covariate"):
            raise ValueError(f"Unsupported stage: {stage}")
        self.stage = stage
        self.ctx_len = ctx_len
        self.pred_len = pred_len
        self.window_len = (ctx_len + pred_len) if (ctx_len is not None and pred_len is not None) else window_len
        self.split = split
        self.flip_aug = flip_aug
        self.tsmixup_prob = float(tsmixup_prob)
        self.real_raw_prob = float(real_raw_prob)

        self.shards: list[dict[str, torch.Tensor]] = []
        self.index: list[tuple[int, int]] = []

        files = split_train_val_files(shard_dirs, split=split, val_ratio=val_ratio)
        for f in files:
            data = torch.load(f, mmap=True, weights_only=True)
            s_idx = len(self.shards)
            self.shards.append(data)
            n = int(data["clean"].shape[0])
            # When only 1 shard exists (smoke mode), partition rows 80/20
            if len(files) == len(shard_dirs) and n >= 5:
                cut = max(1, int(n * 0.8))
                rng_rows = range(0, cut) if split == "train" else range(cut, n)
            else:
                rng_rows = range(n)
            self.index.extend((s_idx, i) for i in rng_rows)

        # Optional real-series pool for TSMixup & curriculum annealing
        self.real_shards: list[dict[str, torch.Tensor]] = []
        self.real_index: list[tuple[int, int]] = []
        if real_shard_dirs:
            r_files = split_train_val_files(real_shard_dirs, split=split, val_ratio=val_ratio)
            for rf in r_files:
                rdata = torch.load(rf, mmap=True, weights_only=True)
                rs_idx = len(self.real_shards)
                self.real_shards.append(rdata)
                rn = int(rdata["clean"].shape[0])
                self.real_index.extend((rs_idx, i) for i in range(rn))

    def set_curriculum_probs(self, tsmixup_prob: float, real_raw_prob: float) -> None:
        self.tsmixup_prob = float(tsmixup_prob)
        self.real_raw_prob = float(real_raw_prob)

    def __len__(self) -> int:
        return len(self.index)

    def _slice_univariate(self, shard_list, idx_pair: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        shard = shard_list[idx_pair[0]]
        clean = shard["clean"][idx_pair[1]]
        obs = shard["observed"][idx_pair[1]]
        L = int(clean.shape[-1])
        win = self.window_len
        if win > L:
            raise ValueError(f"Requested window_len={win} exceeds shard seq_len={L}")
        start = 0 if (self.split != "train" or L == win) else random.randint(0, L - win)
        return obs[start : start + win].clone(), clean[start : start + win].clone()

    def _sample_tsmixup(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Chronos-style TSMixup convex combination of k in {2, 3} normalized real trajectories."""
        k = random.choice((2, 3))
        weights = np.random.dirichlet([1.5] * k).astype(np.float32)
        mix_clean = torch.zeros(self.window_len, dtype=torch.float32)
        nan_union = torch.zeros(self.window_len, dtype=torch.bool)

        for w in weights:
            pair = random.choice(self.real_index)
            obs_i, clean_i = self._slice_univariate(self.real_shards, pair)
            c_mean = clean_i.mean()
            c_std = clean_i.std().clamp_min(1e-4)
            mix_clean = mix_clean + float(w) * ((clean_i - c_mean) / c_std)
            nan_union = nan_union | torch.isnan(obs_i)

        mix_obs = mix_clean.clone()
        if nan_union.float().mean() < 0.25:
            mix_obs[nan_union] = float("nan")
        return mix_obs, mix_clean

    def __getitem__(self, idx: int):
        if self.stage == "univariate":
            u = random.random() if (self.split == "train" and self.real_index) else 1.0
            if u < self.real_raw_prob:
                obs_w, clean_w = self._slice_univariate(self.real_shards, random.choice(self.real_index))
            elif u < (self.real_raw_prob + self.tsmixup_prob):
                obs_w, clean_w = self._sample_tsmixup()
            else:
                obs_w, clean_w = self._slice_univariate(self.shards, self.index[idx])

            if self.flip_aug and self.split == "train" and random.random() < 0.5:
                obs_w = -obs_w
                clean_w = -clean_w

            # Backwards-compatible slice if explicit (ctx_len, pred_len) were requested
            if self.ctx_len is not None and self.pred_len is not None:
                return obs_w[: self.ctx_len], clean_w[self.ctx_len : self.ctx_len + self.pred_len]
            return obs_w, clean_w

        # Multivariate TCM stage
        s_idx, item_idx = self.index[idx]
        shard = self.shards[s_idx]
        clean = shard["clean"][item_idx]
        obs = shard["observed"][item_idx]
        stored_roles = shard["role_id"][item_idx].clone().long()

        L = int(clean.shape[-1])
        win = self.window_len
        start = 0 if (self.split != "train" or L == win) else random.randint(0, L - win)
        x_win = obs[:, start : start + win].clone()
        y_clean_target = clean[0, start : start + win].clone()

        # Map distractor role (3) -> observable 1 (known_future) or 2 (past_only) so model cannot cheat!
        is_dist = stored_roles == 3
        if is_dist.any():
            if self.split == "train":
                rand_role = torch.where(torch.rand_like(stored_roles.float()) < 0.5, 1, 2)
            else:
                # Deterministic mapping in validation
                rand_role = torch.where((torch.arange(len(stored_roles)) % 2) == 0, 1, 2)
            obs_roles = torch.where(is_dist, rand_role, stored_roles)
        else:
            obs_roles = stored_roles

        if self.ctx_len is not None and self.pred_len is not None:
            mask_future = (obs_roles == 0) | (obs_roles == 2)
            x_win[mask_future, self.ctx_len :] = float("nan")
            return x_win, y_clean_target[self.ctx_len : self.ctx_len + self.pred_len], obs_roles

        return x_win, y_clean_target, obs_roles, stored_roles

from __future__ import annotations

import glob
import os
import random
from typing import Sequence
import torch


class TimeH2OMMapDataset(torch.utils.data.Dataset):
    """
    Zero-copy mmap Dataset for TimeH2O Stage 1 (univariate) & Stage 2 (covariate adapter).
    Tip on Colab: copy shards from `/content/drive/...` to local `/content/local_data/` before training.
    """

    def __init__(
        self,
        shard_dirs: Sequence[str],
        stage: str = "univariate",
        ctx_len: int = 1536,
        pred_len: int = 512,
        flip_aug: bool = True,
    ) -> None:
        if stage not in ("univariate", "covariate"):
            raise ValueError(f"Unsupported stage: {stage}")
        self.stage = stage
        self.ctx_len = ctx_len
        self.pred_len = pred_len
        self.flip_aug = flip_aug
        self.shards: list[dict[str, torch.Tensor]] = []
        self.index: list[tuple[int, int]] = []

        files: list[str] = []
        for d in shard_dirs:
            files.extend(sorted(glob.glob(os.path.join(d, "shard_*.pt"))))
        if not files:
            raise FileNotFoundError(f"No shard_*.pt files found in {shard_dirs}")

        for f in files:
            data = torch.load(f, mmap=True, weights_only=True)
            s_idx = len(self.shards)
            self.shards.append(data)
            n = int(data["clean"].shape[0])
            self.index.extend((s_idx, i) for i in range(n))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        s_idx, item_idx = self.index[idx]
        shard = self.shards[s_idx]
        clean = shard["clean"][item_idx]
        obs = shard["observed"][item_idx]
        seq_len = int(clean.shape[-1])
        win = self.ctx_len + self.pred_len
        if win > seq_len:
            raise ValueError(f"ctx_len+pred_len ({win}) exceeds shard seq_len ({seq_len})")
        start = random.randint(0, seq_len - win)

        if self.stage == "univariate":
            x_ctx = obs[start : start + self.ctx_len].clone()
            y_fut = clean[start + self.ctx_len : start + win].clone()
            if self.flip_aug and random.random() < 0.5:
                x_ctx = -x_ctx
                y_fut = -y_fut
            return x_ctx, y_fut

        roles = shard["role_id"][item_idx].clone()
        x_win = obs[:, start : start + win].clone()
        y_fut = clean[0, start + self.ctx_len : start + win].clone()

        # Mask future window for Target (0) and Past-Only Covariates (2)
        mask_future = (roles == 0) | (roles == 2)
        x_win[mask_future, self.ctx_len :] = float("nan")
        return x_win, y_fut, roles

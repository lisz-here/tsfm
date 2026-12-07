from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence
import numpy as np
import torch

from tsfm.datasets_hub.converter import _interp_clean_1d, extract_real_windows_1d, flush_windows_to_shards
from tsfm.synth.storage import atomic_persist_shard

REPO_ID = "Salesforce/GiftEvalPretrain"


def _retry_call(fn: Callable[[], Any], desc: str, retries: int = 4, base_sleep: float = 3.0) -> Any:
    """Retry transient network / mirror / 429 rate-limit errors with exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if attempt == retries:
                break
            wait_s = base_sleep * (2 ** (attempt - 1))
            print(f"  [Retry {attempt}/{retries - 1}] {desc} failed ({exc}); retrying in {wait_s:.0f}s...", flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _save_progress_atomic(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def extract_real_multivariate_windows(
    row: dict[str, Any],
    seq_len: int = 2048,
    stride: int = 1024,
    n_max_vars: int = 12,
    max_nan_ratio: float = 0.20,
    max_windows_per_item: int = 8,
    rng: np.random.Generator | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extract real multivariate / covariate windows `[n_max_vars, seq_len]` + `role_id [n_max_vars]`
    from a LOTSA / GiftEvalPretrain row containing:
      - `target` (`[D, L]` multivariate OR `[L]` 1D when dynamic covariates exist)
      - optional `feat_dynamic_real` (`[K_kf, L]` -> Known-Future `role=1`)
      - optional `past_feat_dynamic_real` (`[K_po, L]` -> Past-Only `role=2`)
    Returns list of `(clean [12, L], observed [12, L], role_id [12] int8)`.
    """
    rng = rng or np.random.default_rng()
    raw_tgt = row.get("target", None)
    if raw_tgt is None:
        return []

    tgt = np.asarray(raw_tgt, dtype=np.float32)
    fdr = row.get("feat_dynamic_real", None)
    pfdr = row.get("past_feat_dynamic_real", None)

    has_fdr = fdr is not None and len(fdr) > 0
    has_pfdr = pfdr is not None and len(pfdr) > 0

    # Only form a multivariate sample if target has >=2 channels OR has dynamic covariates
    if tgt.ndim == 1 and not (has_fdr or has_pfdr):
        return []

    if tgt.ndim == 1:
        tgt = tgt[None, :]  # [1, L]
    elif tgt.ndim == 2 and tgt.shape[0] > tgt.shape[1] and tgt.shape[1] <= 128:
        tgt = tgt.T

    L_total = tgt.shape[1]
    if L_total < seq_len:
        return []

    # Assemble candidate channels `(array_1d, role_code)`: 0=target, 1=known_future, 2=past_only
    target_ch_idx = int(rng.integers(0, tgt.shape[0]))
    primary_target = tgt[target_ch_idx]

    cov_candidates: list[tuple[np.ndarray, int]] = []
    # Companion target channels become past-only covariates (role=2)
    other_indices = [i for i in range(tgt.shape[0]) if i != target_ch_idx]
    if len(other_indices) > (n_max_vars - 1):
        other_indices = rng.choice(other_indices, size=(n_max_vars - 1), replace=False).tolist()
    for oi in other_indices:
        if len(tgt[oi]) == L_total:
            cov_candidates.append((tgt[oi], 2))

    if has_fdr:
        fdr_arr = np.asarray(fdr, dtype=np.float32)
        if fdr_arr.ndim == 1:
            fdr_arr = fdr_arr[None, :]
        for k in range(min(fdr_arr.shape[0], n_max_vars - 1)):
            if fdr_arr.shape[1] >= L_total:
                cov_candidates.append((fdr_arr[k, :L_total], 1))

    if has_pfdr:
        pfdr_arr = np.asarray(pfdr, dtype=np.float32)
        if pfdr_arr.ndim == 1:
            pfdr_arr = pfdr_arr[None, :]
        for k in range(min(pfdr_arr.shape[0], n_max_vars - 1)):
            if pfdr_arr.shape[1] >= L_total:
                cov_candidates.append((pfdr_arr[k, :L_total], 2))

    if not cov_candidates:
        return []

    # Prioritize keeping known_future (1) covariates first, then random subset up to n_max_vars - 1
    cov_candidates.sort(key=lambda item: 0 if item[1] == 1 else 1)
    selected_covs = cov_candidates[: n_max_vars - 1]

    eff_stride = max(stride, (L_total - seq_len) // max(1, max_windows_per_item))
    starts = list(range(0, L_total - seq_len + 1, eff_stride))
    if starts[-1] != (L_total - seq_len):
        starts.append(L_total - seq_len)

    results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s in starts[:max_windows_per_item]:
        t_obs = primary_target[s : s + seq_len].copy()
        t_obs[~np.isfinite(t_obs)] = np.nan
        if float(np.isnan(t_obs).mean()) > max_nan_ratio:
            continue
        t_clean = _interp_clean_1d(t_obs)
        if t_clean is None:
            continue

        clean_mat = np.zeros((n_max_vars, seq_len), dtype=np.float32)
        obs_mat = np.zeros((n_max_vars, seq_len), dtype=np.float32)
        roles_vec = np.full((n_max_vars,), -1, dtype=np.int8)

        clean_mat[0] = t_clean
        obs_mat[0] = t_obs
        roles_vec[0] = 0

        slot = 1
        for c_arr, r_code in selected_covs:
            if slot >= n_max_vars:
                break
            c_obs = c_arr[s : s + seq_len].copy()
            c_obs[~np.isfinite(c_obs)] = np.nan
            if float(np.isnan(c_obs).mean()) > 0.50:
                continue
            # Allow constant/step binary calendar covariates in role=1!
            finite_m = np.isfinite(c_obs)
            if finite_m.sum() < max(8, seq_len // 4):
                continue
            if finite_m.all():
                c_clean = c_obs.astype(np.float32, copy=True)
            else:
                idx = np.arange(seq_len, dtype=np.float64)
                c_clean = np.interp(idx, idx[finite_m], c_obs[finite_m].astype(np.float64)).astype(np.float32)

            clean_mat[slot] = c_clean
            obs_mat[slot] = c_obs
            roles_vec[slot] = r_code
            slot += 1

        if slot >= 2:  # At least Target + 1 valid covariate
            results.append((clean_mat, obs_mat, roles_vec))

    return results


def flush_multivariate_windows_to_shards(
    buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    shard_size: int,
    next_shard_id: int,
    stage_dir: str,
    final_shard_dir: str,
    force_all: bool = False,
) -> tuple[int, int]:
    total_bytes = 0
    while len(buffer) >= shard_size or (force_all and len(buffer) > 0):
        take = min(shard_size, len(buffer))
        chunk = buffer[:take]
        del buffer[:take]

        clean_t = torch.from_numpy(np.stack([c for c, _, _ in chunk], axis=0))
        obs_t = torch.from_numpy(np.stack([o for _, o, _ in chunk], axis=0))
        role_t = torch.from_numpy(np.stack([r for _, _, r in chunk], axis=0))
        assert torch.isfinite(clean_t).all(), "Real multivariate clean channel must be 100% finite!"

        fname = f"shard_{next_shard_id:05d}.pt"
        nbytes = atomic_persist_shard(
            payload={"clean": clean_t, "observed": obs_t, "role_id": role_t, "source": "gifteval_pretrain_mv"},
            stage_dir=stage_dir,
            final_dir=final_shard_dir,
            filename=fname,
        )
        total_bytes += nbytes
        print(f"  [Real MV Shard] {fname} persisted ({take} graphs, {nbytes / 1024**2:.1f} MB)", flush=True)
        next_shard_id += 1
    return next_shard_id, total_bytes


def ingest_arrow_files_to_buffers(
    arrow_files: Sequence[str],
    uni_buf: list[tuple[np.ndarray, np.ndarray]],
    mv_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    seq_len: int = 2048,
    stride: int = 1024,
    downsample_rates: Sequence[int] = (1, 2, 4),
    max_windows_per_subset: int = 2000,
    rng: np.random.Generator | None = None,
) -> tuple[int, int]:
    """Read one subset's `.arrow` shard files and append balanced univariate + multivariate windows."""
    from datasets import Dataset

    rng = rng or np.random.default_rng()
    n_uni, n_mv = 0, 0
    for af in arrow_files:
        ds = Dataset.from_file(af)
        for row in ds:
            if n_uni >= max_windows_per_subset and n_mv >= (max_windows_per_subset // 2):
                return n_uni, n_mv

            # 1. Try multivariate / covariate extraction if applicable
            if n_mv < (max_windows_per_subset // 2):
                mv_wins = extract_real_multivariate_windows(row, seq_len=seq_len, stride=stride, rng=rng)
                if mv_wins:
                    mv_buf.extend(mv_wins)
                    n_mv += len(mv_wins)

            # 2. Extract 1D univariate trajectories across channels
            if n_uni < max_windows_per_subset and row.get("target") is not None:
                arr = np.asarray(row["target"], dtype=np.float32)
                channels = [arr] if arr.ndim == 1 else [arr[c] for c in range(min(arr.shape[0], 16))]
                for ch_1d in channels:
                    wins = extract_real_windows_1d(ch_1d, seq_len=seq_len, stride=stride, downsample_rates=downsample_rates)
                    if wins:
                        uni_buf.extend(wins)
                        n_uni += len(wins)
                        if n_uni >= max_windows_per_subset:
                            break
    return n_uni, n_mv


def selective_download_and_shard_gifteval_pretrain(
    out_pretrain_root: str,
    stage_root: str,
    seq_len: int = 2048,
    stride: int = 1024,
    max_subset_mb: float = 800.0,
    max_total_gb: float = 15.0,
    max_windows_per_subset: int = 2000,
    uni_shard_size: int = 5000,
    mv_shard_size: int = 1000,
) -> dict[str, Any]:
    """
    Smart budget-capped downloader & converter for `Salesforce/GiftEvalPretrain` (~975GB raw -> ~15GB curated!):
      1. Queries `HfApi().list_repo_tree` in 2 seconds to measure exact `.arrow` sizes per subset folder.
      2. Full-downloads compact diverse subsets (`<= max_subset_mb`), and pulls ONLY the first `.arrow` shard
         (`data-00000-of-*.arrow`) for giant multi-shard datasets (like ERA5/cloud) so all domains are represented
         without downloading hundreds of gigabytes!
      3. Immediately converts into zero-leakage `gifteval_pretrain_univariate/` and `gifteval_pretrain_multivariate/`
         `.pt` shards and deletes temporary raw `.arrow` files to save disk!
    """
    from huggingface_hub import HfApi, hf_hub_download

    uni_dir = os.path.join(out_pretrain_root, "gifteval_pretrain_univariate")
    mv_dir = os.path.join(out_pretrain_root, "gifteval_pretrain_multivariate")
    progress_path = os.path.join(out_pretrain_root, "gifteval_pretrain_progress.json")
    done_marker = os.path.join(out_pretrain_root, "_GIFTEVAL_PRETRAIN_DONE")
    os.makedirs(uni_dir, exist_ok=True)
    os.makedirs(mv_dir, exist_ok=True)

    existing_uni = sorted(p for p in os.listdir(uni_dir) if p.startswith("shard_") and p.endswith(".pt"))
    existing_mv = sorted(p for p in os.listdir(mv_dir) if p.startswith("shard_") and p.endswith(".pt"))

    # Load subset-level resume ledger (supports mid-run interruption AND later budget increases, e.g. 15GB -> 40GB!)
    completed_subsets: set[str] = set()
    downloaded_bytes = 0
    total_uni_wins = 0
    total_mv_wins = 0
    processed_subsets: list[dict[str, Any]] = []
    if os.path.exists(progress_path):
        try:
            with open(progress_path, "r", encoding="utf-8") as f:
                prog = json.load(f)
            completed_subsets = set(prog.get("completed_subsets", []))
            downloaded_bytes = int(prog.get("downloaded_bytes", 0))
            total_uni_wins = int(prog.get("total_uni_windows", 0))
            total_mv_wins = int(prog.get("total_mv_graphs", 0))
            processed_subsets = list(prog.get("subsets", []))
        except Exception:
            pass

    budget_bytes = int(max_total_gb * (1024 ** 3))
    subset_cap_bytes = int(max_subset_mb * (1024 ** 2))

    if (os.path.exists(done_marker) and not os.path.exists(progress_path)) or (
        downloaded_bytes >= int(budget_bytes * 0.97) and len(existing_uni) > 0
    ):
        print(
            f"[GiftEvalPretrain | Skip] Budget {max_total_gb:.1f} GB already satisfied "
            f"({downloaded_bytes / 1024**3:.2f} GB, {len(existing_uni)} uni shards, {len(existing_mv)} mv shards).",
            flush=True,
        )
        return {
            "status": "exists",
            "downloaded_gb": round(downloaded_bytes / (1024 ** 3), 3),
            "uni_shards": len(existing_uni),
            "mv_shards": len(existing_mv),
        }

    hf_token = os.environ.get("HF_TOKEN") or None
    print(f"[GiftEvalPretrain] Scanning remote file tree of {REPO_ID} ...", flush=True)
    api = HfApi(token=hf_token)
    tree = _retry_call(
        lambda: list(api.list_repo_tree(repo_id=REPO_ID, repo_type="dataset", recursive=True)),
        desc=f"list_repo_tree({REPO_ID})",
    )

    # Group `.arrow` files by parent subset directory
    subset_arrows: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for item in tree:
        rpath = getattr(item, "path", "") or getattr(item, "rfilename", "")
        size = getattr(item, "size", None)
        if rpath.endswith(".arrow") and size is not None:
            parent = os.path.dirname(rpath)
            if parent:
                subset_arrows[parent].append((rpath, int(size)))

    # Sort subsets from smallest/medium diverse datasets first so budget covers maximum domain diversity!
    sorted_subsets = sorted(
        subset_arrows.items(),
        key=lambda kv: sum(sz for _, sz in kv[1]),
    )
    print(
        f"[GiftEvalPretrain] Discovered {len(sorted_subsets)} Arrow partitions | "
        f"resuming with {len(completed_subsets)} completed ({downloaded_bytes / 1024**3:.2f}/{max_total_gb:.1f} GB).",
        flush=True,
    )

    rng = np.random.default_rng(20261206 + len(completed_subsets))
    uni_buf: list[tuple[np.ndarray, np.ndarray]] = []
    mv_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    uni_shard_id = len(existing_uni)
    mv_shard_id = len(existing_mv)

    dl_cache_dir = os.path.join(stage_root, "hf_ge_pretrain_tmp")
    os.makedirs(dl_cache_dir, exist_ok=True)
    pending_since_ckpt: list[str] = []

    def _checkpoint_progress() -> None:
        _save_progress_atomic(
            progress_path,
            {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "downloaded_bytes": downloaded_bytes,
                "downloaded_gb": round(downloaded_bytes / (1024 ** 3), 3),
                "uni_shards": uni_shard_id,
                "mv_shards": mv_shard_id,
                "total_uni_windows": total_uni_wins,
                "total_mv_graphs": total_mv_wins,
                "completed_subsets": sorted(completed_subsets),
                "subsets": processed_subsets,
            },
        )

    for sub_name, files_info in sorted_subsets:
        if sub_name in completed_subsets:
            continue

        files_sorted = sorted(files_info, key=lambda x: x[0])
        sub_total_b = sum(sz for _, sz in files_sorted)

        # If subset exceeds `max_subset_mb`, pull ONLY its first shard (provided single shard <= 1.2GB)
        if sub_total_b <= subset_cap_bytes:
            chosen_files = files_sorted
        elif files_sorted[0][1] <= int(1.2 * (1024 ** 3)):
            chosen_files = [files_sorted[0]]
        else:
            continue

        need_b = sum(sz for _, sz in chosen_files)
        if downloaded_bytes + need_b > budget_bytes:
            continue

        t0 = time.perf_counter()
        local_arrows = []
        try:
            for rpath, _ in chosen_files:
                lp = _retry_call(
                    lambda rp=rpath: hf_hub_download(
                        repo_id=REPO_ID,
                        filename=rp,
                        repo_type="dataset",
                        local_dir=dl_cache_dir,
                        local_dir_use_symlinks=False,
                        token=hf_token,
                    ),
                    desc=f"hf_hub_download({rpath})",
                )
                local_arrows.append(lp)
            downloaded_bytes += need_b

            n_u, n_m = ingest_arrow_files_to_buffers(
                local_arrows,
                uni_buf=uni_buf,
                mv_buf=mv_buf,
                seq_len=seq_len,
                stride=stride,
                max_windows_per_subset=max_windows_per_subset,
                rng=rng,
            )
            total_uni_wins += n_u
            total_mv_wins += n_m
            pending_since_ckpt.append(sub_name)
            processed_subsets.append({"subset": sub_name, "mb": round(need_b / 1024**2, 1), "uni_wins": n_u, "mv_wins": n_m})
            print(
                f"  [GE-Pretrain | {len(processed_subsets):3d}] {sub_name:35s} "
                f"({need_b / 1024**2:6.1f} MB) -> +{n_u:4d} uni, +{n_m:4d} mv ({time.perf_counter() - t0:.1f}s) "
                f"[Total DL: {downloaded_bytes / 1024**3:.2f}/{max_total_gb:.1f} GB]",
                flush=True,
            )

            flushed_any = False
            if len(uni_buf) >= uni_shard_size:
                uni_shard_id, _ = flush_windows_to_shards(
                    uni_buf, shard_size=uni_shard_size, next_shard_id=uni_shard_id,
                    stage_dir=os.path.join(stage_root, "ge_uni_stage"), final_shard_dir=uni_dir, force_all=False,
                )
                flushed_any = True
            if len(mv_buf) >= mv_shard_size:
                mv_shard_id, _ = flush_multivariate_windows_to_shards(
                    mv_buf, shard_size=mv_shard_size, next_shard_id=mv_shard_id,
                    stage_dir=os.path.join(stage_root, "ge_mv_stage"), final_shard_dir=mv_dir, force_all=False,
                )
                flushed_any = True
            if flushed_any:
                # Mark subsets whose windows are mostly persisted so restarts resume cleanly
                completed_subsets.update(pending_since_ckpt)
                pending_since_ckpt.clear()
                _checkpoint_progress()
        except Exception as exc:
            print(f"  [GE-Pretrain | Warn] Skipped {sub_name}: {exc}", flush=True)
        finally:
            # Immediately clean downloaded raw `.arrow` files so staging disk stays tiny!
            shutil.rmtree(os.path.join(dl_cache_dir, sub_name.split("/")[0]), ignore_errors=True)

    if uni_buf:
        uni_shard_id, _ = flush_windows_to_shards(
            uni_buf, shard_size=uni_shard_size, next_shard_id=uni_shard_id,
            stage_dir=os.path.join(stage_root, "ge_uni_stage"), final_shard_dir=uni_dir, force_all=True,
        )
    if mv_buf:
        mv_shard_id, _ = flush_multivariate_windows_to_shards(
            mv_buf, shard_size=mv_shard_size, next_shard_id=mv_shard_id,
            stage_dir=os.path.join(stage_root, "ge_mv_stage"), final_shard_dir=mv_dir, force_all=True,
        )

    completed_subsets.update(pending_since_ckpt)
    pending_since_ckpt.clear()
    _checkpoint_progress()
    shutil.rmtree(dl_cache_dir, ignore_errors=True)
    Path(done_marker).touch()
    print(
        f"[GiftEvalPretrain | DONE] Downloaded {downloaded_bytes / 1024**3:.2f} GB across {len(processed_subsets)} subsets -> "
        f"{uni_shard_id} uni shards ({total_uni_wins} wins), {mv_shard_id} mv shards ({total_mv_wins} graphs)",
        flush=True,
    )
    return {
        "downloaded_gb": round(downloaded_bytes / (1024 ** 3), 3),
        "num_subsets": len(processed_subsets),
        "uni_shards": uni_shard_id,
        "mv_shards": mv_shard_id,
        "total_uni_windows": total_uni_wins,
        "total_mv_graphs": total_mv_wins,
    }

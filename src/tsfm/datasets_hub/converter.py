from __future__ import annotations

from typing import Sequence
import numpy as np
import torch

from tsfm.synth.storage import atomic_persist_shard


def _interp_clean_1d(arr: np.ndarray) -> np.ndarray | None:
    """
    Fill interior/boundary NaNs via 1D linear interpolation so supervision target `clean`
    is 100% finite while `observed` preserves exact real-world missingness masks!
    Returns None if series is degenerate (constant or too few finite points).
    """
    finite_mask = np.isfinite(arr)
    if finite_mask.sum() < max(16, int(len(arr) * 0.5)):
        return None
    if finite_mask.all():
        clean = arr.astype(np.float32, copy=True)
    else:
        idx = np.arange(len(arr), dtype=np.float64)
        clean = np.interp(idx, idx[finite_mask], arr[finite_mask].astype(np.float64)).astype(np.float32)

    if float(np.std(clean)) < 1e-6:
        return None
    return clean


def extract_real_windows_1d(
    raw_1d: np.ndarray,
    seq_len: int = 2048,
    stride: int = 1024,
    downsample_rates: Sequence[int] = (1, 2, 4),
    max_nan_ratio: float = 0.20,
    max_windows_per_series: int = 16,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Extract genuine contiguous windows of length `seq_len` (plus multi-rate downsampling)
    from a real 1D series `raw_1d`.
    Returns list of `(clean_win [seq_len], observed_win [seq_len])` in float32.
    """
    x = np.asarray(raw_1d, dtype=np.float32).reshape(-1)
    # Trim leading/trailing all-NaN padding common in ragged panel datasets
    valid_pos = np.flatnonzero(np.isfinite(x))
    if len(valid_pos) < seq_len:
        return []
    x = x[valid_pos[0] : valid_pos[-1] + 1]
    if len(x) < seq_len:
        return []

    windows: list[tuple[np.ndarray, np.ndarray]] = []
    for rate in downsample_rates:
        xr = x[::rate] if rate > 1 else x
        n = len(xr)
        if n < seq_len:
            continue

        # Choose stride dynamically if series is huge (e.g. 50,000 steps) so one series doesn't dominate
        eff_stride = max(stride, (n - seq_len) // max(1, max_windows_per_series))
        starts = list(range(0, n - seq_len + 1, eff_stride))
        # Always include the most recent tail window!
        if starts[-1] != (n - seq_len):
            starts.append(n - seq_len)

        for s in starts[:max_windows_per_series]:
            obs_win = xr[s : s + seq_len].copy()
            # Normalize Inf -> NaN in observed
            obs_win[~np.isfinite(obs_win)] = np.nan
            nan_frac = float(np.isnan(obs_win).mean())
            if nan_frac > max_nan_ratio:
                continue
            clean_win = _interp_clean_1d(obs_win)
            if clean_win is None:
                continue
            windows.append((clean_win, obs_win))

    return windows


def flush_windows_to_shards(
    buffer: list[tuple[np.ndarray, np.ndarray]],
    shard_size: int,
    next_shard_id: int,
    stage_dir: str,
    final_shard_dir: str,
    force_all: bool = False,
) -> tuple[int, int]:
    """
    Write accumulated `(clean, observed)` window pairs into `shard_XXXXX.pt` files
    identical in schema to `timeh2o_synth_v1` univariate pools.
    Returns `(updated_next_shard_id, bytes_written)`.
    """
    total_bytes = 0
    while len(buffer) >= shard_size or (force_all and len(buffer) > 0):
        take = min(shard_size, len(buffer))
        chunk = buffer[:take]
        del buffer[:take]

        clean_t = torch.from_numpy(np.stack([c for c, _ in chunk], axis=0))
        obs_t = torch.from_numpy(np.stack([o for _, o in chunk], axis=0))
        assert torch.isfinite(clean_t).all(), "Real shard clean channel must be 100% finite!"

        fname = f"shard_{next_shard_id:05d}.pt"
        nbytes = atomic_persist_shard(
            payload={"clean": clean_t, "observed": obs_t, "source": "real_pretrain"},
            stage_dir=stage_dir,
            final_dir=final_shard_dir,
            filename=fname,
        )
        total_bytes += nbytes
        print(f"  [Real Shard] {fname} persisted ({take} windows, {nbytes / 1024**2:.1f} MB)", flush=True)
        next_shard_id += 1

    return next_shard_id, total_bytes

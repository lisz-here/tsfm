from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
import torch

from .corruption import apply_corruption_filter
from .kernelsynth import generate_kernelsynth_batch
from .rng import make_generators, resolve_device
from .sanity import run_benchmark_and_sanity_plot
from .storage import atomic_persist_shard, update_manifest
from .tcm import generate_tcm_batch
from .tsi import generate_fast_tsi_batch

DEFAULT_POOLS = ("univariate_kernelsynth", "univariate_tsi", "multivariate_tcm")


def _default_config_path() -> Path:
    # Locate repo-root configs/synth_timeh2o_v1.json relative to src/tsfm/synth/cli.py
    repo_candidate = Path(__file__).resolve().parents[3] / "configs" / "synth_timeh2o_v1.json"
    if repo_candidate.exists():
        return repo_candidate
    return Path.cwd() / "configs" / "synth_timeh2o_v1.json"


def _auto_select_preset(device: torch.device) -> str:
    if device.type != "cuda":
        return "smoke"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return "a100" if vram_gb >= 35.0 else "standard"


def _tune_pcfg_for_gpu(pool_name: str, pcfg: dict, device: torch.device) -> dict:
    """Scale batch sizes automatically on L4 (>=20GB VRAM) while keeping T4 (15GB) safe."""
    tuned = dict(pcfg)
    if device.type != "cuda":
        return tuned
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if 20.0 <= vram_gb < 35.0:  # NVIDIA L4 (22.5 GB)
        if pool_name == "univariate_kernelsynth":
            tuned["batch_kernels"] = max(int(tuned["batch_kernels"]), 128)
        elif pool_name == "univariate_tsi":
            tuned["batch_size"] = max(int(tuned["batch_size"]), 2048)
        elif pool_name == "multivariate_tcm":
            tuned["batch_size"] = max(int(tuned["batch_size"]), 128)
    return tuned


def generate_pool(
    pool_name: str,
    pcfg: dict,
    master_seed: int,
    seq_len: int,
    n_max_vars: int,
    max_lag: int,
    out_dir: str,
    stage_dir: str,
    device: torch.device,
    start_time: float,
    max_minutes: float,
    shard_start: int = 0,
    shard_end: int | None = None,
) -> bool:
    pool_dir = os.path.join(out_dir, pool_name)
    os.makedirs(pool_dir, exist_ok=True)

    shard_size = int(pcfg["shard_size"])
    total_samples = int(pcfg["total_samples"])
    num_shards = math.ceil(total_samples / shard_size)
    hi_shard = num_shards if shard_end is None else min(num_shards, shard_end)
    max_sec = max_minutes * 60.0

    total_bytes = 0
    done_shards = 0

    for shard_id in range(shard_start, hi_shard):
        if (time.perf_counter() - start_time) > max_sec:
            print(f"[Budget Stop] Reached max_minutes={max_minutes}; stopping cleanly (resumable).")
            return False

        shard_file = f"shard_{shard_id:05d}.pt"
        final_path = os.path.join(pool_dir, shard_file)
        if os.path.exists(final_path):
            total_bytes += os.path.getsize(final_path)
            done_shards += 1
            continue

        n_target = min(shard_size, total_samples - shard_id * shard_size)
        gen, seed_val = make_generators(master_seed, int(pcfg["pool_id"]), shard_id, device)
        t_shard = time.perf_counter()

        clean_chunks, obs_chunks, role_chunks = [], [], []
        produced = 0
        while produced < n_target:
            rem = n_target - produced
            if pool_name == "univariate_kernelsynth":
                draws = int(pcfg.get("draws_per_kernel", 4))
                need_b = min(int(pcfg["batch_kernels"]), math.ceil(rem / draws))
                raw = generate_kernelsynth_batch(need_b, seq_len, gen, device, draws_per_kernel=draws)[:rem]
                c, o = apply_corruption_filter(raw, gen)
            elif pool_name == "univariate_tsi":
                need_b = min(int(pcfg["batch_size"]), rem)
                raw = generate_fast_tsi_batch(need_b, seq_len, gen, device)
                c, o = apply_corruption_filter(raw, gen)
            elif pool_name == "multivariate_tcm":
                need_b = min(int(pcfg["batch_size"]), rem)
                raw, roles, is_cal = generate_tcm_batch(need_b, seq_len, gen, device, n_max_vars, max_lag)
                c, o = apply_corruption_filter(raw, gen, skip_mask=is_cal, inactive_mask=(roles < 0))
                role_chunks.append(roles.cpu())
            else:
                raise ValueError(f"Unknown pool: {pool_name}")

            clean_chunks.append(c.cpu())
            obs_chunks.append(o.cpu())
            produced += int(c.shape[0])

        payload = {
            "clean": torch.cat(clean_chunks, dim=0),
            "observed": torch.cat(obs_chunks, dim=0),
            "seed": seed_val,
        }
        if role_chunks:
            payload["role_id"] = torch.cat(role_chunks, dim=0)

        if not bool(torch.isfinite(payload["clean"]).all()):
            raise RuntimeError(f"Non-finite values detected in clean channel of {pool_name}/{shard_file}")

        nbytes = atomic_persist_shard(payload, stage_dir, pool_dir, shard_file)
        total_bytes += nbytes
        done_shards += 1

        del clean_chunks, obs_chunks, role_chunks, payload
        if device.type == "cuda":
            torch.cuda.empty_cache()

        dt = time.perf_counter() - t_shard
        print(
            f"[{pool_name}] {shard_file} ({shard_id + 1}/{hi_shard}) | "
            f"{n_target} items | {nbytes / 1024**2:.1f} MB | {dt:.1f}s"
        )

    update_manifest(
        out_dir,
        seq_len=seq_len,
        pool_name=pool_name,
        info={
            "num_shards": num_shards,
            "completed_in_range": done_shards,
            "total_samples": total_samples,
            "persisted_gb": round(total_bytes / (1024 ** 3), 4),
        },
    )
    return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TimeH2O Synthetic Data Pipeline CLI")
    p.add_argument("--config", type=str, default=str(_default_config_path()), help="Path to synth JSON config")
    p.add_argument(
        "--preset",
        type=str,
        default="auto",
        choices=("auto", "smoke", "pilot", "standard", "a100"),
        help="Scale & batch-size preset ('auto' picks a100 on >=35GB VRAM, standard on other CUDA, smoke on CPU)",
    )
    p.add_argument("--out-dir", type=str, required=True, help="Persistent output directory (e.g. Google Drive path)")
    p.add_argument("--stage-dir", type=str, default="", help="Local fast NVMe staging directory before copying to Drive")
    p.add_argument("--pools", nargs="+", default=list(DEFAULT_POOLS), choices=DEFAULT_POOLS)
    p.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    p.add_argument("--seq-len", type=int, default=0, help="Override sequence length (0 uses preset/config)")
    p.add_argument("--max-minutes", type=float, default=120.0, help="Max runtime budget before clean checkpoint exit")
    p.add_argument("--shard-start", type=int, default=0, help="Start shard index (for multi-session sharding)")
    p.add_argument("--shard-end", type=int, default=-1, help="End shard index exclusive (-1 = all)")
    p.add_argument("--sanity-check", action="store_true", help="Run benchmark & save sanity_check.png before synthesis")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = resolve_device(args.device)
    preset_name = _auto_select_preset(device) if args.preset == "auto" else args.preset
    preset = cfg["presets"][preset_name]

    seq_len = int(args.seq_len) if args.seq_len > 0 else int(preset.get("seq_len", cfg["seq_len"]))
    master_seed = int(cfg["master_seed"])
    n_max_vars = int(cfg["n_max_vars"])
    max_lag = int(cfg["max_lag"])

    out_dir = os.path.abspath(args.out_dir)
    if args.stage_dir:
        stage_dir = os.path.abspath(args.stage_dir)
    elif os.path.isdir("/content") and os.access("/content", os.W_OK):
        stage_dir = "/content/staging_shards"
    else:
        stage_dir = os.path.join(out_dir, "_staging")

    gpu_str = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== TimeH2O Synth CLI | device={device} ({gpu_str}) | preset={preset_name} | L={seq_len} ===")
    print(f"    out_dir  : {out_dir}")
    print(f"    stage_dir: {stage_dir}")

    if args.sanity_check:
        plot_path = os.path.join(out_dir, "sanity_check.png")
        run_benchmark_and_sanity_plot(master_seed, seq_len, n_max_vars, max_lag, device, save_plot_path=plot_path)

    t0 = time.perf_counter()
    shard_end = None if args.shard_end < 0 else args.shard_end
    for pool_name in args.pools:
        ok = generate_pool(
            pool_name=pool_name,
            pcfg=_tune_pcfg_for_gpu(pool_name, preset["pools"][pool_name], device),
            master_seed=master_seed,
            seq_len=seq_len,
            n_max_vars=n_max_vars,
            max_lag=max_lag,
            out_dir=out_dir,
            stage_dir=stage_dir,
            device=device,
            start_time=t0,
            max_minutes=args.max_minutes,
            shard_start=args.shard_start,
            shard_end=shard_end,
        )
        if not ok:
            return 2

    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"=== All requested pools persisted cleanly in {elapsed_min:.2f} min -> {out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

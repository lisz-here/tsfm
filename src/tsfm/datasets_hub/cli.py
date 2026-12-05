from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterator
import urllib.request
import numpy as np

from .converter import extract_real_windows_1d, flush_windows_to_shards


def _default_cfg_path() -> Path:
    cand = Path(__file__).resolve().parents[3] / "configs" / "real_datasets_v1.json"
    return cand if cand.exists() else (Path.cwd() / "configs" / "real_datasets_v1.json")


def _write_json_atomic(data: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _sync_dir_to_drive(stage_subdir: str, final_subdir: str) -> int:
    """Copy a local staged dataset directory to Google Drive atomically and mark `_SUCCESS`."""
    parent = os.path.dirname(os.path.abspath(final_subdir))
    os.makedirs(parent, exist_ok=True)
    tmp_dst = final_subdir + "_tmp"
    if os.path.exists(tmp_dst):
        shutil.rmtree(tmp_dst)

    if os.path.abspath(stage_subdir) == os.path.abspath(final_subdir):
        total_b = sum(
            os.path.getsize(os.path.join(r, fn))
            for r, _, files in os.walk(final_subdir)
            for fn in files
        )
        Path(os.path.join(final_subdir, "_SUCCESS")).touch()
        return total_b

    shutil.copytree(stage_subdir, tmp_dst)
    if os.path.exists(final_subdir):
        shutil.rmtree(final_subdir)
    os.replace(tmp_dst, final_subdir)
    Path(os.path.join(final_subdir, "_SUCCESS")).touch()
    shutil.rmtree(stage_subdir, ignore_errors=True)

    return sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, files in os.walk(final_subdir)
        for fn in files
    )


def _iter_1d_series_from_hf(ds, max_series: int | None = None) -> Iterator[np.ndarray]:
    """Yield 1D float32 numpy series from standard Chronos / Monash / fev HuggingFace rows."""
    count = 0
    for row in ds:
        if max_series is not None and count >= max_series:
            break
        val = None
        for key in ("target", "values", "y", "value"):
            if key in row and row[key] is not None:
                val = row[key]
                break
        if val is None:
            # Fallback: find first list/ndarray field of length >= 32
            for v in row.values():
                if isinstance(v, (list, np.ndarray)) and len(v) >= 32:
                    val = v
                    break
        if val is None:
            continue

        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 1:
            yield arr
            count += 1
        elif arr.ndim == 2:
            # Multivariate series [V, L] or [L, V]: assume longer axis is time L
            if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 64:
                arr = arr.T
            for ch in range(arr.shape[0]):
                yield arr[ch]
                count += 1
                if max_series is not None and count >= max_series:
                    break


def download_ltsf_csvs(csv_specs: list[dict], out_bench_root: str, stage_root: str) -> list[dict]:
    ltsf_dir = os.path.join(out_bench_root, "ltsf_classic")
    os.makedirs(ltsf_dir, exist_ok=True)
    os.makedirs(stage_root, exist_ok=True)
    summary = []

    for item in csv_specs:
        name = item["name"]
        url = item["url"]
        final_csv = os.path.join(ltsf_dir, f"{name}.csv")
        if os.path.exists(final_csv) and os.path.getsize(final_csv) > 1024:
            sz = os.path.getsize(final_csv)
            print(f"[LTSF | Skip] {name}.csv already exists ({sz / 1024**2:.2f} MB)", flush=True)
            summary.append({"name": name, "status": "exists", "mb": round(sz / 1024**2, 2)})
            continue

        t0 = time.perf_counter()
        stage_csv = os.path.join(stage_root, f"{name}.csv")
        try:
            urllib.request.urlretrieve(url, stage_csv)
            tmp_dst = final_csv + ".tmp"
            shutil.copyfile(stage_csv, tmp_dst)
            os.replace(tmp_dst, final_csv)
            os.remove(stage_csv)
            sz = os.path.getsize(final_csv)
            print(f"[LTSF | OK] {name}.csv -> {sz / 1024**2:.2f} MB ({time.perf_counter() - t0:.1f}s)", flush=True)
            summary.append({"name": name, "status": "ok", "mb": round(sz / 1024**2, 2)})
        except Exception as exc:
            print(f"[LTSF | Warn] Failed {name}: {exc}", flush=True)
            summary.append({"name": name, "status": f"error: {exc}"})
    return summary


def download_benchmarks_hf(cfg: dict, out_bench_root: str, stage_root: str, tier: str) -> dict[str, Any]:
    from datasets import get_dataset_config_names, load_dataset

    results: dict[str, list[dict]] = {"m4_monash": [], "fev_bench": []}

    # 1. Curated M4 + Monash benchmark subsets
    for spec in cfg["benchmark_hf_subsets"]:
        grp = spec["group"]
        repo = spec["repo"]
        name = spec["name"]
        final_dir = os.path.join(out_bench_root, grp, name)
        if os.path.exists(os.path.join(final_dir, "_SUCCESS")):
            print(f"[Bench | Skip] {grp}/{name} already persisted.", flush=True)
            results[grp].append({"name": name, "status": "exists"})
            continue

        t0 = time.perf_counter()
        stage_dir = os.path.join(stage_root, "bench", grp, name)
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            print(f"[Bench | Pull] Downloading {repo} :: {name} ...", flush=True)
            ds = load_dataset(repo, name)
            ds.save_to_disk(stage_dir)
            nbytes = _sync_dir_to_drive(stage_dir, final_dir)
            print(f"[Bench | OK] {grp}/{name} ({nbytes / 1024**2:.1f} MB, {time.perf_counter() - t0:.1f}s)", flush=True)
            results[grp].append({"name": name, "status": "ok", "mb": round(nbytes / 1024**2, 2)})
        except Exception as exc:
            print(f"[Bench | Warn] Skipped {repo}/{name}: {exc}", flush=True)
            results[grp].append({"name": name, "status": f"error: {exc}"})

    # 2. AutoGluon fev-bench zero-shot evaluation suite
    fev_repo = cfg.get("fev_bench_repo", "autogluon/fev_datasets")
    try:
        fev_configs = get_dataset_config_names(fev_repo)
        limit = len(fev_configs) if tier == "full" else int(cfg.get("fev_max_configs_core", 15))
        selected_fev = fev_configs[:limit]
        print(f"[fev-bench] Found {len(fev_configs)} configs in {fev_repo}; pulling {len(selected_fev)} (tier={tier})", flush=True)

        for cname in selected_fev:
            final_dir = os.path.join(out_bench_root, "fev_bench", cname)
            if os.path.exists(os.path.join(final_dir, "_SUCCESS")):
                print(f"[fev-bench | Skip] {cname} already persisted.", flush=True)
                results["fev_bench"].append({"name": cname, "status": "exists"})
                continue
            t0 = time.perf_counter()
            stage_dir = os.path.join(stage_root, "fev", cname)
            shutil.rmtree(stage_dir, ignore_errors=True)
            try:
                ds = load_dataset(fev_repo, cname)
                ds.save_to_disk(stage_dir)
                nbytes = _sync_dir_to_drive(stage_dir, final_dir)
                print(f"[fev-bench | OK] {cname} ({nbytes / 1024**2:.1f} MB, {time.perf_counter() - t0:.1f}s)", flush=True)
                results["fev_bench"].append({"name": cname, "status": "ok", "mb": round(nbytes / 1024**2, 2)})
            except Exception as exc:
                print(f"[fev-bench | Warn] Skipped {cname}: {exc}", flush=True)
                results["fev_bench"].append({"name": cname, "status": f"error: {exc}"})
    except Exception as exc:
        print(f"[fev-bench | Warn] Could not query {fev_repo}: {exc}", flush=True)

    return results


def download_and_shard_pretrain_real(cfg: dict, out_pretrain_root: str, stage_root: str) -> dict[str, Any]:
    """
    Download leakage-free real pretraining subsets -> save raw Arrow to `raw_arrow/`
    AND convert long real trajectories into `L=2048` `tsfm_shards_univariate/shard_*.pt`!
    """
    from datasets import load_dataset, load_from_disk

    raw_arrow_root = os.path.join(out_pretrain_root, "raw_arrow")
    shard_out_dir = os.path.join(out_pretrain_root, "tsfm_shards_univariate")
    os.makedirs(raw_arrow_root, exist_ok=True)
    os.makedirs(shard_out_dir, exist_ok=True)

    seq_len = int(cfg["seq_len"])
    stride = int(cfg["stride"])
    ds_rates = tuple(int(r) for r in cfg["downsample_rates"])
    max_nan_ratio = float(cfg["max_nan_ratio"])
    shard_size = int(cfg["shard_size"])

    subsets_log = []
    window_buffer: list[tuple[np.ndarray, np.ndarray]] = []
    next_shard_id = 0
    total_shard_bytes = 0
    total_windows = 0

    # Check if shards were already built in an earlier complete run
    existing_shards = sorted(p for p in os.listdir(shard_out_dir) if p.startswith("shard_") and p.endswith(".pt"))
    rebuild_shards = len(existing_shards) == 0

    for spec in cfg["pretrain_hf_subsets"]:
        repo = spec["repo"]
        name = spec["name"]
        max_s = spec.get("max_series", None)
        final_raw_dir = os.path.join(raw_arrow_root, name)

        t0 = time.perf_counter()
        try:
            if os.path.exists(os.path.join(final_raw_dir, "_SUCCESS")):
                print(f"[Pretrain | Cached] {name} already in raw_arrow/", flush=True)
                ds_obj = load_from_disk(final_raw_dir) if rebuild_shards else None
                raw_mb = 0.0
            else:
                print(f"[Pretrain | Pull] Downloading {repo} :: {name} ...", flush=True)
                stage_dir = os.path.join(stage_root, "pretrain_raw", name)
                shutil.rmtree(stage_dir, ignore_errors=True)
                ds_obj = load_dataset(repo, name, split="train")
                ds_obj.save_to_disk(stage_dir)
                nbytes = _sync_dir_to_drive(stage_dir, final_raw_dir)
                raw_mb = round(nbytes / 1024**2, 2)
                print(f"[Pretrain | Saved Raw] {name} ({raw_mb} MB, {time.perf_counter() - t0:.1f}s)", flush=True)

            extracted_here = 0
            if rebuild_shards and ds_obj is not None:
                split_iter = ds_obj["train"] if isinstance(ds_obj, dict) and "train" in ds_obj else ds_obj
                for s1d in _iter_1d_series_from_hf(split_iter, max_series=max_s):
                    wins = extract_real_windows_1d(
                        s1d,
                        seq_len=seq_len,
                        stride=stride,
                        downsample_rates=ds_rates,
                        max_nan_ratio=max_nan_ratio,
                    )
                    if wins:
                        window_buffer.extend(wins)
                        extracted_here += len(wins)
                        total_windows += len(wins)
                        if len(window_buffer) >= shard_size:
                            next_shard_id, wb = flush_windows_to_shards(
                                window_buffer,
                                shard_size=shard_size,
                                next_shard_id=next_shard_id,
                                stage_dir=os.path.join(stage_root, "real_shards"),
                                final_shard_dir=shard_out_dir,
                                force_all=False,
                            )
                            total_shard_bytes += wb

            subsets_log.append({
                "name": name,
                "domain": spec.get("domain", ""),
                "status": "ok",
                "raw_mb": raw_mb,
                "windows_l2048": extracted_here,
            })
        except Exception as exc:
            print(f"[Pretrain | Warn] Skipped {name}: {exc}", flush=True)
            subsets_log.append({"name": name, "status": f"error: {exc}"})

    if rebuild_shards and window_buffer:
        next_shard_id, wb = flush_windows_to_shards(
            window_buffer,
            shard_size=shard_size,
            next_shard_id=next_shard_id,
            stage_dir=os.path.join(stage_root, "real_shards"),
            final_shard_dir=shard_out_dir,
            force_all=True,
        )
        total_shard_bytes += wb

    return {
        "seq_len": seq_len,
        "num_univariate_shards": next_shard_id if rebuild_shards else len(existing_shards),
        "total_windows_extracted": total_windows,
        "shards_gb": round(total_shard_bytes / (1024**3), 3),
        "subsets": subsets_log,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download Canonical Real Time-Series Pretrain & Benchmark Datasets to Drive")
    p.add_argument("--config", type=str, default=str(_default_cfg_path()))
    p.add_argument("--drive-root", type=str, required=True, help="Parent Drive dir (e.g. /content/drive/MyDrive) alongside timeh2o_synth_v1")
    p.add_argument("--mode", type=str, default="all", choices=("all", "pretrain", "benchmarks"))
    p.add_argument("--tier", type=str, default="core", choices=("core", "full"), help="'core' pulls curated high-value suite; 'full' pulls all fev configs")
    p.add_argument("--stage-dir", type=str, default="", help="Local fast temp dir on Colab VM")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    drive_root = os.path.abspath(args.drive_root)
    pretrain_out = os.path.join(drive_root, "timeh2o_real_pretrain_v1")
    bench_out = os.path.join(drive_root, "timeh2o_benchmarks_v1")

    if args.stage_dir:
        stage_root = os.path.abspath(args.stage_dir)
    elif os.path.isdir("/content") and os.access("/content", os.W_OK):
        stage_root = "/content/staging_real_datasets"
    else:
        stage_root = os.path.join(drive_root, "_staging_datasets")

    print("=== TSFM Canonical Dataset Hub Downloader (CPU / Network Only) ===", flush=True)
    print(f"    Sibling to synth : {os.path.join(drive_root, 'timeh2o_synth_v1')}", flush=True)
    print(f"    Real Pretrain Dir: {pretrain_out}", flush=True)
    print(f"    Benchmarks Dir   : {bench_out}", flush=True)

    t0 = time.perf_counter()
    if args.mode in ("all", "pretrain"):
        pt_summary = download_and_shard_pretrain_real(cfg, pretrain_out, stage_root)
        _write_json_atomic(
            {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **pt_summary},
            os.path.join(pretrain_out, "manifest.json"),
        )

    if args.mode in ("all", "benchmarks"):
        ltsf_res = download_ltsf_csvs(cfg["benchmark_ltsf_csvs"], bench_out, stage_root)
        hf_res = download_benchmarks_hf(cfg, bench_out, stage_root, tier=args.tier)
        _write_json_atomic(
            {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "tier": args.tier,
                "ltsf_classic": ltsf_res,
                **hf_res,
            },
            os.path.join(bench_out, "manifest.json"),
        )

    shutil.rmtree(stage_root, ignore_errors=True)
    print(f"=== Dataset Hub Sync Finished in {(time.perf_counter() - t0) / 60.0:.1f} min ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

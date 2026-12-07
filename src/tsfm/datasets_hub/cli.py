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
from .gifteval_pretrain import _retry_call, selective_download_and_shard_gifteval_pretrain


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


# Known dataset roots appearing inside Salesforce/GiftEval (excluded when building GIFT-Eval clean pretrain shards!)
GIFTEVAL_OVERLAP_KEYWORDS = (
    "solar",
    "kdd_cup",
    "m4_",
    "ett",
    "electricity",
    "jena_weather",
    "hospital",
    "covid_deaths",
    "us_births",
    "saugeen",
    "temperature_rain",
    "car_parts",
    "hierarchical_sales",
    "restaurant",
    "bitbrains",
    "bizitobs",
    "loop_seattle",
    "sz_taxi",
    "m_dense",
)


def is_gifteval_safe(subset_name: str, gifteval_dir: str | None = None) -> bool:
    low = subset_name.lower()
    if any(kw in low for kw in GIFTEVAL_OVERLAP_KEYWORDS):
        return False
    if gifteval_dir and os.path.isdir(gifteval_dir):
        for entry in os.listdir(gifteval_dir):
            e_low = entry.lower()
            if len(e_low) >= 4 and (e_low in low or low in e_low):
                return False
    return True


def download_gifteval_repo(out_bench_root: str, stage_root: str, max_workers: int = 8) -> dict[str, Any]:
    """Download official `Salesforce/GiftEval` benchmark repository preserving exact Arrow hierarchy."""
    from huggingface_hub import snapshot_download

    final_dir = os.path.join(out_bench_root, "gift_eval")
    marker = os.path.join(final_dir, "_SUCCESS")
    if os.path.exists(marker):
        print(f"[GIFT-Eval | Skip] Already persisted at {final_dir}", flush=True)
        return {"status": "exists", "path": final_dir}

    t0 = time.perf_counter()
    hf_token = os.environ.get("HF_TOKEN") or None
    is_colab_drive = os.path.abspath(final_dir).startswith("/content/drive/")

    if not is_colab_drive:
        # Local Linux server NVMe/disk fast-path: download directly into final_dir with native resume & zero double-copy!
        os.makedirs(final_dir, exist_ok=True)
        print(f"[GIFT-Eval | Direct Pull] Downloading Salesforce/GiftEval -> {final_dir} (workers={max_workers}) ...", flush=True)
        _retry_call(
            lambda: snapshot_download(
                repo_id="Salesforce/GiftEval",
                repo_type="dataset",
                local_dir=final_dir,
                local_dir_use_symlinks=False,
                max_workers=max_workers,
                token=hf_token,
            ),
            desc="snapshot_download(Salesforce/GiftEval)",
        )
        shutil.rmtree(os.path.join(final_dir, ".cache"), ignore_errors=True)
        total_bytes = sum(
            os.path.getsize(os.path.join(r, fn))
            for r, _, files in os.walk(final_dir)
            for fn in files
        )
        Path(marker).touch()
        gb = round(total_bytes / (1024 ** 3), 3)
        print(f"[GIFT-Eval | OK] Ready at {final_dir} ({gb} GB in {(time.perf_counter() - t0)/60:.1f} min)", flush=True)
        return {"status": "ok", "path": final_dir, "gb": gb}

    stage_dir = os.path.join(stage_root, "gift_eval_dl")
    os.makedirs(stage_dir, exist_ok=True)
    print("[GIFT-Eval | Pull] Downloading Salesforce/GiftEval via snapshot_download ...", flush=True)
    _retry_call(
        lambda: snapshot_download(
            repo_id="Salesforce/GiftEval",
            repo_type="dataset",
            local_dir=stage_dir,
            local_dir_use_symlinks=False,
            max_workers=max_workers,
            token=hf_token,
        ),
        desc="snapshot_download(Salesforce/GiftEval)",
    )

    # Copy dataset subdirectories incrementally to Google Drive so large multi-GB transfer is safe & resumable
    os.makedirs(final_dir, exist_ok=True)
    total_bytes = 0
    for item in sorted(os.listdir(stage_dir)):
        if item.startswith(".cache") or item.startswith(".huggingface"):
            continue
        src_p = os.path.join(stage_dir, item)
        dst_p = os.path.join(final_dir, item)
        if os.path.isdir(src_p):
            if not os.path.exists(os.path.join(dst_p, "_COPIED")):
                tmp_d = dst_p + "_tmp"
                shutil.rmtree(tmp_d, ignore_errors=True)
                shutil.copytree(src_p, tmp_d)
                shutil.rmtree(dst_p, ignore_errors=True)
                os.replace(tmp_d, dst_p)
                Path(os.path.join(dst_p, "_COPIED")).touch()
            shutil.rmtree(src_p, ignore_errors=True)
        elif os.path.isfile(src_p):
            tmp_f = dst_p + ".tmp"
            shutil.copyfile(src_p, tmp_f)
            os.replace(tmp_f, dst_p)
            os.remove(src_p)

    for r, _, files in os.walk(final_dir):
        for fn in files:
            total_bytes += os.path.getsize(os.path.join(r, fn))
    Path(marker).touch()
    shutil.rmtree(stage_dir, ignore_errors=True)
    gb = round(total_bytes / (1024 ** 3), 3)
    print(f"[GIFT-Eval | OK] Persisted to {final_dir} ({gb} GB in {(time.perf_counter() - t0)/60:.1f} min)", flush=True)
    return {"status": "ok", "path": final_dir, "gb": gb}


def build_gifteval_clean_pretrain_shards(
    cfg: dict,
    out_pretrain_root: str,
    gifteval_dir: str,
    stage_root: str,
) -> dict[str, Any]:
    """
    Build `tsfm_shards_univariate_gifteval_clean/` strictly from already-downloaded `raw_arrow/`
    subsets that have ZERO overlap with `Salesforce/GiftEval`!
    """
    from datasets import load_from_disk

    raw_arrow_root = os.path.join(out_pretrain_root, "raw_arrow")
    clean_shard_dir = os.path.join(out_pretrain_root, "tsfm_shards_univariate_gifteval_clean")
    os.makedirs(clean_shard_dir, exist_ok=True)

    existing = sorted(p for p in os.listdir(clean_shard_dir) if p.startswith("shard_") and p.endswith(".pt"))
    if existing:
        print(f"[GIFT-Clean Shards | Skip] Already built {len(existing)} zero-leakage shards in {clean_shard_dir}", flush=True)
        return {"clean_shards": len(existing), "path": clean_shard_dir}

    if not os.path.isdir(raw_arrow_root):
        print("[GIFT-Clean Shards | Info] raw_arrow/ not found yet; skipping clean shard rebuild.", flush=True)
        return {"clean_shards": 0}

    seq_len = int(cfg["seq_len"])
    stride = int(cfg["stride"])
    ds_rates = tuple(int(r) for r in cfg["downsample_rates"])
    max_nan_ratio = float(cfg["max_nan_ratio"])
    shard_size = int(cfg["shard_size"])

    kept_subsets, dropped_subsets = [], []
    buf: list[tuple[np.ndarray, np.ndarray]] = []
    next_id = 0
    total_wins = 0

    for sub in sorted(os.listdir(raw_arrow_root)):
        sub_path = os.path.join(raw_arrow_root, sub)
        if not os.path.isdir(sub_path):
            continue
        if not is_gifteval_safe(sub, gifteval_dir):
            dropped_subsets.append(sub)
            print(f"  [Leakage Guard] Excluded '{sub}' (overlaps with GIFT-Eval benchmark!)", flush=True)
            continue

        kept_subsets.append(sub)
        ds_obj = load_from_disk(sub_path)
        split_iter = ds_obj["train"] if isinstance(ds_obj, dict) and "train" in ds_obj else ds_obj
        max_s = 15000 if "wiki" in sub else None
        for s1d in _iter_1d_series_from_hf(split_iter, max_series=max_s):
            wins = extract_real_windows_1d(s1d, seq_len=seq_len, stride=stride, downsample_rates=ds_rates, max_nan_ratio=max_nan_ratio)
            if wins:
                buf.extend(wins)
                total_wins += len(wins)
                if len(buf) >= shard_size:
                    next_id, _ = flush_windows_to_shards(
                        buf, shard_size=shard_size, next_shard_id=next_id,
                        stage_dir=os.path.join(stage_root, "gift_clean_shards"),
                        final_shard_dir=clean_shard_dir, force_all=False,
                    )

    if buf:
        next_id, _ = flush_windows_to_shards(
            buf, shard_size=shard_size, next_shard_id=next_id,
            stage_dir=os.path.join(stage_root, "gift_clean_shards"),
            final_shard_dir=clean_shard_dir, force_all=True,
        )

    print(f"[GIFT-Clean Shards | OK] Built {next_id} zero-leakage shards ({total_wins} windows) | kept={kept_subsets} | excluded={dropped_subsets}", flush=True)
    return {"clean_shards": next_id, "total_windows": total_wins, "kept": kept_subsets, "excluded": dropped_subsets}


def download_clean_chronos_pretrain_direct(
    cfg: dict,
    out_pretrain_root: str,
    gifteval_dir: str,
    stage_root: str,
) -> dict[str, Any]:
    """
    Streamlined server downloader: checks leakage BEFORE downloading, pulls ONLY GIFT-Eval-safe
    `autogluon/chronos_datasets` subsets, converts directly into `tsfm_shards_univariate_gifteval_clean/`,
    and immediately cleans temporary download cache so disk usage stays minimal!
    """
    from datasets import load_dataset

    clean_shard_dir = os.path.join(out_pretrain_root, "tsfm_shards_univariate_gifteval_clean")
    os.makedirs(clean_shard_dir, exist_ok=True)
    existing = sorted(p for p in os.listdir(clean_shard_dir) if p.startswith("shard_") and p.endswith(".pt"))
    if existing:
        print(f"[Chronos-Clean | Skip] Already built {len(existing)} zero-leakage shards in {clean_shard_dir}", flush=True)
        return {"clean_shards": len(existing), "path": clean_shard_dir}

    # If raw_arrow/ happens to exist already, reuse it instead of re-downloading
    raw_arrow_root = os.path.join(out_pretrain_root, "raw_arrow")
    if os.path.isdir(raw_arrow_root) and os.listdir(raw_arrow_root):
        return build_gifteval_clean_pretrain_shards(cfg, out_pretrain_root, gifteval_dir, stage_root)

    seq_len = int(cfg["seq_len"])
    stride = int(cfg["stride"])
    ds_rates = tuple(int(r) for r in cfg["downsample_rates"])
    max_nan_ratio = float(cfg["max_nan_ratio"])
    shard_size = int(cfg["shard_size"])
    hf_token = os.environ.get("HF_TOKEN") or None

    kept_subsets, skipped_overlap = [], []
    buf: list[tuple[np.ndarray, np.ndarray]] = []
    next_id = 0
    total_wins = 0
    tmp_hf_cache = os.path.join(stage_root, "chronos_hf_tmp")

    for spec in cfg["pretrain_hf_subsets"]:
        repo = spec["repo"]
        name = spec["name"]
        max_s = spec.get("max_series", None)

        if not is_gifteval_safe(name, gifteval_dir):
            skipped_overlap.append(name)
            print(f"  [Leakage Guard] Skipping download of '{name}' (overlaps with GIFT-Eval)", flush=True)
            continue

        t0 = time.perf_counter()
        os.makedirs(tmp_hf_cache, exist_ok=True)
        try:
            print(f"[Chronos-Clean | Pull] Downloading {repo} :: {name} ...", flush=True)
            ds_obj = _retry_call(
                lambda r=repo, n=name: load_dataset(r, n, split="train", cache_dir=tmp_hf_cache, token=hf_token),
                desc=f"load_dataset({repo}/{name})",
            )
            kept_subsets.append(name)
            sub_wins = 0
            for s1d in _iter_1d_series_from_hf(ds_obj, max_series=max_s):
                wins = extract_real_windows_1d(
                    s1d, seq_len=seq_len, stride=stride, downsample_rates=ds_rates, max_nan_ratio=max_nan_ratio
                )
                if wins:
                    buf.extend(wins)
                    sub_wins += len(wins)
                    total_wins += len(wins)
                    if len(buf) >= shard_size:
                        next_id, _ = flush_windows_to_shards(
                            buf, shard_size=shard_size, next_shard_id=next_id,
                            stage_dir=os.path.join(stage_root, "gift_clean_shards"),
                            final_shard_dir=clean_shard_dir, force_all=False,
                        )
            print(f"[Chronos-Clean | OK] {name} -> +{sub_wins} windows ({time.perf_counter() - t0:.1f}s)", flush=True)
        except Exception as exc:
            print(f"[Chronos-Clean | Warn] Skipped {name}: {exc}", flush=True)
        finally:
            shutil.rmtree(tmp_hf_cache, ignore_errors=True)

    if buf:
        next_id, _ = flush_windows_to_shards(
            buf, shard_size=shard_size, next_shard_id=next_id,
            stage_dir=os.path.join(stage_root, "gift_clean_shards"),
            final_shard_dir=clean_shard_dir, force_all=True,
        )

    print(
        f"[Chronos-Clean | DONE] Built {next_id} zero-leakage shards ({total_wins} windows) | "
        f"kept={kept_subsets} | excluded={skipped_overlap}",
        flush=True,
    )
    return {"clean_shards": next_id, "total_windows": total_wins, "kept": kept_subsets, "excluded": skipped_overlap}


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
    p.add_argument(
        "--mode",
        type=str,
        default="server",
        choices=("server", "all", "pretrain", "benchmarks", "gifteval", "gifteval_pretrain"),
        help="'server' pulls ONLY zero-leakage pretrain pools (Chronos-clean + GiftEvalPretrain) + official GIFT-Eval benchmark",
    )
    p.add_argument("--tier", type=str, default="core", choices=("core", "full"), help="'core' pulls curated high-value suite; 'full' pulls all fev configs")
    p.add_argument("--ge-max-gb", type=float, default=15.0, help="Download budget cap (GB) when pulling Salesforce/GiftEvalPretrain")
    p.add_argument("--ge-max-subset-mb", type=float, default=800.0, help="Per-subset full-download threshold (MB) for GiftEvalPretrain")
    p.add_argument("--max-workers", type=int, default=8, help="Parallel download threads for HuggingFace snapshot_download")
    p.add_argument("--stage-dir", type=str, default="", help="Local fast temp dir")
    return p


def _dir_stats(path: str) -> tuple[int, float]:
    if not os.path.isdir(path):
        return 0, 0.0
    shards = [fn for fn in os.listdir(path) if fn.startswith("shard_") and fn.endswith(".pt")]
    total_b = sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, files in os.walk(path)
        for fn in files
    )
    return len(shards), total_b / (1024 ** 3)


def _print_dataset_readiness_summary(drive_root: str) -> None:
    pre_root = os.path.join(drive_root, "timeh2o_real_pretrain_v1")
    ben_root = os.path.join(drive_root, "timeh2o_benchmarks_v1")
    checks = [
        ("Chronos Zero-Leakage Univariate", os.path.join(pre_root, "tsfm_shards_univariate_gifteval_clean"), True),
        ("GiftEvalPretrain Univariate",     os.path.join(pre_root, "gifteval_pretrain_univariate"), True),
        ("GiftEvalPretrain Multivariate",   os.path.join(pre_root, "gifteval_pretrain_multivariate"), True),
        ("Official Salesforce/GiftEval",    os.path.join(ben_root, "gift_eval"), False),
    ]
    print("\n================ Dataset Assets Readiness ================", flush=True)
    for label, path, is_shard_pool in checks:
        n_sh, gb = _dir_stats(path)
        if is_shard_pool:
            ok = n_sh > 0
            detail = f"{n_sh:4d} shards | {gb:6.2f} GB"
        else:
            ok = os.path.exists(os.path.join(path, "_SUCCESS"))
            detail = f"{('READY' if ok else 'MISSING'):>11s} | {gb:6.2f} GB"
        mark = "OK" if ok else "--"
        print(f"  [{mark}] {label:33s} : {detail} ({path})", flush=True)
    print("==========================================================", flush=True)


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
    if args.mode == "server":
        # 1. Official GIFT-Eval benchmark first (so exact directory overlap check is live)
        ge_res = download_gifteval_repo(bench_out, stage_root, max_workers=args.max_workers)
        # 2. Zero-leakage Chronos pretrain shards directly (no wasted overlapping downloads or extra raw copies)
        clean_res = download_clean_chronos_pretrain_direct(
            cfg,
            out_pretrain_root=pretrain_out,
            gifteval_dir=os.path.join(bench_out, "gift_eval"),
            stage_root=stage_root,
        )
        _write_json_atomic(
            {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "gift_eval": ge_res, "gifteval_clean_pretrain": clean_res},
            os.path.join(bench_out, "gift_eval_manifest.json"),
        )
        # 3. Budget-capped resumable Salesforce/GiftEvalPretrain (univariate + multivariate covariate shards)
        if args.ge_max_gb > 0:
            ge_pt = selective_download_and_shard_gifteval_pretrain(
                out_pretrain_root=pretrain_out,
                stage_root=stage_root,
                seq_len=int(cfg["seq_len"]),
                stride=int(cfg["stride"]),
                max_subset_mb=args.ge_max_subset_mb,
                max_total_gb=args.ge_max_gb,
            )
            _write_json_atomic(
                {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **ge_pt},
                os.path.join(pretrain_out, "gifteval_pretrain_manifest.json"),
            )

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

    if args.mode in ("all", "gifteval"):
        ge_res = download_gifteval_repo(bench_out, stage_root, max_workers=args.max_workers)
        clean_res = build_gifteval_clean_pretrain_shards(
            cfg,
            out_pretrain_root=pretrain_out,
            gifteval_dir=os.path.join(bench_out, "gift_eval"),
            stage_root=stage_root,
        )
        _write_json_atomic(
            {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "gift_eval": ge_res, "gifteval_clean_pretrain": clean_res},
            os.path.join(bench_out, "gift_eval_manifest.json"),
        )

    if args.mode in ("all", "gifteval_pretrain") and args.ge_max_gb > 0:
        ge_pt = selective_download_and_shard_gifteval_pretrain(
            out_pretrain_root=pretrain_out,
            stage_root=stage_root,
            seq_len=int(cfg["seq_len"]),
            stride=int(cfg["stride"]),
            max_subset_mb=args.ge_max_subset_mb,
            max_total_gb=args.ge_max_gb,
        )
        _write_json_atomic(
            {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **ge_pt},
            os.path.join(pretrain_out, "gifteval_pretrain_manifest.json"),
        )

    shutil.rmtree(stage_root, ignore_errors=True)
    _print_dataset_readiness_summary(drive_root)
    print(f"=== Dataset Hub Sync Finished in {(time.perf_counter() - t0) / 60.0:.1f} min ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

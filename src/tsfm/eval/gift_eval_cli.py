from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Any
import numpy as np
import torch

from tsfm.eval.predictor import TimeH2OGluonTSPredictor, load_trained_timeh2o
from tsfm.synth.rng import resolve_device

# Official Salesforce GIFT-Eval Short & Medium/Long task specifications
SHORT_DATASETS = [
    "m4_yearly", "m4_quarterly", "m4_monthly", "m4_weekly", "m4_daily", "m4_hourly",
    "electricity/15T", "electricity/H", "electricity/D", "electricity/W",
    "solar/10T", "solar/H", "solar/D", "solar/W",
    "hospital", "covid_deaths",
    "us_births/D", "us_births/M", "us_births/W",
    "saugeenday/D", "saugeenday/M", "saugeenday/W",
    "temperature_rain_with_missing",
    "kdd_cup_2018_with_missing/H", "kdd_cup_2018_with_missing/D",
    "car_parts_with_missing", "restaurant",
    "hierarchical_sales/D", "hierarchical_sales/W",
    "LOOP_SEATTLE/5T", "LOOP_SEATTLE/H", "LOOP_SEATTLE/D",
    "SZ_TAXI/15T", "SZ_TAXI/H",
    "M_DENSE/H", "M_DENSE/D",
    "ett1/15T", "ett1/H", "ett1/D", "ett1/W",
    "ett2/15T", "ett2/H", "ett2/D", "ett2/W",
    "jena_weather/10T", "jena_weather/H", "jena_weather/D",
    "bitbrains_fast_storage/5T", "bitbrains_fast_storage/H",
    "bitbrains_rnd/5T", "bitbrains_rnd/H",
    "bizitobs_application", "bizitobs_service", "bizitobs_l2c/5T", "bizitobs_l2c/H",
]

MED_LONG_DATASETS = [
    "electricity/15T", "electricity/H",
    "solar/10T", "solar/H",
    "kdd_cup_2018_with_missing/H",
    "LOOP_SEATTLE/5T", "LOOP_SEATTLE/H",
    "SZ_TAXI/15T",
    "M_DENSE/H",
    "ett1/15T", "ett1/H",
    "ett2/15T", "ett2/H",
    "jena_weather/10T", "jena_weather/H",
    "bitbrains_fast_storage/5T", "bitbrains_rnd/5T",
    "bizitobs_application", "bizitobs_service", "bizitobs_l2c/5T", "bizitobs_l2c/H",
]

# Fast representative 12-task subset covering diverse frequencies, domains & horizons (~2-4 min on GPU!)
QUICK_TASKS = [
    ("m4_hourly", "short"),
    ("m4_daily", "short"),
    ("m4_weekly", "short"),
    ("electricity/H", "short"),
    ("hospital", "short"),
    ("ett1/H", "short"),
    ("ett2/D", "short"),
    ("jena_weather/H", "short"),
    ("saugeenday/D", "short"),
    ("hierarchical_sales/D", "short"),
    ("ett1/H", "medium"),
    ("electricity/H", "medium"),
]


def _build_task_list(scope: str) -> list[tuple[str, str]]:
    if scope == "quick":
        return list(QUICK_TASKS)
    tasks = [(ds, "short") for ds in SHORT_DATASETS]
    if scope == "all":
        for ds in MED_LONG_DATASETS:
            tasks.append((ds, "medium"))
            tasks.append((ds, "long"))
    return tasks


def _load_completed_tasks(csv_path: str) -> dict[str, dict[str, str]]:
    done: dict[str, dict[str, str]] = {}
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[row["dataset"]] = row
    return done


def _save_comparison_plot(summaries: dict[str, dict[str, float]], out_dir: str) -> None:
    if len(summaries) < 1:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    names = list(summaries.keys())
    crps_vals = [summaries[n]["mean_CRPS"] for n in names]
    mase_vals = [summaries[n]["mean_MASE"] for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(6, 3 * len(names)), 4.5))
    b1 = ax.bar(x - w / 2, crps_vals, w, label="Mean CRPS (WQL, lower is better)")
    b2 = ax.bar(x + w / 2, mase_vals, w, label="Mean MASE (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("GIFT-Eval Zero-Shot Benchmark Comparison")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "gifteval_comparison.png"), dpi=140)
    plt.close(fig)


def evaluate_checkpoint_on_gifteval(
    model_tag: str,
    ckpt_path: str,
    gift_eval_dir: str,
    out_dir: str,
    scope: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    os.environ["GIFT_EVAL"] = os.path.abspath(gift_eval_dir)
    from gift_eval.data import Dataset
    from gluonts.ev.metrics import MAE, MASE, MSE, ND, SMAPE, MeanWeightedSumQuantileLoss
    from gluonts.model import evaluate_model
    from gluonts.time_feature import get_seasonality

    q_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    metrics = [
        MeanWeightedSumQuantileLoss(quantile_levels=q_levels),
        MASE(),
        SMAPE(),
        ND(),
        MAE(),
        MSE(forecast_type="mean"),
    ]

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{model_tag}_gifteval_{scope}.csv")
    completed = _load_completed_tasks(csv_path)

    model = load_trained_timeh2o(ckpt_path, device)
    tasks = _build_task_list(scope)
    fieldnames = ["dataset", "term", "CRPS", "MASE", "sMAPE", "ND", "MAE", "MSE"]

    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    print(f"=== Evaluating [{model_tag}] on GIFT-Eval (scope={scope}, {len(tasks)} tasks) ===", flush=True)
    for idx, (ds_name, term) in enumerate(tasks, 1):
        task_key = f"{ds_name}/{term}"
        if task_key in completed:
            print(f"  [{idx}/{len(tasks)}] {task_key:35s} -> [Cached] CRPS={completed[task_key]['CRPS']} | MASE={completed[task_key]['MASE']}", flush=True)
            continue

        t0 = time.perf_counter()
        try:
            # Determine univariate vs multivariate following official gift-eval notebook convention
            probe_ds = Dataset(name=ds_name, term=term, to_univariate=False)
            to_uni = probe_ds.target_dim > 1
            ds = Dataset(name=ds_name, term=term, to_univariate=to_uni)

            predictor = TimeH2OGluonTSPredictor(
                model=model,
                prediction_length=ds.prediction_length,
                device=device,
                batch_size=batch_size,
                enable_adapter=True,
            )
            season_num = get_seasonality(ds.freq)
            res_df = evaluate_model(
                predictor,
                test_data=ds.test_data,
                metrics=metrics,
                batch_size=batch_size,
                axis=None,
                mask_invalid_label=True,
                allow_nan_forecast=False,
                seasonality=season_num,
            )

            # Extract metric columns robustly across GluonTS versions
            def _pick(substrs: tuple[str, ...]) -> float:
                for col in res_df.columns:
                    if any(s in col for s in substrs):
                        return float(res_df[col].iloc[0])
                return float("nan")

            row = {
                "dataset": task_key,
                "term": term,
                "CRPS": f"{_pick(('mean_weighted_sum_quantile_loss', 'MeanWeightedSumQuantileLoss')):.5f}",
                "MASE": f"{_pick(('MASE',)):.5f}",
                "sMAPE": f"{_pick(('sMAPE', 'SMAPE')):.5f}",
                "ND": f"{_pick(('ND',)):.5f}",
                "MAE": f"{_pick(('MAE',)):.5f}",
                "MSE": f"{_pick(('MSE',)):.5f}",
            }
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
            completed[task_key] = row
            print(
                f"  [{idx}/{len(tasks)}] {task_key:35s} -> CRPS={row['CRPS']} | MASE={row['MASE']} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"  [{idx}/{len(tasks)}] {task_key:35s} -> [Skipped: {exc}]", flush=True)

    crps_list = [float(r["CRPS"]) for r in completed.values() if np.isfinite(float(r["CRPS"]))]
    mase_list = [float(r["MASE"]) for r in completed.values() if np.isfinite(float(r["MASE"]))]
    summary = {
        "model": model_tag,
        "ckpt": ckpt_path,
        "scope": scope,
        "evaluated_tasks": len(crps_list),
        "mean_CRPS": round(float(np.mean(crps_list)), 5) if crps_list else float("nan"),
        "geom_mean_CRPS": round(float(np.exp(np.mean(np.log(np.clip(crps_list, 1e-5, None))))), 5) if crps_list else float("nan"),
        "mean_MASE": round(float(np.mean(mase_list)), 5) if mase_list else float("nan"),
        "csv_path": csv_path,
    }
    print(f"=== [{model_tag}] Summary: Mean CRPS={summary['mean_CRPS']:.4f} | Mean MASE={summary['mean_MASE']:.4f} ===", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Official Salesforce GIFT-Eval Benchmark Runner for TimeH2O")
    p.add_argument("--gift-eval-dir", type=str, required=True, help="Path to downloaded Salesforce/GiftEval directory")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for CSV results & comparison plots")
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more `tag=/path/to/ckpt_best.pt` pairs (e.g. stage1_synth=... stage2_real=...)",
    )
    p.add_argument("--scope", type=str, default="short", choices=("quick", "short", "all"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    all_summaries: dict[str, dict[str, Any]] = {}
    for spec in args.models:
        if "=" in spec:
            tag, ckpt_p = spec.split("=", 1)
        else:
            tag, ckpt_p = Path_stem(spec), spec
        if not os.path.exists(ckpt_p):
            print(f"[Warn] Checkpoint not found for '{tag}': {ckpt_p}, skipping.", flush=True)
            continue
        all_summaries[tag] = evaluate_checkpoint_on_gifteval(
            model_tag=tag,
            ckpt_path=ckpt_p,
            gift_eval_dir=args.gift_eval_dir,
            out_dir=args.out_dir,
            scope=args.scope,
            batch_size=args.batch_size,
            device=device,
        )

    summary_json = os.path.join(args.out_dir, f"summary_{args.scope}.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    _save_comparison_plot(all_summaries, args.out_dir)
    print(f"=== Saved GIFT-Eval summary to {summary_json} ===", flush=True)
    return 0


def Path_stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


if __name__ == "__main__":
    raise SystemExit(main())

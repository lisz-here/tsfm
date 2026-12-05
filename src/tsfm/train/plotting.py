from __future__ import annotations

import json
import os
import shutil
from typing import Any
import torch


def append_jsonl(record: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _atomic_write_fig(fig, stage_dir: str, final_path: str) -> None:
    os.makedirs(stage_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
    bn = os.path.basename(final_path)
    stage_p = os.path.join(stage_dir, bn)
    tmp_p = final_path + ".tmp"
    fig.savefig(stage_p, dpi=140)
    if os.path.abspath(stage_dir) == os.path.abspath(os.path.dirname(final_path)):
        os.replace(stage_p, final_path)
    else:
        shutil.copyfile(stage_p, tmp_p)
        os.replace(tmp_p, final_path)
        os.remove(stage_p)


def save_training_curves_png(
    train_logs: list[dict[str, Any]],
    val_logs: list[dict[str, Any]],
    phase: str,
    stage_dir: str,
    save_dir: str,
) -> None:
    """Render live Loss / WQL / Covariate-Probe curves directly to `<save_dir>/training_curves.png`."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    has_probe = any("cov_gain_wql" in v for v in val_logs)
    ncols = 3 if has_probe else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.2))

    # Panel 1: Train Loss & Val Loss
    if train_logs:
        axes[0].plot([r["step"] for r in train_logs], [r["loss"] for r in train_logs], label="Train Loss", alpha=0.75)
    if val_logs:
        axes[0].plot([r["step"] for r in val_logs], [r["val_loss"] for r in val_logs], marker="o", lw=1.8, label="Val Loss")
    axes[0].set_title(f"[{phase}] Pinball Quantile Loss")
    axes[0].set_xlabel("Step")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    # Panel 2: Train WQL & Val WQL
    if train_logs:
        axes[1].plot([r["step"] for r in train_logs], [r["wql"] for r in train_logs], label="Train WQL", alpha=0.65)
    if val_logs:
        axes[1].plot([r["step"] for r in val_logs], [r["val_wql"] for r in val_logs], marker="s", lw=1.8, label="Val WQL")
    axes[1].set_title(f"[{phase}] Weighted Quantile Loss (WQL)")
    axes[1].set_xlabel("Step")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    # Panel 3 (Stage 2 Adapter only): Covariate Shuffle Ablation Gain
    if has_probe:
        p_steps = [r["step"] for r in val_logs if "cov_gain_wql" in r]
        p_gains = [r["cov_gain_wql"] for r in val_logs if "cov_gain_wql" in r]
        axes[2].axhline(0.0, color="gray", ls="--", lw=1.0)
        axes[2].plot(p_steps, p_gains, marker="D", color="tab:green", lw=1.8, label="Shuffled WQL - True WQL")
        axes[2].set_title("Covariate Causal Gain (>0 = Active)")
        axes[2].set_xlabel("Step")
        axes[2].grid(True, alpha=0.25)
        axes[2].legend()

    plt.tight_layout()
    _atomic_write_fig(fig, stage_dir, os.path.join(save_dir, "training_curves.png"))
    plt.close(fig)


@torch.no_grad()
def save_forecast_preview_png(
    model,
    sample_batch,
    phase: str,
    ctx_len: int,
    pred_len: int,
    device: torch.device,
    stage_dir: str,
    save_dir: str,
) -> None:
    """Plot 4 zero-shot multi-patch TTA forecasts with 10%-90% & 20%-80% quantile fan charts."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    was_training = model.training
    model.eval()
    win = ctx_len + pred_len

    if phase == "backbone":
        obs_w, clean_w = sample_batch
        n_show = min(4, obs_w.shape[0])
        ctx = obs_w[:n_show, :ctx_len].to(device)
        gt_fut = clean_w[:n_show, ctx_len:win].cpu().numpy()
        ctx_np = obs_w[:n_show, :ctx_len].cpu().numpy()
        preds = model.predict(ctx, pred_len=pred_len, enable_adapter=False).cpu().numpy()
    else:
        x_win, y_clean_tgt, obs_roles, _ = sample_batch
        n_show = min(4, x_win.shape[0])
        ctx = x_win[:n_show, :, :ctx_len].to(device)
        kf = x_win[:n_show, :, ctx_len:win].to(device)
        roles_dev = obs_roles[:n_show].to(device)
        gt_fut = y_clean_tgt[:n_show, ctx_len:win].cpu().numpy()
        ctx_np = x_win[:n_show, 0, :ctx_len].cpu().numpy()
        preds = model.predict(ctx, pred_len=pred_len, known_future_vars=kf, roles=roles_dev, enable_adapter=True).cpu().numpy()

    if was_training:
        model.train()

    # Show last min(256, ctx_len) history steps for crisp visual inspection
    tail_ctx = min(256, ctx_len)
    t_hist = range(ctx_len - tail_ctx, ctx_len)
    t_fut = range(ctx_len, ctx_len + pred_len)

    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    axes_flat = axes.flatten()
    for i in range(4):
        ax = axes_flat[i]
        if i >= n_show:
            ax.axis("off")
            continue
        ax.plot(t_hist, ctx_np[i, -tail_ctx:], color="tab:blue", lw=1.1, label="Observed Context")
        ax.plot(t_fut, gt_fut[i], color="black", lw=1.3, label="Clean Ground Truth")
        ax.plot(t_fut, preds[i, :, 4], color="tab:orange", lw=1.5, label="Pred Median (0.5)")
        ax.fill_between(t_fut, preds[i, :, 0], preds[i, :, 8], color="tab:orange", alpha=0.18, label="10%–90% Interval")
        ax.fill_between(t_fut, preds[i, :, 1], preds[i, :, 7], color="tab:orange", alpha=0.28, label="20%–80% Interval")
        ax.axvline(ctx_len, color="gray", ls="--", lw=0.9)
        ax.set_title(f"Val Sample #{i}")
        ax.grid(True, alpha=0.2)
        if i == 0:
            ax.legend(fontsize=8, loc="best")

    plt.tight_layout()
    _atomic_write_fig(fig, stage_dir, os.path.join(save_dir, "forecast_preview.png"))
    plt.close(fig)

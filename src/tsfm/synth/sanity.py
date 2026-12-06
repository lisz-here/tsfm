from __future__ import annotations

import os
import time
import torch

from .corruption import apply_corruption_filter
from .kernelsynth import generate_kernelsynth_batch
from .rng import make_generators
from .tcm import generate_tcm_batch
from .tsi import generate_fast_tsi_batch


def run_benchmark_and_sanity_plot(
    master_seed: int,
    seq_len: int,
    n_max_vars: int,
    max_lag: int,
    device: torch.device,
    save_plot_path: str | None = None,
) -> dict[str, float]:
    """Run quick throughput benchmark + save Sanity Check plot (clean vs observed & ACF)."""
    gen, _ = make_generators(master_seed, 999, 0, device)
    b_ks = 64 if device.type == "cuda" else 8
    b_tsi = 512 if device.type == "cuda" else 64
    b_tcm = 64 if device.type == "cuda" else 8

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ks = generate_kernelsynth_batch(b_ks, seq_len, gen, device, draws_per_kernel=4)
    ks_clean, ks_obs = apply_corruption_filter(ks, gen)
    if device.type == "cuda":
        torch.cuda.synchronize()
    rate_ks = ks.shape[0] / max(1e-6, time.perf_counter() - t0)

    t0 = time.perf_counter()
    tsi = generate_fast_tsi_batch(b_tsi, seq_len, gen, device)
    tsi_clean, tsi_obs = apply_corruption_filter(tsi, gen)
    if device.type == "cuda":
        torch.cuda.synchronize()
    rate_tsi = tsi.shape[0] / max(1e-6, time.perf_counter() - t0)

    t0 = time.perf_counter()
    tcm_x, tcm_roles, tcm_cal = generate_tcm_batch(b_tcm, seq_len, gen, device, n_max_vars, max_lag)
    tcm_clean, tcm_obs = apply_corruption_filter(tcm_x, gen, skip_mask=tcm_cal, inactive_mask=(tcm_roles < 0))
    if device.type == "cuda":
        torch.cuda.synchronize()
    rate_tcm = tcm_x.shape[0] / max(1e-6, time.perf_counter() - t0)

    assert torch.isfinite(ks_clean).all() and torch.isfinite(tsi_clean).all() and torch.isfinite(tcm_clean).all()
    assert (tcm_roles[:, 0] == 0).all()

    print(
        f"[Sanity Benchmark | {device}] "
        f"KernelSynth: {rate_ks:.1f} seq/s | FastTSI: {rate_tsi:.1f} seq/s | TCM: {rate_tcm:.1f} graph/s"
    )

    if save_plot_path:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[Sanity Plot] matplotlib not installed; skipping plot generation.", flush=True)
            return {"kernelsynth_seq_s": rate_ks, "tsi_seq_s": rate_tsi, "tcm_graph_s": rate_tcm}

        os.makedirs(os.path.dirname(os.path.abspath(save_plot_path)), exist_ok=True)
        fig, axes = plt.subplots(2, 2, figsize=(14, 7))
        axes[0, 0].plot(ks_clean[0].cpu().numpy(), label="clean", lw=1.2)
        axes[0, 0].plot(ks_obs[0].cpu().numpy(), label="observed", alpha=0.65, lw=0.9)
        axes[0, 0].set_title("KernelSynth (Dual-Channel)")
        axes[0, 0].legend()

        axes[0, 1].plot(tsi_clean[0].cpu().numpy(), label="clean", lw=1.2)
        axes[0, 1].plot(tsi_obs[0].cpu().numpy(), label="observed", alpha=0.65, lw=0.9)
        axes[0, 1].set_title("Fast TSI (Changepoints + Harmonics + Events)")
        axes[0, 1].legend()

        roles_0 = tcm_roles[0].cpu().numpy()
        axes[1, 0].plot(tcm_clean[0, 0].cpu().numpy(), label="Target (clean)", lw=1.3, color="black")
        shown = 0
        for slot in range(1, n_max_vars):
            if roles_0[slot] in (1, 2):
                lbl = "Known-Future" if roles_0[slot] == 1 else "Past-Only"
                axes[1, 0].plot(tcm_obs[0, slot].cpu().numpy(), alpha=0.6, lw=0.9, label=f"Cov {slot} ({lbl})")
                shown += 1
                if shown >= 2:
                    break
        axes[1, 0].set_title("TCM Target vs Causal Covariates")
        axes[1, 0].legend()

        lags_step = [l for l in (1, 4, 12, 24, 48) if l < seq_len]
        for name, arr, mk in (("KernelSynth ACF", ks_clean, "o"), ("FastTSI ACF", tsi_clean, "s")):
            x0 = arr - arr.mean(dim=-1, keepdim=True)
            var = (x0 * x0).sum(dim=-1) + 1e-8
            vals = [(x0[:, :-lag] * x0[:, lag:]).sum(dim=-1) / var for lag in lags_step]
            axes[1, 1].plot([str(l) for l in lags_step], torch.stack(vals, dim=-1).mean(dim=0).cpu().numpy(), marker=mk, label=name)
        axes[1, 1].set_title("Mean Autocorrelation Across Lags")
        axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig(save_plot_path, dpi=140)
        plt.close(fig)
        print(f"[Sanity Plot] Saved to {save_plot_path}")

    return {"kernelsynth_seq_s": rate_ks, "tsi_seq_s": rate_tsi, "tcm_graph_s": rate_tcm}

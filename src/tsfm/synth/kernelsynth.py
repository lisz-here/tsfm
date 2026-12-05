from __future__ import annotations

import math
import torch

from .rng import rand_log_uniform, rand_uniform


def _normalize_kernel_diag(K: torch.Tensor) -> torch.Tensor:
    diag_mean = torch.diagonal(K, dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).unsqueeze(-1)
    return K / diag_mean.clamp_min(1e-5)


@torch.no_grad()
def sample_base_kernel_batch(
    B: int,
    t: torch.Tensor,
    abs_diff: torch.Tensor,
    sq_dist: torch.Tensor,
    seq_len: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample B independent base covariance matrices in [B, L, L] across 4 kernel families."""
    device = t.device
    k_type = torch.randint(0, 4, (B,), generator=gen, device=device)

    # 0: Linear / Quadratic Trend Kernel
    c = rand_uniform((B, 1, 1), 0.0, 1.0, gen, device)
    offset = rand_uniform((B, 1, 1), 0.05, 0.5, gen, device)
    t_centered = t.view(1, -1, 1) - c
    K_lin = t_centered * t_centered.transpose(-1, -2) + offset
    K_lin = torch.where(torch.rand((B, 1, 1), generator=gen, device=device) < 0.30, K_lin.square(), K_lin)

    # 1: Periodic (ExpSineSquared) — mix canonical frequencies + broad log-uniform frequencies
    canonical = torch.tensor([7.0, 12.0, 14.0, 24.0, 30.0, 48.0, 52.0, 96.0, 168.0, 336.0], device=device)
    idx_p = torch.randint(0, len(canonical), (B, 1, 1), generator=gen, device=device)
    p_canon = canonical[idx_p] * rand_uniform((B, 1, 1), 0.90, 1.10, gen, device)
    p_broad = rand_log_uniform((B, 1, 1), 5.0, max(16.0, seq_len * 0.5), gen, device)
    period_steps = torch.where(
        torch.rand((B, 1, 1), generator=gen, device=device) < 0.65,
        p_canon,
        p_broad,
    ).clamp(min=4.0, max=float(seq_len))
    p_norm = period_steps / float(seq_len)
    ell_per = rand_log_uniform((B, 1, 1), 0.35, 2.5, gen, device)
    K_per = torch.exp(-2.0 * torch.sin(math.pi * abs_diff / p_norm).square() / ell_per.square())

    # 2: RBF Smooth Fluctuation Kernel
    ell_rbf = rand_log_uniform((B, 1, 1), 6.0 / seq_len, 0.65, gen, device)
    K_rbf = torch.exp(-0.5 * sq_dist / ell_rbf.square())

    # 3: Rational Quadratic Multi-Scale Kernel
    ell_rq = rand_log_uniform((B, 1, 1), 5.0 / seq_len, 0.50, gen, device)
    alpha_rq = rand_log_uniform((B, 1, 1), 0.2, 5.0, gen, device)
    K_rq = (1.0 + sq_dist / (2.0 * alpha_rq * ell_rq.square())).pow(-alpha_rq)

    kt = k_type.view(B, 1, 1)
    K = torch.where(kt == 0, K_lin, torch.where(kt == 1, K_per, torch.where(kt == 2, K_rbf, K_rq)))
    return _normalize_kernel_diag(K)


@torch.no_grad()
def generate_kernelsynth_batch(
    num_kernels_batch: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device,
    draws_per_kernel: int = 4,
) -> torch.Tensor:
    """
    GPU-batched Gaussian Process composite kernel synthesizer.
    Amortizes O(L^3) Cholesky across `draws_per_kernel` orthogonal realizations per random kernel tree.
    """
    B = num_kernels_batch
    t = torch.linspace(0.0, 1.0, seq_len, device=device, dtype=torch.float32)
    diff = (t[:, None] - t[None, :]).unsqueeze(0)
    abs_diff = diff.abs()
    sq_dist = diff.square()

    J = torch.randint(1, 6, (B, 1, 1), generator=gen, device=device)
    K_comp = sample_base_kernel_batch(B, t, abs_diff, sq_dist, seq_len, gen)

    for step in range(1, 5):
        active = step < J
        if not active.any():
            break
        K_next = sample_base_kernel_batch(B, t, abs_diff, sq_dist, seq_len, gen)
        w = rand_uniform((B, 1, 1), 0.3, 2.0, gen, device)
        is_add = torch.rand((B, 1, 1), generator=gen, device=device) < 0.65
        K_combined = _normalize_kernel_diag(torch.where(is_add, K_comp + w * K_next, K_comp * K_next))
        K_comp = torch.where(active, K_combined, K_comp)

    K_comp = 0.5 * (K_comp + K_comp.transpose(-1, -2))
    has_rough = torch.rand((B, 1, 1), generator=gen, device=device) < 0.25
    jitter = torch.where(
        has_rough,
        rand_log_uniform((B, 1, 1), 1e-3, 1.5e-2, gen, device),
        torch.full((B, 1, 1), 2e-4, device=device),
    )
    eye = torch.eye(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
    L_mat, info = torch.linalg.cholesky_ex(K_comp + jitter * eye)

    bad = info != 0
    if bad.any():
        bad_idx = bad.nonzero(as_tuple=True)[0]
        L_retry, info_retry = torch.linalg.cholesky_ex(K_comp[bad_idx] + 5e-3 * eye)
        still_bad = info_retry != 0
        if still_bad.any():
            sb_idx = still_bad.nonzero(as_tuple=True)[0]
            vals, vecs = torch.linalg.eigh(K_comp[bad_idx[sb_idx]])
            L_retry[sb_idx] = vecs * vals.clamp_min(1e-4).sqrt().unsqueeze(-2)
        L_mat[bad_idx] = L_retry

    z = torch.randn((B, seq_len, draws_per_kernel), generator=gen, device=device, dtype=torch.float32)
    return torch.bmm(L_mat, z).permute(0, 2, 1).reshape(B * draws_per_kernel, seq_len)

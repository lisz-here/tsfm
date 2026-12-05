from __future__ import annotations

import torch

from .rng import rand_log_uniform, rand_uniform, sample_student_t, std_along_time


@torch.no_grad()
def apply_corruption_filter(
    raw_series: torch.Tensor,
    gen: torch.Generator,
    skip_mask: torch.Tensor | None = None,
    inactive_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Dual-channel Layer 4 Real-World Imperfection Filter:
      - clean   : 100% finite supervision target (preserves zero-truncation & quantization)
      - observed: adds Student-t / heteroscedastic noise + scattered & contiguous block NaNs
    """
    orig_shape = raw_series.shape
    seq_len = orig_shape[-1]
    device = raw_series.device
    flat = raw_series.reshape(-1, seq_len)
    M = flat.shape[0]

    skip = skip_mask.reshape(M) if skip_mask is not None else torch.zeros(M, dtype=torch.bool, device=device)
    inactive = inactive_mask.reshape(M) if inactive_mask is not None else torch.zeros(M, dtype=torch.bool, device=device)

    normed = std_along_time(flat)
    base = torch.where(skip.unsqueeze(-1), flat, normed)

    # 1. Zero-inflation & lower-bound clamping (25%)
    do_clamp = (~skip) & (~inactive) & (torch.rand((M,), generator=gen, device=device) < 0.25)
    shift = rand_uniform((M, 1), -0.25, 1.15, gen, device)
    clean = torch.where(do_clamp.unsqueeze(-1), torch.clamp_min(base + shift, 0.0), base)

    # 2. Quantization staircase (20%)
    do_quant = (~skip) & (~inactive) & (torch.rand((M,), generator=gen, device=device) < 0.20)
    granularity = rand_log_uniform((M, 1), 4.0, 40.0, gen, device)
    clean = torch.where(do_quant.unsqueeze(-1), torch.round(clean * granularity) / granularity, clean)
    clean = torch.where(inactive.unsqueeze(-1), torch.zeros_like(clean), clean)
    clean = torch.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0)

    # 3. Heavy-tailed Student-t (30%) + heteroscedastic observation noise (35%)
    is_student = torch.rand((M, 1), generator=gen, device=device) < 0.30
    df = rand_uniform((M, 1), 2.5, 5.0, gen, device)
    noise_t = sample_student_t((M, seq_len), df, gen, device).clamp(-25.0, 25.0)
    noise_g = torch.randn((M, seq_len), generator=gen, device=device)
    raw_noise = torch.where(is_student, noise_t, noise_g)

    noise_scale = rand_uniform((M, 1), 0.02, 0.15, gen, device)
    is_hetero = torch.rand((M, 1), generator=gen, device=device) < 0.35
    hetero_env = torch.where(is_hetero, 0.5 + 0.7 * clean.abs(), torch.ones_like(clean))
    noisy = clean + (~skip & ~inactive).unsqueeze(-1).float() * raw_noise * noise_scale * hetero_env

    noisy = torch.where(do_clamp.unsqueeze(-1), torch.clamp_min(noisy, 0.0), noisy)
    noisy = torch.where(do_quant.unsqueeze(-1), torch.round(noisy * granularity) / granularity, noisy)

    # 4. Scattered (1%~5%) + Contiguous Block (5~50 steps) NaNs
    has_nan_inj = (~inactive) & (torch.rand((M,), generator=gen, device=device) < 0.65)
    p_scatter = rand_uniform((M, 1), 0.01, 0.05, gen, device)
    nan_mask = has_nan_inj.unsqueeze(-1) & (torch.rand((M, seq_len), generator=gen, device=device) < p_scatter)

    t_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    n_blocks = torch.randint(1, 4, (M, 1), generator=gen, device=device)
    for b_idx in range(3):
        blk_on = has_nan_inj.unsqueeze(-1) & (b_idx < n_blocks)
        blk_len = torch.randint(5, 51, (M, 1), generator=gen, device=device)
        blk_start = torch.randint(0, max(1, seq_len - 5), (M, 1), generator=gen, device=device)
        nan_mask = nan_mask | (blk_on & (t_idx >= blk_start) & (t_idx < blk_start + blk_len))

    observed = torch.where(nan_mask, torch.full_like(noisy, float("nan")), noisy)
    observed = torch.where(inactive.unsqueeze(-1), torch.zeros_like(observed), observed)
    return clean.reshape(orig_shape), observed.reshape(orig_shape)

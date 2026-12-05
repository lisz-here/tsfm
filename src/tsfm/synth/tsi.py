from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .rng import rand_log_uniform, rand_uniform


@torch.no_grad()
def generate_fast_tsi_batch(
    B: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """O(L) structural series: regime-switching trend + multi-harmonic seasonality + promo spikes."""
    t = torch.linspace(0.0, 1.0, seq_len, device=device, dtype=torch.float32).unsqueeze(0)
    t_idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)

    # 1. Piecewise linear/exponential trend + 1~3 changepoints
    slope = rand_uniform((B, 1), -3.0, 3.0, gen, device)
    trend = slope * t
    has_exp = torch.rand((B, 1), generator=gen, device=device) < 0.25
    exp_rate = rand_uniform((B, 1), -2.0, 2.0, gen, device)
    exp_term = rand_uniform((B, 1), -1.0, 1.0, gen, device) * (
        torch.expm1(exp_rate * t) / exp_rate.abs().clamp_min(0.5)
    )
    trend = trend + torch.where(has_exp, exp_term, torch.zeros_like(trend))

    for cp_prob in (0.65, 0.35, 0.15):
        active_cp = (torch.rand((B, 1), generator=gen, device=device) < cp_prob).float()
        cp = torch.randint(seq_len // 6, (5 * seq_len) // 6, (B, 1), generator=gen, device=device)
        t_cp = cp.float() / float(seq_len)
        after = (t_idx >= cp).float()
        d_slope = rand_uniform((B, 1), -4.0, 4.0, gen, device)
        l_shift = (
            rand_uniform((B, 1), -1.5, 1.5, gen, device)
            * (torch.rand((B, 1), generator=gen, device=device) < 0.6).float()
        )
        trend = trend + active_cp * after * (d_slope * (t - t_cp) + l_shift)

    # 2. Asymmetric multi-harmonic Fourier seasonality (additive + multiplicative)
    canonical = torch.tensor([7.0, 12.0, 14.0, 24.0, 30.0, 48.0, 96.0, 168.0, 336.0], device=device)
    s_add = torch.zeros((B, seq_len), device=device, dtype=torch.float32)
    s_mul = torch.zeros((B, seq_len), device=device, dtype=torch.float32)
    num_modes = torch.randint(1, 4, (B, 1), generator=gen, device=device)

    for m in range(3):
        mode_on = (m < num_modes).float()
        idx_p = torch.randint(0, len(canonical), (B, 1), generator=gen, device=device)
        p_canon = canonical[idx_p] * rand_uniform((B, 1), 0.95, 1.05, gen, device)
        p_broad = rand_log_uniform((B, 1), 5.0, max(16.0, seq_len * 0.45), gen, device)
        period = torch.where(torch.rand((B, 1), generator=gen, device=device) < 0.70, p_canon, p_broad)
        max_h = torch.randint(2, 6, (B, 1), generator=gen, device=device)

        wave = torch.zeros((B, seq_len), device=device, dtype=torch.float32)
        for h in range(1, 5):
            h_on = (h < max_h).float()
            amp_a = torch.randn((B, 1), generator=gen, device=device) / float(h)
            amp_b = torch.randn((B, 1), generator=gen, device=device) / float(h)
            angle = (2.0 * math.pi * float(h)) * (t_idx / period)
            wave = wave + h_on * (amp_a * torch.sin(angle) + amp_b * torch.cos(angle))

        to_mul = (torch.rand((B, 1), generator=gen, device=device) < 0.30).float()
        s_mul = s_mul + mode_on * to_mul * wave * 0.35
        s_add = s_add + mode_on * (1.0 - to_mul) * wave

    # 3. Event impulses + exponential decay + demand cannibalization dip
    events = torch.zeros((B, seq_len), device=device, dtype=torch.float32)
    has_events = (torch.rand((B, 1), generator=gen, device=device) < 0.45).float()
    num_ev = torch.randint(1, 6, (B, 1), generator=gen, device=device)
    for e in range(5):
        ev_on = has_events * (e < num_ev).float()
        pos = torch.randint(0, seq_len, (B, 1), generator=gen, device=device).float()
        dt = t_idx - pos
        valid = (dt >= 0.0).float()
        sign = torch.where(torch.rand((B, 1), generator=gen, device=device) < 0.65, 1.0, -1.0)
        amp = sign * rand_uniform((B, 1), 1.5, 4.5, gen, device)
        tau = rand_uniform((B, 1), 1.0, 10.0, gen, device)
        pulse = valid * amp * torch.exp(-dt.clamp_min(0.0) / tau)
        has_dip = (torch.rand((B, 1), generator=gen, device=device) < 0.25).float()
        dip = valid * has_dip * (-0.35 * amp) * torch.exp(-((dt - tau * 1.5).square()) / (2.0 * tau.square()))
        events = events + ev_on * (pulse + dip)

    raw_eps = torch.randn((B, 1, seq_len + 15), generator=gen, device=device) * 0.12
    decay_k = torch.exp(-torch.arange(16, device=device, dtype=torch.float32) / 3.5).view(1, 1, 16)
    bg = F.conv1d(raw_eps, decay_k).squeeze(1)

    return trend * (1.0 + s_mul) + s_add + events + bg


@torch.no_grad()
def generate_calendar_exogenous_batch(
    B: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic / quasi-periodic switches, promo flags, and step price ladders."""
    t_idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
    kind = torch.randint(0, 3, (B, 1), generator=gen, device=device)

    periods = torch.tensor([7.0, 12.0, 24.0, 48.0, 168.0], device=device)
    p = periods[torch.randint(0, len(periods), (B, 1), generator=gen, device=device)]
    phase = rand_uniform((B, 1), 0.0, 1.0, gen, device) * p
    duty = rand_uniform((B, 1), 0.15, 0.40, gen, device)
    cal_flag = (((t_idx + phase) % p) / p < duty).float()

    promo = torch.zeros((B, seq_len), device=device, dtype=torch.float32)
    for _ in range(4):
        on = (torch.rand((B, 1), generator=gen, device=device) < 0.6).float()
        start = torch.randint(0, max(1, seq_len - 10), (B, 1), generator=gen, device=device).float()
        width = torch.randint(2, 12, (B, 1), generator=gen, device=device).float()
        promo = torch.maximum(promo, on * ((t_idx >= start) & (t_idx < start + width)).float())

    ladder = torch.zeros((B, seq_len), device=device, dtype=torch.float32)
    for _ in range(3):
        cp = torch.randint(seq_len // 8, (7 * seq_len) // 8, (B, 1), generator=gen, device=device).float()
        step_val = rand_uniform((B, 1), -1.5, 1.5, gen, device)
        ladder = ladder + step_val * (t_idx >= cp).float()

    return torch.where(kind == 0, cal_flag, torch.where(kind == 1, promo, ladder))

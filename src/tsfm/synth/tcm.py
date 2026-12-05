from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .kernelsynth import generate_kernelsynth_batch
from .rng import rand_uniform, std_along_time
from .tsi import generate_calendar_exogenous_batch, generate_fast_tsi_batch


@torch.no_grad()
def generate_tcm_batch(
    B: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device,
    n_max: int = 12,
    max_lag: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-CPU-sync batched Temporal Causal Model (TCM / CauKer) over random DAGs.
    Returns:
      values : [B, n_max, L] float32 (row 0 is guaranteed Target)
      role_id: [B, n_max] int8 (0=target, 1=known_future, 2=past_only, 3=distractor, -1=padding)
      is_cal : [B, n_max] bool (binary/step exogenous indicator)
    """
    total_slots = B * n_max
    n_gp_kernels = max(8, B // 2)
    gp_pool = generate_kernelsynth_batch(n_gp_kernels, seq_len, gen, device, draws_per_kernel=4)
    tsi_needed = max(B, total_slots - gp_pool.shape[0])
    tsi_pool = generate_fast_tsi_batch(tsi_needed, seq_len, gen, device)
    cont_pool = torch.cat([gp_pool, tsi_pool], dim=0)[:total_slots]
    perm = torch.randperm(total_slots, generator=gen, device=device)
    base_exo = cont_pool[perm].view(B, n_max, seq_len)

    cal_exo = generate_calendar_exogenous_batch(total_slots, seq_len, gen, device).view(B, n_max, seq_len)
    use_cal = torch.rand((B, n_max, 1), generator=gen, device=device) < 0.25
    X = torch.where(use_cal, cal_exo, base_exo)
    is_cal_slot = use_cal.squeeze(-1)

    endo_pool = generate_fast_tsi_batch(total_slots, seq_len, gen, device).view(B, n_max, seq_len)

    n_dag = torch.randint(3, 10, (B,), generator=gen, device=device)
    n_dist = torch.randint(1, 3, (B,), generator=gen, device=device)
    n_roots = torch.clamp(n_dag // 2, min=1, max=4)

    P_MAX = 4
    H_DIM = 16
    t_arange = torch.arange(seq_len, device=device).view(1, 1, seq_len)

    for j in range(1, 9):
        is_child = (j >= n_roots) & (j < n_dag)
        if not is_child.any():
            continue

        deg = torch.randint(1, min(P_MAX, j) + 1, (B,), generator=gen, device=device)
        parent_idx = torch.randint(0, j, (B, P_MAX), generator=gen, device=device)
        parent_idx[:, 0] = j - 1
        active_p = (torch.arange(P_MAX, device=device).unsqueeze(0) < deg.unsqueeze(1)).float()

        gather_idx = parent_idx.unsqueeze(-1).expand(B, P_MAX, seq_len)
        pa_series = torch.gather(X[:, :j, :], dim=1, index=gather_idx)

        raw_lag = torch.randint(1, max_lag + 1, (B, P_MAX, 1), generator=gen, device=device)
        is_inst = torch.rand((B, P_MAX, 1), generator=gen, device=device) < 0.35
        lags = torch.where(is_inst, torch.zeros_like(raw_lag), raw_lag)
        lagged_t = (t_arange - lags).clamp_min(0)
        pa_lagged = torch.gather(pa_series, dim=2, index=lagged_t)

        pa_norm = std_along_time(pa_lagged) * active_p.unsqueeze(-1)
        mlp_in = pa_norm.transpose(1, 2)

        scale_w1 = (1.5 * torch.rsqrt(deg.float().clamp_min(1.0))).view(B, 1, 1)
        W1 = torch.randn((B, P_MAX, H_DIM), generator=gen, device=device) * scale_w1
        b1 = rand_uniform((B, 1, H_DIM), -0.4, 0.4, gen, device)
        h_pre = torch.bmm(mlp_in, W1) + b1

        act_type = torch.randint(0, 4, (B, 1, 1), generator=gen, device=device)
        h_act = torch.where(
            act_type == 0,
            torch.tanh(h_pre),
            torch.where(
                act_type == 1,
                F.leaky_relu(h_pre, 0.2),
                torch.where(act_type == 2, F.silu(h_pre), torch.sin(h_pre)),
            ),
        )
        W2 = torch.randn((B, H_DIM, 1), generator=gen, device=device) / math.sqrt(H_DIM)
        causal_out = torch.bmm(h_act, W2).squeeze(-1)

        alpha = rand_uniform((B, 1), 0.55, 0.90, gen, device)
        child_traj = (
            torch.sqrt(alpha) * std_along_time(causal_out)
            + torch.sqrt(1.0 - alpha) * std_along_time(endo_pool[:, j, :])
        )

        X[:, j, :] = torch.where(is_child.unsqueeze(-1), child_traj, X[:, j, :])
        is_cal_slot[:, j] = torch.where(is_child, torch.zeros_like(is_cal_slot[:, j]), is_cal_slot[:, j])

    slot_idx = torch.arange(n_max, device=device).unsqueeze(0).expand(B, n_max)
    target_node = (n_dag - 1).unsqueeze(1)
    n_dag_col = n_dag.unsqueeze(1)
    n_total_col = (n_dag + n_dist).unsqueeze(1)

    kf_prob = torch.where(
        is_cal_slot,
        torch.full((B, n_max), 0.85, device=device),
        torch.full((B, n_max), 0.50, device=device),
    )
    cov_role = torch.where(torch.rand((B, n_max), generator=gen, device=device) < kf_prob, 1, 2)

    raw_roles = torch.full((B, n_max), -1, dtype=torch.int8, device=device)
    raw_roles = torch.where(slot_idx < target_node, cov_role.to(torch.int8), raw_roles)
    raw_roles = torch.where(slot_idx == target_node, torch.zeros_like(raw_roles), raw_roles)
    raw_roles = torch.where(
        (slot_idx >= n_dag_col) & (slot_idx < n_total_col),
        torch.full_like(raw_roles, 3),
        raw_roles,
    )

    rand_key = torch.rand((B, n_max), generator=gen, device=device)
    sort_key = torch.where(
        raw_roles == 0,
        torch.full_like(rand_key, -1.0),
        torch.where(raw_roles > 0, rand_key, 2.0 + slot_idx.float() * 0.01),
    )
    perm_idx = torch.argsort(sort_key, dim=1)

    out_X = torch.gather(X, dim=1, index=perm_idx.unsqueeze(-1).expand(-1, -1, seq_len))
    out_roles = torch.gather(raw_roles, dim=1, index=perm_idx)
    out_is_cal = torch.gather(is_cal_slot, dim=1, index=perm_idx)
    out_X = torch.where((out_roles < 0).unsqueeze(-1), torch.zeros_like(out_X), out_X)
    return out_X, out_roles, out_is_cal

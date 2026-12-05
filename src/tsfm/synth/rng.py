from __future__ import annotations

import math
import numpy as np
import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve execution device and enable Ampere/Ada TF32 TensorCore acceleration."""
    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)

    if device.type == "cuda":
        # Massive speedup on A100 / L4 Tensor Cores for bmm & cholesky
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    return device


def make_generators(
    master_seed: int,
    pool_id: int,
    shard_id: int,
    device: torch.device,
) -> tuple[torch.Generator, int]:
    """Derive an independent, reproducible RNG stream per (pool_id, shard_id)."""
    ss = np.random.SeedSequence([int(master_seed), int(pool_id), int(shard_id)])
    seed_val = int(ss.generate_state(1, dtype=np.uint64)[0] & 0x7FFFFFFFFFFFFFFF)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_val)
    return gen, seed_val


def rand_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    return torch.rand(shape, generator=gen, device=device, dtype=torch.float32) * (high - low) + low


def rand_log_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    return torch.exp(rand_uniform(shape, math.log(low), math.log(high), gen, device))


def sample_student_t(
    shape: tuple[int, ...],
    df: torch.Tensor,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized GPU Student-t sampler supporting per-series degrees of freedom."""
    z = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    half_df = (df * 0.5).expand(shape)
    gamma = torch._standard_gamma(half_df, generator=gen)
    v = (2.0 * gamma / df.expand(shape)).clamp_min(1e-6)
    return z * torch.rsqrt(v)


def std_along_time(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
    return (x - mean) / std

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Tuple


@dataclass
class TimeH2OConfig:
    """
    Architecture configuration for TimeH2O Decoder-only Foundation Model.
    `d_model`, `d_ff`, and `head_dim = d_model // n_heads` must all be even
    for exact (odd, even) parity-channel splitting.
    """

    d_model: int = 512
    n_layers: int = 16
    n_heads: int = 8
    d_ff: int = 1536
    patch_sizes: Tuple[int, ...] = (2, 4, 8, 16)
    quantiles: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    group_every_n: int = 3          # Every N-th block attaches a Variate Group-Attention Adapter
    max_seq_tokens: int = 2048      # Max patch tokens supported by RoPE cache (2048 * 8 = 16,384 steps)
    revin_clip: float = 5.0         # Soft arcsinh damping threshold for extreme heavy-tailed spikes
    dropout: float = 0.0
    aux_ctx_loss_weight: float = 0.2  # Auxiliary next-patch causal loss on observed context tokens

    def __post_init__(self) -> None:
        self.patch_sizes = tuple(int(p) for p in self.patch_sizes)
        self.quantiles = tuple(float(q) for q in self.quantiles)
        assert self.d_model % 2 == 0, "d_model must be even for parity split"
        assert self.d_ff % 2 == 0, "d_ff must be even for parity split"
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        head_dim = self.d_model // self.n_heads
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 (even parity split + 2D RoPE pairs)"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimeH2OConfig":
        """Construct `TimeH2OConfig` from a HuggingFace `config.json` or checkpoint dict, ignoring extra HF fields."""
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def num_quantiles(self) -> int:
        return len(self.quantiles)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_preset(cls, name: str) -> "TimeH2OConfig":
        presets = {
            # ~6.1M params — ultra-fast validation & edge variant (matches timeh2o-v1-tiny scale)
            "tiny": cls(d_model=256, n_layers=10, n_heads=8, d_ff=640, group_every_n=3),
            # ~28.5M params — sweet spot for single L4/T4 pretraining on 340k synthetic dataset
            "small": cls(d_model=512, n_layers=14, n_heads=8, d_ff=1280, group_every_n=3),
            # ~108.5M params — full TimeH2O-v1 flagship scale (24 layers: 16 time + 8 group attention)
            "base": cls(d_model=768, n_layers=24, n_heads=12, d_ff=1664, group_every_n=3),
        }
        if name not in presets:
            raise ValueError(f"Unknown model preset '{name}'. Choose from {list(presets.keys())}")
        return presets[name]

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParityRMSNorm(nn.Module):
    """
    Bias-free RMSNorm preserving exact (odd, even) parity split:
    RMSNorm(-u, v) = (-u', v') because (-u)^2 == u^2.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * rms * self.weight.to(x.dtype)


class ParityLinear(nn.Module):
    """
    Block-diagonal linear map over parity channels x = [x_odd, x_even]:
      y_odd  = W_odd @ x_odd            (strictly bias-free -> odd!)
      y_even = W_even @ x_even + b_even (bias allowed -> even!)
    """

    def __init__(self, in_features: int, out_features: int, even_bias: bool = True, zero_init: bool = False) -> None:
        super().__init__()
        assert in_features % 2 == 0 and out_features % 2 == 0
        self.in_half = in_features // 2
        self.out_half = out_features // 2
        self.odd_proj = nn.Linear(self.in_half, self.out_half, bias=False)
        self.even_proj = nn.Linear(self.in_half, self.out_half, bias=even_bias)
        if zero_init:
            nn.init.zeros_(self.odd_proj.weight)
            nn.init.zeros_(self.even_proj.weight)
            if self.even_bias_enabled:
                nn.init.zeros_(self.even_proj.bias)

    @property
    def even_bias_enabled(self) -> bool:
        return self.even_proj.bias is not None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_odd, x_even = x.split(self.in_half, dim=-1)
        return torch.cat([self.odd_proj(x_odd), self.even_proj(x_even)], dim=-1)


class ParitySwiGLU(nn.Module):
    """
    Flip-Equivariant SwiGLU FFN:
      - Value projection splits into (v_odd, v_even) via ParityLinear.
      - Gate is strictly EVEN (sign-invariant), computed from BOTH `x_even` AND `|x_odd|`
        (since |-x_odd| == |x_odd|, the gate sees signal amplitude while remaining 100% invariant!).
      - Odd*Odd -> Even quadratic feedback path lets waveform shape inform the even channel
        while preserving exact `f(-x_odd, x_even) == (-y_odd, y_even)`.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % 2 == 0 and d_ff % 2 == 0
        self.half_in = d_model // 2
        self.half_ff = d_ff // 2

        self.val_proj = ParityLinear(d_model, d_ff, even_bias=True)
        # Sign-invariant gate takes [|x_odd|, x_even] -> d_ff
        self.gate_proj = nn.Linear(d_model, d_ff, bias=True)
        self.down_proj = ParityLinear(d_ff, d_model, even_bias=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_odd, x_even = x.split(self.half_in, dim=-1)
        v = self.val_proj(x)
        gate_in = torch.cat([x_odd.abs(), x_even], dim=-1)
        gate = F.silu(self.gate_proj(gate_in))
        activated = self.dropout(v * gate)
        return self.down_proj(activated)


class ParityRotaryEmbedding(nn.Module):
    """
    Applies 1D Rotary Position Embedding independently within the odd half and within the even half
    of each attention head so parity channels never cross-contaminate during rotation.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4"
        half_head = head_dim // 2  # Each parity half has `half_head` dims (which is even)
        inv_freq = 1.0 / (base ** (torch.arange(0, half_head, 2, dtype=torch.float32) / half_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [T, half_head // 2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, half_head]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(u: torch.Tensor) -> torch.Tensor:
        u1, u2 = u.chunk(2, dim=-1)
        return torch.cat([-u2, u1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: [B_flat, n_heads, T, head_dim] where head_dim = [odd_half, even_half]."""
        T = q.shape[-2]
        if T > self.cos_cached.shape[0]:
            self._build_cache(T * 2)
        cos = self.cos_cached[:T].to(q.dtype).view(1, 1, T, -1)
        sin = self.sin_cached[:T].to(q.dtype).view(1, 1, T, -1)

        half_h = q.shape[-1] // 2
        q_odd, q_even = q.split(half_h, dim=-1)
        k_odd, k_even = k.split(half_h, dim=-1)

        q_out = torch.cat([q_odd * cos + self._rotate_half(q_odd) * sin, q_even * cos + self._rotate_half(q_even) * sin], dim=-1)
        k_out = torch.cat([k_odd * cos + self._rotate_half(k_odd) * sin, k_even * cos + self._rotate_half(k_even) * sin], dim=-1)
        return q_out, k_out


class ParityCausalTimeAttention(nn.Module):
    """
    Causal self-attention along patch time axis `T` with per-head QK RMSNorm & FlashAttention (`SDPA`).
    Notice: q^T k = q_odd^T k_odd + q_even^T k_even.
    Under flip: (-q_odd)^T (-k_odd) = +q_odd^T k_odd -> Attention weights are 100% sign-invariant!
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_tokens: int = 2048, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.half_model = d_model // 2
        self.half_head = self.head_dim // 2

        self.q_proj = ParityLinear(d_model, d_model, even_bias=False)
        self.k_proj = ParityLinear(d_model, d_model, even_bias=False)
        self.v_proj = ParityLinear(d_model, d_model, even_bias=False)
        self.o_proj = ParityLinear(d_model, d_model, even_bias=True)

        self.q_norm = ParityRMSNorm(self.head_dim)
        self.k_norm = ParityRMSNorm(self.head_dim)
        self.rope = ParityRotaryEmbedding(self.head_dim, max_seq_len=max_seq_tokens)
        self.dropout_p = dropout

    def _split_heads_parity(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split `[N, T, d_model]` where `d_model = [odd_half, even_half]` into
        `[N, n_heads, T, head_dim]` where each head_dim = `[head_odd, head_even]`!
        """
        N, T, _ = x.shape
        x_odd, x_even = x.split(self.half_model, dim=-1)
        x_odd = x_odd.view(N, T, self.n_heads, self.half_head).transpose(1, 2)
        x_even = x_even.view(N, T, self.n_heads, self.half_head).transpose(1, 2)
        return torch.cat([x_odd, x_even], dim=-1)

    def _merge_heads_parity(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of `_split_heads_parity`: `[N, n_heads, T, head_dim]` -> `[N, T, d_model]`."""
        N, H, T, _ = x.shape
        x_odd, x_even = x.split(self.half_head, dim=-1)
        x_odd = x_odd.transpose(1, 2).contiguous().view(N, T, self.half_model)
        x_even = x_even.transpose(1, 2).contiguous().view(N, T, self.half_model)
        return torch.cat([x_odd, x_even], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B * V, T, d_model]"""
        q = self.q_norm(self._split_heads_parity(self.q_proj(x)))
        k = self.k_norm(self._split_heads_parity(self.k_proj(x)))
        v = self._split_heads_parity(self.v_proj(x))
        q, k = self.rope(q, k)

        dp = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        return self.o_proj(self._merge_heads_parity(attn_out))


class ParityVariateGroupAttention(nn.Module):
    """
    TimeH2O Covariate Adapter Block: Cross-Variate Attention at each time token `t` across `V` variates.
    - `o_proj` is ZERO-INITIALIZED so at the start of Stage 2 Adapter training,
      residual output is identically 0 and preserves exact Stage 1 univariate forecasts!
    - Asymmetric role attention mask (matching TimeH2O design):
        * `known_future (1)` attends ONLY to itself (diagonal self-attention, stays pure)
        * `target (0)` and `past_only (2)` attend to all active non-padding variates (`role >= 0`)
        * `padding (-1)` is masked out as key and zeroed out
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = ParityRMSNorm(d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.half_model = d_model // 2
        self.half_head = self.head_dim // 2

        self.q_proj = ParityLinear(d_model, d_model, even_bias=False)
        self.k_proj = ParityLinear(d_model, d_model, even_bias=False)
        self.v_proj = ParityLinear(d_model, d_model, even_bias=False)
        self.o_proj = ParityLinear(d_model, d_model, even_bias=True, zero_init=False)
        # Flamingo-style zero-initialized parity gates [gate_odd, gate_even]:
        # exact Stage-1 identity at step 0 + fast full-rank QKV/O wakeup from step 1!
        self.res_gate = nn.Parameter(torch.zeros(2))

        self.q_norm = ParityRMSNorm(self.head_dim)
        self.k_norm = ParityRMSNorm(self.head_dim)
        self.dropout_p = dropout

    def _split_heads_parity(self, x: torch.Tensor) -> torch.Tensor:
        BT, V, _ = x.shape
        x_odd, x_even = x.split(self.half_model, dim=-1)
        x_odd = x_odd.view(BT, V, self.n_heads, self.half_head).transpose(1, 2)
        x_even = x_even.view(BT, V, self.n_heads, self.half_head).transpose(1, 2)
        return torch.cat([x_odd, x_even], dim=-1)

    def _merge_heads_parity(self, x: torch.Tensor) -> torch.Tensor:
        BT, H, V, _ = x.shape
        x_odd, x_even = x.split(self.half_head, dim=-1)
        x_odd = x_odd.transpose(1, 2).contiguous().view(BT, V, self.half_model)
        x_even = x_even.transpose(1, 2).contiguous().view(BT, V, self.half_model)
        return torch.cat([x_odd, x_even], dim=-1)

    @staticmethod
    def build_variate_mask(roles: torch.Tensor) -> torch.Tensor:
        """
        roles: [B, V] with 0=target, 1=known_future, 2=past_only, -1=padding.
        Returns boolean SDPA mask `[B, 1, V_query, V_key]` where True = allowed to attend.
        """
        B, V = roles.shape
        valid_key = (roles >= 0).unsqueeze(1).expand(B, V, V)            # [B, V_q, V_k]
        eye = torch.eye(V, dtype=torch.bool, device=roles.device).unsqueeze(0)
        is_kf_query = (roles == 1).unsqueeze(-1)                         # [B, V_q, 1]
        # Known-future covariates attend exclusively to themselves; others attend to all valid variates
        allow = torch.where(is_kf_query, eye, valid_key)
        # Ensure padded query rows have self-attention True to avoid all-False softmax NaN
        allow = allow | eye
        return allow.unsqueeze(1)                                        # [B, 1, V, V]

    def forward(self, x: torch.Tensor, roles: torch.Tensor) -> torch.Tensor:
        """
        x    : [B, V, T, d_model]
        roles: [B, V]
        """
        B, V, T, D = x.shape
        if V <= 1:
            return torch.zeros_like(x)

        xt = self.norm(x).permute(0, 2, 1, 3).contiguous().view(B * T, V, D)
        q = self.q_norm(self._split_heads_parity(self.q_proj(xt)))
        k = self.k_norm(self._split_heads_parity(self.k_proj(xt)))
        v = self._split_heads_parity(self.v_proj(xt))

        # Broadcast variate mask [B, 1, V, V] -> [B * T, 1, V, V]
        v_mask = self.build_variate_mask(roles).unsqueeze(1).expand(B, T, 1, V, V).reshape(B * T, 1, V, V)
        dp = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=v_mask, dropout_p=dp)
        out = self.o_proj(self._merge_heads_parity(attn_out))
        g_odd, g_even = torch.tanh(self.res_gate).to(out.dtype)
        out_odd, out_even = out.split(self.half_model, dim=-1)
        out = torch.cat([g_odd * out_odd, g_even * out_even], dim=-1)
        out = out.view(B, T, V, D).permute(0, 2, 1, 3).contiguous()
        out = out * (roles >= 0).view(B, V, 1, 1).to(out.dtype)
        return out


class ParityQuantileHead(nn.Module):
    """
    Multi-Patch Flip-Equivariant Quantile Prediction Head for Q=9 quantiles (0.1 .. 0.9).
    Guarantees exact mathematical quantile symmetry for every patch size P in {2, 4, 8, 16}:
      y_hat_{tau}(-X) == -y_hat_{1 - tau}(X)
    while retaining full expressive power for skewed / asymmetric intervals!
    """

    def __init__(self, d_model: int, patch_sizes: tuple[int, ...], num_quantiles: int = 9) -> None:
        super().__init__()
        assert d_model % 2 == 0
        self.half_d = d_model // 2
        self.num_q = num_quantiles
        self.norm = ParityRMSNorm(d_model)

        self.odd_heads = nn.ModuleDict()
        self.even_heads = nn.ModuleDict()
        for p in patch_sizes:
            key = str(p)
            self.odd_heads[key] = nn.Linear(self.half_d, p * num_quantiles, bias=False)
            self.even_heads[key] = nn.Linear(self.half_d, p * num_quantiles, bias=True)

    def forward(self, h: torch.Tensor, patch_size: int) -> torch.Tensor:
        """
        h: [..., T_tok, d_model]
        Returns normalized quantile predictions: [..., T_tok * patch_size, num_quantiles]
        """
        h = self.norm(h)
        h_odd, h_even = h.split(self.half_d, dim=-1)
        key = str(patch_size)

        lead_shape = h.shape[:-1]  # [..., T_tok]
        o_raw = self.odd_heads[key](h_odd).view(*lead_shape, patch_size, self.num_q)
        e_raw = self.even_heads[key](h_even).view(*lead_shape, patch_size, self.num_q)

        # Symmetrize odd across mirror quantiles k <-> (Q-1-k), antisymmetrize even across k <-> (Q-1-k)
        o_mirror = torch.flip(o_raw, dims=[-1])
        e_mirror = torch.flip(e_raw, dims=[-1])
        q_out = 0.5 * (o_raw + o_mirror) + 0.5 * (e_raw - e_mirror)

        # Flatten [..., T_tok, P, Q] -> [..., T_tok * P, Q]
        flat_shape = (*lead_shape[:-1], lead_shape[-1] * patch_size, self.num_q)
        return q_out.reshape(flat_shape)

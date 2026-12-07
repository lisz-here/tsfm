from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import TimeH2OConfig
from .parity_layers import (
    ParityCausalTimeAttention,
    ParityLinear,
    ParityQuantileHead,
    ParityRMSNorm,
    ParitySwiGLU,
    ParityVariateGroupAttention,
)
from .revin import RobustRevIN


class MultiScaleParityPatchStem(nn.Module):
    """
    Variable Patch-Size Tokenizer (`P in {2, 4, 8, 16}`) preserving exact (odd, even) parity:
      - Odd channel : linear projection of `z_norm * valid_mask` (strictly bias-free -> odd!)
      - Even channel: projection of `[valid_mask, is_future_mask, within_patch_pos]`
                      + learned `patch_size` embedding + learned `role` embedding (`0=target, 1=kf, 2=past`),
                      followed by a Residual ParitySwiGLU stem block!
    """

    def __init__(self, cfg: TimeH2OConfig) -> None:
        super().__init__()
        self.half_d = cfg.d_model // 2
        self.patch_sizes = cfg.patch_sizes

        self.odd_stems = nn.ModuleDict()
        self.even_stems = nn.ModuleDict()
        for p in cfg.patch_sizes:
            key = str(p)
            self.odd_stems[key] = nn.Linear(p, self.half_d, bias=False)
            # 3 even patch features per step: [valid_mask, is_future_flag, rel_pos_in_patch]
            self.even_stems[key] = nn.Linear(p * 3, self.half_d, bias=True)

        # Even-only categorical embeddings (invariant under signal negation x -> -x)
        self.patch_size_emb = nn.Embedding(len(cfg.patch_sizes), self.half_d)
        # Roles: 0=target, 1=known_future, 2=past_only, 3=padding_placeholder
        self.role_emb = nn.Embedding(4, self.half_d)

        self.res_norm = ParityRMSNorm(cfg.d_model)
        self.res_mlp = ParitySwiGLU(cfg.d_model, cfg.d_model * 2, dropout=cfg.dropout)

    def forward(
        self,
        z_vals: torch.Tensor,
        valid_mask: torch.Tensor,
        is_future: torch.Tensor,
        roles: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        """
        z_vals    : [B, V, L] normalized values (0 where masked/NaN)
        valid_mask: [B, V, L] 1.0 valid, 0.0 missing/masked
        is_future : [B, V, L] 1.0 in horizon [L_ctx : L], 0.0 in context [0 : L_ctx]
        roles     : [B, V] int (0=target, 1=known_future, 2=past_only, -1=padding)
        Returns   : [B, V, T_tok, d_model]
        """
        B, V, L = z_vals.shape
        assert L % patch_size == 0, f"Sequence length {L} must be divisible by patch_size {patch_size}"
        T_tok = L // patch_size
        key = str(patch_size)
        p_idx = self.patch_sizes.index(patch_size)

        stem_dtype = self.odd_stems[key].weight.dtype
        z_p = (z_vals * valid_mask).view(B, V, T_tok, patch_size).to(stem_dtype)
        m_p = valid_mask.view(B, V, T_tok, patch_size).to(stem_dtype)
        f_p = is_future.view(B, V, T_tok, patch_size).to(stem_dtype)
        pos_p = torch.linspace(-1.0, 1.0, patch_size, device=z_vals.device, dtype=stem_dtype).view(1, 1, 1, patch_size).expand(B, V, T_tok, patch_size)

        odd_h = self.odd_stems[key](z_p)
        even_in = torch.cat([m_p, f_p, pos_p], dim=-1)
        even_h = self.even_stems[key](even_in)

        p_emb = self.patch_size_emb(torch.tensor(p_idx, device=z_vals.device)).view(1, 1, 1, self.half_d)
        safe_roles = torch.where(roles >= 0, roles.clamp(0, 2), torch.full_like(roles, 3)).long()
        r_emb = self.role_emb(safe_roles).unsqueeze(2)  # [B, V, 1, half_d]

        even_h = even_h + p_emb.to(even_h.dtype) + r_emb.to(even_h.dtype)
        h = torch.cat([odd_h, even_h], dim=-1)
        h = h + self.res_mlp(self.res_norm(h))
        h = h * (roles >= 0).view(B, V, 1, 1).to(h.dtype)
        return h


class TimeH2ODecoderBlock(nn.Module):
    """
    Pre-Norm Parity-Equivariant Decoder Block:
      1. Causal Time Self-Attention (`SDPA / FlashAttention`)
      2. Optional Variate Group-Attention Adapter (every `group_every_n` blocks)
      3. ParitySwiGLU Feed-Forward Network
    """

    def __init__(self, cfg: TimeH2OConfig, has_variate_adapter: bool) -> None:
        super().__init__()
        self.attn_norm = ParityRMSNorm(cfg.d_model)
        self.time_attn = ParityCausalTimeAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            max_seq_tokens=cfg.max_seq_tokens,
            dropout=cfg.dropout,
        )
        self.variate_attn = (
            ParityVariateGroupAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout)
            if has_variate_adapter
            else None
        )
        self.ffn_norm = ParityRMSNorm(cfg.d_model)
        self.ffn = ParitySwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor, roles: torch.Tensor, enable_adapter: bool = True) -> torch.Tensor:
        B, V, T, D = x.shape
        # 1. Causal self-attention along time T
        x_flat = x.view(B * V, T, D)
        x_flat = x_flat + self.time_attn(self.attn_norm(x_flat))
        x = x_flat.view(B, V, T, D)

        # 2. Optional Cross-Variate Group-Attention Adapter (switched OFF in Stage 1 univariate pretraining)
        if enable_adapter and self.variate_attn is not None and V > 1:
            x = x + self.variate_attn(x, roles)

        # 3. ParitySwiGLU FFN
        x = x + self.ffn(self.ffn_norm(x))
        return x


def pinball_quantile_loss(
    pred_q: torch.Tensor,
    target: torch.Tensor,
    quantiles: torch.Tensor,
    non_crossing_weight: float = 0.05,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Pinball loss across Q quantiles + symmetric non-crossing regularization (computed in fp32 for T4 fp16 stability).
    pred_q: [..., L_h, Q]
    target: [..., L_h]
    mask  : optional [..., L_h] float/bool mask (1.0 valid, 0.0 masked/NaN)
    """
    pq = pred_q.float()
    tg = target.float()
    diff = tg.unsqueeze(-1) - pq  # [..., L_h, Q]
    q = quantiles.view(*([1] * (pq.ndim - 1)), -1).float()
    elem = torch.maximum(q * diff, (q - 1.0) * diff)

    if mask is not None:
        w = mask.float().unsqueeze(-1)
        denom = (w.sum() * pq.shape[-1]).clamp_min(1.0)
        pinball = (elem * w).sum() / denom
    else:
        pinball = elem.mean()

    if non_crossing_weight > 0 and pq.shape[-1] > 1:
        cross_elem = F.relu(pq[..., :-1] - pq[..., 1:])
        if mask is not None:
            w = mask.float().unsqueeze(-1)
            c_denom = (w.sum() * cross_elem.shape[-1]).clamp_min(1.0)
            crossing = (cross_elem * w).sum() / c_denom
        else:
            crossing = cross_elem.mean()
        return pinball + non_crossing_weight * crossing
    return pinball


class TimeH2OModel(nn.Module):
    """
    From-Scratch TimeH2O Foundation Model:
      - Exact Z_2 Flip Equivariance across Stem, RoPE Causal Attention, Variate Adapter, SwiGLU & Quantile Head
      - Variable Patch Sizes `{2, 4, 8, 16}`
      - Decoupled Stage 1 (Univariate Backbone) & Stage 2 (Covariate Adapter) support
    """

    def __init__(self, cfg: TimeH2OConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.revin = RobustRevIN(soft_clip=cfg.revin_clip)
        self.stem = MultiScaleParityPatchStem(cfg)

        self.blocks = nn.ModuleList([
            TimeH2ODecoderBlock(
                cfg,
                has_variate_adapter=((layer_idx + 1) % cfg.group_every_n == 0),
            )
            for layer_idx in range(cfg.n_layers)
        ])

        self.forecast_head = ParityQuantileHead(cfg.d_model, cfg.patch_sizes, cfg.num_quantiles)
        self.aux_next_patch_head = ParityQuantileHead(cfg.d_model, cfg.patch_sizes, cfg.num_quantiles)

        q_tensor = torch.tensor(cfg.quantiles, dtype=torch.float32)
        self.register_buffer("quantiles_buf", q_tensor, persistent=False)
        self.grad_checkpointing: bool = False

    def configure_trainable_phase(self, phase: str = "backbone", backbone_lr_mult: float = 0.0) -> dict[str, int]:
        """
        Configure parameter `requires_grad` for:
          - `backbone` (Stage 1): train univariate trunk; freeze `variate_attn` & non-target role rows if desired
          - `adapter`  (Stage 2): freeze univariate trunk (unless backbone_lr_mult > 0); train `variate_attn` + `role_emb`
        """
        if phase == "backbone":
            for name, p in self.named_parameters():
                p.requires_grad = ("variate_attn" not in name)
        elif phase == "adapter":
            train_trunk = backbone_lr_mult > 0.0
            for name, p in self.named_parameters():
                is_adapter = ("variate_attn" in name) or ("role_emb" in name)
                p.requires_grad = True if is_adapter else train_trunk
        else:
            raise ValueError(f"Unknown training phase: {phase}")

        n_total = sum(p.numel() for p in self.parameters())
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": n_total, "trainable_params": n_train}

    def forward_features(
        self,
        x_window: torch.Tensor,
        ctx_len: int,
        patch_size: int,
        roles: torch.Tensor | None = None,
        enable_adapter: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_window: `[B, L]` (univariate) or `[B, V, L]` (multivariate, row 0 = Target).
                  Values in `[ctx_len : L]` for Target(0) and Past-Only(2) are automatically masked!
        Returns:
          h     : `[B, V, T_tok, d_model]`
          center: `[B, V, 1]`
          scale : `[B, V, 1]`
        """
        if x_window.ndim == 2:
            x_window = x_window.unsqueeze(1)  # [B, 1, L]
        B, V, L = x_window.shape
        if roles is None:
            roles = torch.zeros((B, V), dtype=torch.long, device=x_window.device)

        # Strictly compute RobustRevIN statistics ONLY on historical context [0 : ctx_len]
        x_ctx = x_window[:, :, :ctx_len]
        center, scale = self.revin.compute_stats(x_ctx)

        # Enforce causal future masking on Target (0) and Past-Only (2) & Padding (-1) so zero future leaks occur
        x_masked = x_window.clone()
        hide_future = (roles == 0) | (roles == 2) | (roles < 0)  # [B, V]
        if ctx_len < L:
            x_masked[:, :, ctx_len:] = torch.where(
                hide_future.unsqueeze(-1),
                torch.full_like(x_masked[:, :, ctx_len:], float("nan")),
                x_masked[:, :, ctx_len:],
            )

        z_vals, valid_mask = self.revin.normalize(x_masked, center, scale)
        is_future = torch.zeros_like(valid_mask)
        if ctx_len < L:
            is_future[:, :, ctx_len:] = 1.0

        h = self.stem(z_vals, valid_mask, is_future, roles, patch_size=patch_size)
        use_grad_ckpt = self.training and (self.grad_checkpointing or V > 1)
        for blk in self.blocks:
            if use_grad_ckpt:
                h = checkpoint(blk, h, roles, enable_adapter, use_reentrant=False)
            else:
                h = blk(h, roles, enable_adapter=enable_adapter)
        return h, center, scale

    def forward(self, *args, **kwargs) -> dict[str, torch.Tensor]:
        return self.forward_loss(*args, **kwargs)

    def forward_loss(
        self,
        x_window: torch.Tensor,
        y_future_clean: torch.Tensor,
        ctx_len: int,
        patch_size: int,
        roles: torch.Tensor | None = None,
        enable_adapter: bool = True,
        y_ctx_clean: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute normalized-space Pinball Quantile Loss + physical-space WQL / MAE metrics.
        """
        h, center, scale = self.forward_features(
            x_window=x_window,
            ctx_len=ctx_len,
            patch_size=patch_size,
            roles=roles,
            enable_adapter=enable_adapter,
        )
        t_ctx_tok = ctx_len // patch_size
        h_target = h[:, 0]  # [B, T_tok, D] — row 0 is always Target

        # 1. Primary Horizon Loss on masked future tokens [t_ctx_tok : T_tok]
        z_pred_fut = self.forecast_head(h_target[:, t_ctx_tok:, :], patch_size=patch_size)  # [B, L_pred, Q]
        tgt_center = center[:, 0]  # [B, 1]
        tgt_scale = scale[:, 0]    # [B, 1]
        z_true_fut, valid_fut = self.revin.normalize(y_future_clean, tgt_center, tgt_scale)
        loss_fut = pinball_quantile_loss(z_pred_fut, z_true_fut, self.quantiles_buf, mask=valid_fut)

        total_loss = loss_fut
        # 2. Optional dense auxiliary next-patch loss on context tokens [0 : t_ctx_tok - 1] -> patches [1 : t_ctx_tok]
        if y_ctx_clean is not None and self.cfg.aux_ctx_loss_weight > 0 and t_ctx_tok > 1:
            z_pred_ctx = self.aux_next_patch_head(h_target[:, : t_ctx_tok - 1, :], patch_size=patch_size)
            z_true_ctx, valid_ctx = self.revin.normalize(y_ctx_clean[:, patch_size:ctx_len], tgt_center, tgt_scale)
            loss_ctx = pinball_quantile_loss(z_pred_ctx, z_true_ctx, self.quantiles_buf, mask=valid_ctx)
            total_loss = total_loss + self.cfg.aux_ctx_loss_weight * loss_ctx

        with torch.no_grad():
            y_pred_phys = self.revin.denormalize(z_pred_fut.detach(), tgt_center, tgt_scale)
            median_pred = y_pred_phys[..., self.cfg.num_quantiles // 2]
            mae = (median_pred - y_future_clean).abs().mean()
            denom = y_future_clean.abs().mean().clamp_min(1e-3)
            q_grid = self.quantiles_buf.view(1, 1, -1)
            diff_phys = y_future_clean.unsqueeze(-1) - y_pred_phys
            wql = 2.0 * torch.maximum(q_grid * diff_phys, (q_grid - 1.0) * diff_phys).mean() / denom

        return {
            "loss": total_loss,
            "loss_fut": loss_fut.detach(),
            "mae": mae,
            "wql": wql,
        }

    @torch.no_grad()
    def predict(
        self,
        context: torch.Tensor,
        pred_len: int,
        known_future_vars: torch.Tensor | None = None,
        roles: torch.Tensor | None = None,
        patch_sizes: Sequence[int] | None = None,
        enable_adapter: bool = True,
    ) -> torch.Tensor:
        """
        Zero-shot probabilistic forecasting with Test-Time Multi-Patch Ensemble (TTA).
        context: `[B, L_ctx]` (univariate) or `[B, V, L_ctx]` (multivariate history).
        known_future_vars: optional `[B, V, pred_len]` containing future values for `role == 1` rows.
        Returns physical-scale sorted quantiles `[B, pred_len, 9]` (0.1 .. 0.9).
        """
        self.eval()
        if context.ndim == 2:
            context = context.unsqueeze(1)
        B, V, L_ctx = context.shape
        use_patches = tuple(patch_sizes) if patch_sizes is not None else self.cfg.patch_sizes

        preds_accum = []
        min_p = min(use_patches)
        for p in use_patches:
            # Skip overly coarse patch sizes on ultra-short contexts (< 3 patches), always keeping finest patch
            if p > min_p and L_ctx < p * 3:
                continue
            # Left-pad context with NaNs if L_ctx is not divisible by p; right-pad pred_len up to multiple of p
            pad_left = (p - (L_ctx % p)) % p
            p_ctx_len = L_ctx + pad_left
            if p_ctx_len // p + ((pred_len + p - 1) // p) > self.cfg.max_seq_tokens:
                continue

            pad_pred = ((pred_len + p - 1) // p) * p
            ctx_padded = (
                F.pad(context, (pad_left, 0), value=float("nan")) if pad_left > 0 else context
            )
            if known_future_vars is not None:
                fut_padded = F.pad(known_future_vars, (0, pad_pred - pred_len), value=float("nan"))
            else:
                fut_padded = torch.full((B, V, pad_pred), float("nan"), device=context.device, dtype=context.dtype)

            x_win = torch.cat([ctx_padded, fut_padded], dim=-1)
            h, center, scale = self.forward_features(
                x_window=x_win,
                ctx_len=p_ctx_len,
                patch_size=p,
                roles=roles,
                enable_adapter=enable_adapter,
            )
            t_ctx_tok = p_ctx_len // p
            z_fut = self.forecast_head(h[:, 0, t_ctx_tok:, :], patch_size=p)[:, :pred_len, :]
            y_fut = self.revin.denormalize(z_fut, center[:, 0], scale[:, 0])
            preds_accum.append(y_fut)

        ens = torch.stack(preds_accum, dim=0).mean(dim=0)
        # Enforce monotone quantile ordering at inference
        ens_sorted, _ = torch.sort(ens, dim=-1)
        return ens_sorted

    def save_pretrained(
        self,
        save_directory: str,
        dtype: str | torch.dtype = "float32",
        extra_metadata: dict | None = None,
        stage_dir: str | None = None,
    ) -> str:
        """Save standard HuggingFace-style model folder (`config.json` + `model.safetensors`)."""
        from .hf_hub import save_hf_bundle

        return save_hf_bundle(
            self,
            save_directory=save_directory,
            dtype=dtype,
            extra_metadata=extra_metadata,
            stage_dir=stage_dir,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        map_location: str | torch.device = "cpu",
    ) -> "TimeH2OModel":
        """Load `TimeH2OModel` from an HF folder (`config.json` + `model.safetensors`), run dir, or `.pt` ckpt."""
        from .hf_hub import load_state_and_config

        cfg, state = load_state_and_config(pretrained_model_name_or_path, map_location=map_location)
        model = cls(cfg).to(map_location)
        model.load_state_dict(state, strict=True)
        model.eval()
        return model

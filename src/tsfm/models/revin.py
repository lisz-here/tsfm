from __future__ import annotations

import torch
import torch.nn as nn


class RobustRevIN(nn.Module):
    """
    Window-level NaN-aware Robust Instance Normalization (Median + IQR + soft arcsinh damping).
    Strictly preserves flip equivariance:
      norm(-x) = -norm(x), center(-x) = -center(x), scale(-x) = +scale(x).
    """

    def __init__(self, soft_clip: float = 5.0, eps: float = 1e-4) -> None:
        super().__init__()
        self.soft_clip = float(soft_clip)
        self.eps = float(eps)

    @torch.no_grad()
    def compute_stats(self, x_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute robust (median, scale) strictly along the last dimension `L_ctx` ignoring NaNs.
        Uses torch.nanquantile with linear interpolation so median(-x) == -median(x) even for even counts.
        """
        orig_dtype = x_ctx.dtype
        xf = x_ctx.float()
        all_nan = torch.isnan(xf).all(dim=-1, keepdim=True)
        safe_x = torch.where(all_nan, torch.zeros_like(xf), xf)

        q = torch.tensor([0.25, 0.50, 0.75], device=xf.device, dtype=torch.float32)
        qs = torch.nanquantile(safe_x, q, dim=-1, keepdim=True)  # [3, ..., 1]
        q25, median, q75 = qs[0], qs[1], qs[2]
        iqr_scale = (q75 - q25) / 1.3489795  # Consistent with unit Gaussian std

        # Fallback to MAD / RMS deviation when series is step/sparse with zero IQR (e.g. zero-inflated sales)
        diff = safe_x - median
        valid = (~torch.isnan(xf)).float()
        denom = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        rms_dev = torch.sqrt((torch.nan_to_num(diff, nan=0.0).square() * valid).sum(dim=-1, keepdim=True) / denom)

        scale = torch.maximum(iqr_scale, rms_dev * 0.5)
        # If series is strictly constant, use scale = 1.0 (invariant under x -> -x)
        scale = torch.where(scale < self.eps, torch.ones_like(scale), scale)
        median = torch.where(all_nan, torch.zeros_like(median), median)
        return median.to(orig_dtype), scale.to(orig_dtype)

    def normalize(
        self,
        x: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          z_clean   : normalized tensor with NaNs replaced by 0.0 (odd-parity safe)
          valid_mask: 1.0 where x was finite, 0.0 where x was NaN (even-parity channel)
        """
        valid_mask = torch.isfinite(x).to(x.dtype)
        z = (torch.nan_to_num(x, nan=0.0) - center) / scale
        if self.soft_clip > 0:
            c = self.soft_clip
            z = torch.arcsinh(z / c) * c
        z = z * valid_mask
        return z, valid_mask

    def denormalize(
        self,
        z_pred: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inverse transform for predicted quantiles `z_pred` of shape [..., T_pred, Q].
        Note: we invert the linear location-scale transform directly so model outputs
        live in damped-normalized quantile space during loss computation or physical space at inference.
        """
        # Expand center/scale [..., 1] -> [..., 1, 1] when z_pred has trailing quantile dim
        while center.ndim < z_pred.ndim:
            center = center.unsqueeze(-1)
            scale = scale.unsqueeze(-1)
        if self.soft_clip > 0:
            c = self.soft_clip
            # Clamp slightly inside sinh float32 overflow (~85) for complete training safety
            z_pred = torch.sinh((z_pred / c).clamp(-12.0, 12.0)) * c
        return z_pred * scale + center

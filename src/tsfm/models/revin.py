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

    @torch._dynamo.disable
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
          z_clean   : normalized float32 tensor with NaNs replaced by 0.0 (odd-parity safe)
          valid_mask: 1.0 where x was finite, 0.0 where x was NaN (even-parity channel)
        Always computed in fp32 so T4 fp16 autocast never overflows on extreme heavy-tailed inputs!
        """
        xf = x.float()
        cf = center.float()
        sf = scale.float()
        valid_mask = torch.isfinite(xf).float()
        z = (torch.nan_to_num(xf, nan=0.0) - cf) / sf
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
        Inverse transform in fp32 (prevents `sinh` overflow beyond fp16 max=65504 on T4 GPUs!).
        """
        zp = z_pred.float()
        cf = center.float()
        sf = scale.float()
        while cf.ndim < zp.ndim:
            cf = cf.unsqueeze(-1)
            sf = sf.unsqueeze(-1)
        if self.soft_clip > 0:
            c = self.soft_clip
            zp = torch.sinh((zp / c).clamp(-10.0, 10.0)) * c
        return zp * sf + cf

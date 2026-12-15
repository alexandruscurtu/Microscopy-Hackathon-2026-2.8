"""Compact smooth Residual U-Net refiner and correlated STEM noise synthesizer."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Smooth 2-layer residual-friendly conv block (GroupNorm + SiLU for clean gradients)."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g1 = min(groups, out_ch)
        while out_ch % g1 != 0:
            g1 -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g1, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g1, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactResidualUNet(nn.Module):
    """Lightweight 3-level Residual U-Net (~200k params) that refines physics STEM renders.

    - Zero-initialized output head: starts as an exact identity around `phys_img`.
    - Smooth SiLU activations + bilinear upsampling + reflect padding:
      preserves clean, artifact-free gradients for Analysis-by-Synthesis optimization.
    - Bounded residual via tanh * max_residual prevents wild extrapolation on out-of-distribution cells.
    """

    def __init__(
        self,
        in_channels: int = 5,
        base_channels: int = 24,
        max_residual: float = 0.20,
    ) -> None:
        super().__init__()
        c1 = base_channels       # 24
        c2 = base_channels * 2   # 48
        c3 = base_channels * 3   # 72
        self.max_residual = float(max_residual)

        # Encoder
        self.enc1 = ConvBlock(in_channels, c1)
        self.down1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1, padding_mode="reflect")
        self.enc2 = ConvBlock(c1, c2)
        self.down2 = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1, padding_mode="reflect")
        self.bottleneck = ConvBlock(c2, c3)

        # Decoder
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)

        # Zero-initialized final head -> exact physics identity at step 0
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict bounded residual delta_I (B, 1, H, W) from physics features (B, C, H, W)."""
        e1 = self.enc1(features)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        raw_delta = self.head(d1)
        return self.max_residual * torch.tanh(raw_delta)


class CorrelatedSTEMNoiseModel(nn.Module):
    """Calibrated signal-dependent spatially-correlated noise generator (Poisson-Gaussian + PSF blur).

    Discovered from the train split:
    - Background noise has mean ~0 (centered around clean bias), std ~5.9/255, and strong
      nearest-neighbor spatial correlation (dx_corr ~ 0.78, dy_corr ~ 0.78).
    - Higher intensity regions have slightly higher noise variance (shot noise component).
    """

    def __init__(
        self,
        init_sigma_bg: float = 6.0 / 255.0,
        init_sigma_shot: float = 8.5 / 255.0,
        init_blur_sigma_px: float = 0.95,
        kernel_size: int = 9,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.log_sigma_bg = nn.Parameter(torch.tensor(math.log(init_sigma_bg), dtype=torch.float32))
        self.log_sigma_shot = nn.Parameter(torch.tensor(math.log(init_sigma_shot), dtype=torch.float32))
        self.log_blur_sigma = nn.Parameter(torch.tensor(math.log(init_blur_sigma_px), dtype=torch.float32))
        # Optional fine 2D radial power spectrum buffer fitted directly on training residuals
        self.register_buffer("fitted_psd_sqrt", torch.ones(256, 129, dtype=torch.float32))
        self.register_buffer("use_fitted_psd", torch.tensor(False))

    def _gaussian_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        k = self.kernel_size
        s = torch.exp(self.log_blur_sigma).clamp(min=0.1, max=3.0)
        ax = torch.arange(k, dtype=dtype, device=device) - (k - 1) / 2.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kern = torch.exp(-(xx * xx + yy * yy) / (2.0 * s * s))
        # Normalize so unit white noise convolved with kern preserves unit std!
        kern = kern / torch.sqrt((kern * kern).sum().clamp(min=1e-12))
        return kern.view(1, 1, k, k)

    @torch.no_grad()
    def fit_from_residuals(self, clean_imgs: torch.Tensor, target_imgs: torch.Tensor) -> dict:
        """Fit exact spatial noise PSD and signal-dependent variance strictly on training residuals.

        Args:
            clean_imgs: (N, 1, 256, 256) predicted clean images in [0, 1]
            target_imgs: (N, 1, 256, 256) ground-truth train images in [0, 1]
        """
        resid = target_imgs - clean_imgs  # (N, 1, H, W)
        # 1. Fit linear variance law Var(r | I) = sigma_bg^2 + sigma_shot^2 * I
        I_flat = clean_imgs.reshape(-1)
        r2_flat = (resid * resid).reshape(-1)
        # Bin across 10 intensity quantiles for robust fit
        qs = torch.linspace(0.0, 1.0, 11, device=I_flat.device)
        edges = torch.quantile(I_flat, qs)
        xs, ys = [], []
        for i in range(10):
            m = (I_flat >= edges[i]) & (I_flat <= edges[i + 1])
            if m.sum() > 100:
                xs.append(float(I_flat[m].mean()))
                ys.append(float(r2_flat[m].mean()))
        xs_t = torch.tensor(xs, dtype=torch.float64)
        ys_t = torch.tensor(ys, dtype=torch.float64)
        # Least squares y = a + b * x with non-negative clamp
        A = torch.stack([torch.ones_like(xs_t), xs_t], dim=1)
        sol = torch.linalg.lstsq(A, ys_t).solution
        var_bg = max(float(sol[0]), 1e-6)
        var_shot = max(float(sol[1]), 1e-6)
        self.log_sigma_bg.fill_(math.log(math.sqrt(var_bg)))
        self.log_sigma_shot.fill_(math.log(math.sqrt(var_shot)))

        # 2. Fit empirical 2D noise amplitude spectrum from standardized residuals
        sigma_map = torch.sqrt((var_bg + var_shot * clean_imgs.clamp(min=0.0)).clamp(min=1e-6))
        z_resid = resid / sigma_map  # standardized noise (mean ~0, var ~1)
        F_res = torch.fft.rfft2(z_resid[:, 0])  # (N, H, W//2+1)
        psd = (F_res.abs() ** 2).mean(dim=0)  # (H, W//2+1)
        # Normalize PSD so that ifft2(white_fft * sqrt(psd)) has unit spatial variance
        H, W = resid.shape[-2], resid.shape[-1]
        psd_norm = psd / (psd.mean() + 1e-12)
        self.fitted_psd_sqrt.copy_(torch.sqrt(psd_norm.clamp(min=0.0)).to(self.fitted_psd_sqrt.dtype))
        self.use_fitted_psd.fill_(True)

        # Also measure nearest-neighbor correlation for diagnostics
        dx_corr = float(torch.corrcoef(torch.stack([z_resid[:, :, :, :-1].reshape(-1), z_resid[:, :, :, 1:].reshape(-1)]))[0, 1])
        dy_corr = float(torch.corrcoef(torch.stack([z_resid[:, :, :-1, :].reshape(-1), z_resid[:, :, 1:, :].reshape(-1)]))[0, 1])
        return {
            "sigma_bg_255": round(math.sqrt(var_bg) * 255.0, 2),
            "sigma_shot_255": round(math.sqrt(var_shot) * 255.0, 2),
            "resid_dx_corr": round(dx_corr, 4),
            "resid_dy_corr": round(dy_corr, 4),
        }

    def sample_noise(self, clean_img: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample realistic correlated STEM noise matching the empirical train noise spectrum.

        Args:
            clean_img: (B, 1, H, W) clean predicted image in [0, 1]
        Returns:
            noise: (B, 1, H, W) noise tensor to add to clean_img
        """
        B, C, H, W = clean_img.shape
        device, dtype = clean_img.device, clean_img.dtype
        white = torch.randn((B, 1, H, W), device=device, dtype=dtype, generator=generator)

        if bool(self.use_fitted_psd) and H == 256 and W == 256:
            Fw = torch.fft.rfft2(white[:, 0])
            corr = torch.fft.irfft2(Fw * self.fitted_psd_sqrt[None, :, :], s=(H, W)).unsqueeze(1)
            # Re-standardize exact per-sample spatial variance to 1
            corr = corr / (corr.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6))
        else:
            kern = self._gaussian_kernel(device, dtype)
            pad = self.kernel_size // 2
            corr = F.conv2d(F.pad(white, (pad, pad, pad, pad), mode="reflect"), kern)

        sigma_bg = torch.exp(self.log_sigma_bg)
        sigma_shot = torch.exp(self.log_sigma_shot)
        local_std = torch.sqrt((sigma_bg ** 2 + (sigma_shot ** 2) * clean_img.clamp(min=0.0)).clamp(min=1e-8))
        return corr * local_std

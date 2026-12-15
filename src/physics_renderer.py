"""Differentiable physics-informed forward STEM renderer.

Implements the exact physical imaging mechanisms discovered on the C2DB STEM train split:
- Fixed 12.80 A field of view (0.05 A/pixel at 256x256)
- Exact periodic 2D lattice replication in continuous coordinates
- Smooth differentiable per-element deduplication for same-(x,y) stacked columns
- Learnable Z-contrast power law + regularized per-element scattering offsets
- Separable multi-Gaussian radial PSF (sub-pixel exact, analytic gradients)
- Learnable min-max normalization + contrast gamma + affine intensity calibration
- Rich 5-channel physics feature map output for the Residual U-Net refiner
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .crystal import MAX_Z


class DifferentiablePhysicsRenderer(nn.Module):
    """Differentiable multi-Gaussian STEM forward simulator."""

    def __init__(
        self,
        fov_A: float = 12.80,
        num_gaussians: int = 4,
        init_sigmas: Tuple[float, ...] = (0.28, 0.44, 0.62, 0.95),
        init_psf_weights: Tuple[float, ...] = (0.15, 0.65, 0.15, 0.05),
        init_z_pow: float = 1.65,
        init_contrast_gamma: float = 1.15,
        init_dedup_sigma_A: float = 0.022,
        init_scale: float = 207.0 / 255.0,
        init_bias: float = 16.0 / 255.0,
    ) -> None:
        super().__init__()
        self.register_buffer("fov_A", torch.tensor(float(fov_A), dtype=torch.float32))
        self.num_gaussians = num_gaussians

        assert len(init_sigmas) == num_gaussians and len(init_psf_weights) == num_gaussians
        self.log_sigmas = nn.Parameter(
            torch.tensor([math.log(s) for s in init_sigmas], dtype=torch.float32)
        )
        self.psf_logits = nn.Parameter(
            torch.tensor([math.log(max(w, 1e-4)) for w in init_psf_weights], dtype=torch.float32)
        )
        self.z_pow = nn.Parameter(torch.tensor(float(init_z_pow), dtype=torch.float32))
        # Per-element residual log-multiplier (regularized toward 0 so unseen elements follow Z^z_pow)
        self.delta_z = nn.Parameter(torch.zeros(MAX_Z + 1, dtype=torch.float32))
        self.log_dedup_sigma = nn.Parameter(
            torch.tensor(math.log(init_dedup_sigma_A), dtype=torch.float32)
        )
        self.log_contrast_gamma = nn.Parameter(
            torch.tensor(math.log(init_contrast_gamma), dtype=torch.float32)
        )
        # Learnable min-subtraction fraction in [0, 1] (1 = pure min-max, 0 = pure max-norm)
        self.min_sub_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))

    @property
    def sigmas(self) -> torch.Tensor:
        return torch.exp(self.log_sigmas).clamp(min=0.06, max=2.5)

    @property
    def psf_weights(self) -> torch.Tensor:
        return F.softmax(self.psf_logits, dim=0)

    @property
    def dedup_sigma(self) -> torch.Tensor:
        return torch.exp(self.log_dedup_sigma).clamp(min=0.005, max=0.08)

    @property
    def contrast_gamma(self) -> torch.Tensor:
        return torch.exp(self.log_contrast_gamma).clamp(min=0.3, max=3.0)

    @property
    def min_sub_weight(self) -> torch.Tensor:
        return torch.sigmoid(self.min_sub_logit)

    def element_weights(self, z_nums: torch.Tensor) -> torch.Tensor:
        """Compute scattering weight f(Z) = Z^z_pow * exp(delta_z[Z])."""
        z_idx = z_nums.long().clamp(1, MAX_Z)
        z_float = z_nums.to(self.z_pow.dtype).clamp(min=1.0)
        return torch.pow(z_float, self.z_pow) * torch.exp(self.delta_z[z_idx].clamp(-0.6, 0.6))

    def _compute_lattice_and_atoms(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        gamma_deg: torch.Tensor,
        frac_xy: torch.Tensor,
        z_nums: torch.Tensor,
        rot_deg: torch.Tensor,
        shift_x: torch.Tensor,
        shift_y: torch.Tensor,
        pad_A: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replicate unit cell periodically to cover [-pad_A, fov + pad_A]^2.

        Returns:
            pts: (P, 2) atom Cartesian positions in Angstroms
            w_dedup: (P,) deduplicated element scattering weights
            w_raw: (P,) non-deduplicated element scattering weights
            z_rep: (P,) atomic numbers
        """
        device = a.device
        dtype = a.dtype

        g = torch.deg2rad(gamma_deg)
        zero = torch.zeros_like(a)
        L = torch.stack(
            [
                torch.stack([a, zero]),
                torch.stack([b * torch.cos(g), b * torch.sin(g)]),
            ],
            dim=0,
        )  # (2, 2), rows are a_vec, b_vec

        th = torch.deg2rad(rot_deg)
        c, s = torch.cos(th), torch.sin(th)
        R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])], dim=0)
        L_rot = L @ R.T

        # Smooth per-element deduplication inside the unit cell (periodic minimum-image distance)
        df = frac_xy[:, None, :] - frac_xy[None, :, :]  # (K, K, 2)
        df = df - torch.round(df)
        dr = df @ L_rot  # (K, K, 2) in Angstroms
        d2_cell = (dr * dr).sum(dim=-1)
        same_el = (z_nums[:, None] == z_nums[None, :]).to(dtype)
        ds = self.dedup_sigma
        overlap = same_el * torch.exp(-d2_cell / (2.0 * ds * ds))
        atom_mult = 1.0 / overlap.sum(dim=-1).clamp(min=1.0)  # (K,)

        el_w = self.element_weights(z_nums)  # (K,)
        w_unit_dedup = atom_mult * el_w
        w_unit_raw = el_w

        # Compute bounding integer cell indices (detached — integer topology only)
        fov_f = float(self.fov_A.detach().cpu())
        with torch.no_grad():
            L_np = L_rot.detach().cpu().numpy().astype(np.float64)
            det = abs(np.linalg.det(L_np))
            if det < 1e-4:
                # Guard against degenerate lattice during optimization
                cell_idx = torch.zeros((1, 2), dtype=dtype, device=device)
            else:
                sh_np = np.array(
                    [float(shift_x.detach().cpu()), float(shift_y.detach().cpu())],
                    dtype=np.float64,
                )
                box_pad = pad_A + 1.0
                corners = np.array(
                    [
                        [-box_pad, -box_pad],
                        [fov_f + box_pad, -box_pad],
                        [-box_pad, fov_f + box_pad],
                        [fov_f + box_pad, fov_f + box_pad],
                    ],
                    dtype=np.float64,
                )
                fc = (corners - sh_np) @ np.linalg.inv(L_np)
                n_min = np.floor(fc.min(axis=0)).astype(int) - 1
                n_max = np.ceil(fc.max(axis=0)).astype(int) + 1
                # Cap extreme supercells during wild optimization steps
                n_min = np.clip(n_min, -20, 20)
                n_max = np.clip(n_max, -20, 20)
                n1 = torch.arange(n_min[0], n_max[0] + 1, dtype=dtype, device=device)
                n2 = torch.arange(n_min[1], n_max[1] + 1, dtype=dtype, device=device)
                N1, N2 = torch.meshgrid(n1, n2, indexing="ij")
                cell_idx = torch.stack([N1.reshape(-1), N2.reshape(-1)], dim=-1)  # (M, 2)

        M = cell_idx.shape[0]
        # Wrap unit-cell fractional coords into [0, 1) cleanly (gradient-preserving)
        frac_wrapped = frac_xy - torch.floor(frac_xy.detach())
        all_frac = cell_idx[:, None, :] + frac_wrapped[None, :, :]  # (M, K, 2)
        all_xy = all_frac.reshape(-1, 2) @ L_rot + torch.stack([shift_x, shift_y])

        all_w_dedup = w_unit_dedup[None, :].expand(M, -1).reshape(-1)
        all_w_raw = w_unit_raw[None, :].expand(M, -1).reshape(-1)
        all_z = z_nums.to(dtype)[None, :].expand(M, -1).reshape(-1)

        with torch.no_grad():
            mask = (
                (all_xy[:, 0] >= -pad_A)
                & (all_xy[:, 0] <= fov_f + pad_A)
                & (all_xy[:, 1] >= -pad_A)
                & (all_xy[:, 1] <= fov_f + pad_A)
            )
        return all_xy[mask], all_w_dedup[mask], all_w_raw[mask], all_z[mask]

    def render_single(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        gamma_deg: torch.Tensor,
        frac_xy: torch.Tensor,
        z_nums: torch.Tensor,
        rot_deg: torch.Tensor,
        shift_x: torch.Tensor,
        shift_y: torch.Tensor,
        img_size: int = 256,
        flip_x: bool = False,
        return_features: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Render a single 2D crystal structure to a clean STEM image in [0, 1].

        Args:
            a, b, gamma_deg: scalar tensors (Angstroms, degrees)
            frac_xy: (K, 2) fractional coordinates
            z_nums: (K,) atomic numbers
            rot_deg, shift_x, shift_y: scalar pose tensors
            img_size: output spatial resolution (default 256)
            flip_x: mirror horizontally if True
            return_features: if True, also return (5, H, W) physics feature tensor
        """
        device = a.device
        dtype = a.dtype

        sigmas = self.sigmas
        psf_w = self.psf_weights
        max_sig = float(sigmas.max().detach().cpu())
        pad_A = 4.0 * max_sig + 0.5

        pts, w_dedup, w_raw, z_rep = self._compute_lattice_and_atoms(
            a, b, gamma_deg, frac_xy, z_nums, rot_deg, shift_x, shift_y, pad_A=pad_A
        )

        grid_1d = (torch.arange(img_size, dtype=dtype, device=device) + 0.5) / img_size * self.fov_A
        gx = grid_1d.flip(0) if flip_x else grid_1d
        gy = grid_1d.flip(0)  # origin at bottom-left in Cartesian coords (image row 0 = top)

        if pts.shape[0] == 0:
            zero_img = torch.full((img_size, img_size), float(self.bias.detach()), dtype=dtype, device=device)
            feats = torch.zeros((5, img_size, img_size), dtype=dtype, device=device) if return_features else None
            return zero_img, feats

        dx2 = (pts[:, 0:1] - gx[None, :]) ** 2  # (P, W)
        dy2 = (pts[:, 1:2] - gy[None, :]) ** 2  # (P, H)

        # Separable multi-Gaussian radial PSF accumulation
        raw = torch.zeros((img_size, img_size), dtype=dtype, device=device)
        for m in range(self.num_gaussians):
            inv_2s2 = 1.0 / (2.0 * sigmas[m] * sigmas[m])
            ex = torch.exp(-dx2 * inv_2s2)
            ey = torch.exp(-dy2 * inv_2s2)
            raw = raw + psf_w[m] * ((ey * w_dedup[:, None]).T @ ex)

        # Differentiable min-max normalization + contrast gamma + affine calibration
        beta_min = self.min_sub_weight
        r_min = raw.min()
        r_max = raw.max()
        denom = (r_max - beta_min * r_min).clamp(min=1e-6)
        raw_norm = ((raw - beta_min * r_min) / denom).clamp(min=0.0, max=1.0)
        gamma_val = self.contrast_gamma
        toned = torch.pow(raw_norm.clamp(min=1e-6), gamma_val)
        phys_img = (self.scale * toned + self.bias).clamp(0.0, 1.0)

        if not return_features:
            return phys_img, None

        # Auxiliary physics channels for Residual U-Net
        # ch2: sharp atom-core map (sigma = 0.18 A)
        inv_2s_sharp = 1.0 / (2.0 * 0.18 * 0.18)
        ex_s = torch.exp(-dx2 * inv_2s_sharp)
        ey_s = torch.exp(-dy2 * inv_2s_sharp)
        sharp = (ey_s * w_dedup[:, None]).T @ ex_s
        sharp_norm = sharp / (sharp.max().detach().clamp(min=1e-6))

        # ch3: density-weighted local atomic number Z / 85 (sigma = 0.40 A)
        inv_2s_z = 1.0 / (2.0 * 0.40 * 0.40)
        ex_z = torch.exp(-dx2 * inv_2s_z)
        ey_z = torch.exp(-dy2 * inv_2s_z)
        dens = (ey_z * w_dedup[:, None]).T @ ex_z
        z_weighted = (ey_z * (w_dedup * (z_rep / 85.0))[:, None]).T @ ex_z
        z_map = z_weighted / (dens + 1e-4)

        # ch4: stacked-column excess (non-deduplicated minus deduplicated)
        w_diff = (w_raw - w_dedup).clamp(min=0.0)
        if float(w_diff.max().detach().cpu()) > 1e-6:
            excess = (ey_z * w_diff[:, None]).T @ ex_z
            excess_norm = excess / (r_max.detach().clamp(min=1e-6))
        else:
            excess_norm = torch.zeros_like(phys_img)

        features = torch.stack([phys_img, raw_norm, sharp_norm, z_map, excess_norm], dim=0)
        return phys_img, features

    def render_fast_1g(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        gamma_deg: torch.Tensor,
        frac_xy: torch.Tensor,
        z_nums: torch.Tensor,
        rot_deg: torch.Tensor,
        shift_x: torch.Tensor,
        shift_y: torch.Tensor,
        img_size: int = 64,
        flip_x: bool = False,
    ) -> torch.Tensor:
        """Ultra-fast single-Gaussian render using effective mean PSF sigma (for coarse pose search)."""
        device = a.device
        dtype = a.dtype
        sigmas = self.sigmas
        psf_w = self.psf_weights
        eff_sig = (psf_w * sigmas).sum().clamp(min=0.15, max=1.5)
        pad_A = 3.5 * float(eff_sig.detach().cpu()) + 0.5

        pts, w_dedup, _, _ = self._compute_lattice_and_atoms(
            a, b, gamma_deg, frac_xy, z_nums, rot_deg, shift_x, shift_y, pad_A=pad_A
        )
        grid_1d = (torch.arange(img_size, dtype=dtype, device=device) + 0.5) / img_size * self.fov_A
        gx = grid_1d.flip(0) if flip_x else grid_1d
        gy = grid_1d.flip(0)
        if pts.shape[0] == 0:
            return torch.full((img_size, img_size), float(self.bias.detach()), dtype=dtype, device=device)
        inv_2s2 = 1.0 / (2.0 * eff_sig * eff_sig)
        dx2 = (pts[:, 0:1] - gx[None, :]) ** 2
        dy2 = (pts[:, 1:2] - gy[None, :]) ** 2
        raw = (torch.exp(-dy2 * inv_2s2) * w_dedup[:, None]).T @ torch.exp(-dx2 * inv_2s2)
        beta_min = self.min_sub_weight
        r_min, r_max = raw.min(), raw.max()
        raw_norm = ((raw - beta_min * r_min) / (r_max - beta_min * r_min).clamp(min=1e-6)).clamp(0.0, 1.0)
        toned = torch.pow(raw_norm.clamp(min=1e-6), self.contrast_gamma)
        return (self.scale * toned + self.bias).clamp(0.0, 1.0)

    def physics_summary(self) -> Dict[str, object]:
        """Return human-readable summary of learned physical parameters."""
        with torch.no_grad():
            return {
                "fov_A": float(self.fov_A),
                "sigmas_A": [round(float(x), 4) for x in self.sigmas],
                "psf_weights": [round(float(x), 4) for x in self.psf_weights],
                "z_pow": round(float(self.z_pow), 4),
                "dedup_sigma_A": round(float(self.dedup_sigma), 4),
                "contrast_gamma": round(float(self.contrast_gamma), 4),
                "min_sub_weight": round(float(self.min_sub_weight), 4),
                "scale_255": round(float(self.scale) * 255.0, 2),
                "bias_255": round(float(self.bias) * 255.0, 2),
                "delta_z_std": round(float(self.delta_z.std()), 4),
            }

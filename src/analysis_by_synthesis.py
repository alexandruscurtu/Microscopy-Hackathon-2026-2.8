"""Analysis-by-Synthesis: pose alignment, candidate reranking, and gradient-based structure refinement."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .crystal import CrystalStructure2D
from .forward_model import HybridSTEMGenerator, Pose2D


def _gaussian_blur_2d(img: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Apply isotropic 2D Gaussian blur to (H, W) tensor."""
    if sigma_px <= 1e-3:
        return img
    k = max(3, int(round(sigma_px * 6)) | 1)
    ax = torch.arange(k, dtype=img.dtype, device=img.device) - (k - 1) / 2.0
    g1 = torch.exp(-0.5 * (ax / sigma_px) ** 2)
    g1 = g1 / g1.sum()
    x = img.unsqueeze(0).unsqueeze(0)
    pad = k // 2
    x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), g1.view(1, 1, 1, k))
    x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), g1.view(1, 1, k, 1))
    return x[0, 0]


def fft_log_magnitude_loss(pred: torch.Tensor, target: torch.Tensor, high_freq_cutoff: int = 48) -> torch.Tensor:
    """Shift-invariant 2D FFT log-magnitude loss focused on Bragg-peak spatial frequencies."""
    H, W = target.shape
    # Hann window reduces finite-FOV edge streaks in FFT
    wy = torch.hann_window(H, dtype=target.dtype, device=target.device)
    wx = torch.hann_window(W, dtype=target.dtype, device=target.device)
    win = wy[:, None] * wx[None, :]

    p0 = (pred - pred.mean()) * win
    t0 = (target - target.mean()) * win
    Fp = torch.fft.fftshift(torch.fft.fft2(p0)).abs()
    Ft = torch.fft.fftshift(torch.fft.fft2(t0)).abs()

    cy, cx = H // 2, W // 2
    r = min(high_freq_cutoff, cy - 1, cx - 1)
    Fp_c = torch.log1p(Fp[cy - r : cy + r + 1, cx - r : cx + r + 1])
    Ft_c = torch.log1p(Ft[cy - r : cy + r + 1, cx - r : cx + r + 1])
    return F.mse_loss(Fp_c, Ft_c)


def image_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Compute RMSE (/255), PSNR, Pearson r, and FFT loss between [0,1] images."""
    with torch.no_grad():
        mse = float(F.mse_loss(pred, target))
        rmse_255 = float(np.sqrt(mse) * 255.0)
        psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
        dp = pred - pred.mean()
        dt = target - target.mean()
        corr = float((dp * dt).sum() / (torch.norm(dp) * torch.norm(dt) + 1e-12))
        fft_l = float(fft_log_magnitude_loss(pred, target))
    return {
        "mse": mse,
        "rmse_255": rmse_255,
        "psnr": psnr,
        "pearson_r": corr,
        "fft_loss": fft_l,
    }


def _fft_phase_corr_single(
    target_np: np.ndarray,
    pred_np: np.ndarray,
    fov_A: float,
) -> Tuple[float, float, float]:
    """Return (max_norm_xcorr, shift_x_A, shift_y_A) for circular alignment."""
    t0 = target_np - target_np.mean()
    p0 = pred_np - pred_np.mean()
    denom = float(np.linalg.norm(t0) * np.linalg.norm(p0))
    if denom < 1e-12:
        return -1.0, 0.0, 0.0
    cc = np.fft.irfft2(np.fft.rfft2(t0) * np.conj(np.fft.rfft2(p0)), s=target_np.shape) / denom
    idx = np.unravel_index(np.argmax(cc), cc.shape)
    H, W = target_np.shape
    dy = int(idx[0]) if int(idx[0]) <= H // 2 else int(idx[0]) - H
    dx = int(idx[1]) if int(idx[1]) <= W // 2 else int(idx[1]) - W
    px_A = fov_A / float(W)
    return float(cc[idx]), dx * px_A, -dy * px_A


def _fft_phase_corr_batch_torch(
    target_2d: torch.Tensor,
    preds_b: torch.Tensor,
    fov_A: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched circular FFT phase correlation on GPU/CPU without host copies.

    Args:
        target_2d: (H, W) target image tensor
        preds_b: (B, H, W) candidate rendered images
        fov_A: physical field of view in Angstroms

    Returns:
        (max_cc, shift_x_A, shift_y_A) each of shape (B,)
    """
    B, H, W = preds_b.shape
    t0 = (target_2d - target_2d.mean()).unsqueeze(0)  # (1, H, W)
    p0 = preds_b - preds_b.mean(dim=(-2, -1), keepdim=True)
    t_norm = torch.linalg.norm(t0)
    p_norms = torch.linalg.norm(p0.reshape(B, -1), dim=-1)
    denom = t_norm * p_norms
    valid = denom >= 1e-12

    Ft = torch.fft.rfft2(t0)
    Fp = torch.fft.rfft2(p0)
    cc_map = torch.fft.irfft2(Ft * torch.conj(Fp), s=(H, W)) / denom.clamp(min=1e-12)[:, None, None]
    cc_flat = cc_map.reshape(B, -1)
    max_cc, flat_idx = cc_flat.max(dim=-1)
    iy = torch.div(flat_idx, W, rounding_mode="floor")
    ix = flat_idx % W
    dy = torch.where(iy <= H // 2, iy, iy - H).to(preds_b.dtype)
    dx = torch.where(ix <= W // 2, ix, ix - W).to(preds_b.dtype)
    px_A = fov_A / float(W)
    shx = dx * px_A
    shy = -dy * px_A

    max_cc = torch.where(valid, max_cc, torch.full_like(max_cc, -1.0))
    shx = torch.where(valid, shx, torch.zeros_like(shx))
    shy = torch.where(valid, shy, torch.zeros_like(shy))
    return max_cc, shx, shy


def align_pose(
    model: HybridSTEMGenerator,
    target_img: torch.Tensor,
    struct: CrystalStructure2D,
    angle_step: int = 15,
    coarse_size: int = 64,
    refine_size: int = 128,
    refine_steps: int = 20,
    refine_rot: bool = False,
    check_flip: bool = True,
    flip_trigger_cc: float = 0.88,
    top_k_refine: int = 2,
    use_unet_for_score: bool = True,
) -> Tuple[Pose2D, Dict[str, float]]:
    """Fast 2-stage rigid pose alignment (rot, shift_x, shift_y, flip_x) for a candidate structure.

    Uses ultra-fast 1-Gaussian 64x64 coarse angle sweep + 128x128 gradient shift refinement,
    then scores once at full 256x256 resolution with the complete model.
    """
    device = next(model.parameters()).device
    target_256 = target_img.to(device=device, dtype=torch.float32)
    fov_A = float(model.physics.fov_A.detach().cpu())

    target_coarse_t = F.interpolate(
        target_256.unsqueeze(0).unsqueeze(0),
        size=(coarse_size, coarse_size),
        mode="area",
    )[0, 0]
    target_ref = F.interpolate(
        target_256.unsqueeze(0).unsqueeze(0),
        size=(refine_size, refine_size),
        mode="area",
    )[0, 0]

    a_t = torch.tensor(struct.a, dtype=torch.float32, device=device)
    b_t = torch.tensor(struct.b, dtype=torch.float32, device=device)
    g_t = torch.tensor(struct.gamma, dtype=torch.float32, device=device)
    fxy_t = torch.tensor(struct.frac_xy, dtype=torch.float32, device=device)
    z_t = torch.tensor(struct.z_nums, dtype=torch.long, device=device)
    zero_t = torch.tensor(0.0, dtype=torch.float32, device=device)

    def _sweep_angles(flip_x: bool) -> List[Tuple[float, float, float, float, bool]]:
        angles = list(range(0, 360, angle_step))
        with torch.no_grad():
            preds_c = torch.stack(
                [
                    model.physics.render_fast_1g(
                        a_t, b_t, g_t, fxy_t, z_t,
                        torch.tensor(float(ang), dtype=torch.float32, device=device),
                        zero_t, zero_t,
                        img_size=coarse_size, flip_x=flip_x,
                    )
                    for ang in angles
                ],
                dim=0,
            )
            ccs, shxs, shys = _fft_phase_corr_batch_torch(target_coarse_t, preds_c, fov_A)
            if flip_x:
                shxs = -shxs
        cands = [
            (
                float(ccs[i].item()),
                float(angles[i]),
                float(shxs[i].item()),
                float(shys[i].item()),
                flip_x,
            )
            for i in range(len(angles))
        ]
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands

    cands = _sweep_angles(flip_x=False)
    if check_flip and cands[0][0] < flip_trigger_cc:
        cands_flip = _sweep_angles(flip_x=True)
        cands = sorted(cands + cands_flip, key=lambda x: x[0], reverse=True)

    selected = cands[:top_k_refine]
    best_mse = float("inf")
    best_pose = Pose2D()

    for _, rot0, shx0, shy0, flip0 in selected:
        shx = torch.tensor(shx0, dtype=torch.float32, device=device, requires_grad=True)
        shy = torch.tensor(shy0, dtype=torch.float32, device=device, requires_grad=True)
        rot = torch.tensor(rot0, dtype=torch.float32, device=device, requires_grad=refine_rot)
        params = [{"params": [shx, shy], "lr": 0.03}]
        if refine_rot:
            params.append({"params": [rot], "lr": 0.25})
        opt = torch.optim.Adam(params)
        for _ in range(refine_steps):
            opt.zero_grad()
            pred = model.physics.render_fast_1g(
                a_t, b_t, g_t, fxy_t, z_t, rot, shx, shy,
                img_size=refine_size, flip_x=flip0,
            )
            loss = F.mse_loss(pred, target_ref)
            loss.backward()
            opt.step()

        with torch.no_grad():
            pred = model.physics.render_fast_1g(
                a_t, b_t, g_t, fxy_t, z_t, rot, shx, shy,
                img_size=refine_size, flip_x=flip0,
            )
            mse = float(F.mse_loss(pred, target_ref))
            if mse < best_mse:
                best_mse = mse
                best_pose = Pose2D(
                    rot_deg=float(rot.detach().cpu()) % 360.0,
                    shift_x=float(shx.detach().cpu()),
                    shift_y=float(shy.detach().cpu()),
                    flip_x=flip0,
                )

    with torch.no_grad():
        pred_final, _ = model.forward_from_structure(
            struct, pose=best_pose, img_size=256,
            apply_unet=use_unet_for_score, device=device,
        )
        metrics = image_metrics(pred_final, target_256)
    return best_pose, metrics


@dataclass
class RankedCandidate:
    index: int
    structure: CrystalStructure2D
    pose: Pose2D
    score: float
    metrics: Dict[str, float]


def rerank_candidates(
    model: HybridSTEMGenerator,
    target_img: torch.Tensor,
    candidates: Sequence[CrystalStructure2D],
    fft_weight: float = 0.0003,
    refine_rot: bool = False,
) -> List[RankedCandidate]:
    """Verify and rank candidate crystal structures against an observed STEM image."""
    results: List[RankedCandidate] = []
    for idx, cand in enumerate(candidates):
        pose, metrics = align_pose(
            model, target_img, cand,
            refine_rot=refine_rot,
            use_unet_for_score=model.use_unet,
        )
        score = metrics["mse"] + fft_weight * metrics["fft_loss"]
        results.append(RankedCandidate(index=idx, structure=cand, pose=pose, score=score, metrics=metrics))
    results.sort(key=lambda r: r.score)
    return results


def _quick_shift_align(
    model: HybridSTEMGenerator,
    target_256: torch.Tensor,
    struct: CrystalStructure2D,
    pose: Pose2D,
    steps: int = 10,
) -> Pose2D:
    """Re-center (shift_x, shift_y) quickly after snapping lattice parameters."""
    device = target_256.device
    target_ref = F.interpolate(
        target_256.unsqueeze(0).unsqueeze(0), size=(128, 128), mode="area"
    )[0, 0]
    a_t = torch.tensor(struct.a, dtype=torch.float32, device=device)
    b_t = torch.tensor(struct.b, dtype=torch.float32, device=device)
    g_t = torch.tensor(struct.gamma, dtype=torch.float32, device=device)
    fxy_t = torch.tensor(struct.frac_xy, dtype=torch.float32, device=device)
    z_t = torch.tensor(struct.z_nums, dtype=torch.long, device=device)
    rot_t = torch.tensor(pose.rot_deg, dtype=torch.float32, device=device)
    shx = torch.tensor(pose.shift_x, dtype=torch.float32, device=device, requires_grad=True)
    shy = torch.tensor(pose.shift_y, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([shx, shy], lr=0.025)
    for _ in range(steps):
        opt.zero_grad()
        pred = model.physics.render_fast_1g(
            a_t, b_t, g_t, fxy_t, z_t, rot_t, shx, shy, img_size=128, flip_x=pose.flip_x
        )
        loss = F.mse_loss(pred, target_ref)
        loss.backward()
        opt.step()
    return Pose2D(
        rot_deg=pose.rot_deg,
        shift_x=float(shx.detach().cpu()),
        shift_y=float(shy.detach().cpu()),
        flip_x=pose.flip_x,
    )


def snap_crystal_symmetry(
    model: HybridSTEMGenerator,
    target_256: torch.Tensor,
    struct: CrystalStructure2D,
    pose: Pose2D,
    a_b_tol: float = 0.05,
    gamma_tol: float = 1.8,
    rot_tol: float = 1.5,
    max_mse_ratio: float = 1.015,
) -> Tuple[CrystalStructure2D, Pose2D, Dict[str, float], bool]:
    """Snap near-canonical 2D lattices (hexagonal/square/rectangular) when image fit stays intact."""
    device = target_256.device
    with torch.no_grad():
        base_pred, _ = model.forward_from_structure(
            struct, pose=pose, img_size=256, apply_unet=model.use_unet, device=device
        )
        base_metrics = image_metrics(base_pred, target_256)

    candidates: List[Tuple[CrystalStructure2D, Pose2D]] = []
    ab_mean = 0.5 * (struct.a + struct.b)
    ab_close = abs(struct.a - struct.b) <= a_b_tol

    if ab_close and abs(struct.gamma - 120.0) <= gamma_tol:
        s_hex = copy.deepcopy(struct)
        s_hex.a, s_hex.b, s_hex.gamma = ab_mean, ab_mean, 120.0
        candidates.append((s_hex, pose))
    if ab_close and abs(struct.gamma - 60.0) <= gamma_tol:
        s_hex60 = copy.deepcopy(struct)
        s_hex60.a, s_hex60.b, s_hex60.gamma = ab_mean, ab_mean, 60.0
        candidates.append((s_hex60, pose))
    if ab_close and abs(struct.gamma - 90.0) <= gamma_tol:
        s_sq = copy.deepcopy(struct)
        s_sq.a, s_sq.b, s_sq.gamma = ab_mean, ab_mean, 90.0
        candidates.append((s_sq, pose))
    elif abs(struct.gamma - 90.0) <= gamma_tol:
        s_rect = copy.deepcopy(struct)
        s_rect.gamma = 90.0
        candidates.append((s_rect, pose))

    nearest_rot15 = round(pose.rot_deg / 15.0) * 15.0
    if abs(pose.rot_deg - nearest_rot15) <= rot_tol:
        rot_pose = Pose2D(
            rot_deg=nearest_rot15 % 360.0,
            shift_x=pose.shift_x,
            shift_y=pose.shift_y,
            flip_x=pose.flip_x,
        )
        candidates.append((copy.deepcopy(struct), rot_pose))
        if candidates and len(candidates) > 1:
            candidates.append((copy.deepcopy(candidates[0][0]), rot_pose))

    if not candidates:
        return struct, pose, base_metrics, False

    best_struct = struct
    best_pose = pose
    best_metrics = base_metrics
    best_mse = base_metrics["mse"] * max_mse_ratio
    snapped = False

    for cand_s, cand_p in candidates:
        aligned_p = _quick_shift_align(model, target_256, cand_s, cand_p, steps=10)
        with torch.no_grad():
            pred, _ = model.forward_from_structure(
                cand_s, pose=aligned_p, img_size=256, apply_unet=model.use_unet, device=device
            )
            m = image_metrics(pred, target_256)
        if m["mse"] <= best_mse:
            best_mse = m["mse"]
            best_struct = cand_s
            best_pose = aligned_p
            best_metrics = m
            snapped = True

    return best_struct, best_pose, best_metrics, snapped


def refine_structure(
    model: HybridSTEMGenerator,
    target_img: torch.Tensor,
    init_struct: CrystalStructure2D,
    coarse_steps: int = 80,
    fine_steps: int = 60,
    refine_coords: bool = True,
    refine_gamma: bool = True,
    use_unet_in_fine: bool = True,
    prior_weight_coords: float = 5e-4,
    fft_weight: float = 0.0004,
    min_visibility_for_coord_opt: float = 0.08,
    scale_sweep: Tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
    snap_symmetry: bool = True,
    revert_if_worse: bool = True,
) -> Tuple[CrystalStructure2D, Pose2D, Dict[str, float]]:
    """Differentiable Analysis-by-Synthesis refinement of (a, b, gamma, frac_xy) from a noisy guess.

    Multi-stage strategy for wide basin of attraction + sub-0.05 A accuracy:
      1. Optional isotropic scale sweep around init (a, b) with fast pose alignment to escape
         periodic local minima when initial lattice error is large (up to ~0.4-0.6 A).
      2. Coarse stage (blurred pixel MSE + shift-invariant FFT Bragg loss via physics renderer):
         pulls lattice parameters (a, b, gamma) and heavy atomic columns into the global basin.
      3. Fine stage (full-res pixel MSE + FFT loss via full HybridSTEMGenerator physics+U-Net):
         refines lattice parameters and fractional coordinates to sub-pixel precision while
         anchoring low-Z invisible atoms via visibility-weighted `prior_weight_coords`.
      4. Optional canonical symmetry snapping and safety revert if image error degrades.
    """
    device = next(model.parameters()).device
    target_256 = target_img.to(device=device, dtype=torch.float32)

    # Freeze model weights so gradients only flow to structure & pose tensors
    req_grad_backup = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        # Stage 0: Scale sweep to pick best initial lattice scale + pose (escapes phase-wrap minima)
        best_init_s = copy.deepcopy(init_struct)
        best_pose = Pose2D()
        best_init_score = float("inf")
        init_pose_ref: Optional[Pose2D] = None
        for sc in scale_sweep:
            cand = copy.deepcopy(init_struct)
            cand.a = float(np.clip(init_struct.a * sc, 2.0, 12.0))
            cand.b = float(np.clip(init_struct.b * sc, 2.0, 12.0))
            pose_c, m_c = align_pose(
                model, target_256, cand,
                refine_steps=15, top_k_refine=1,
                use_unet_for_score=False,
            )
            if abs(sc - 1.0) < 1e-6:
                init_pose_ref = pose_c
            score_c = m_c["mse"] + fft_weight * m_c["fft_loss"]
            if score_c < best_init_score:
                best_init_score = score_c
                best_init_s = cand
                best_pose = pose_c

        if init_pose_ref is None:
            init_pose_ref, _ = align_pose(
                model, target_256, init_struct,
                refine_steps=15, top_k_refine=1,
                use_unet_for_score=False,
            )
        with torch.no_grad():
            init_pred_ref, _ = model.forward_from_structure(
                init_struct, pose=init_pose_ref, img_size=256,
                apply_unet=model.use_unet, device=device,
            )
            init_metrics_ref = image_metrics(init_pred_ref, target_256)

        # Parameterize structure & pose
        a_p = torch.tensor(best_init_s.a, dtype=torch.float32, device=device, requires_grad=True)
        b_p = torch.tensor(best_init_s.b, dtype=torch.float32, device=device, requires_grad=True)
        g_p = torch.tensor(best_init_s.gamma, dtype=torch.float32, device=device, requires_grad=refine_gamma)
        init_fxy = torch.tensor(init_struct.frac_xy, dtype=torch.float32, device=device)
        dfxy = torch.zeros_like(init_fxy, requires_grad=refine_coords)
        z_t = torch.tensor(init_struct.z_nums, dtype=torch.long, device=device)

        rot_p = torch.tensor(best_pose.rot_deg, dtype=torch.float32, device=device, requires_grad=True)
        shx_p = torch.tensor(best_pose.shift_x, dtype=torch.float32, device=device, requires_grad=True)
        shy_p = torch.tensor(best_pose.shift_y, dtype=torch.float32, device=device, requires_grad=True)
        flip_x = best_pose.flip_x

        # Physics-aware visibility weighting:
        # Atoms with very low relative STEM contrast (Z / Z_max)^2 < min_visibility have negligible
        # image signal, so anchoring them prevents background noise from drifting invisible light atoms
        # (e.g. H, Li, O, F next to heavy W, Pt, Hg, Ir).
        z_float = z_t.to(torch.float32)
        rel_vis = (z_float / z_float.max().clamp(min=1.0)) ** 2  # (K,) in (0, 1]
        vis_mask = torch.clamp((rel_vis - min_visibility_for_coord_opt) / 0.10, 0.0, 1.0)  # smooth 0..1
        # Strongly anchor low-visibility atoms while avoiding bias on clearly visible heavy atoms
        anchor_w = (1.0 - 0.85 * vis_mask)[:, None]

        def _current_fxy() -> torch.Tensor:
            if not refine_coords:
                return init_fxy
            masked_d = dfxy * vis_mask[:, None]
            # Always subtract visibility-weighted mean delta so global rigid translation is
            # strictly handled by (shx_p, shy_p), never by drifting visible atoms relative to
            # invisible low-Z atoms (e.g. single heavy atom + light O/H in HgO2, OSW).
            w_sum = vis_mask.sum()
            if float(w_sum.detach().cpu()) > 1e-6:
                mean_d = (masked_d * vis_mask[:, None]).sum(dim=0, keepdim=True) / w_sum
                masked_d = masked_d - mean_d * vis_mask[:, None]
            return init_fxy + masked_d

        # Stage 1: Coarse optimization (blurred MSE + FFT loss via fast physics renderer)
        param_groups = [
            {"params": [a_p, b_p], "lr": 0.025},
            {"params": [shx_p, shy_p], "lr": 0.03},
            {"params": [rot_p], "lr": 0.15},
        ]
        if refine_gamma:
            param_groups.append({"params": [g_p], "lr": 0.12})
        if refine_coords:
            param_groups.append({"params": [dfxy], "lr": 0.010})
        opt1 = torch.optim.Adam(param_groups)
        target_blur2 = _gaussian_blur_2d(target_256, 2.0)

        for step in range(coarse_steps):
            opt1.zero_grad()
            a_c = a_p.clamp(2.0, 12.0)
            b_c = b_p.clamp(2.0, 12.0)
            g_c = g_p.clamp(50.0, 135.0)
            fxy = _current_fxy()
            pred, _ = model.physics.render_single(
                a_c, b_c, g_c, fxy, z_t, rot_p, shx_p, shy_p,
                img_size=256, flip_x=flip_x, return_features=False,
            )
            blur_s = 2.0 if step < coarse_steps // 2 else 0.0
            if blur_s > 0:
                loss_pix = F.mse_loss(_gaussian_blur_2d(pred, blur_s), target_blur2)
            else:
                loss_pix = F.mse_loss(pred, target_256)
            loss_fft = fft_log_magnitude_loss(pred, target_256)
            loss_prior = prior_weight_coords * (anchor_w * (dfxy ** 2)).mean() if refine_coords else 0.0
            loss = loss_pix + (2.5 * fft_weight) * loss_fft + loss_prior
            loss.backward()
            opt1.step()

        # Stage 2: Fine optimization through full model (physics + Residual U-Net)
        fine_groups = [
            {"params": [a_p, b_p], "lr": 0.008},
            {"params": [shx_p, shy_p], "lr": 0.01},
            {"params": [rot_p], "lr": 0.05},
        ]
        if refine_gamma:
            fine_groups.append({"params": [g_p], "lr": 0.05})
        if refine_coords:
            fine_groups.append({"params": [dfxy], "lr": 0.005})
        opt2 = torch.optim.Adam(fine_groups)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(fine_steps, 1), eta_min=1e-4)

        best_loss = float("inf")
        best_state = None
        for _ in range(fine_steps):
            opt2.zero_grad()
            a_c = a_p.clamp(2.0, 12.0)
            b_c = b_p.clamp(2.0, 12.0)
            g_c = g_p.clamp(50.0, 135.0)
            fxy = _current_fxy()
            pred, _ = model.forward_single(
                a_c, b_c, g_c, fxy, z_t, rot_p, shx_p, shy_p,
                img_size=256, flip_x=flip_x, apply_unet=(use_unet_in_fine and model.use_unet),
            )
            loss_pix = F.mse_loss(pred, target_256)
            loss_fft = fft_log_magnitude_loss(pred, target_256)
            loss_prior = prior_weight_coords * (anchor_w * (dfxy ** 2)).mean() if refine_coords else 0.0
            loss = loss_pix + (0.5 * fft_weight) * loss_fft + loss_prior
            loss.backward()
            opt2.step()
            sched2.step()

            lval = float(loss_pix.detach().cpu())
            if lval < best_loss:
                best_loss = lval
                best_state = (
                    float(a_c.detach().cpu()),
                    float(b_c.detach().cpu()),
                    float(g_c.detach().cpu()),
                    fxy.detach().cpu().numpy().copy(),
                    float(rot_p.detach().cpu()) % 360.0,
                    float(shx_p.detach().cpu()),
                    float(shy_p.detach().cpu()),
                )

        assert best_state is not None
        a_f, b_f, g_f, fxy_f, rot_f, shx_f, shy_f = best_state
        refined = copy.deepcopy(init_struct)
        refined.a = a_f
        refined.b = b_f
        refined.gamma = g_f
        refined.frac_coords = init_struct.frac_coords.copy()
        refined.frac_coords[:, :2] = fxy_f % 1.0
        final_pose = Pose2D(rot_deg=rot_f, shift_x=shx_f, shift_y=shy_f, flip_x=flip_x)

        with torch.no_grad():
            pred_final, _ = model.forward_from_structure(
                refined, pose=final_pose, img_size=256,
                apply_unet=model.use_unet, device=device,
            )
            metrics = image_metrics(pred_final, target_256)

        did_snap = False
        if snap_symmetry:
            refined, final_pose, metrics, did_snap = snap_crystal_symmetry(
                model, target_256, refined, final_pose
            )

        reverted = 0.0
        if revert_if_worse and (
            not np.isfinite(metrics["mse"]) or metrics["mse"] > init_metrics_ref["mse"] * 1.02
        ):
            refined = copy.deepcopy(init_struct)
            final_pose = init_pose_ref
            metrics = dict(init_metrics_ref)
            did_snap = False
            reverted = 1.0

        metrics["init_rmse_255"] = float(init_metrics_ref["rmse_255"])
        metrics["snapped"] = 1.0 if did_snap else 0.0
        metrics["reverted"] = reverted
        return refined, final_pose, metrics
    finally:
        for p, rg in zip(model.parameters(), req_grad_backup):
            p.requires_grad_(rg)

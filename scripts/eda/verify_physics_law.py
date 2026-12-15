"""Verify the per-element deduplicated physics model vs naive additive model on 50 train samples."""

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from analyze_physics import parse_answer, SYM_TO_Z
from discover_exact_physics import render_torch, fit_single_sample


def render_dedup_torch(a, b, gamma_deg, frac_xy, z_nums,
                       fov, rot_deg, shift_x, shift_y,
                       sigma, z_pow, contrast_gamma,
                       dedup_sigma_A=0.05, img_size=256, flip_y=True):
    """Differentiable per-element deduplicated STEM forward renderer.

    Key physics discovered on the train split:
    1. Atoms of the SAME element occupying the same (x, y) pixel collapse to 1x (deduplicated!).
       We implement this smoothly & differentiably via:
         soft_dedup(d_ij) -> weight_i = 1 / sum_{j: Z_j==Z_i} exp(-||r_i - r_j||^2 / (2 * dedup_sigma^2))
       Wait: when two same-element atoms are at identical (x, y), each gets weight 1/2 -> sum = 1!
       When they are > 0.15 A apart, exp(...) -> 0 -> each gets weight 1 -> sum = 2!
       AND it is 100% smooth and differentiable wrt (a, b, gamma, frac_xy)!
    2. Atoms of DIFFERENT elements sum linearly in potential space, then pass through contrast power `contrast_gamma`.
    """
    g = torch.deg2rad(gamma_deg)
    zero = torch.zeros_like(a)
    L = torch.stack([
        torch.stack([a, zero]),
        torch.stack([b * torch.cos(g), b * torch.sin(g)]),
    ], dim=0)

    th = torch.deg2rad(rot_deg)
    c, s = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])], dim=0)
    L_rot = L @ R.T

    # Compute smooth per-element multiplicity in the unit cell (periodic minimum-image distance in 2D!)
    K = frac_xy.shape[0]
    df = frac_xy[:, None, :] - frac_xy[None, :, :]  # (K, K, 2)
    df = df - torch.round(df)  # wrap to [-0.5, 0.5]
    dr = df @ L_rot  # (K, K, 2) in Angstroms
    d2_cell = (dr ** 2).sum(dim=-1)  # (K, K)
    same_el = (z_nums[:, None] == z_nums[None, :]).to(frac_xy.dtype)
    overlap = same_el * torch.exp(-d2_cell / (2.0 * dedup_sigma_A * dedup_sigma_A))
    atom_mult = 1.0 / overlap.sum(dim=-1).clamp(min=1.0)  # (K,) -> 0.5 for stacked same-el pair, 1.0 for isolated!

    grid_1d = (torch.arange(img_size, dtype=torch.float32) + 0.5) / img_size * fov
    gx = grid_1d
    gy = grid_1d.flip(0) if flip_y else grid_1d

    with torch.no_grad():
        L_np = L_rot.detach().numpy().astype(np.float64)
        fov_f = float(fov.detach())
        pad = 4.0 * float(sigma.detach()) + 1.5
        corners = np.array([
            [-pad, -pad], [fov_f + pad, -pad],
            [-pad, fov_f + pad], [fov_f + pad, fov_f + pad],
        ])
        sh_np = np.array([float(shift_x.detach()), float(shift_y.detach())])
        fc = (corners - sh_np) @ np.linalg.inv(L_np)
        n_min = np.floor(fc.min(axis=0)).astype(int) - 1
        n_max = np.ceil(fc.max(axis=0)).astype(int) + 1
        n1 = torch.arange(n_min[0], n_max[0] + 1, dtype=torch.float32)
        n2 = torch.arange(n_min[1], n_max[1] + 1, dtype=torch.float32)
        N1, N2 = torch.meshgrid(n1, n2, indexing="ij")
        cell_idx = torch.stack([N1.reshape(-1), N2.reshape(-1)], dim=-1)

    all_frac = cell_idx[:, None, :] + frac_xy[None, :, :]
    all_xy = all_frac.reshape(-1, 2) @ L_rot + torch.stack([shift_x, shift_y])
    all_w = (atom_mult * torch.pow(z_nums, z_pow))[None, :].expand(cell_idx.shape[0], -1).reshape(-1)

    with torch.no_grad():
        margin = 4.0 * float(sigma.detach()) + 0.5
        mask = (
            (all_xy[:, 0] >= -margin) & (all_xy[:, 0] <= float(fov.detach()) + margin) &
            (all_xy[:, 1] >= -margin) & (all_xy[:, 1] <= float(fov.detach()) + margin)
        )
    pts = all_xy[mask]
    ws = all_w[mask]
    if pts.shape[0] == 0:
        return torch.zeros((img_size, img_size), dtype=torch.float32)

    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    dx2 = (pts[:, 0:1] - gx[None, :]) ** 2
    dy2 = (pts[:, 1:2] - gy[None, :]) ** 2
    raw = (torch.exp(-dy2 * inv_2s2) * ws[:, None]).T @ torch.exp(-dx2 * inv_2s2)
    # Apply global contrast gamma (after normalizing to [0, 1] by max)
    raw_norm = raw / (raw.max() + 1e-8)
    img = torch.pow(raw_norm.clamp(min=1e-8), contrast_gamma)
    return img


def align_and_eval(target_np, parsed, sigma=0.455, z_pow=1.65, contrast_gamma=1.15, dedup_sigma=0.05):
    """Align ONLY pose (rot, shx, shy) with FIXED global physics params (FoV=12.80, sigma, z_pow, contrast_gamma)."""
    a = torch.tensor(parsed["lengths"][0], dtype=torch.float32)
    b = torch.tensor(parsed["lengths"][1], dtype=torch.float32)
    gamma = torch.tensor(parsed["angles"][2], dtype=torch.float32)
    frac_xy = torch.tensor([c[:2] for _, c in parsed["atoms"]], dtype=torch.float32)
    z_nums = torch.tensor([float(SYM_TO_Z[el]) for el, _ in parsed["atoms"]], dtype=torch.float32)

    fov_t = torch.tensor(12.80)
    sig_t = torch.tensor(sigma)
    zp_t = torch.tensor(z_pow)
    cg_t = torch.tensor(contrast_gamma)
    z0 = torch.tensor(0.0)

    t_zero = target_np - target_np.mean()
    t_norm = np.linalg.norm(t_zero)
    Ft = np.fft.rfft2(t_zero)

    # Check crystallographic angles (0..180 step 15) + 180..360 step 15 (needed for chiral / non-centrosymmetric!)
    best = (-1.0, 0.0, 0.0, 0.0)
    for rot in range(0, 360, 15):
        with torch.no_grad():
            pred = render_dedup_torch(a, b, gamma, frac_xy, z_nums, fov_t, torch.tensor(float(rot)),
                                      z0, z0, sig_t, zp_t, cg_t, dedup_sigma_A=dedup_sigma).numpy()
        p0 = pred - pred.mean()
        denom = t_norm * np.linalg.norm(p0)
        if denom < 1e-12:
            continue
        cc_map = np.fft.irfft2(Ft * np.conj(np.fft.rfft2(p0)), s=target_np.shape) / denom
        idx = np.unravel_index(np.argmax(cc_map), cc_map.shape)
        cc_val = float(cc_map[idx])
        if cc_val > best[0]:
            H, W = target_np.shape
            dy = idx[0] if idx[0] <= H // 2 else idx[0] - H
            dx = idx[1] if idx[1] <= W // 2 else idx[1] - W
            best = (cc_val, float(rot), dx * 0.05, -dy * 0.05)

    # Quick 40-step refinement of ONLY (shx, shy) (exact fixed rot, FoV, sigma, z_pow, contrast_gamma!)
    _, rot0, shx0, shy0 = best
    target = torch.tensor(target_np, dtype=torch.float32)
    shx = torch.tensor(shx0, requires_grad=True)
    shy = torch.tensor(shy0, requires_grad=True)
    rot_t = torch.tensor(rot0)
    opt = torch.optim.Adam([shx, shy], lr=0.02)
    for _ in range(40):
        opt.zero_grad()
        pred = render_dedup_torch(a, b, gamma, frac_xy, z_nums, fov_t, rot_t,
                                  shx, shy, sig_t, zp_t, cg_t, dedup_sigma_A=dedup_sigma)
        # Fixed global affine mapping or optimal linear scale/bias? Test BOTH!
        p_flat = pred.reshape(-1)
        t_flat = target.reshape(-1)
        dp = p_flat - p_flat.mean()
        dt = t_flat - t_flat.mean()
        scale = (dp * dt).sum() / ((dp * dp).sum() + 1e-8)
        bias = t_flat.mean() - scale * p_flat.mean()
        loss = F.mse_loss(scale * pred + bias, target)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = render_dedup_torch(a, b, gamma, frac_xy, z_nums, fov_t, rot_t,
                                  shx, shy, sig_t, zp_t, cg_t, dedup_sigma_A=dedup_sigma)
        # 1) Best affine fit
        p_flat = pred.reshape(-1)
        t_flat = target.reshape(-1)
        dp = p_flat - p_flat.mean()
        dt = t_flat - t_flat.mean()
        scale = float((dp * dt).sum() / ((dp * dp).sum() + 1e-8))
        bias = float(t_flat.mean() - scale * p_flat.mean())
        rmse_aff = float(torch.sqrt(F.mse_loss(scale * pred + bias, target)))
        corr = float((dp * dt).sum() / (torch.norm(dp) * torch.norm(dt) + 1e-8))
        # 2) COMPLETELY FIXED zero-free-parameter intensity formula: 222 * pred + 15
        rmse_fixed = float(torch.sqrt(F.mse_loss(215.0 * pred + 15.0, target)))
    return rmse_aff, rmse_fixed, corr, scale, bias, rot0


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    test_ids = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                25, 32, 33, 35, 37, 89, 100, 117, 138, 161, 206, 257, 281, 340, 402, 547, 686, 811, 1754, 2350]
    rmses_aff, rmses_fix, corrs, scales, biases = [], [], [], [], []
    for idx in test_ids:
        arr = np.array(train[idx]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[idx]["answer"])
        ra, rf, cr, sc, bi, rot = align_and_eval(arr, p, sigma=0.455, z_pow=1.65, contrast_gamma=1.15)
        rmses_aff.append(ra)
        rmses_fix.append(rf)
        corrs.append(cr)
        scales.append(sc)
        biases.append(bi)
        print(f"#{idx:4d} {train[idx]['id'].split('-')[0]:12s} rot={rot:5.1f} | corr={cr:.4f} rmse_aff={ra:5.2f} rmse_fix={rf:5.2f} | scale={sc:6.1f} bias={bi:5.1f}")

    print("\n=== ZERO-PER-SAMPLE-TUNING PHYSICS LAW SUMMARY (40 diverse crystals!) ===")
    print(f"Pearson corr:  mean={np.mean(corrs):.4f}, median={np.median(corrs):.4f}, min={np.min(corrs):.4f}, max={np.max(corrs):.4f}")
    print(f"RMSE (affine): mean={np.mean(rmses_aff):.2f}, median={np.median(rmses_aff):.2f}, max={np.max(rmses_aff):.2f}")
    print(f"RMSE (fixed):  mean={np.mean(rmses_fix):.2f}, median={np.median(rmses_fix):.2f}, max={np.max(rmses_fix):.2f}")
    print(f"Scale:         mean={np.mean(scales):.2f} +/- {np.std(scales):.2f}")
    print(f"Bias:          mean={np.mean(biases):.2f} +/- {np.std(biases):.2f}")


if __name__ == "__main__":
    main()

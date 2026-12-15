"""Fit exact continuous physics parameters (FoV, rot, shift, sigma, z_pow, noise) on train samples."""

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from analyze_physics import parse_answer, lattice_matrix_2d, SYM_TO_Z


def render_torch(a, b, gamma_deg, frac_xy, z_nums, fov, rot_deg, shift_x, shift_y,
                 sigma, z_pow, img_size=256, flip_y=True):
    """Differentiable periodic 2D Gaussian STEM forward model (no circular wrap artifacts)."""
    g = torch.deg2rad(gamma_deg)
    zero = torch.zeros_like(a)
    L = torch.stack([
        torch.stack([a, zero]),
        torch.stack([b * torch.cos(g), b * torch.sin(g)]),
    ], dim=0)  # (2, 2) rows: a_vec, b_vec

    th = torch.deg2rad(rot_deg)
    c, s = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])], dim=0)
    L_rot = L @ R.T  # (2, 2)

    # Pixel coordinates in Angstroms
    grid_1d = (torch.arange(img_size, dtype=torch.float32) + 0.5) / img_size * fov
    gx = grid_1d
    gy = grid_1d.flip(0) if flip_y else grid_1d

    # Compute integer supercell shifts (detached integer indices)
    with torch.no_grad():
        L_np = L_rot.detach().numpy().astype(np.float64)
        fov_f = float(fov.detach())
        pad = 3.5 * float(sigma.detach()) + 2.0
        corners = np.array([
            [-pad, -pad],
            [fov_f + pad, -pad],
            [-pad, fov_f + pad],
            [fov_f + pad, fov_f + pad],
        ])
        sh_np = np.array([float(shift_x.detach()), float(shift_y.detach())])
        fc = (corners - sh_np) @ np.linalg.inv(L_np)
        n_min = np.floor(fc.min(axis=0)).astype(int) - 1
        n_max = np.ceil(fc.max(axis=0)).astype(int) + 1
        n1 = torch.arange(n_min[0], n_max[0] + 1, dtype=torch.float32)
        n2 = torch.arange(n_min[1], n_max[1] + 1, dtype=torch.float32)
        N1, N2 = torch.meshgrid(n1, n2, indexing="ij")
        cell_idx = torch.stack([N1.reshape(-1), N2.reshape(-1)], dim=-1)  # (M, 2)

    # All replicated fractional coords: (M, K, 2) -> (M*K, 2)
    all_frac = cell_idx[:, None, :] + frac_xy[None, :, :]  # (M, K, 2)
    all_xy = all_frac.reshape(-1, 2) @ L_rot + torch.stack([shift_x, shift_y])  # (N, 2)
    all_z = z_nums[None, :].expand(cell_idx.shape[0], -1).reshape(-1)

    # Filter to box with margin
    with torch.no_grad():
        margin = 4.0 * float(sigma.detach()) + 0.5
        mask = (
            (all_xy[:, 0] >= -margin) & (all_xy[:, 0] <= float(fov.detach()) + margin) &
            (all_xy[:, 1] >= -margin) & (all_xy[:, 1] <= float(fov.detach()) + margin)
        )
    pts = all_xy[mask]
    zs = all_z[mask]
    if pts.shape[0] == 0:
        return torch.zeros((img_size, img_size), dtype=torch.float32)

    weights = torch.pow(zs, z_pow)  # (P,)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    # Separable Gaussian splatting: ex (P, W), ey (P, H) -> (H, W) = (ey.T * w) @ ex
    dx2 = (pts[:, 0:1] - gx[None, :]) ** 2  # (P, W)
    dy2 = (pts[:, 1:2] - gy[None, :]) ** 2  # (P, H)
    ex = torch.exp(-dx2 * inv_2s2)  # (P, W)
    ey = torch.exp(-dy2 * inv_2s2)  # (P, H)
    img = (ey * weights[:, None]).T @ ex  # (H, W)
    return img


def fit_single_sample(target_np: np.ndarray, parsed, coarse_angles=range(0, 180, 15)):
    target = torch.tensor(target_np, dtype=torch.float32)
    a = torch.tensor(parsed["lengths"][0], dtype=torch.float32)
    b = torch.tensor(parsed["lengths"][1], dtype=torch.float32)
    gamma = torch.tensor(parsed["angles"][2], dtype=torch.float32)
    frac_xy = torch.tensor([c[:2] for _, c in parsed["atoms"]], dtype=torch.float32)
    z_nums = torch.tensor([float(SYM_TO_Z[el]) for el, _ in parsed["atoms"]], dtype=torch.float32)

    # Coarse search over rot and flip_y using FFT phase corr at fov=12.8
    best_init = (-1.0, 0.0, 0.0, 0.0, True)
    t_zero = target_np - target_np.mean()
    t_norm = np.linalg.norm(t_zero)
    Ft = np.fft.rfft2(t_zero)
    fov_init = torch.tensor(12.8)
    sig_init = torch.tensor(0.45)
    zp_init = torch.tensor(1.7)
    z0 = torch.tensor(0.0)

    for flip_y in [True]:
        for rot in coarse_angles:
            with torch.no_grad():
                pred = render_torch(a, b, gamma, frac_xy, z_nums, fov_init,
                                    torch.tensor(float(rot)), z0, z0, sig_init, zp_init, flip_y=flip_y).numpy()
            p0 = pred - pred.mean()
            denom = t_norm * np.linalg.norm(p0)
            if denom < 1e-12:
                continue
            cc_map = np.fft.irfft2(Ft * np.conj(np.fft.rfft2(p0)), s=target_np.shape) / denom
            idx = np.unravel_index(np.argmax(cc_map), cc_map.shape)
            cc_val = float(cc_map[idx])
            if cc_val > best_init[0]:
                H, W = target_np.shape
                dy = idx[0] if idx[0] <= H // 2 else idx[0] - H
                dx = idx[1] if idx[1] <= W // 2 else idx[1] - W
                # Convert pixel shift to Angstrom shift (note flip_y)
                sh_x = dx * (12.8 / 256.0)
                sh_y = (-dy if flip_y else dy) * (12.8 / 256.0)
                best_init = (cc_val, float(rot), sh_x, sh_y, flip_y)

    _, rot0, shx0, shy0, flip_y = best_init

    # Continuous optimization of (fov, rot, shift_x, shift_y, sigma, z_pow)
    fov = torch.tensor(12.8, requires_grad=True)
    rot = torch.tensor(rot0, requires_grad=True)
    shx = torch.tensor(shx0, requires_grad=True)
    shy = torch.tensor(shy0, requires_grad=True)
    sigma = torch.tensor(0.45, requires_grad=True)
    z_pow = torch.tensor(1.7, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [fov, shx, shy, sigma], "lr": 0.05},
        {"params": [rot], "lr": 0.5},
        {"params": [z_pow], "lr": 0.05},
    ])

    for step in range(120):
        opt.zero_grad()
        pred = render_torch(a, b, gamma, frac_xy, z_nums,
                            fov.clamp(5.0, 25.0), rot, shx, shy,
                            sigma.clamp(0.1, 2.0), z_pow.clamp(0.1, 4.0), flip_y=flip_y)
        # Optimal linear fit scale * pred + bias to target
        p_flat = pred.reshape(-1)
        t_flat = target.reshape(-1)
        p_mean = p_flat.mean()
        t_mean = t_flat.mean()
        dp = p_flat - p_mean
        dt = t_flat - t_mean
        scale = (dp * dt).sum() / ((dp * dp).sum() + 1e-8)
        bias = t_mean - scale * p_mean
        recon = scale * pred + bias
        loss = F.mse_loss(recon, target)
        loss.backward()
        opt.step()
        if step == 70:
            for pg in opt.param_groups:
                pg["lr"] *= 0.2

    with torch.no_grad():
        pred = render_torch(a, b, gamma, frac_xy, z_nums,
                            fov.clamp(5.0, 25.0), rot, shx, shy,
                            sigma.clamp(0.1, 2.0), z_pow.clamp(0.1, 4.0), flip_y=flip_y)
        p_flat = pred.reshape(-1)
        t_flat = target.reshape(-1)
        dp = p_flat - p_flat.mean()
        dt = t_flat - t_flat.mean()
        scale = (dp * dt).sum() / ((dp * dp).sum() + 1e-8)
        bias = t_flat.mean() - scale * p_flat.mean()
        recon = scale * pred + bias
        rmse = float(torch.sqrt(F.mse_loss(recon, target)))
        corr = float((dp * dt).sum() / (torch.norm(dp) * torch.norm(dt) + 1e-8))
        resid = (target - recon).numpy()

    return {
        "fov": float(fov.detach()),
        "rot": float(rot.detach()) % 180.0,
        "shx": float(shx.detach()),
        "shy": float(shy.detach()),
        "sigma": float(sigma.detach()),
        "z_pow": float(z_pow.detach()),
        "scale": float(scale),
        "bias": float(bias),
        "rmse": rmse,
        "corr": corr,
        "resid_std": float(resid.std()),
        "pred_max_scaled": float((scale * pred + bias).max()),
        "pred_min_scaled": float((scale * pred + bias).min()),
    }


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    # 1. Inspect pure noise samples (max < 150)
    print("=== Pure Noise / Dark Samples Analysis ===")
    dark_vals = []
    for i in range(len(train)):
        arr = np.array(train[i]["image"], dtype=np.float64)
        if arr.max() < 150:
            dark_vals.append(arr)
            # Check spatial autocorrelation (is noise spatially white or blurred?)
            dx_corr = np.corrcoef(arr[:, :-1].ravel(), arr[:, 1:].ravel())[0, 1]
            dy_corr = np.corrcoef(arr[:-1, :].ravel(), arr[1:, :].ravel())[0, 1]
            if len(dark_vals) <= 5:
                q = np.percentile(arr, [0, 5, 25, 50, 75, 95, 100])
                print(f"  dark idx={i:4d}: mean={arr.mean():.2f} std={arr.std():.2f} dx_corr={dx_corr:.3f} dy_corr={dy_corr:.3f} pct={np.round(q,1)}")

    # 2. Continuous physics fit on first 30 clean samples
    print("\n=== Continuous Physics Fit on 30 Clean Train Samples ===")
    results = []
    count = 0
    for i in range(len(train)):
        arr = np.array(train[i]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[i]["answer"])
        r = fit_single_sample(arr, p)
        results.append((i, p, r))
        uniq_z = sorted(set(SYM_TO_Z[el] for el, _ in p["atoms"]))
        print(
            f"#{i:2d} a={p['lengths'][0]:4.2f} b={p['lengths'][1]:4.2f} g={p['angles'][2]:3.0f} "
            f"Z={str(uniq_z):14s} | fov={r['fov']:6.3f} rot={r['rot']:6.2f} "
            f"sh=({r['shx']:5.2f},{r['shy']:5.2f}) sig={r['sigma']:.3f} zpow={r['z_pow']:.2f} "
            f"bias={r['bias']:5.2f} | corr={r['corr']:.4f} rmse={r['rmse']:5.2f}"
        )
        count += 1
        if count >= 30:
            break

    fovs = [r["fov"] for _, _, r in results]
    sigs = [r["sigma"] for _, _, r in results]
    zpows = [r["z_pow"] for _, p, r in results if len(set(el for el, _ in p["atoms"])) >= 2]
    corrs = [r["corr"] for _, _, r in results]
    rmses = [r["rmse"] for _, _, r in results]
    biases = [r["bias"] for _, _, r in results]
    print("\n=== Summary across 30 clean samples ===")
    print(f"FoV (A):   mean={np.mean(fovs):.4f}, std={np.std(fovs):.4f}, med={np.median(fovs):.4f}, min={np.min(fovs):.4f}, max={np.max(fovs):.4f}")
    print(f"Sigma (A): mean={np.mean(sigs):.4f}, std={np.std(sigs):.4f}, med={np.median(sigs):.4f}, min={np.min(sigs):.4f}, max={np.max(sigs):.4f}")
    print(f"Z_pow:     mean={np.mean(zpows):.4f}, std={np.std(zpows):.4f}, med={np.median(zpows):.4f}")
    print(f"Bias:      mean={np.mean(biases):.2f}, std={np.std(biases):.2f}, med={np.median(biases):.2f}")
    print(f"Corr:      mean={np.mean(corrs):.4f}, med={np.median(corrs):.4f}, min={np.min(corrs):.4f}, max={np.max(corrs):.4f}")
    print(f"RMSE(/255):mean={np.mean(rmses):.2f}, med={np.median(rmses):.2f}, min={np.min(rmses):.2f}, max={np.max(rmses):.2f}")


if __name__ == "__main__":
    main()

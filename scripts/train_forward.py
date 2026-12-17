"""Train & validate the Hybrid Forward STEM Generative Model strictly on the HF train split.

Pipeline (uses ONLY internal `train_fit` / `val` split inside HF `train`, NEVER touches `test`):
  Stage 1: Calibrate DifferentiablePhysicsRenderer (multi-Gaussian PSF, Z-contrast, dedup, tone curve)
  Stage 2: Train CompactResidualUNet on 5-channel physics maps (with D4 dihedral augmentation)
  Stage 3: Fit CorrelatedSTEMNoiseModel on training residuals (for realistic noisy STEM sampling)
  Stage 4: Full evaluation on held-out `val` split + save checkpoint & visual comparison plot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from skimage.metrics import structural_similarity as ssim_fn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis_by_synthesis import fft_log_magnitude_loss
from src.crystal import CrystalStructure2D, parse_structure_text
from src.forward_model import HybridSTEMGenerator, Pose2D


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sobel_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L2 spatial gradient loss (unbiased under zero-mean additive noise)."""
    dx_p = pred[..., :, 1:] - pred[..., :, :-1]
    dx_t = target[..., :, 1:] - target[..., :, :-1]
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (F.mse_loss(dx_p, dx_t) + F.mse_loss(dy_p, dy_t))


def load_internal_splits(
    data_dir: str,
    aligned_json: str,
    min_train_align_r: float = 0.85,
    train_on_all: bool = False,
) -> Tuple[List[Dict], List[Dict]]:
    """Load strictly train-split samples partitioned into internal train_fit and val."""
    ds = load_from_disk(data_dir)
    train_ds = ds["train"]  # STRICTLY train split only!
    with open(aligned_json) as f:
        aligned = json.load(f)

    train_items: List[Dict] = []
    val_items: List[Dict] = []
    skipped_low_r = 0

    for rec in aligned["records"]:
        if rec.get("is_corrupted_dark", False):
            continue
        idx = int(rec["train_idx"])
        row = train_ds[idx]
        struct = parse_structure_text(row["answer"], sample_id=row["id"])
        img = np.asarray(row["image"], dtype=np.float32) / 255.0
        pose = Pose2D(
            rot_deg=float(rec["rot_deg"]),
            shift_x=float(rec["shift_x"]),
            shift_y=float(rec["shift_y"]),
            flip_x=bool(rec["flip_x"]),
        )
        item = {
            "train_idx": idx,
            "id": row["id"],
            "struct": struct,
            "pose": pose,
            "image": torch.from_numpy(img),
            "init_r": float(rec["init_pearson_r"]),
        }
        if rec["internal_split"] == "val":
            val_items.append(item)
            if train_on_all and item["init_r"] >= min_train_align_r:
                train_items.append(item)  # final model: val is also trained on (val metrics no longer held out)
        else:
            if item["init_r"] < min_train_align_r:
                skipped_low_r += 1
                continue
            train_items.append(item)

    print(
        f"Loaded internal splits (strictly from HF train): "
        f"train_fit={len(train_items)} (filtered {skipped_low_r} low-r outliers), val={len(val_items)}"
    )
    return train_items, val_items


@torch.no_grad()
def evaluate_split(
    model: HybridSTEMGenerator,
    items: List[Dict],
    device: torch.device,
    apply_unet: bool,
) -> Dict[str, float]:
    model.eval()
    mses, maes, psnrs, ssims, corrs, ffts = [], [], [], [], [], []
    for it in items:
        target = it["image"].to(device)
        pred, _ = model.forward_from_structure(
            it["struct"], pose=it["pose"], img_size=256,
            apply_unet=apply_unet, device=device,
        )
        mse = float(F.mse_loss(pred, target))
        mae = float(F.l1_loss(pred, target))
        psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
        dp = pred - pred.mean()
        dt = target - target.mean()
        corr = float((dp * dt).sum() / (torch.norm(dp) * torch.norm(dt) + 1e-12))
        fft_l = float(fft_log_magnitude_loss(pred, target))
        p_np = pred.cpu().numpy()
        t_np = target.cpu().numpy()
        ssim_val = float(ssim_fn(t_np, p_np, data_range=1.0))

        mses.append(mse)
        maes.append(mae)
        psnrs.append(psnr)
        ssims.append(ssim_val)
        corrs.append(corr)
        ffts.append(fft_l)

    rmses_255 = [np.sqrt(m) * 255.0 for m in mses]
    maes_255 = [m * 255.0 for m in maes]
    return {
        "rmse_255_mean": float(np.mean(rmses_255)),
        "rmse_255_median": float(np.median(rmses_255)),
        "mae_255_mean": float(np.mean(maes_255)),
        "psnr_mean": float(np.mean(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "pearson_r_mean": float(np.mean(corrs)),
        "pearson_r_median": float(np.median(corrs)),
        "fft_loss_mean": float(np.mean(ffts)),
    }


def train_physics_stage(
    model: HybridSTEMGenerator,
    train_items: List[Dict],
    val_items: List[Dict],
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 0.03,
    delta_z_l2: float = 1e-3,
    seed: int = 42,
) -> None:
    print(f"\n=== Stage 1: Differentiable Physics Renderer Calibration ({epochs} epochs) ===")
    model.physics.train()
    rng = np.random.default_rng(seed)

    opt = torch.optim.Adam(
        [
            {"params": [model.physics.log_sigmas, model.physics.psf_logits,
                        model.physics.z_pow, model.physics.log_dedup_sigma,
                        model.physics.log_contrast_gamma, model.physics.min_sub_logit,
                        model.physics.scale, model.physics.bias], "lr": lr},
            {"params": [model.physics.delta_z], "lr": lr * 0.5},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        order = rng.permutation(len(train_items))
        total_loss = 0.0
        n_samples = 0

        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            opt.zero_grad()
            batch_mse = torch.tensor(0.0, device=device)
            for bi in batch_idx:
                it = train_items[int(bi)]
                target = it["image"].to(device)
                pred, _ = model.forward_from_structure(
                    it["struct"], pose=it["pose"], img_size=256,
                    apply_unet=False, device=device,
                )
                batch_mse = batch_mse + F.mse_loss(pred, target)
            batch_mse = batch_mse / len(batch_idx)
            reg = delta_z_l2 * (model.physics.delta_z ** 2).mean()
            loss = batch_mse + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.physics.parameters(), 2.0)
            opt.step()

            total_loss += float(batch_mse.detach().cpu()) * len(batch_idx)
            n_samples += len(batch_idx)

        sched.step()
        train_rmse = np.sqrt(total_loss / max(n_samples, 1)) * 255.0
        val_m = evaluate_split(model, val_items, device, apply_unet=False)
        print(
            f"  [Phys Ep {ep}/{epochs}] {time.time()-t0:4.1f}s | "
            f"train_rmse={train_rmse:.2f} | val_rmse={val_m['rmse_255_mean']:.2f} "
            f"(med={val_m['rmse_255_median']:.2f}) | val_r={val_m['pearson_r_mean']:.4f} "
            f"| val_ssim={val_m['ssim_mean']:.4f} | val_psnr={val_m['psnr_mean']:.2f} dB"
        )
    print("  Learned physics params:", model.physics.physics_summary())


def precompute_physics_features(
    model: HybridSTEMGenerator,
    items: List[Dict],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute (N, 5, 256, 256) float16 physics features and (N, 1, 256, 256) float16 targets."""
    model.eval()
    N = len(items)
    feats_buf = torch.empty((N, 5, 256, 256), dtype=torch.float16)
    targs_buf = torch.empty((N, 1, 256, 256), dtype=torch.float16)
    with torch.no_grad():
        for i, it in enumerate(items):
            s = it["struct"]
            p = it["pose"]
            _, feats = model.physics.render_single(
                torch.tensor(s.a, dtype=torch.float32, device=device),
                torch.tensor(s.b, dtype=torch.float32, device=device),
                torch.tensor(s.gamma, dtype=torch.float32, device=device),
                torch.tensor(s.frac_xy, dtype=torch.float32, device=device),
                torch.tensor(s.z_nums, dtype=torch.long, device=device),
                torch.tensor(p.rot_deg, dtype=torch.float32, device=device),
                torch.tensor(p.shift_x, dtype=torch.float32, device=device),
                torch.tensor(p.shift_y, dtype=torch.float32, device=device),
                img_size=256,
                flip_x=p.flip_x,
                return_features=True,
            )
            assert feats is not None
            feats_buf[i] = feats.cpu().to(torch.float16)
            targs_buf[i, 0] = it["image"].to(torch.float16)
    return feats_buf, targs_buf


def train_unet_stage(
    model: HybridSTEMGenerator,
    train_feats: torch.Tensor,
    train_targs: torch.Tensor,
    val_feats: torch.Tensor,
    val_targs: torch.Tensor,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 16,
    crop_size: int = 128,
    lr: float = 1.5e-3,
    grad_weight: float = 0.08,
    res_l2: float = 5e-4,
    seed: int = 42,
) -> None:
    print(f"\n=== Stage 2: Compact Residual U-Net Training ({epochs} epochs, crop={crop_size}) ===")
    rng = np.random.default_rng(seed)
    n_train = train_feats.shape[0]
    n_val = val_feats.shape[0]

    opt = torch.optim.AdamW(model.refiner.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)

    best_val_mse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.refiner.state_dict().items()}

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.refiner.train()
        order = rng.permutation(n_train)
        tr_mse_sum = 0.0
        tr_n = 0

        for start in range(0, n_train, batch_size):
            bidx = order[start : start + batch_size]
            xf = train_feats[bidx].to(device=device, dtype=torch.float32)  # (B, 5, 256, 256)
            yt = train_targs[bidx].to(device=device, dtype=torch.float32)  # (B, 1, 256, 256)

            # Random crop (if crop_size < 256) + D4 dihedral symmetry augmentation (8x)
            if crop_size < 256:
                max_off = 256 - crop_size
                ry = int(rng.integers(0, max_off + 1))
                rx = int(rng.integers(0, max_off + 1))
                xf = xf[:, :, ry : ry + crop_size, rx : rx + crop_size]
                yt = yt[:, :, ry : ry + crop_size, rx : rx + crop_size]
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                xf = torch.rot90(xf, k_rot, dims=(-2, -1))
                yt = torch.rot90(yt, k_rot, dims=(-2, -1))
            if rng.random() < 0.5:
                xf = torch.flip(xf, dims=(-1,))
                yt = torch.flip(yt, dims=(-1,))

            opt.zero_grad()
            delta = model.refiner(xf)
            pred = (xf[:, 0:1] + delta).clamp(0.0, 1.0)
            mse = F.mse_loss(pred, yt)
            g_loss = sobel_grad_loss(pred, yt)
            reg = res_l2 * (delta ** 2).mean()
            loss = mse + grad_weight * g_loss + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), 1.0)
            opt.step()

            tr_mse_sum += float(mse.detach().cpu()) * len(bidx)
            tr_n += len(bidx)

        sched.step()

        # Full-resolution 256x256 validation
        model.refiner.eval()
        val_per_img_rmses = []
        val_mse_sum = 0.0
        val_delta_rms = 0.0
        with torch.no_grad():
            for start in range(0, n_val, batch_size):
                xf = val_feats[start : start + batch_size].to(device=device, dtype=torch.float32)
                yt = val_targs[start : start + batch_size].to(device=device, dtype=torch.float32)
                delta = model.refiner(xf)
                pred = (xf[:, 0:1] + delta).clamp(0.0, 1.0)
                bs = xf.shape[0]
                per_mse = ((pred - yt) ** 2).mean(dim=(1, 2, 3))
                val_per_img_rmses.extend((torch.sqrt(per_mse) * 255.0).cpu().tolist())
                val_mse_sum += float(per_mse.sum().cpu())
                val_delta_rms += float(torch.sqrt((delta ** 2).mean())) * bs

        val_mse = val_mse_sum / max(n_val, 1)
        val_rmse_mean = float(np.mean(val_per_img_rmses))
        val_rmse_med = float(np.median(val_per_img_rmses))
        tr_rmse_255 = np.sqrt(tr_mse_sum / max(tr_n, 1)) * 255.0
        delta_255 = (val_delta_rms / max(n_val, 1)) * 255.0
        marker = ""
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.refiner.state_dict().items()}
            marker = " *best*"
        print(
            f"  [UNet Ep {ep:2d}/{epochs}] {time.time()-t0:4.1f}s | "
            f"train_rmse={tr_rmse_255:.2f} | val_rmse={val_rmse_mean:.2f} (med={val_rmse_med:.2f}) | "
            f"delta_rms={delta_255:.2f}/255{marker}",
            flush=True,
        )

    model.refiner.load_state_dict({k: v.to(device) for k, v in best_state.items()})


def fit_noise_stage(
    model: HybridSTEMGenerator,
    train_feats: torch.Tensor,
    train_targs: torch.Tensor,
    val_feats: torch.Tensor,
    val_targs: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    print("\n=== Stage 3: Calibrating Spatially-Correlated STEM Noise Model ===")
    model.eval()
    n_fit = min(800, train_feats.shape[0])
    clean_list = []
    with torch.no_grad():
        for start in range(0, n_fit, batch_size):
            xf = train_feats[start : start + batch_size].to(device=device, dtype=torch.float32)
            delta = model.refiner(xf) if model.use_unet else 0.0
            pred = (xf[:, 0:1] + delta).clamp(0.0, 1.0)
            clean_list.append(pred.cpu())
    clean_fit = torch.cat(clean_list, dim=0)
    targs_fit = train_targs[:n_fit].to(torch.float32)
    noise_stats = model.noise_model.fit_from_residuals(clean_fit, targs_fit)
    model.noise_model.to(device)
    print("  Fitted noise parameters:", noise_stats)

    # Verify synthetic noise realism on val_holdout
    with torch.no_grad():
        xf_v = val_feats[:64].to(device=device, dtype=torch.float32)
        yt_v = val_targs[:64].to(device=device, dtype=torch.float32)
        clean_v = (xf_v[:, 0:1] + (model.refiner(xf_v) if model.use_unet else 0.0)).clamp(0.0, 1.0)
        syn_noise = model.noise_model.sample_noise(clean_v)
        syn_noisy = (clean_v + syn_noise).clamp(0.0, 1.0)
        real_res = yt_v - clean_v
        syn_res = syn_noisy - clean_v
        r_dx = float(torch.corrcoef(torch.stack([real_res[..., :-1].reshape(-1), real_res[..., 1:].reshape(-1)]))[0, 1])
        s_dx = float(torch.corrcoef(torch.stack([syn_res[..., :-1].reshape(-1), syn_res[..., 1:].reshape(-1)]))[0, 1])
        print(
            f"  Noise realism check on val (64 imgs): "
            f"real_std={float(real_res.std())*255:.2f} vs syn_std={float(syn_res.std())*255:.2f} | "
            f"real_dx_corr={r_dx:.3f} vs syn_dx_corr={s_dx:.3f}"
        )
    return noise_stats


@torch.no_grad()
def save_val_visual_grid(
    model: HybridSTEMGenerator,
    val_items: List[Dict],
    device: torch.device,
    out_path: Path,
    n_show: int = 6,
) -> None:
    model.eval()
    fig, axes = plt.subplots(n_show, 5, figsize=(15, 3.0 * n_show))
    for i in range(n_show):
        it = val_items[i]
        target = it["image"].to(device)
        clean_hyb, clean_phys = model.forward_from_structure(
            it["struct"], pose=it["pose"], img_size=256, apply_unet=True, device=device
        )
        noisy_gen = model.sample_from_structure(
            it["struct"], pose=it["pose"], num_samples=1, add_noise=True, seed=100 + i, device=device
        )[0]

        t_np = target.cpu().numpy() * 255.0
        p_np = clean_phys.cpu().numpy() * 255.0
        h_np = clean_hyb.cpu().numpy() * 255.0
        g_np = noisy_gen.cpu().numpy() * 255.0
        res_np = t_np - h_np
        rmse_p = float(np.sqrt(np.mean((t_np - p_np) ** 2)))
        rmse_h = float(np.sqrt(np.mean((t_np - h_np) ** 2)))
        name = it["id"].split("-")[0]

        axes[i, 0].imshow(t_np, cmap="gray", vmin=0, vmax=255)
        axes[i, 0].set_title(f"Real Val: {name}", fontsize=9)
        axes[i, 1].imshow(p_np, cmap="gray", vmin=0, vmax=255)
        axes[i, 1].set_title(f"Physics (RMSE={rmse_p:.2f})", fontsize=9)
        axes[i, 2].imshow(h_np, cmap="gray", vmin=0, vmax=255)
        axes[i, 2].set_title(f"Hybrid Clean (RMSE={rmse_h:.2f})", fontsize=9)
        axes[i, 3].imshow(g_np, cmap="gray", vmin=0, vmax=255)
        axes[i, 3].set_title("Hybrid + Correlated Noise", fontsize=9)
        axes[i, 4].imshow(res_np, cmap="RdBu_r", vmin=-35, vmax=35)
        axes[i, 4].set_title(f"Residual (std={res_np.std():.2f})", fontsize=9)
        for c in range(5):
            axes[i, c].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved validation comparison grid to {out_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--aligned-json", type=str, default="data/train_aligned.json")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/forward_stem_hybrid.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--physics-epochs", type=int, default=5)
    parser.add_argument("--unet-epochs", type=int, default=16)
    parser.add_argument("--unet-channels", type=int, default=16)
    parser.add_argument("--unet-lr", type=float, default=2.0e-3)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-on-all", action="store_true",
                        help="final model: also train on internal val (val numbers are then not held out)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    print(f"Training HybridSTEMGenerator on device={device}")

    train_items, val_items = load_internal_splits(args.data_dir, args.aligned_json, train_on_all=args.train_on_all)

    model = HybridSTEMGenerator(
        fov_A=12.80,
        unet_base_channels=args.unet_channels,
        max_residual=0.20,
        use_unet=True,
    ).to(device)
    n_phys = sum(p.numel() for p in model.physics.parameters())
    n_unet = sum(p.numel() for p in model.refiner.parameters())
    print(f"Parameters: physics={n_phys}, residual_unet={n_unet:,}")

    # Baseline uncalibrated physics metrics on val
    m_init = evaluate_split(model, val_items, device, apply_unet=False)
    print(f"Uncalibrated Physics baseline on val: { {k: round(v, 4) for k, v in m_init.items()} }")

    # Stage 1: Physics calibration
    train_physics_stage(
        model, train_items, val_items, device,
        epochs=args.physics_epochs, batch_size=32, lr=0.03, seed=args.seed,
    )
    m_phys = evaluate_split(model, val_items, device, apply_unet=False)

    # Precompute 5-channel physics feature maps for Stage 2 & Stage 3
    print("\nPrecomputing 5-channel physics feature maps for Stage 2...")
    t0 = time.time()
    train_feats, train_targs = precompute_physics_features(model, train_items, device)
    val_feats, val_targs = precompute_physics_features(model, val_items, device)
    print(f"  Precomputed {len(train_items)} train + {len(val_items)} val feature maps in {time.time()-t0:.1f}s")

    # Stage 2: Residual U-Net
    train_unet_stage(
        model, train_feats, train_targs, val_feats, val_targs, device,
        epochs=args.unet_epochs, batch_size=args.batch_size, crop_size=args.crop_size,
        lr=args.unet_lr, seed=args.seed,
    )

    # Stage 3: Correlated Noise Model
    noise_stats = fit_noise_stage(model, train_feats, train_targs, val_feats, val_targs, device)

    # Final held-out validation metrics
    m_hybrid = evaluate_split(model, val_items, device, apply_unet=True)
    print("\n================ HELD-OUT VALIDATION SUMMARY (Internal Val Split) ================")
    print(f"  Uncalibrated Physics : RMSE={m_init['rmse_255_mean']:.2f}/255 (med {m_init['rmse_255_median']:.2f}) | PSNR={m_init['psnr_mean']:.2f} dB | SSIM={m_init['ssim_mean']:.4f} | r={m_init['pearson_r_mean']:.4f}")
    print(f"  Trained Physics Only : RMSE={m_phys['rmse_255_mean']:.2f}/255 (med {m_phys['rmse_255_median']:.2f}) | PSNR={m_phys['psnr_mean']:.2f} dB | SSIM={m_phys['ssim_mean']:.4f} | r={m_phys['pearson_r_mean']:.4f}")
    print(f"  Hybrid (Phys + UNet) : RMSE={m_hybrid['rmse_255_mean']:.2f}/255 (med {m_hybrid['rmse_255_median']:.2f}) | PSNR={m_hybrid['psnr_mean']:.2f} dB | SSIM={m_hybrid['ssim_mean']:.4f} | r={m_hybrid['pearson_r_mean']:.4f}")

    extra_meta = {
        "train_fit_size": len(train_items),
        "val_size": len(val_items),
        "val_metrics_init": m_init,
        "val_metrics_physics": m_phys,
        "val_metrics_hybrid": m_hybrid,
        "noise_stats": noise_stats,
    }
    model.save_checkpoint(args.checkpoint, extra_meta=extra_meta)
    print(f"Saved model checkpoint to {Path(args.checkpoint).resolve()}")

    metrics_path = Path("outputs/forward_val_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(extra_meta | {"physics_summary": model.physics.physics_summary()}, f, indent=2)

    save_val_visual_grid(model, val_items, device, Path("outputs/val_generation_comparison.png"), n_show=6)


if __name__ == "__main__":
    main()

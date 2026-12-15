"""Combined Hybrid Forward STEM Generative Model (Physics Renderer + Residual U-Net + Noise Model)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .crystal import CrystalStructure2D
from .physics_renderer import DifferentiablePhysicsRenderer
from .unet_refiner import CompactResidualUNet, CorrelatedSTEMNoiseModel


@dataclass
class Pose2D:
    """Rigid 2D crystal pose inside the 12.80 A x 12.80 A STEM field of view."""

    rot_deg: float = 0.0
    shift_x: float = 0.0
    shift_y: float = 0.0
    flip_x: bool = False


class HybridSTEMGenerator(nn.Module):
    """End-to-end differentiable Forward STEM Generative Model.

    - `forward_clean(...)`: Differentiable deterministic expected STEM image E[I | structure, pose]
      (ideal for Analysis-by-Synthesis verification, reranking, and gradient-based refinement).
    - `sample(...)`: Generative mode adding calibrated spatially-correlated STEM noise
      to produce photorealistic synthetic STEM micrographs.
    """

    def __init__(
        self,
        fov_A: float = 12.80,
        unet_base_channels: int = 24,
        max_residual: float = 0.20,
        use_unet: bool = True,
    ) -> None:
        super().__init__()
        self.physics = DifferentiablePhysicsRenderer(fov_A=fov_A)
        self.use_unet = use_unet
        self.refiner = CompactResidualUNet(
            in_channels=5,
            base_channels=unet_base_channels,
            max_residual=max_residual,
        )
        self.noise_model = CorrelatedSTEMNoiseModel()

    def forward_single(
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
        apply_unet: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable forward pass for a single crystal.

        Returns:
            clean_img: (H, W) final clean STEM prediction in [0, 1]
            phys_img:  (H, W) pure physics-renderer prediction in [0, 1]
        """
        run_unet = self.use_unet if apply_unet is None else apply_unet
        phys_img, feats = self.physics.render_single(
            a=a,
            b=b,
            gamma_deg=gamma_deg,
            frac_xy=frac_xy,
            z_nums=z_nums,
            rot_deg=rot_deg,
            shift_x=shift_x,
            shift_y=shift_y,
            img_size=img_size,
            flip_x=flip_x,
            return_features=run_unet,
        )
        if not run_unet or feats is None:
            return phys_img, phys_img

        delta = self.refiner(feats.unsqueeze(0))[0, 0]
        clean_img = (phys_img + delta).clamp(0.0, 1.0)
        return clean_img, phys_img

    def forward_from_structure(
        self,
        struct: CrystalStructure2D,
        pose: Optional[Pose2D] = None,
        img_size: int = 256,
        apply_unet: Optional[bool] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience wrapper accepting a CrystalStructure2D and optional Pose2D."""
        if device is None:
            device = next(self.parameters()).device
        if pose is None:
            pose = Pose2D()
        a = torch.tensor(struct.a, dtype=torch.float32, device=device)
        b = torch.tensor(struct.b, dtype=torch.float32, device=device)
        gamma = torch.tensor(struct.gamma, dtype=torch.float32, device=device)
        frac_xy = torch.tensor(struct.frac_xy, dtype=torch.float32, device=device)
        z_nums = torch.tensor(struct.z_nums, dtype=torch.long, device=device)
        rot = torch.tensor(pose.rot_deg, dtype=torch.float32, device=device)
        shx = torch.tensor(pose.shift_x, dtype=torch.float32, device=device)
        shy = torch.tensor(pose.shift_y, dtype=torch.float32, device=device)
        return self.forward_single(
            a, b, gamma, frac_xy, z_nums, rot, shx, shy,
            img_size=img_size, flip_x=pose.flip_x, apply_unet=apply_unet,
        )

    @torch.no_grad()
    def sample_from_structure(
        self,
        struct: CrystalStructure2D,
        pose: Optional[Pose2D] = None,
        num_samples: int = 1,
        add_noise: bool = True,
        seed: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Generate realistic 256x256 STEM image samples in [0, 1], shape (num_samples, 256, 256)."""
        clean_img, _ = self.forward_from_structure(struct, pose=pose, img_size=256, device=device)
        batch = clean_img.unsqueeze(0).unsqueeze(0).expand(num_samples, 1, -1, -1).contiguous()
        if not add_noise:
            return batch[:, 0]
        gen = None
        if seed is not None:
            gen = torch.Generator(device=batch.device)
            gen.manual_seed(seed)
        noise = self.noise_model.sample_noise(batch, generator=gen)
        return (batch + noise).clamp(0.0, 1.0)[:, 0]

    def save_checkpoint(self, path: str | Path, extra_meta: Optional[Dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "config": {
                "fov_A": float(self.physics.fov_A),
                "unet_base_channels": self.refiner.enc1.net[0].out_channels,
                "max_residual": self.refiner.max_residual,
                "use_unet": self.use_unet,
            },
            "physics_summary": self.physics.physics_summary(),
            "meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> Tuple["HybridSTEMGenerator", Dict]:
        payload = torch.load(str(path), map_location=device, weights_only=False)
        cfg = payload["config"]
        model = cls(
            fov_A=cfg["fov_A"],
            unet_base_channels=cfg["unet_base_channels"],
            max_residual=cfg["max_residual"],
            use_unet=cfg["use_unet"],
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, payload.get("meta", {})

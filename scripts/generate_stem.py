"""CLI to synthesize realistic 256x256 STEM images from any 2D crystal structure text."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_structure_text
from src.forward_model import HybridSTEMGenerator, Pose2D


EXAMPLE_MOS2 = """
3.19 3.19 18.56
90 90 120
Mo 0.000 0.000 0.500
S 0.667 0.333 0.589
S 0.667 0.333 0.411. The miller index is (0 0 1).
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 256x256 STEM image from crystal parameters.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/forward_stem_hybrid.pt")
    parser.add_argument("--structure-file", type=str, default="", help="Path to text file in MicroscopyGPT answer format")
    parser.add_argument("--rot-deg", type=float, default=30.0)
    parser.add_argument("--shift-x", type=float, default=0.0)
    parser.add_argument("--shift-y", type=float, default=0.0)
    parser.add_argument("--noisy", action="store_true", help="Add calibrated spatially-correlated STEM noise")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="outputs/generated_stem.png")
    args = parser.parse_args()

    text = Path(args.structure_file).read_text() if args.structure_file else EXAMPLE_MOS2
    struct = parse_structure_text(text)
    pose = Pose2D(rot_deg=args.rot_deg, shift_x=args.shift_x, shift_y=args.shift_y)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = HybridSTEMGenerator.load_checkpoint(args.checkpoint, device=device)
    img_t = model.sample_from_structure(
        struct, pose=pose, num_samples=1, add_noise=args.noisy, seed=args.seed, device=device
    )[0]
    arr = np.round(img_t.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(out_path)
    print(f"Saved generated STEM image ({'noisy' if args.noisy else 'clean'}) to {out_path.resolve()}")


if __name__ == "__main__":
    main()

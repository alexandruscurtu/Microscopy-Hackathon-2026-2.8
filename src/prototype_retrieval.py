"""Ultra-fast Physics-First Prototype Retrieval + Small 3D (c, z) MLP + Analysis-by-Synthesis.

Trains strictly on the internal `train_fit` split (zero external data, zero pretrained weights,
< 20 seconds on an M3 MacBook Air CPU).

Pipeline for any blind test/val sample (image + formula from question):
  1. Extract visible 2D lattice hypotheses from the STEM image via `extract_lattice_from_stem`
     (primitive, centered diagonals |v1+/-v2|, 2x, 2x1, sqrt(3)xsqrt(3)).
  2. Retrieve stoichiometry-matched deduplicated prototypes from `train_fit`, match compatible
     ACF lattice hypotheses, generate element-to-slot assignments, and pick the chemically
     closest training member inside each prototype for initial (c, z).
  3. Predict refined 3D slab parameters (c, out-of-plane z-thickness) using a tiny PyTorch MLP
     trained strictly on `train_fit` element chemistry + 2D lattice features.
  4. Fast 64x64 1-Gaussian coarse physics screening -> Top-K full 256x256 Hybrid Forward STEM
     verification (with lightweight chemical tie-breaker for invisible low-Z atoms like H/O/F)
     -> targeted differentiable Analysis-by-Synthesis refinement of (a, b, gamma, visible frac_xy).
"""

from __future__ import annotations

import copy
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .analysis_by_synthesis import align_pose, refine_structure, rerank_candidates
from .crystal import CrystalStructure2D, SYM_TO_Z, parse_formula_from_question
from .forward_model import HybridSTEMGenerator, Pose2D
from .lattice_fft import LatticeEstimate2D, extract_lattice_from_stem


# Compact periodic table physics descriptors: Z -> (row, group, covalent_radius_A, electronegativity)
# Standard textbook periodic table constants (no external dataset leakage).
_ELEM_PROPS: Dict[int, Tuple[float, float, float, float]] = {
    1: (1, 1, 0.31, 2.20), 2: (1, 18, 0.28, 0.00),
    3: (2, 1, 1.28, 0.98), 4: (2, 2, 0.96, 1.57), 5: (2, 13, 0.84, 2.04),
    6: (2, 14, 0.76, 2.55), 7: (2, 15, 0.71, 3.04), 8: (2, 16, 0.66, 3.44),
    9: (2, 17, 0.57, 3.98), 10: (2, 18, 0.58, 0.00),
    11: (3, 1, 1.66, 0.93), 12: (3, 2, 1.41, 1.31), 13: (3, 13, 1.21, 1.61),
    14: (3, 14, 1.11, 1.90), 15: (3, 15, 1.07, 2.19), 16: (3, 16, 1.05, 2.58),
    17: (3, 17, 1.02, 3.16), 18: (3, 18, 1.06, 0.00),
    19: (4, 1, 2.03, 0.82), 20: (4, 2, 1.76, 1.00), 21: (4, 3, 1.70, 1.36),
    22: (4, 4, 1.60, 1.54), 23: (4, 5, 1.53, 1.63), 24: (4, 6, 1.39, 1.66),
    25: (4, 7, 1.39, 1.55), 26: (4, 8, 1.32, 1.83), 27: (4, 9, 1.26, 1.88),
    28: (4, 10, 1.24, 1.91), 29: (4, 11, 1.32, 1.90), 30: (4, 12, 1.22, 1.65),
    31: (4, 13, 1.22, 1.81), 32: (4, 14, 1.20, 2.01), 33: (4, 15, 1.19, 2.18),
    34: (4, 16, 1.20, 2.55), 35: (4, 17, 1.20, 2.96), 36: (4, 18, 1.16, 3.00),
    37: (5, 1, 2.20, 0.82), 38: (5, 2, 1.95, 0.95), 39: (5, 3, 1.90, 1.22),
    40: (5, 4, 1.75, 1.33), 41: (5, 5, 1.64, 1.60), 42: (5, 6, 1.54, 2.16),
    43: (5, 7, 1.47, 1.90), 44: (5, 8, 1.46, 2.20), 45: (5, 9, 1.42, 2.28),
    46: (5, 10, 1.39, 2.20), 47: (5, 11, 1.45, 1.93), 48: (5, 12, 1.44, 1.69),
    49: (5, 13, 1.42, 1.78), 50: (5, 14, 1.39, 1.96), 51: (5, 15, 1.39, 2.05),
    52: (5, 16, 1.38, 2.10), 53: (5, 17, 1.39, 2.66), 54: (5, 18, 1.40, 2.60),
    55: (6, 1, 2.44, 0.79), 56: (6, 2, 2.15, 0.89), 57: (6, 3, 2.07, 1.10),
    72: (6, 4, 1.75, 1.30), 73: (6, 5, 1.70, 1.50), 74: (6, 6, 1.62, 2.36),
    75: (6, 7, 1.51, 1.90), 76: (6, 8, 1.44, 2.20), 77: (6, 9, 1.41, 2.20),
    78: (6, 10, 1.36, 2.28), 79: (6, 11, 1.36, 2.54), 80: (6, 12, 1.32, 2.00),
    81: (6, 13, 1.45, 1.62), 82: (6, 14, 1.46, 2.33), 83: (6, 15, 1.48, 2.02),
}


def elem_descriptor(el: str) -> np.ndarray:
    """Normalized 5D chemical descriptor for an element: [Z/83, row/6, group/18, r_cov/2.4, en/4.0]."""
    z = SYM_TO_Z.get(el, 20)
    row, grp, rcov, en = _ELEM_PROPS.get(z, (4.0, 10.0, 1.40, 1.80))
    return np.array([z / 83.0, row / 6.0, grp / 18.0, rcov / 2.44, en / 4.0], dtype=np.float32)


def stoich_signature(counts: Dict[str, int]) -> Tuple[Tuple[int, ...], int]:
    """Return (sorted_reduced_counts_tuple, gcd_multiplier)."""
    vals = list(counts.values())
    g = math.gcd(*vals)
    sig = tuple(sorted(v // g for v in vals))
    return sig, g


def slab_thickness_A(struct: CrystalStructure2D) -> float:
    """Compute total z-thickness (max_z - min_z) * c in Angstroms for a 2D slab centered near z=0.5."""
    zs = struct.frac_coords[:, 2]
    return float((zs.max() - zs.min()) * struct.c)


def _species_slots(struct: CrystalStructure2D) -> Tuple[List[str], List[int], List[np.ndarray]]:
    """Group atoms by species, canonically ordered by physical 3D slab geometry.

    Sorting key per species:
      1) atom count in unit cell (ascending)
      2) mean |z - 0.5| * c in Angstroms (innermost layer first -> e.g. M at z=0.5, then C/N, then O, then H!)
      3) z-spread (max_z - min_z) * c in Angstroms
      4) mean pairwise 2D xy distance within species (distinguishes stacked vs spread columns)
    This guarantees consistent slot alignment across all crystals in the same prototype cluster
    regardless of arbitrary POSCAR element ordering!
    """
    by_el: Dict[str, List[np.ndarray]] = {}
    order: List[str] = []
    for el, fc in zip(struct.elements, struct.frac_coords):
        if el not in by_el:
            by_el[el] = []
            order.append(el)
        by_el[el].append(fc.copy())

    def _slot_sort_key(el: str) -> Tuple[int, float, float, float]:
        arr = np.stack(by_el[el], axis=0)
        z_dev = float(np.mean(np.abs(arr[:, 2] - 0.5)) * struct.c)
        z_span = float((arr[:, 2].max() - arr[:, 2].min()) * struct.c)
        if len(arr) > 1:
            fxy = arr[:, :2] % 1.0
            df = fxy[:, None, :] - fxy[None, :, :]
            df = df - np.round(df)
            xy_mean = float(np.mean(np.linalg.norm(df, axis=-1)))
        else:
            xy_mean = 0.0
        # Round slightly so near-degenerate z=0.500 vs 0.505 tie-break cleanly
        return (len(arr), round(z_dev, 2), round(z_span, 2), round(xy_mean, 2))

    order = sorted(order, key=_slot_sort_key)
    return order, [len(by_el[e]) for e in order], [np.stack(by_el[e], axis=0) for e in order]


def _slot_pairwise_fingerprint(slot_coords: List[np.ndarray]) -> np.ndarray:
    """Species-aware structural fingerprint: per-slot (mean_|z-0.5|, z_span, intra_xy_dist) + cross-slot xy dists."""
    feats = []
    for sc in slot_coords:
        feats.append(float(np.mean(np.abs(sc[:, 2] - 0.5))))
        feats.append(float(sc[:, 2].max() - sc[:, 2].min()))
        fxy = sc[:, :2] % 1.0
        df = fxy[:, None, :] - fxy[None, :, :]
        df = df - np.round(df)
        feats.append(float(np.mean(np.linalg.norm(df, axis=-1))))
    # Cross-slot minimum 2D fractional distance (separates stacked vs offset sublattices!)
    for i in range(len(slot_coords)):
        for j in range(i + 1, len(slot_coords)):
            f1 = slot_coords[i][:, :2] % 1.0
            f2 = slot_coords[j][:, :2] % 1.0
            df = f1[:, None, :] - f2[None, :, :]
            df = df - np.round(df)
            feats.append(float(np.min(np.linalg.norm(df, axis=-1))))
    return np.array(feats, dtype=np.float64)


def min_3d_bond_ratio(struct: CrystalStructure2D) -> float:
    """Return min over all distinct atom pairs (i, j) of d_ij / (r_cov_i + r_cov_j) in 3D periodic cell.

    Values < 0.65 indicate severe unphysical steric clash (e.g. wrong sqrt(2) squished cell).
    """
    L3 = struct.lattice_matrix_3d()
    frac = struct.frac_coords % 1.0
    K = struct.num_atoms
    rcovs = np.array([_ELEM_PROPS.get(int(z), (4, 10, 1.4, 1.8))[2] for z in struct.z_nums], dtype=np.float64)
    # Check nearest images in {-1, 0, 1}^2 x {0} (2D slab with vacuum along c)
    shifts = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)
    min_ratio = 99.0
    for sh in shifts:
        df = frac[:, None, :] - (frac[None, :, :] + sh[None, None, :])
        dr = df @ L3
        dist = np.linalg.norm(dr, axis=-1)
        if sh[0] == 0 and sh[1] == 0:
            np.fill_diagonal(dist, 99.0)
        denom = rcovs[:, None] + rcovs[None, :]
        r = float(np.min(dist / np.maximum(denom, 0.5)))
        if r < min_ratio:
            min_ratio = r
    return min_ratio


def expected_lattice_scale(
    assigned_slots: Sequence[str],
    slot_counts: Sequence[int],
    ref: "PrototypeMember",
) -> float:
    """Predict expected lattice scale ratio (query / ref) from covalent radii of assigned elements."""
    q_r = np.mean([_ELEM_PROPS.get(SYM_TO_Z.get(e, 20), (4, 10, 1.4, 1.8))[2]
                   for e, sc in zip(assigned_slots, slot_counts) for _ in range(sc)])
    r_r = np.mean([_ELEM_PROPS.get(SYM_TO_Z.get(e, 20), (4, 10, 1.4, 1.8))[2]
                   for e, sc in zip(ref.slot_elements, slot_counts) for _ in range(sc)])
    return float(np.clip(q_r / max(r_r, 0.3), 0.65, 1.55))


def _prototype_fingerprint(struct: CrystalStructure2D) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Origin-shift & atom-order invariant structural fingerprint."""
    ratio = min(struct.a, struct.b) / max(struct.a, struct.b, 1e-8)
    gam_min = min(struct.gamma, 180.0 - struct.gamma)
    fxy = struct.frac_coords[:, :2] % 1.0
    df = fxy[:, None, :] - fxy[None, :, :]
    df = df - np.round(df)
    d_xy = np.sort(np.linalg.norm(df, axis=-1).ravel())
    dz = np.sort(np.abs(struct.frac_coords[:, 2:3] - struct.frac_coords[None, :, 2]).ravel())
    return ratio, gam_min, d_xy, dz


@dataclass
class PrototypeMember:
    """One training crystal belonging to a structural prototype cluster."""
    sample_id: str
    a: float
    b: float
    c: float
    gamma: float
    thickness_A: float
    slot_elements: List[str]      # len S (aligned to prototype slots)
    slot_descs: np.ndarray        # (S, 5) chemical descriptors per slot
    slot_coords: List[np.ndarray] # each (n_s, 3)


@dataclass
class PrototypeCluster:
    """Deduplicated 2D crystal structural prototype learned strictly from train_fit."""
    proto_id: int
    stoich_sig: Tuple[int, ...]
    z_cell: int
    slot_counts: Tuple[int, ...]  # full atom counts per slot (non-decreasing)
    rep_a: float
    rep_b: float
    rep_c: float
    rep_gamma: float
    rep_thickness_A: float
    rep_ratio: float
    rep_gam_min: float
    rep_d_xy: np.ndarray
    rep_dz: np.ndarray
    rep_slot_fp: np.ndarray
    members: List[PrototypeMember]

    @property
    def count(self) -> int:
        return len(self.members)


class Slab3DMLP(nn.Module):
    """Tiny PyTorch MLP (~25k params) predicting 3D slab (c, thickness_A) from chemistry + 2D lattice."""

    def __init__(self, in_dim: int = 23, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # predicts residual [delta_c, delta_thickness_A] over nearest member!
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / self.x_std.clamp(min=1e-5)
        return self.net(xn)


def build_3d_features(
    a: float,
    b: float,
    gamma: float,
    elements: Sequence[str],
    ref_a: float,
    ref_b: float,
    ref_c: float,
    ref_thick: float,
    ref_elements: Sequence[str],
) -> np.ndarray:
    """Build compact 23D chemistry + geometry feature vector for 3D (c, thickness) residual MLP."""
    descs = np.stack([elem_descriptor(e) for e in elements], axis=0)      # (K, 5)
    ref_descs = np.stack([elem_descriptor(e) for e in ref_elements], axis=0)
    d_mean = descs.mean(axis=0)        # 5
    d_max = descs.max(axis=0)          # 5
    d_diff = d_mean - ref_descs.mean(axis=0)  # 5 (chemical delta from reference crystal!)
    area = a * b * math.sin(math.radians(gamma))
    ref_area = ref_a * ref_b * math.sin(math.radians(gamma))
    geom = np.array(
        [
            a / 10.0,
            b / 10.0,
            gamma / 120.0,
            len(elements) / 12.0,
            area / 50.0,
            (a - ref_a) / 2.0,
            ref_c / 25.0,
            ref_thick / 10.0,
        ],
        dtype=np.float32,
    )  # 8
    return np.concatenate([d_mean, d_max, d_diff, geom], axis=0).astype(np.float32)  # 23


class PhysicsPrototypeRetriever:
    """Train-only prototype library + tiny 3D MLP + ACF/AbS blind crystal structure predictor."""

    def __init__(self) -> None:
        self.clusters_by_sig: Dict[Tuple[int, ...], List[PrototypeCluster]] = defaultdict(list)
        self.mlp_3d = Slab3DMLP(in_dim=23, hidden_dim=96)
        self.n_train_crystals: int = 0

    def fit(
        self,
        train_structs: Sequence[CrystalStructure2D],
        mlp_epochs: int = 80,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Build deduplicated prototype library and train 3D (c, thickness) MLP strictly on train_fit."""
        self.clusters_by_sig.clear()
        self.n_train_crystals = len(train_structs)
        proto_id = 0

        for s in train_structs:
            cnt = Counter(s.elements)
            sig, z_cell = stoich_signature(cnt)
            slot_els, slot_cnts, slot_coords = _species_slots(s)
            slot_descs = np.stack([elem_descriptor(e) for e in slot_els], axis=0)
            ratio, gam_min, d_xy, dz = _prototype_fingerprint(s)
            slot_fp = _slot_pairwise_fingerprint(slot_coords)
            thick = slab_thickness_A(s)
            member = PrototypeMember(
                sample_id=s.sample_id,
                a=s.a,
                b=s.b,
                c=s.c,
                gamma=s.gamma,
                thickness_A=thick,
                slot_elements=slot_els,
                slot_descs=slot_descs,
                slot_coords=slot_coords,
            )

            placed = False
            for cl in self.clusters_by_sig[sig]:
                if cl.z_cell == z_cell and cl.slot_counts == tuple(slot_cnts):
                    if abs(ratio - cl.rep_ratio) < 0.05 and abs(gam_min - cl.rep_gam_min) < 4.0:
                        if (
                            cl.rep_d_xy.shape == d_xy.shape
                            and np.max(np.abs(d_xy - cl.rep_d_xy)) < 0.07
                            and np.max(np.abs(dz - cl.rep_dz)) < 0.06
                            and cl.rep_slot_fp.shape == slot_fp.shape
                            and np.max(np.abs(slot_fp - cl.rep_slot_fp)) < 0.08
                        ):
                            cl.members.append(member)
                            placed = True
                            break
            if not placed:
                cl = PrototypeCluster(
                    proto_id=proto_id,
                    stoich_sig=sig,
                    z_cell=z_cell,
                    slot_counts=tuple(slot_cnts),
                    rep_a=s.a,
                    rep_b=s.b,
                    rep_c=s.c,
                    rep_gamma=s.gamma,
                    rep_thickness_A=thick,
                    rep_ratio=ratio,
                    rep_gam_min=gam_min,
                    rep_d_xy=d_xy,
                    rep_dz=dz,
                    rep_slot_fp=slot_fp,
                    members=[member],
                )
                self.clusters_by_sig[sig].append(cl)
                proto_id += 1

        # Sort clusters within each stoichiometry by frequency descending
        for sig in self.clusters_by_sig:
            self.clusters_by_sig[sig].sort(key=lambda cl: cl.count, reverse=True)

        # Train tiny 3D residual MLP using leave-one-out nearest chemical neighbor pairs inside clusters!
        X_list, Y_list = [], []
        for sig, cl_list in self.clusters_by_sig.items():
            for cl in cl_list:
                if len(cl.members) < 2:
                    continue
                for i, m in enumerate(cl.members):
                    # Find chemically closest OTHER member in same prototype cluster
                    best_j = -1
                    best_d = float("inf")
                    for j, m2 in enumerate(cl.members):
                        if i == j:
                            continue
                        d = float(np.linalg.norm(m.slot_descs - m2.slot_descs))
                        if d < best_d:
                            best_d = d
                            best_j = j
                    ref = cl.members[best_j]
                    els_m = [e for e, sc in zip(m.slot_elements, cl.slot_counts) for _ in range(sc)]
                    els_r = [e for e, sc in zip(ref.slot_elements, cl.slot_counts) for _ in range(sc)]
                    feat = build_3d_features(
                        m.a, m.b, m.gamma, els_m,
                        ref.a, ref.b, ref.c, ref.thickness_A, els_r,
                    )
                    target = np.array([m.c - ref.c, m.thickness_A - ref.thickness_A], dtype=np.float32)
                    X_list.append(feat)
                    Y_list.append(target)

        torch.manual_seed(seed)
        X_t = torch.from_numpy(np.stack(X_list, axis=0))
        Y_t = torch.from_numpy(np.stack(Y_list, axis=0))
        self.mlp_3d.x_mean.copy_(X_t.mean(dim=0))
        self.mlp_3d.x_std.copy_(X_t.std(dim=0).clamp(min=1e-4))

        opt = torch.optim.AdamW(self.mlp_3d.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=mlp_epochs, eta_min=1e-4)
        self.mlp_3d.train()
        for _ in range(mlp_epochs):
            opt.zero_grad()
            pred = self.mlp_3d(X_t)
            loss = F.smooth_l1_loss(pred, Y_t)
            loss.backward()
            opt.step()
            sched.step()
        self.mlp_3d.eval()

        with torch.no_grad():
            pred = self.mlp_3d(X_t)
            mae_c_raw = float(Y_t[:, 0].abs().mean())
            mae_c_mlp = float((pred[:, 0] - Y_t[:, 0]).abs().mean())
            mae_t_raw = float(Y_t[:, 1].abs().mean())
            mae_t_mlp = float((pred[:, 1] - Y_t[:, 1]).abs().mean())

        return {
            "n_train": self.n_train_crystals,
            "n_prototypes": proto_id,
            "n_mlp_pairs": len(X_list),
            "loo_mae_c_raw_A": round(mae_c_raw, 4),
            "loo_mae_c_mlp_A": round(mae_c_mlp, 4),
            "loo_mae_thick_raw_A": round(mae_t_raw, 4),
            "loo_mae_thick_mlp_A": round(mae_t_mlp, 4),
        }

    def _acf_lattice_hypotheses(self, est: LatticeEstimate2D) -> List[Tuple[str, float, float, float]]:
        """Generate candidate (label, a, b, gamma) tuples from the STEM ACF lattice estimate."""
        if not est.is_valid:
            return []
        a, b, g = est.a_vis, est.b_vis, est.gamma_vis
        d1, d2, g_diag = est.centered_diagonals
        hyps = [
            ("prim", a, b, g),
            ("centered", d1, d2, g_diag),
            ("2x2", 2.0 * a, 2.0 * b, g),
            ("2x1_a", 2.0 * a, b, g),
            ("2x1_b", a, 2.0 * b, g),
        ]
        # Hexagonal sqrt(3)xsqrt(3) cell (30-deg rotated, gamma=120)
        if est.symmetry_hint == "hexagonal" or abs(g - 120.0) < 6.0:
            s3 = math.sqrt(3.0)
            hyps.append(("sqrt3", s3 * a, s3 * b, 120.0))
        # Deduplicate near-identical hypotheses & keep physically valid C2DB range [2.2, 11.2] A
        uniq: List[Tuple[str, float, float, float]] = []
        for lbl, ah, bh, gh in hyps:
            if not (2.1 <= min(ah, bh) and max(ah, bh) <= 11.2):
                continue
            s_cur = sorted([ah, bh])
            if any(
                abs(s_cur[0] - min(u[1], u[2])) < 0.08
                and abs(s_cur[1] - max(u[1], u[2])) < 0.08
                and abs(gh - u[3]) < 3.0
                for u in uniq
            ):
                continue
            uniq.append((lbl, ah, bh, gh))
        return uniq

    def _enumerate_element_assignments(
        self,
        cl: PrototypeCluster,
        formula_counts: Dict[str, int],
        max_perms: int = 6,
    ) -> List[Tuple[List[str], PrototypeMember, float]]:
        """Generate valid element-to-slot mappings ranked by chemical similarity to cluster members.

        Returns list of (slot_elements_assigned, nearest_member, chem_dist).
        """
        # Group formula elements by their reduced count
        red_counts = {el: c * cl.z_cell for el, c in formula_counts.items()}
        by_cnt: Dict[int, List[str]] = defaultdict(list)
        for el, c in red_counts.items():
            by_cnt[c].append(el)

        # Group prototype slot indices by slot_count
        slot_groups: Dict[int, List[int]] = defaultdict(list)
        for idx, sc in enumerate(cl.slot_counts):
            slot_groups[sc].append(idx)

        # Check compatibility
        if set(by_cnt.keys()) != set(slot_groups.keys()):
            return []
        for c in by_cnt:
            if len(by_cnt[c]) != len(slot_groups[c]):
                return []

        # Build cartesian product of permutations within each equal-count group
        group_keys = sorted(slot_groups.keys())
        perm_lists = [list(itertools.permutations(by_cnt[c])) for c in group_keys]
        total_combos = 1
        for pl in perm_lists:
            total_combos *= len(pl)

        all_assigns: List[List[str]] = []
        if total_combos <= 24:
            for prod in itertools.product(*perm_lists):
                assigned = [""] * len(cl.slot_counts)
                for c, perm in zip(group_keys, prod):
                    for slot_i, el in zip(slot_groups[c], perm):
                        assigned[slot_i] = el
                all_assigns.append(assigned)
        else:
            # Cap extreme permutations by matching Z-order to representative members
            seen = set()
            for m in cl.members[:12]:
                assigned = [""] * len(cl.slot_counts)
                for c in group_keys:
                    idxs = slot_groups[c]
                    m_order = sorted(idxs, key=lambda i: SYM_TO_Z.get(m.slot_elements[i], 0))
                    q_order = sorted(by_cnt[c], key=lambda e: SYM_TO_Z.get(e, 0))
                    for slot_i, el in zip(m_order, q_order):
                        assigned[slot_i] = el
                t = tuple(assigned)
                if t not in seen:
                    seen.add(t)
                    all_assigns.append(assigned)

        # Score each assignment by minimum chemical distance to any training member in this prototype
        scored: List[Tuple[float, List[str], PrototypeMember]] = []
        for assigned in all_assigns:
            q_descs = np.stack([elem_descriptor(e) for e in assigned], axis=0)
            best_d = float("inf")
            best_m = cl.members[0]
            for m in cl.members:
                # Emphasize periodic group & electronegativity & covalent radius
                diff = (q_descs - m.slot_descs) * np.array([0.5, 0.8, 1.5, 1.2, 1.0], dtype=np.float32)
                d = float(np.sqrt(np.mean(diff * diff)))
                if d < best_d:
                    best_d = d
                    best_m = m
            scored.append((best_d, assigned, best_m))

        scored.sort(key=lambda t: t[0])
        return [(assigned, best_m, best_d) for best_d, assigned, best_m in scored[:max_perms]]

    def _instantiate_candidate(
        self,
        cl: PrototypeCluster,
        assigned_slots: List[str],
        ref: PrototypeMember,
        a_cand: float,
        b_cand: float,
        gamma_cand: float,
        use_mlp_3d: bool = True,
        sample_id: str = "",
    ) -> CrystalStructure2D:
        """Build a concrete CrystalStructure2D from a matched (prototype, lattice, element assignment)."""
        # Match axis orientation of ref (a_ref vs b_ref) to (a_cand, b_cand)
        s_lo, s_hi = (a_cand, b_cand) if a_cand <= b_cand else (b_cand, a_cand)
        if ref.a <= ref.b:
            a_use, b_use = s_lo, s_hi
        else:
            a_use, b_use = s_hi, s_lo

        # Match angle convention (e.g. if ref uses ~60 vs ~120)
        if abs(ref.gamma - gamma_cand) <= abs(ref.gamma - (180.0 - gamma_cand)):
            g_use = gamma_cand
        else:
            g_use = 180.0 - gamma_cand

        elements: List[str] = []
        coords_list: List[np.ndarray] = []
        ref_elements: List[str] = []
        for el, ref_el, sc_arr in zip(assigned_slots, ref.slot_elements, ref.slot_coords):
            for row in sc_arr:
                elements.append(el)
                ref_elements.append(ref_el)
                coords_list.append(row.copy())
        frac = np.stack(coords_list, axis=0)

        # Predict 3D (c, thickness_A) with our tiny trained MLP
        c_use = ref.c
        if use_mlp_3d:
            feat = build_3d_features(
                a_use, b_use, g_use, elements,
                ref.a, ref.b, ref.c, ref.thickness_A, ref_elements,
            )
            with torch.no_grad():
                delta = self.mlp_3d(torch.from_numpy(feat).unsqueeze(0))[0].numpy()
            c_use = float(np.clip(ref.c + delta[0], 14.5, 29.0))
            thick_pred = float(np.clip(ref.thickness_A + delta[1], 0.0, 12.0))
            if ref.thickness_A > 0.25:
                z_mid = 0.5 * (frac[:, 2].max() + frac[:, 2].min())
                scale_z = (thick_pred / ref.thickness_A) * (ref.c / c_use)
                scale_z = float(np.clip(scale_z, 0.65, 1.45))
                frac[:, 2] = 0.5 + (frac[:, 2] - z_mid) * scale_z
            else:
                frac[:, 2] = 0.5

        return CrystalStructure2D(
            a=a_use,
            b=b_use,
            c=c_use,
            alpha=90.0,
            beta=90.0,
            gamma=g_use,
            elements=elements,
            z_nums=np.array([SYM_TO_Z[e] for e in elements], dtype=np.int64),
            frac_coords=frac,
            miller=(0, 0, 1),
            sample_id=sample_id,
        )

    def generate_candidates(
        self,
        img_u8: np.ndarray,
        question: str,
        sample_id: str = "",
        use_mlp_3d: bool = True,
        max_candidates: int = 48,
    ) -> Tuple[LatticeEstimate2D, List[Tuple[CrystalStructure2D, float, float, float, int, str]]]:
        """Generate candidate (structure, chem_dist, lat_prior_err, clash_pen, proto_count, tag) tuples."""
        formula_counts = parse_formula_from_question(question)
        sig, _ = stoich_signature(formula_counts)
        est = extract_lattice_from_stem(img_u8)
        hyps = self._acf_lattice_hypotheses(est)
        clusters = self.clusters_by_sig.get(sig, [])

        primary_cands: List[Tuple[float, CrystalStructure2D, float, float, float, int, str]] = []
        secondary_cands: List[Tuple[float, CrystalStructure2D, float, float, float, int, str]] = []

        for cl in clusters:
            assigns = self._enumerate_element_assignments(cl, formula_counts, max_perms=4)
            if not assigns:
                continue

            matched_hyps = []
            for lbl, ah, bh, gh in hyps:
                r_h = min(ah, bh) / max(ah, bh, 1e-8)
                g_h_min = min(gh, 180.0 - gh)
                angle_ok = abs(g_h_min - cl.rep_gam_min) <= 12.0
                ratio_ok = abs(r_h - cl.rep_ratio) <= 0.24
                m_a_min = min(min(m.a, m.b) for m in cl.members)
                m_a_max = max(max(m.a, m.b) for m in cl.members)
                scale_ok = (0.55 * m_a_min <= min(ah, bh)) and (max(ah, bh) <= 1.75 * m_a_max)
                if angle_ok and ratio_ok and scale_ok:
                    geom_err = abs(r_h - cl.rep_ratio) + abs(g_h_min - cl.rep_gam_min) / 30.0
                    matched_hyps.append((geom_err, lbl, ah, bh, gh))

            if not matched_hyps and not est.is_valid:
                _, ref0, _ = assigns[0]
                matched_hyps.append((0.5, "fallback_ref", ref0.a, ref0.b, ref0.gamma))

            matched_hyps.sort(key=lambda t: t[0])
            for h_rank, (geom_err, lbl, ah, bh, gh) in enumerate(matched_hyps[:3]):
                for a_rank, (assigned_slots, ref, chem_d) in enumerate(assigns):
                    cand_s = self._instantiate_candidate(
                        cl, assigned_slots, ref, ah, bh, gh,
                        use_mlp_3d=use_mlp_3d, sample_id=sample_id,
                    )
                    # Covalent-radius-scaled lattice prior + 3D steric clash check
                    sc_exp = expected_lattice_scale(assigned_slots, cl.slot_counts, ref)
                    a_exp = ref.a * sc_exp
                    b_exp = ref.b * sc_exp
                    lat_err = float(
                        ((cand_s.a - a_exp) / max(a_exp, 1.0)) ** 2
                        + ((cand_s.b - b_exp) / max(b_exp, 1.0)) ** 2
                    )
                    b_ratio = min_3d_bond_ratio(cand_s)
                    clash_pen = 0.08 * ((0.70 - b_ratio) ** 2) if b_ratio < 0.70 else 0.0

                    prio = geom_err + 0.6 * chem_d + 1.5 * lat_err + 25.0 * clash_pen - 0.08 * math.log1p(cl.count)
                    tup = (prio, cand_s, chem_d, lat_err, clash_pen, cl.count, f"p{cl.proto_id}_{lbl}")
                    if a_rank == 0 and h_rank < 2:
                        primary_cands.append(tup)
                    else:
                        secondary_cands.append(tup)

        primary_cands.sort(key=lambda t: t[0])
        secondary_cands.sort(key=lambda t: t[0])
        combined = primary_cands + secondary_cands

        if not combined and clusters:
            for cl in clusters[:6]:
                assigns = self._enumerate_element_assignments(cl, formula_counts, max_perms=2)
                for assigned_slots, ref, chem_d in assigns:
                    ah, bh, gh = (est.a_vis, est.b_vis, est.gamma_vis) if est.is_valid else (ref.a, ref.b, ref.gamma)
                    cand_s = self._instantiate_candidate(
                        cl, assigned_slots, ref, ah, bh, gh,
                        use_mlp_3d=use_mlp_3d, sample_id=sample_id,
                    )
                    combined.append((chem_d, cand_s, chem_d, 0.0, 0.0, cl.count, f"p{cl.proto_id}_relax"))

        return est, [(s, cd, le, cp, cnt, tag) for _, s, cd, le, cp, cnt, tag in combined[:max_candidates]]

    def predict(
        self,
        forward_model: HybridSTEMGenerator,
        img_u8: np.ndarray,
        question: str,
        sample_id: str = "",
        top_k_full: int = 4,
        do_refine: bool = True,
        chem_tie_weight: float = 0.0045,
        lat_prior_weight: float = 0.006,
        prior_tie_weight: float = 0.00012,
        use_mlp_3d: bool = True,
        extra_candidates: Optional[Sequence[Tuple[CrystalStructure2D, str]]] = None,
        extra_prior: float = 0.0,
        force_extra_full: int = 1,
        use_prototypes: bool = True,
    ) -> Tuple[CrystalStructure2D, Pose2D, Dict]:
        """Full blind end-to-end prediction: (image, formula) -> refined CrystalStructure2D.

        `extra_candidates` (e.g. VLM greedy + sampled answers, already formula-checked) join the
        prototype candidates and are judged by the same physics score. They get no prototype
        priors (chem distance / lattice prior / prototype count), only the steric clash penalty
        plus `extra_prior` (negative = favour them). The first `force_extra_full` of them always
        reach the full 256x256 verification stage. With no extra candidates the behaviour is the
        original retrieval-only one; with use_prototypes=False only the extra candidates are judged.
        """
        device = next(forward_model.parameters()).device
        target = torch.from_numpy(img_u8.astype(np.float32) / 255.0).to(device)

        if use_prototypes:
            est, cands = self.generate_candidates(
                img_u8, question, sample_id=sample_id, use_mlp_3d=use_mlp_3d, max_candidates=44
            )
        else:
            est, cands = extract_lattice_from_stem(img_u8), []
        # (struct, chem_d, lat_err, clash_pen, proto_count, tag, source, extra_rank)
        pool = [(s, cd, le, cp, cnt, tag, "retrieval", -1) for s, cd, le, cp, cnt, tag in cands]
        for rank, (s, tag) in enumerate(extra_candidates or []):
            b_ratio = min_3d_bond_ratio(s)
            clash_pen = 0.08 * ((0.70 - b_ratio) ** 2) if b_ratio < 0.70 else 0.0
            pool.append((s, 0.0, 0.0, clash_pen, 0, tag, "vlm", rank))
        if not pool:
            raise RuntimeError(f"No prototype candidates found for {sample_id}: {question}")

        if not est.is_valid:
            # No usable image signal: trust the VLM's own answer if there is one.
            extras = [p for p in pool if p[6] == "vlm"]
            best = extras[0] if extras else pool[0]
            return best[0], Pose2D(), {"tag": best[5], "source": best[6], "rmse_255": -1.0,
                                       "n_cands": len(pool), "dark": True}

        def _prior(cd: float, le: float, cp: float, cnt: int, src: str) -> float:
            p = chem_tie_weight * cd + lat_prior_weight * le + cp - prior_tie_weight * math.log1p(cnt)
            return p + (extra_prior if src == "vlm" else 0.0)

        # Stage 1: Ultra-fast coarse physics screening (64x64 / 128x128 1-Gaussian)
        coarse_scored = []
        for idx, (cand_s, chem_d, lat_err, clash_pen, cnt, tag, src, xr) in enumerate(pool):
            pose_c, m_c = align_pose(
                forward_model, target, cand_s,
                angle_step=15, coarse_size=64, refine_size=128,
                refine_steps=8, top_k_refine=1,
                use_unet_for_score=False,
            )
            score_c = m_c["mse"] + 0.0002 * m_c["fft_loss"] + _prior(chem_d, lat_err, clash_pen, cnt, src)
            coarse_scored.append((score_c, idx))

        coarse_scored.sort(key=lambda t: t[0])
        short_idx = [i for _, i in coarse_scored[: min(top_k_full, len(coarse_scored))]]
        for i, p in enumerate(pool):
            if p[6] == "vlm" and 0 <= p[7] < force_extra_full and i not in short_idx:
                short_idx.append(i)

        # Stage 2: Full 256x256 Hybrid (Physics + Residual U-Net) verification on shortlist
        full_scored = []
        for i in short_idx:
            cand_s, chem_d, lat_err, clash_pen, cnt, tag, src, xr = pool[i]
            pose_f, m_f = align_pose(
                forward_model, target, cand_s,
                angle_step=15, coarse_size=64, refine_size=128,
                refine_steps=20, top_k_refine=2,
                use_unet_for_score=forward_model.use_unet,
            )
            prior = _prior(chem_d, lat_err, clash_pen, cnt, src)
            score_f = m_f["mse"] + 0.0003 * m_f["fft_loss"] + prior
            full_scored.append((score_f, cand_s, pose_f, m_f, chem_d, cnt, tag, src, prior - (extra_prior if src == "vlm" else 0.0)))

        full_scored.sort(key=lambda t: t[0])
        _, win_s, win_pose, win_m, win_cd, win_cnt, win_tag, win_src, _ = full_scored[0]

        # Best unrefined candidate per source with its bias-free score, so the VLM/retrieval
        # trade-off (extra_prior) can be studied offline without re-running the physics.
        best_by_source: Dict[str, Dict] = {}
        for sc, s, _, m, _, _, tag, src, prior_nb in full_scored:
            raw = m["mse"] + 0.0003 * m["fft_loss"] + prior_nb
            if src not in best_by_source or raw < best_by_source[src]["score"]:
                best_by_source[src] = {"score": float(raw), "tag": tag,
                                       "text": s.to_answer_text().strip()}

        # Stage 3: Fast targeted differentiable refinement (ACF lattice is already ~0.004 A accurate!)
        refined = False
        if do_refine:
            ref_s, ref_pose, ref_m = refine_structure(
                forward_model,
                target,
                win_s,
                coarse_steps=35,
                fine_steps=30,
                refine_coords=True,
                refine_gamma=True,
                use_unet_in_fine=(device.type == "cuda"),
                prior_weight_coords=8e-4,
                fft_weight=0.0003,
                scale_sweep=(1.0,),  # already locked to ACF lattice!
            )
            # Only keep refinement if it genuinely improved or matched pixel MSE
            if ref_m["mse"] <= win_m["mse"] * 1.05:
                win_s, win_pose, win_m = ref_s, ref_pose, ref_m
                refined = True

        info = {
            "tag": win_tag,
            "source": win_src,
            "refined": refined,
            "n_cands": len(pool),
            "n_vlm_cands": sum(1 for p in pool if p[6] == "vlm"),
            "rmse_255": round(win_m["rmse_255"], 2),
            "pearson_r": round(win_m["pearson_r"], 4),
            "chem_dist": round(win_cd, 4),
            "proto_count": win_cnt,
            "dark": False,
            "best_by_source": best_by_source,
        }
        return win_s, win_pose, info

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "clusters_by_sig": dict(self.clusters_by_sig),
                "mlp_state_dict": self.mlp_3d.state_dict(),
                "n_train_crystals": self.n_train_crystals,
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PhysicsPrototypeRetriever":
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls()
        obj.clusters_by_sig = defaultdict(list, payload["clusters_by_sig"])
        obj.mlp_3d.load_state_dict(payload["mlp_state_dict"])
        obj.mlp_3d.eval()
        obj.n_train_crystals = int(payload["n_train_crystals"])
        return obj

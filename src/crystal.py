"""Crystal structure parsing, formatting (MicroscopyGPT & POSCAR), and crystallographic metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

ELEMENTS: Tuple[str, ...] = (
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",
)
SYM_TO_Z: Dict[str, int] = {sym: z for z, sym in enumerate(ELEMENTS) if sym}
Z_TO_SYM: Dict[int, str] = {z: sym for z, sym in enumerate(ELEMENTS) if sym}
MAX_Z: int = len(ELEMENTS) - 1


@dataclass
class CrystalStructure2D:
    """2D crystal structure parsed from MicroscopyGPT text format."""

    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    elements: List[str]
    z_nums: np.ndarray        # (K,) int64
    frac_coords: np.ndarray   # (K, 3) float64
    miller: Tuple[int, int, int] = (0, 0, 1)
    sample_id: str = ""

    @property
    def num_atoms(self) -> int:
        return len(self.elements)

    @property
    def frac_xy(self) -> np.ndarray:
        return self.frac_coords[:, :2]

    def lattice_matrix_2d(self) -> np.ndarray:
        """Return 2x2 matrix with rows [a_vec, b_vec] in Angstroms."""
        g = np.deg2rad(self.gamma)
        return np.array(
            [[self.a, 0.0], [self.b * np.cos(g), self.b * np.sin(g)]],
            dtype=np.float64,
        )

    def lattice_matrix_3d(self) -> np.ndarray:
        """Return standard 3x3 crystallographic lattice matrix (rows = a, b, c) in Angstroms."""
        al = np.deg2rad(self.alpha)
        be = np.deg2rad(self.beta)
        ga = np.deg2rad(self.gamma)
        ax, ay, az = self.a, 0.0, 0.0
        bx = self.b * np.cos(ga)
        by = self.b * np.sin(ga)
        bz = 0.0
        cx = self.c * np.cos(be)
        cy = self.c * (np.cos(al) - np.cos(be) * np.cos(ga)) / max(np.sin(ga), 1e-8)
        cz_sq = max(self.c ** 2 - cx ** 2 - cy ** 2, 1e-12)
        cz = np.sqrt(cz_sq)
        return np.array(
            [[ax, ay, az], [bx, by, bz], [cx, cy, cz]],
            dtype=np.float64,
        )

    def to_answer_text(self) -> str:
        """Format back to MicroscopyGPT answer text format."""
        lines = [
            f"{self.a:.2f} {self.b:.2f} {self.c:.2f}",
            f"{int(round(self.alpha))} {int(round(self.beta))} {int(round(self.gamma))}",
        ]
        for el, xyz in zip(self.elements, self.frac_coords):
            lines.append(f"{el} {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f}")
        body = "\n".join(lines)
        h, k, l = self.miller
        return f"\n{body}. The miller index is ({h} {k} {l}). "

    def to_poscar(self, comment: str = "Predicted 2D structure") -> str:
        """Export structure to VASP POSCAR format (used by JARVIS-Leaderboard AtomGen)."""
        L = self.lattice_matrix_3d()
        # Preserve species order while grouping coordinates by element
        uniq_els: List[str] = []
        grouped: Dict[str, List[np.ndarray]] = {}
        for el, fc in zip(self.elements, self.frac_coords):
            if el not in grouped:
                uniq_els.append(el)
                grouped[el] = []
            grouped[el].append(fc % 1.0)
        lines = [
            comment,
            "1.0",
            f"  {L[0, 0]:14.8f}  {L[0, 1]:14.8f}  {L[0, 2]:14.8f}",
            f"  {L[1, 0]:14.8f}  {L[1, 1]:14.8f}  {L[1, 2]:14.8f}",
            f"  {L[2, 0]:14.8f}  {L[2, 1]:14.8f}  {L[2, 2]:14.8f}",
            " ".join(uniq_els),
            " ".join(str(len(grouped[el])) for el in uniq_els),
            "Direct",
        ]
        for el in uniq_els:
            for fc in grouped[el]:
                lines.append(f"  {fc[0]:12.8f}  {fc[1]:12.8f}  {fc[2]:12.8f}")
        return "\n".join(lines) + "\n"


def parse_structure_text(text: str, sample_id: str = "") -> CrystalStructure2D:
    """Parse a MicroscopyGPT answer string into a CrystalStructure2D."""
    miller_match = re.search(r"The miller index is \(([^)]+)\)", text)
    if miller_match:
        miller = tuple(int(x) for x in miller_match.group(1).split())
        struct_part = text[: miller_match.start()]
    else:
        miller = (0, 0, 1)
        struct_part = text

    struct_part = struct_part.strip().rstrip(".")
    lines = [ln.strip() for ln in struct_part.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"Malformed structure text (too few lines): {text!r}")

    lengths = [float(x) for x in lines[0].split()]
    angles = [float(x) for x in lines[1].split()]
    if len(lengths) != 3 or len(angles) != 3:
        raise ValueError(f"Malformed lattice lines: {lines[:2]!r}")

    elements: List[str] = []
    z_list: List[int] = []
    coords: List[List[float]] = []
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) != 4:
            raise ValueError(f"Malformed atom line: {ln!r}")
        el = parts[0]
        if el not in SYM_TO_Z:
            raise ValueError(f"Unknown chemical element: {el!r}")
        elements.append(el)
        z_list.append(SYM_TO_Z[el])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

    return CrystalStructure2D(
        a=lengths[0],
        b=lengths[1],
        c=lengths[2],
        alpha=angles[0],
        beta=angles[1],
        gamma=angles[2],
        elements=elements,
        z_nums=np.array(z_list, dtype=np.int64),
        frac_coords=np.array(coords, dtype=np.float64),
        miller=miller,  # type: ignore[arg-type]
        sample_id=sample_id,
    )


def parse_formula_from_question(question: str) -> Dict[str, int]:
    """Extract reduced chemical formula element counts from MicroscopyGPT question string."""
    m = re.search(r"The chemical formula is ([A-Za-z0-9]+)\.", question)
    if not m:
        raise ValueError(f"Could not extract chemical formula from question: {question!r}")
    counts: Dict[str, int] = {}
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", m.group(1)):
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
    if not counts:
        raise ValueError(f"Empty formula parsed from question: {question!r}")
    return counts


def compute_3d_structure_rmsd(
    pred: CrystalStructure2D,
    true: CrystalStructure2D,
    allow_z_flip: bool = False,
    allow_origin_shift: bool = True,
) -> float:
    """Compute periodic 3D atomic RMSD (in Angstroms) between predicted and true 2D slabs.

    Same-element atoms are matched by Hungarian assignment under 3D periodic boundary conditions
    in the true lattice frame, minimized over a rigid origin shift (unless allow_origin_shift=False).
    allow_z_flip=True also tries z -> 1 - z, a 180-deg in-plane rotation, inversion and (a == b)
    x<->y exchange: a top-down projection cannot tell which face of the layer points up.

    Defaults (strict, no flips) match the vlm-lattice-hint metrics; the physics-retrieval
    scripts pass allow_z_flip=True explicitly.
    """
    if sorted(pred.elements) != sorted(true.elements):
        return float("inf")

    L_true = true.lattice_matrix_3d()
    els_pred = pred.elements
    els_true = true.elements
    f_true = true.frac_coords % 1.0

    counts = {el: els_true.count(el) for el in set(els_true)}
    anchor_el = min(counts, key=lambda e: counts[e])
    p_anchors = [i for i, e in enumerate(els_pred) if e == anchor_el]
    t_anchors = [i for i, e in enumerate(els_true) if e == anchor_el]

    def _eval_3d(fp_base: np.ndarray, shift_f: np.ndarray) -> float:
        sq_dists: List[float] = []
        for el in sorted(set(els_true)):
            p_idx = [i for i, e in enumerate(els_pred) if e == el]
            t_idx = [i for i, e in enumerate(els_true) if e == el]
            fp = fp_base[p_idx] + shift_f[None, :]
            ft = f_true[t_idx]
            df = fp[:, None, :] - ft[None, :, :]
            df = df - np.round(df)
            dr = df @ L_true
            cost = (dr ** 2).sum(axis=-1)
            r_ind, c_ind = linear_sum_assignment(cost)
            sq_dists.extend(cost[r_ind, c_ind].tolist())
        return float(np.sqrt(np.mean(sq_dists)))

    if not allow_origin_shift:
        return _eval_3d(pred.frac_coords % 1.0, np.zeros(3))

    best_rmsd = _eval_3d(pred.frac_coords % 1.0, np.zeros(3))
    z_variants = [pred.frac_coords % 1.0]
    if allow_z_flip:
        # 180-deg in-plane rotation (-x, -y, z), z-mirror (x, y, 1-z), inversion (-x, -y, 1-z)
        for sx, sy, sz in [(1, 1, -1), (-1, -1, 1), (-1, -1, -1)]:
            v = pred.frac_coords.copy()
            if sx < 0:
                v[:, 0] = -v[:, 0]
            if sy < 0:
                v[:, 1] = -v[:, 1]
            if sz < 0:
                v[:, 2] = 1.0 - v[:, 2]
            z_variants.append(v % 1.0)
        # For equal a == b lattices (square / hexagonal), also check (y, x) exchange symmetry
        if abs(true.a - true.b) < 0.15:
            for base in list(z_variants):
                sw = base[:, [1, 0, 2]] % 1.0
                z_variants.append(sw)

    for fp_base in z_variants:
        for pi in p_anchors:
            for ti in t_anchors:
                shift = f_true[ti] - fp_base[pi]
                for _ in range(2):
                    res_list = []
                    for el in sorted(set(els_true)):
                        p_idx = [i for i, e in enumerate(els_pred) if e == el]
                        t_idx = [i for i, e in enumerate(els_true) if e == el]
                        fp = fp_base[p_idx] + shift[None, :]
                        ft = f_true[t_idx]
                        df = fp[:, None, :] - ft[None, :, :]
                        df = df - np.round(df)
                        dr = df @ L_true
                        cost = (dr ** 2).sum(axis=-1)
                        r_ind, c_ind = linear_sum_assignment(cost)
                        for ri, ci in zip(r_ind, c_ind):
                            res_list.append(df[ri, ci])
                    shift = shift - np.mean(res_list, axis=0)
                val = _eval_3d(fp_base, shift)
                if val < best_rmsd:
                    best_rmsd = val
    return best_rmsd


def compute_2d_structure_rmsd(
    pred: CrystalStructure2D,
    true: CrystalStructure2D,
    allow_origin_shift: bool = True,
) -> float:
    """Compute periodic 2D atomic RMSD (in Angstroms) between predicted and true structures.

    Matches atoms of the same element via Hungarian assignment under periodic boundary
    conditions in the true lattice frame, optionally minimizing over a rigid 2D origin shift.
    """
    if sorted(pred.elements) != sorted(true.elements):
        return float("inf")

    L_true = true.lattice_matrix_2d()
    # Evaluate in fractional coords mapped into true metric
    f_pred = pred.frac_xy % 1.0
    f_true = true.frac_xy % 1.0
    els_pred = pred.elements
    els_true = true.elements

    def _eval_with_shift(shift_f: np.ndarray) -> float:
        sq_dists: List[float] = []
        for el in sorted(set(els_true)):
            p_idx = [i for i, e in enumerate(els_pred) if e == el]
            t_idx = [i for i, e in enumerate(els_true) if e == el]
            fp = f_pred[p_idx] + shift_f[None, :]
            ft = f_true[t_idx]
            df = fp[:, None, :] - ft[None, :, :]
            df = df - np.round(df)
            dr = df @ L_true
            cost = (dr ** 2).sum(axis=-1)
            r_ind, c_ind = linear_sum_assignment(cost)
            sq_dists.extend(cost[r_ind, c_ind].tolist())
        return float(np.sqrt(np.mean(sq_dists)))

    if not allow_origin_shift:
        return _eval_with_shift(np.zeros(2))

    # Try anchoring each same-element atom pair + refine shift iteratively
    best_rmsd = _eval_with_shift(np.zeros(2))
    # Pick rarest element to generate exact candidate origin shifts
    counts = {el: els_true.count(el) for el in set(els_true)}
    anchor_el = min(counts, key=lambda e: counts[e])
    p_anchors = [i for i, e in enumerate(els_pred) if e == anchor_el]
    t_anchors = [i for i, e in enumerate(els_true) if e == anchor_el]

    for pi in p_anchors:
        for ti in t_anchors:
            shift = f_true[ti] - f_pred[pi]
            # 2 steps of mean-residual centering
            for _ in range(2):
                res_list = []
                for el in sorted(set(els_true)):
                    p_idx = [i for i, e in enumerate(els_pred) if e == el]
                    t_idx = [i for i, e in enumerate(els_true) if e == el]
                    fp = f_pred[p_idx] + shift[None, :]
                    ft = f_true[t_idx]
                    df = fp[:, None, :] - ft[None, :, :]
                    df = df - np.round(df)
                    dr = df @ L_true
                    cost = (dr ** 2).sum(axis=-1)
                    r_ind, c_ind = linear_sum_assignment(cost)
                    for ri, ci in zip(r_ind, c_ind):
                        res_list.append(df[ri, ci])
                shift = shift - np.mean(res_list, axis=0)
            val = _eval_with_shift(shift)
            if val < best_rmsd:
                best_rmsd = val
    return best_rmsd


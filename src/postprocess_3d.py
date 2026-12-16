"""3D crystal post-processing adapted from vlm-setup2 for the vlm-lattice-hint pipeline.

Provides three composable, train-only post-processing stages:
  1. `RetrievalFormulaRepair`: Repairs predictions that fail to parse or violate the
     chemical formula in `question`, via nearest-lattice lookup in `train_fit`.
  2. `snap_lattice_supercell`: Snaps predicted `(a, b, gamma)` to the nearest small
     integer supercell (1x..4x area) of the image-measured `lattice_fft` basis when
     confidence is high and the match is within tolerance.
  3. `ZHeightCorrector`: `HistGradientBoostingRegressor` trained strictly on `train_fit`
     structures to refine out-of-plane atom heights `|z - z_center|` from chemical
     element properties, in-plane neighbor geometry, and the VLM's height guess.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .crystal import SYM_TO_Z, CrystalStructure2D, parse_structure_text
from .vlm_data import composition_matches_formula, formula_from_question


# ------------------------------------------------------------------------------
# 1. Nearest-lattice formula & density repair (from vlm-setup2/vlm/baseline.py)
# ------------------------------------------------------------------------------
MIN_AREA_PER_ATOM = 0.6   # below train_fit min (0.69 A^2/atom)
MAX_AREA_PER_ATOM = 10.5  # above train_fit 99.5th pct (9.71 A^2/atom)


def inplane_area_2d(struct: CrystalStructure2D) -> float:
    """In-plane 2D unit cell area a * b * sin(gamma) in A^2."""
    return float(struct.a * struct.b * np.sin(np.radians(struct.gamma)))


def area_per_atom_2d(struct: CrystalStructure2D) -> float:
    """In-plane cell area per atom in A^2/atom."""
    return inplane_area_2d(struct) / max(int(struct.num_atoms), 1)


def _stoich_pattern(formula_dict: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(sorted(formula_dict.values()))


def _hint_feature(hint: Optional[Dict[str, Any]]) -> np.ndarray:
    if not hint or not hint.get("is_valid", False):
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return np.array(
        [
            float(hint.get("a_vis", 0.0)),
            float(hint.get("b_vis", 0.0)),
            float(hint.get("gamma_vis", 90.0)) / 30.0,
        ],
        dtype=np.float64,
    )


def _relabel_structure_elements(
    src_struct: CrystalStructure2D,
    src_formula: Dict[str, int],
    dst_formula: Dict[str, int],
) -> CrystalStructure2D:
    """Relabel elements of a prototype structure to match `dst_formula` by stoichiometry rank + Z."""
    src_ranked = sorted(src_formula.items(), key=lambda kv: (kv[1], SYM_TO_Z.get(kv[0], 0)))
    dst_ranked = sorted(dst_formula.items(), key=lambda kv: (kv[1], SYM_TO_Z.get(kv[0], 0)))
    if [c for _, c in src_ranked] != [c for _, c in dst_ranked]:
        return copy.deepcopy(src_struct)
    mapping = {s_el: d_el for (s_el, _), (d_el, _) in zip(src_ranked, dst_ranked)}
    out = copy.deepcopy(src_struct)
    out.elements = [mapping.get(el, el) for el in src_struct.elements]
    out.z_nums = np.array([SYM_TO_Z.get(el, 6) for el in out.elements], dtype=np.int64)
    return out


class RetrievalFormulaRepair:
    """Nearest-lattice prototype lookup in `train_fit` for formula-violating predictions."""

    def __init__(
        self,
        fit_questions: Sequence[str],
        fit_answers: Sequence[str],
        fit_hints: Sequence[Dict[str, Any]],
    ) -> None:
        self.structs: List[CrystalStructure2D] = []
        self.formulas: List[Dict[str, int]] = []
        self.feats: List[np.ndarray] = []
        self.by_formula: Dict[Tuple[Tuple[str, int], ...], List[int]] = {}
        self.by_pattern: Dict[Tuple[int, ...], List[int]] = {}

        for q, ans, h in zip(fit_questions, fit_answers, fit_hints):
            s = parse_structure_text(ans)
            fm = formula_from_question(q)
            idx = len(self.structs)
            self.structs.append(s)
            self.formulas.append(fm)
            self.feats.append(_hint_feature(h))
            fkey = tuple(sorted(fm.items()))
            self.by_formula.setdefault(fkey, []).append(idx)
            self.by_pattern.setdefault(_stoich_pattern(fm), []).append(idx)

        self.feat_mat = np.vstack(self.feats) if self.feats else np.zeros((0, 3), dtype=np.float64)

    def lookup(
        self,
        question: str,
        hint: Optional[Dict[str, Any]],
        sample_id: str = "",
    ) -> Tuple[CrystalStructure2D, str]:
        fm = formula_from_question(question)
        fkey = tuple(sorted(fm.items()))
        pat = _stoich_pattern(fm)
        if fkey in self.by_formula:
            cands, mode = self.by_formula[fkey], "formula"
        elif pat in self.by_pattern:
            cands, mode = self.by_pattern[pat], "pattern"
        else:
            cands, mode = list(range(len(self.structs))), "any"

        q_feat = _hint_feature(hint)
        dists = np.abs(self.feat_mat[cands] - q_feat).sum(axis=1)
        best_i = cands[int(np.argmin(dists))]
        src_s = self.structs[best_i]
        if mode == "formula":
            out = copy.deepcopy(src_s)
        else:
            out = _relabel_structure_elements(src_s, self.formulas[best_i], fm)
        out.sample_id = sample_id
        return out, mode

    def lookup_denser_prototype(
        self,
        pred: CrystalStructure2D,
        question: str,
        hint: Optional[Dict[str, Any]],
        sample_id: str = "",
        min_apa: float = MIN_AREA_PER_ATOM,
        max_apa: float = MAX_AREA_PER_ATOM,
        max_rel_cell_diff: float = 0.25,
    ) -> Optional[Tuple[CrystalStructure2D, str]]:
        """Find a matching-stoichiometry train_fit prototype with more atoms and physical density."""
        fm = formula_from_question(question)
        fkey = tuple(sorted(fm.items()))
        pat = _stoich_pattern(fm)
        cands: List[int] = []
        mode = ""
        for pool, pool_mode in (
            (self.by_formula.get(fkey, []), "formula"),
            (self.by_pattern.get(pat, []), "pattern"),
        ):
            pool_cands = [
                i for i in pool
                if self.structs[i].num_atoms > pred.num_atoms
                and min_apa <= area_per_atom_2d(self.structs[i]) <= max_apa
            ]
            if pool_cands:
                cands = pool_cands
                mode = pool_mode
                break
        if not cands:
            return None

        apa_pred = area_per_atom_2d(pred)
        use_hint_target = apa_pred > 15.0 and bool(hint and hint.get("is_valid", False))
        if use_hint_target:
            ta = float(hint.get("a_vis", pred.a))
            tb = float(hint.get("b_vis", pred.b))
            tg = float(hint.get("gamma_vis", pred.gamma))
        else:
            ta, tb, tg = float(pred.a), float(pred.b), float(pred.gamma)

        def _cell_dist(idx: int) -> float:
            s = self.structs[idx]
            sa, sb = sorted((float(s.a), float(s.b)))
            qa, qb = sorted((ta, tb))
            dg = min(abs(float(s.gamma) - tg), abs((180.0 - float(s.gamma)) - tg))
            return abs(sa - qa) + abs(sb - qb) + dg / 30.0

        best_i = min(cands, key=_cell_dist)
        best_s = self.structs[best_i]

        if apa_pred <= 15.0:
            sa, sb = sorted((float(best_s.a), float(best_s.b)))
            qa, qb = sorted((float(pred.a), float(pred.b)))
            rel_diff = max(abs(sa - qa) / max(qa, 1e-6), abs(sb - qb) / max(qb, 1e-6))
            if rel_diff > max_rel_cell_diff:
                return None

        if mode == "formula":
            out = copy.deepcopy(best_s)
        else:
            out = _relabel_structure_elements(best_s, self.formulas[best_i], fm)

        # Keep VLM's exact (a, b, gamma) when the prototype cell closely matches the predicted cell
        if apa_pred <= 15.0:
            sa, sb = sorted((float(out.a), float(out.b)))
            qa, qb = sorted((float(pred.a), float(pred.b)))
            if max(abs(sa - qa) / max(qa, 1e-6), abs(sb - qb) / max(qb, 1e-6)) < 0.15:
                if abs(out.a - pred.a) + abs(out.b - pred.b) <= abs(out.a - pred.b) + abs(out.b - pred.a):
                    out.a, out.b = float(pred.a), float(pred.b)
                else:
                    out.a, out.b = float(pred.b), float(pred.a)
        out.sample_id = sample_id
        return out, mode

    def repair_if_needed(
        self,
        pred: Optional[CrystalStructure2D],
        question: str,
        hint: Optional[Dict[str, Any]],
        sample_id: str = "",
        check_density: bool = True,
        min_area_per_atom: float = MIN_AREA_PER_ATOM,
        max_area_per_atom: float = MAX_AREA_PER_ATOM,
    ) -> Tuple[CrystalStructure2D, bool, str]:
        """Return `(structure, was_repaired, mode)` if `pred` fails parse, formula, or density check."""
        fm = formula_from_question(question)
        if pred is None or not composition_matches_formula(pred.elements, fm):
            repaired, mode = self.lookup(question, hint, sample_id=sample_id)
            return repaired, True, f"repaired_{mode}"

        if check_density:
            apa = area_per_atom_2d(pred)
            if apa > max_area_per_atom:
                denser = self.lookup_denser_prototype(
                    pred,
                    question,
                    hint,
                    sample_id=sample_id,
                    min_apa=min_area_per_atom,
                    max_apa=max_area_per_atom,
                )
                if denser is not None:
                    return denser[0], True, f"repaired_sparse_{denser[1]}"
            elif apa < min_area_per_atom:
                repaired, mode = self.lookup(question, hint, sample_id=sample_id)
                return repaired, True, f"repaired_dense_{mode}"

        return pred, False, "kept"


# ------------------------------------------------------------------------------
# 2. Small-supercell lattice snap (from vlm-setup2/vlm/postprocess.py)
# ------------------------------------------------------------------------------
_SUPERCELL_MATS: List[np.ndarray] = [
    m
    for m in (np.array(bits, dtype=np.float64).reshape(2, 2) for bits in itertools.product(range(-3, 4), repeat=4))
    if 1 <= abs(round(float(np.linalg.det(m)))) <= 4
]


def _cell_2d(a: float, b: float, gamma_deg: float) -> np.ndarray:
    g = np.radians(gamma_deg)
    return np.array([[a, 0.0], [b * np.cos(g), b * np.sin(g)]], dtype=np.float64)


def _abg_from_cell(V: np.ndarray) -> Tuple[float, float, float]:
    a = float(np.linalg.norm(V[0]))
    b = float(np.linalg.norm(V[1]))
    if a < 1e-8 or b < 1e-8:
        return 0.0, 0.0, 90.0
    cos_g = float(np.clip(np.dot(V[0], V[1]) / (a * b), -1.0, 1.0))
    return a, b, float(np.degrees(np.arccos(cos_g)))


def snap_lattice_supercell(
    struct: Optional[CrystalStructure2D],
    hint: Optional[Dict[str, Any]],
    rel_tol: float = 0.06,
    ang_tol: float = 4.0,
    min_conf: float = 0.55,
) -> Tuple[Optional[CrystalStructure2D], bool]:
    """Snap predicted `(a, b, gamma)` to the closest 1x..4x supercell of the image ACF lattice."""
    if struct is None or not hint or not hint.get("is_valid", False):
        return struct, False
    if float(hint.get("confidence", 0.0)) < min_conf:
        return struct, False
    a_vis = float(hint.get("a_vis", 0.0))
    b_vis = float(hint.get("b_vis", 0.0))
    g_vis = float(hint.get("gamma_vis", 90.0))
    if a_vis <= 0.5 or b_vis <= 0.5:
        return struct, False

    pa, pb, pg = float(struct.a), float(struct.b), float(struct.gamma)
    V = _cell_2d(a_vis, b_vis, g_vis)
    best: Optional[Tuple[Tuple[float, float], float, float, float]] = None

    for M in _SUPERCELL_MATS:
        a, b, g = _abg_from_cell(M @ V)
        if a <= 0.5 or b <= 0.5:
            continue
        for gg in (g, 180.0 - g):
            err = max(abs(a - pa) / max(pa, 1e-6), abs(b - pb) / max(pb, 1e-6))
            d_ang = abs(gg - pg)
            if err < rel_tol and d_ang < ang_tol:
                key = (err, d_ang)
                if best is None or key < best[0]:
                    best = (key, a, b, gg)

    if best is None:
        return struct, False

    out = copy.deepcopy(struct)
    out.a = float(best[1])
    out.b = float(best[2])
    out.gamma = float(best[3])
    return out, True


# ------------------------------------------------------------------------------
# 3. Gradient-boosted z-height correction (from vlm-setup2/vlm/postprocess.py)
# ------------------------------------------------------------------------------
_ELEM_PROP_CACHE: Dict[str, List[float]] = {}


def _elem_props(el: str) -> List[float]:
    if el not in _ELEM_PROP_CACHE:
        from pymatgen.core import Element

        e = Element(el)
        r = e.atomic_radius or e.atomic_radius_calculated or 1.5
        x_val = float(e.X) if (e.X is not None and e.X == e.X) else 2.0
        _ELEM_PROP_CACHE[el] = [float(e.Z), float(r), x_val, float(e.row), float(e.group)]
    return _ELEM_PROP_CACHE[el]


def _layer_heights(struct: CrystalStructure2D) -> Tuple[np.ndarray, float]:
    """Return `(heights_A_from_center, center_A)` handling periodic wrap across z=0/1."""
    c_len = float(struct.c)
    z = (struct.frac_coords[:, 2] % 1.0) * c_len
    if z.size == 0:
        return z, 0.5 * c_len
    if float(z.max() - z.min()) > 0.5 * c_len:
        z = np.where(z < 0.5 * c_len, z + c_len, z)
    center = 0.5 * float(z.max() + z.min())
    return z - center, center


def _atom_z_features(struct: CrystalStructure2D, h_guess: np.ndarray) -> np.ndarray:
    """Build per-atom chemistry + in-plane neighbor + height-guess feature matrix."""
    L2 = struct.lattice_matrix_2d()
    xy = struct.frac_coords[:, :2] % 1.0
    n = struct.num_atoms
    shifts = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)
    props = np.array([_elem_props(el) for el in struct.elements], dtype=np.float64)
    thick = float(h_guess.max() - h_guess.min()) if n > 0 else 0.0
    mean_z = float(np.mean(props[:, 0])) if n > 0 else 0.0
    n_unique = len(set(struct.elements))

    feats: List[List[float]] = []
    for i in range(n):
        d = xy[None, :, :] - xy[i][None, None, :] + shifts[:, None, :]
        cart = d.reshape(-1, 2) @ L2
        dist = np.linalg.norm(cart, axis=1).reshape(len(shifts), n).min(axis=0)
        dist[i] = np.inf

        other = np.array([el != struct.elements[i] for el in struct.elements], dtype=bool)
        same_col = int(np.sum(dist < 0.3))
        if other.any():
            d_other = np.sort(dist[other])[:2]
            if len(d_other) < 2:
                d_other = np.pad(d_other, (0, 2 - len(d_other)), constant_values=9.0)
            nearest_other_j = int(np.argmin(np.where(other, dist, np.inf)))
        else:
            d_other = np.array([9.0, 9.0], dtype=np.float64)
            nearest_other_j = i

        feats.append(
            props[i].tolist()
            + props[nearest_other_j][:2].tolist()
            + d_other.tolist()
            + [
                float(same_col),
                float(abs(h_guess[i])),
                thick,
                float(n),
                float(n_unique),
                mean_z,
                float(struct.a),
                float(struct.b),
                float(struct.gamma),
            ]
        )
    return np.array(feats, dtype=np.float64)


class ZHeightCorrector:
    """Gradient-boosted out-of-plane height (`|z - z_center|`) corrector trained on `train_fit`."""

    def __init__(self, model: Any) -> None:
        self.model = model

    @classmethod
    def fit(
        cls,
        train_answers: Sequence[str],
        noise: float = 0.3,
        copies: int = 3,
        seed: int = 0,
    ) -> "ZHeightCorrector":
        from sklearn.ensemble import HistGradientBoostingRegressor

        rng = np.random.default_rng(seed)
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for ans in train_answers:
            s = parse_structure_text(ans)
            h, _ = _layer_heights(s)
            for _ in range(copies):
                scale = rng.choice([0.5, 1.0, 2.0], size=len(h))
                g = h + rng.normal(0.0, noise, size=len(h)) * scale
                xs.append(_atom_z_features(s, g))
                ys.append(np.abs(h))
        X = np.vstack(xs)
        y = np.concatenate(ys)
        reg = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=63,
            l2_regularization=1.0,
            random_state=seed,
        )
        reg.fit(X, y)
        return cls(reg)

    def correct(
        self,
        struct: Optional[CrystalStructure2D],
        blend: float = 1.0,
        min_h: float = 0.05,
    ) -> Optional[CrystalStructure2D]:
        """Refine `|height|` of off-plane atoms while keeping center-plane atoms and +/- side."""
        if struct is None or struct.num_atoms == 0:
            return struct
        h, center = _layer_heights(struct)
        pred_abs = np.clip(self.model.predict(_atom_z_features(struct, h)), 0.0, None)
        blended_abs = (1.0 - blend) * np.abs(h) + blend * pred_abs
        signed_h = np.where(np.abs(h) < min_h, h, np.sign(h) * blended_abs)
        out = copy.deepcopy(struct)
        out.frac_coords = struct.frac_coords.copy()
        out.frac_coords[:, 2] = ((center + signed_h) / float(struct.c)) % 1.0
        return out

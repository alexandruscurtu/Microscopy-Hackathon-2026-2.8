"""Official JARVIS-Leaderboard (AtomGen) compatible 3D crystal structure metrics & validation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from .crystal import (
    CrystalStructure2D,
    compute_2d_structure_rmsd,
    compute_3d_structure_rmsd,
)

try:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure as PymatgenStructure

    HAS_PYMATGEN = True
except ImportError:
    StructureMatcher = None  # type: ignore[assignment,misc]
    PymatgenStructure = None  # type: ignore[assignment,misc]
    HAS_PYMATGEN = False


def classify_crystal_symmetry(struct: CrystalStructure2D) -> str:
    """Classify a 2D crystal lattice into hexagonal, square, rectangular, or oblique."""
    a, b, gamma = float(struct.a), float(struct.b), float(struct.gamma)
    ratio = abs(a - b) / max(a, b, 1e-8)
    if ratio < 0.04 and (abs(gamma - 120.0) < 4.5 or abs(gamma - 60.0) < 4.5):
        return "hexagonal"
    if ratio < 0.04 and abs(gamma - 90.0) < 3.5:
        return "square"
    if abs(gamma - 90.0) < 3.5:
        return "rectangular"
    return "oblique"


def _min_periodic_distance_3d(struct: CrystalStructure2D) -> float:
    """Compute minimum periodic 3D distance (Angstroms) between any two atoms in the cell."""
    k = struct.num_atoms
    if k == 0:
        return 0.0
    L = struct.lattice_matrix_3d()
    f = struct.frac_coords % 1.0
    if k == 1:
        # Shortest nonzero lattice translation vector
        norms = []
        for n1 in (-1, 0, 1):
            for n2 in (-1, 0, 1):
                for n3 in (-1, 0, 1):
                    if n1 == 0 and n2 == 0 and n3 == 0:
                        continue
                    norms.append(float(np.linalg.norm(np.array([n1, n2, n3], dtype=np.float64) @ L)))
        return min(norms)

    df = f[:, None, :] - f[None, :, :]
    df = df - np.round(df)
    dr = df @ L
    dmat = np.linalg.norm(dr, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    return float(np.min(dmat))


def validate_poscar_structure(struct: CrystalStructure2D, min_dist_A: float = 0.5) -> Dict[str, Any]:
    """Check physical validity, POSCAR round-trip parsing, and atomic overlap."""
    nums = [struct.a, struct.b, struct.c, struct.alpha, struct.beta, struct.gamma]
    finite_ok = (
        struct.num_atoms > 0
        and all(math.isfinite(float(x)) for x in nums)
        and np.all(np.isfinite(struct.frac_coords))
        and all(0.5 < float(x) < 100.0 for x in (struct.a, struct.b, struct.c))
        and all(10.0 < float(x) < 170.0 for x in (struct.alpha, struct.beta, struct.gamma))
    )

    poscar_str = ""
    poscar_ok = False
    poscar_pymatgen_ok: Optional[bool] = None
    min_dist = float("nan")
    has_overlap = True

    if finite_ok:
        try:
            poscar_str = struct.to_poscar()
            poscar_ok = bool(poscar_str.strip())
            min_dist = _min_periodic_distance_3d(struct)
            has_overlap = bool(not math.isfinite(min_dist) or min_dist < min_dist_A)
        except Exception:
            poscar_ok = False

    if poscar_ok and HAS_PYMATGEN and PymatgenStructure is not None:
        try:
            pmg_s = PymatgenStructure.from_str(poscar_str, fmt="poscar")
            poscar_pymatgen_ok = len(pmg_s) == struct.num_atoms
        except Exception:
            poscar_pymatgen_ok = False

    valid = bool(finite_ok and poscar_ok and (poscar_pymatgen_ok is not False))
    return {
        "poscar_valid": valid,
        "poscar_pymatgen_ok": poscar_pymatgen_ok,
        "min_interatomic_dist_A": float(min_dist) if math.isfinite(min_dist) else None,
        "has_atom_overlap": has_overlap,
    }


def pymatgen_structure_match(
    pred: CrystalStructure2D,
    true: CrystalStructure2D,
    ltol: float = 0.3,
    stol: float = 0.5,
    angle_tol: float = 10.0,
) -> Dict[str, Any]:
    """Run pymatgen StructureMatcher.get_rms_dist on POSCAR strings (JARVIS AtomGen convention)."""
    if not HAS_PYMATGEN or StructureMatcher is None or PymatgenStructure is None:
        return {
            "available": False,
            "matched": False,
            "rms_norm": None,
            "rms_A": None,
            "max_dist_norm": None,
        }
    try:
        s_true = PymatgenStructure.from_str(true.to_poscar(), fmt="poscar")
        s_pred = PymatgenStructure.from_str(pred.to_poscar(), fmt="poscar")
        matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)
        res = matcher.get_rms_dist(s_true, s_pred)
    except Exception:
        return {
            "available": True,
            "matched": False,
            "rms_norm": None,
            "rms_A": None,
            "max_dist_norm": None,
        }

    if res is None:
        return {
            "available": True,
            "matched": False,
            "rms_norm": None,
            "rms_A": None,
            "max_dist_norm": None,
        }

    rms_norm, max_norm = float(res[0]), float(res[1])
    vol_per_atom = max(float(s_true.volume) / max(len(s_true), 1), 1e-8)
    scale_A = vol_per_atom ** (1.0 / 3.0)
    return {
        "available": True,
        "matched": True,
        "rms_norm": rms_norm,
        "rms_A": rms_norm * scale_A,
        "max_dist_norm": max_norm,
    }


def evaluate_pair_3d(
    pred: Optional[CrystalStructure2D],
    true: CrystalStructure2D,
    run_pymatgen: bool = True,
) -> Dict[str, Any]:
    """Evaluate a single predicted crystal structure against ground truth in 2D and 3D."""
    sym_true = classify_crystal_symmetry(true)
    if pred is None:
        return {
            "parsed": False,
            "comp_match": False,
            "symmetry": sym_true,
            "poscar_valid": False,
            "has_atom_overlap": True,
            "min_interatomic_dist_A": None,
            "err_a": None,
            "err_b": None,
            "err_c": None,
            "err_gamma": None,
            "err_gamma_equiv": None,
            "rmsd_2d": None,
            "rmsd_3d": None,
            "pmg_available": bool(run_pymatgen and HAS_PYMATGEN),
            "pmg_matched": False,
            "pmg_rms_norm": None,
            "pmg_rms_A": None,
            "pmg_strict_matched": False,
            "pmg_strict_rms_norm": None,
            "pmg_strict_rms_A": None,
        }

    comp = sorted(pred.elements) == sorted(true.elements)
    val_info = validate_poscar_structure(pred)

    rmsd_2d: Optional[float] = None
    rmsd_3d: Optional[float] = None
    if comp:
        try:
            r2 = compute_2d_structure_rmsd(pred, true)
            rmsd_2d = float(r2) if math.isfinite(r2) else None
        except Exception:
            rmsd_2d = None
        try:
            r3 = compute_3d_structure_rmsd(pred, true)
            rmsd_3d = float(r3) if math.isfinite(r3) else None
        except Exception:
            rmsd_3d = None

    err_gamma = abs(float(pred.gamma) - float(true.gamma))
    err_gamma_equiv = min(err_gamma, abs((180.0 - float(pred.gamma)) - float(true.gamma)))

    pmg_relaxed = {"available": False, "matched": False, "rms_norm": None, "rms_A": None}
    pmg_strict = {"available": False, "matched": False, "rms_norm": None, "rms_A": None}
    if run_pymatgen and HAS_PYMATGEN and val_info["poscar_valid"]:
        pmg_relaxed = pymatgen_structure_match(pred, true, ltol=0.3, stol=0.5, angle_tol=10.0)
        pmg_strict = pymatgen_structure_match(pred, true, ltol=0.2, stol=0.3, angle_tol=5.0)

    return {
        "parsed": True,
        "comp_match": comp,
        "symmetry": sym_true,
        "poscar_valid": val_info["poscar_valid"],
        "has_atom_overlap": val_info["has_atom_overlap"],
        "min_interatomic_dist_A": val_info["min_interatomic_dist_A"],
        "err_a": abs(float(pred.a) - float(true.a)),
        "err_b": abs(float(pred.b) - float(true.b)),
        "err_c": abs(float(pred.c) - float(true.c)),
        "err_gamma": err_gamma,
        "err_gamma_equiv": err_gamma_equiv,
        "rmsd_2d": rmsd_2d,
        "rmsd_3d": rmsd_3d,
        "pmg_available": bool(pmg_relaxed["available"]),
        "pmg_matched": bool(pmg_relaxed["matched"]),
        "pmg_rms_norm": pmg_relaxed["rms_norm"],
        "pmg_rms_A": pmg_relaxed["rms_A"],
        "pmg_strict_matched": bool(pmg_strict["matched"]),
        "pmg_strict_rms_norm": pmg_strict["rms_norm"],
        "pmg_strict_rms_A": pmg_strict["rms_A"],
    }


def summarize_3d_results(rows: List[Dict[str, Any]], rmsd_cap_A: float = 1.0) -> Dict[str, Any]:
    """Aggregate per-sample 2D + 3D + JARVIS/pymatgen evaluation metrics."""
    n_raw = len(rows)
    n = max(n_raw, 1)
    parsed = [r for r in rows if r.get("parsed")]

    def _mean(key: str, pool: Optional[List[Dict[str, Any]]] = None) -> float:
        src = parsed if pool is None else pool
        vals = [float(r[key]) for r in src if r.get(key) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def _median(key: str, pool: Optional[List[Dict[str, Any]]] = None) -> float:
        src = parsed if pool is None else pool
        vals = [float(r[key]) for r in src if r.get(key) is not None]
        return float(np.median(vals)) if vals else float("nan")

    r2s = [float(r["rmsd_2d"]) for r in rows if r.get("rmsd_2d") is not None]
    r3s = [float(r["rmsd_3d"]) for r in rows if r.get("rmsd_3d") is not None]
    cap2 = [min(float(r["rmsd_2d"]), rmsd_cap_A) if r.get("rmsd_2d") is not None else rmsd_cap_A for r in rows]
    cap3 = [min(float(r["rmsd_3d"]), rmsd_cap_A) if r.get("rmsd_3d") is not None else rmsd_cap_A for r in rows]

    out: Dict[str, Any] = {
        "n": n_raw,
        "parse_rate": len(parsed) / n,
        "comp_match_rate": sum(1 for r in rows if r.get("comp_match")) / n,
        "poscar_valid_rate": sum(1 for r in rows if r.get("poscar_valid")) / n,
        "no_overlap_rate": sum(1 for r in rows if r.get("parsed") and not r.get("has_atom_overlap")) / n,
        "mae_a": _mean("err_a"),
        "mae_b": _mean("err_b"),
        "mae_c": _mean("err_c"),
        "mae_gamma": _mean("err_gamma"),
        "mae_gamma_equiv": _mean("err_gamma_equiv"),
        "lattice_a_within_0.3A": sum(1 for r in parsed if r.get("err_a") is not None and r["err_a"] < 0.3) / n,
        "rmsd_2d_mean": float(np.mean(r2s)) if r2s else float("nan"),
        "rmsd_2d_median": float(np.median(r2s)) if r2s else float("nan"),
        "rmsd_2d_below_0.1A": sum(1 for x in r2s if x < 0.1) / n,
        "rmsd_3d_mean": float(np.mean(r3s)) if r3s else float("nan"),
        "rmsd_3d_median": float(np.median(r3s)) if r3s else float("nan"),
        "rmsd_3d_below_0.1A": sum(1 for x in r3s if x < 0.1) / n,
        "score_capped_rmsd_2d": float(np.mean(cap2)) if cap2 else float("nan"),
        "score_capped_rmsd_3d": float(np.mean(cap3)) if cap3 else float("nan"),
    }

    pmg_ran = any(r.get("pmg_available") for r in rows)
    out["pymatgen_available"] = bool(HAS_PYMATGEN and pmg_ran)
    if out["pymatgen_available"]:
        pmg_norms = [float(r["pmg_rms_norm"]) for r in rows if r.get("pmg_rms_norm") is not None]
        pmg_as = [float(r["pmg_rms_A"]) for r in rows if r.get("pmg_rms_A") is not None]
        out.update({
            "pmg_match_rate": sum(1 for r in rows if r.get("pmg_matched")) / n,
            "pmg_rms_norm_mean": float(np.mean(pmg_norms)) if pmg_norms else float("nan"),
            "pmg_rms_A_mean": float(np.mean(pmg_as)) if pmg_as else float("nan"),
            "pmg_rms_norm_below_0.1": sum(1 for x in pmg_norms if x < 0.1) / n,
            "pmg_strict_match_rate": sum(1 for r in rows if r.get("pmg_strict_matched")) / n,
        })
    return out


def summarize_by_symmetry(rows: List[Dict[str, Any]], rmsd_cap_A: float = 1.0) -> Dict[str, Dict[str, Any]]:
    """Group evaluation rows by ground-truth crystal symmetry and summarize each."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        sym = str(r.get("symmetry", "unknown"))
        grouped.setdefault(sym, []).append(r)
    order = ["hexagonal", "square", "rectangular", "oblique", "unknown"]
    out: Dict[str, Dict[str, Any]] = {}
    for sym in order:
        if sym in grouped:
            out[sym] = summarize_3d_results(grouped[sym], rmsd_cap_A=rmsd_cap_A)
    for sym, sub in grouped.items():
        if sym not in out:
            out[sym] = summarize_3d_results(sub, rmsd_cap_A=rmsd_cap_A)
    return out

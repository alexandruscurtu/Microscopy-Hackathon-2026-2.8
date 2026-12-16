"""Post-process predicted structures with information from the image and the train set.

  1. lattice snap : if the predicted cell is close to a small supercell (1x-4x area) of the
                    cell measured from the image, take that supercell's exact a, b, gamma.
                    The model chooses the cell, the image supplies the precision.
  2. z correction : atom heights (distance from the layer centre, in A) are re-predicted by a
                    gradient-boosting model trained on the fit split, from the model's own
                    height guess plus element and in-plane-neighbour features.

  python postprocess.py --pred runs\\setup2_fast\\pred_val_repaired.jsonl --split val ^
                        --out runs\\setup2_fast\\pred_val_post.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from common import Structure, load_jsonl, parse_structure

# ---------------------------------------------------------------- 1. lattice snap

_MATS = [np.array(m).reshape(2, 2) for m in itertools.product(range(-3, 4), repeat=4)]
_MATS = [m for m in _MATS if 1 <= abs(round(np.linalg.det(m))) <= 4]


def _cell(a, b, g):
    g = np.radians(g)
    return np.array([[a, 0.0], [b * np.cos(g), b * np.sin(g)]])


def _abg(V):
    a, b = np.linalg.norm(V[0]), np.linalg.norm(V[1])
    g = np.degrees(np.arccos(np.clip(V[0] @ V[1] / (a * b), -1, 1)))
    return a, b, g


def snap_lattice(s: Structure, measured, rel_tol=0.06, ang_tol=4.0):
    """Return (structure, snapped?)."""
    if s is None or not measured:
        return s, False
    pa, pb, pg = s.abc[0], s.abc[1], s.angles[2]
    V = _cell(measured["a"], measured["b"], measured["gamma"])
    best = None
    for M in _MATS:
        a, b, g = _abg(M @ V)
        for gg in (g, 180.0 - g):  # either sign convention for gamma
            err = max(abs(a - pa) / pa, abs(b - pb) / pb)
            if err < rel_tol and abs(gg - pg) < ang_tol:
                key = (err, abs(gg - pg))
                if best is None or key < best[0]:
                    best = (key, a, b, gg)
    if best is None:
        return s, False
    out = Structure(s.abc.copy(), s.angles.copy(), list(s.elements), s.frac.copy())
    out.abc[0], out.abc[1], out.angles[2] = best[1], best[2], best[3]
    return out, True


# ---------------------------------------------------------------- 2. z correction

def _elem_props(el, _cache={}):
    if el not in _cache:
        from pymatgen.core import Element
        e = Element(el)
        r = e.atomic_radius or e.atomic_radius_calculated or 1.5
        _cache[el] = [float(e.Z), float(r), float(e.X if e.X == e.X else 2.0), float(e.row), float(e.group)]
    return _cache[el]


def _heights(s: Structure):
    """Atom heights in A relative to the layer centre (midpoint of lowest/highest atom)."""
    z = (s.frac[:, 2] % 1.0) * s.abc[2]
    if z.max() - z.min() > s.abc[2] / 2:  # layer wraps around the cell boundary
        z = np.where(z < s.abc[2] / 2, z + s.abc[2], z)
    return z - (z.max() + z.min()) / 2, (z.max() + z.min()) / 2


def _atom_features(s: Structure, h_guess: np.ndarray):
    """Per-atom features from elements, in-plane geometry and a guess of the heights."""
    L = s.lattice_matrix()[:2, :2]
    xy = s.frac[:, :2] % 1.0
    n = len(s.elements)
    shifts = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    props = np.array([_elem_props(e) for e in s.elements])
    thick = h_guess.max() - h_guess.min()
    feats = []
    for i in range(n):
        d = xy[None, None, :, :] - xy[i] + shifts[:, None, None, :]
        cart = (d.reshape(-1, 2) @ L)
        dist = np.linalg.norm(cart, axis=1).reshape(len(shifts), n).min(0)
        dist[i] = np.inf
        other = np.array([e != s.elements[i] for e in s.elements])
        same_col = int(np.sum(dist < 0.3))
        d_other = np.sort(dist[other])[:2] if other.any() else np.array([9.0, 9.0])
        d_other = np.pad(d_other, (0, 2 - len(d_other)), constant_values=9.0)
        j = int(np.argmin(np.where(other, dist, np.inf))) if other.any() else i
        feats.append(props[i].tolist() + props[j][:2].tolist() + d_other.tolist() + [
            same_col, abs(h_guess[i]), thick, n, len(set(s.elements)),
            float(np.mean(props[:, 0])), s.abc[0], s.abc[1], s.angles[2]])
    return np.array(feats, dtype=float)


def train_z_model(fit_records, noise=0.3, copies=3, seed=0):
    """Train on true fit structures; the 'model guess' feature is the true height plus noise,
    so the regressor learns to correct an imperfect guess using chemistry and geometry."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(seed)
    X, y = [], []
    for r in fit_records:
        s = parse_structure(r["answer"])
        h, _ = _heights(s)
        for _ in range(copies):
            g = h + rng.normal(0, noise, len(h)) * rng.choice([0.5, 1, 2], len(h))
            X.append(_atom_features(s, g)); y.append(np.abs(h))
    X, y = np.vstack(X), np.concatenate(y)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
                                      l2_regularization=1.0, random_state=seed)
    m.fit(X, y)
    return m


def correct_z(s: Structure, model, min_h=0.05):
    """Replace |height| of each atom by the regressor's estimate, keep the model's side (+/-)."""
    if s is None or len(s.elements) == 0:
        return s
    h, centre = _heights(s)
    hp = np.clip(model.predict(_atom_features(s, h)), 0, None)
    sign = np.sign(h)
    hp = np.where(np.abs(h) < min_h, h, sign * hp)  # atoms on the centre plane stay there
    out = Structure(s.abc.copy(), s.angles.copy(), list(s.elements), s.frac.copy())
    out.frac[:, 2] = ((centre + hp) / s.abc[2]) % 1.0
    return out


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prepared", default="prepared")
    ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--no-z", action="store_true")
    ap.add_argument("--snap-tol", type=float, default=0.10, help="max relative a/b difference to snap")
    ap.add_argument("--include-val", action="store_true", help="also train the z model on the val split")
    args = ap.parse_args()
    if args.include_val and args.split == "val":
        raise SystemExit("--include-val with --split val would train on the answers being scored")

    recs = {r["id"]: r for r in load_jsonl(Path(args.prepared) / f"{args.split}.jsonl")}
    preds = load_jsonl(args.pred)
    zmodel = None
    if not args.no_z:
        train = load_jsonl(Path(args.prepared) / "fit.jsonl")
        if args.include_val:
            train += load_jsonl(Path(args.prepared) / "val.jsonl")
        print(f"training z model on {len(train)} train structures ...", flush=True)
        zmodel = train_z_model(train)
    n_snap = n_z = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for p in preds:
            r = recs[p["id"]]
            s = parse_structure(p["prediction"])
            if s is not None:
                if not args.no_snap:
                    s, ok = snap_lattice(s, r["measured"], rel_tol=args.snap_tol)
                    n_snap += ok
                if zmodel is not None:
                    s = correct_z(s, zmodel); n_z += 1
                text = s.to_text()
            else:
                text = p["prediction"]
            out = {"id": p["id"], "prediction": text}
            if "source" in p:
                out["source"] = p["source"]
            f.write(json.dumps(out) + "\n")
    print(f"{len(preds)} predictions: lattice snapped {n_snap}, z corrected {n_z} -> {args.out}")


if __name__ == "__main__":
    main()

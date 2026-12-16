"""Score predictions the way the JARVIS-Leaderboard AtomGen benchmark does.

  python evaluate.py --pred runs/setup1/pred_val.jsonl --split val

Metrics
  parse_rate   share of predictions that could be read as a structure
  mae_a        mean |a_pred - a_true| in A (target < 0.3)  -- unreadable predictions excluded
  mae_b, mae_gamma
  composition  share with exactly the right element counts
  match_rate   share that pymatgen StructureMatcher could match at all
  rmsd         mean StructureMatcher.get_rms_dist over matched structures (target < 0.1),
               with the leaderboard's settings stol=0.5, angle_tol=10, ltol=0.3.
               Like the leaderboard, unmatched structures are silently left out, so
               always read rmsd together with match_rate.
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure as PmgStructure

from common import parse_structure

warnings.filterwarnings("ignore")
MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)


def to_pmg(s):
    return PmgStructure(Lattice(s.lattice_matrix()), s.elements, s.frac % 1.0)


def score(pred_text, true_text):
    t = parse_structure(true_text)
    p = parse_structure(pred_text)
    row = {"parsed": p is not None}
    if p is None:
        return row
    row["err_a"] = abs(p.abc[0] - t.abc[0])
    row["err_b"] = abs(p.abc[1] - t.abc[1])
    row["err_gamma"] = abs(p.angles[2] - t.angles[2])
    row["composition_ok"] = Counter(p.elements) == Counter(t.elements)
    try:
        r = MATCHER.get_rms_dist(to_pmg(p), to_pmg(t))
    except Exception:
        r = None
    row["matched"] = r is not None
    if r is not None:
        row["rmsd"] = float(r[0])
    return row


def summarize(rows):
    n = len(rows)
    P = [r for r in rows if r["parsed"]]
    M = [r for r in P if r.get("matched")]
    f = lambda k, rs: float(np.mean([r[k] for r in rs])) if rs else float("nan")
    return {
        "n": n,
        "parse_rate": len(P) / n,
        "mae_a": f("err_a", P),
        "mae_b": f("err_b", P),
        "mae_gamma": f("err_gamma", P),
        "frac_a_within_0.3": float(np.mean([r["err_a"] < 0.3 for r in P])) if P else float("nan"),
        "composition": float(np.mean([r["composition_ok"] for r in P])) * len(P) / n if P else 0.0,
        "match_rate": len(M) / n,
        "rmsd": f("rmsd", M),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--prepared", default="prepared")
    ap.add_argument("--per-sample-csv", default=None)
    args = ap.parse_args()

    truth = {}
    for l in open(Path(args.prepared) / f"{args.split}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        truth[r["id"]] = r["answer"]
    preds = [json.loads(l) for l in open(args.pred, encoding="utf-8") if l.strip()]
    rows = []
    for p in preds:
        s = score(p["prediction"], truth[p["id"]])
        s["id"] = p["id"]
        rows.append(s)
    missing = len(truth) - len(rows)
    summ = summarize(rows)
    print(json.dumps(summ, indent=2))
    if missing:
        print(f"note: {missing} of {len(truth)} {args.split} samples have no prediction yet")
    ok_a = summ["mae_a"] < 0.3
    ok_r = summ["rmsd"] < 0.1
    print(f"target MAE(a) < 0.3: {'PASS' if ok_a else 'fail'}   target RMSD < 0.1: {'PASS' if ok_r else 'fail'}"
          f"  (RMSD over {summ['match_rate']:.0%} matched)")
    out_csv = args.per_sample_csv or str(Path(args.pred).with_suffix("")) + f"_scores.csv"
    keys = ["id", "parsed", "err_a", "err_b", "err_gamma", "composition_ok", "matched", "rmsd"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    Path(str(Path(args.pred).with_suffix("")) + "_summary.json").write_text(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

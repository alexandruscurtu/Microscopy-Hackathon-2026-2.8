"""Non-ML reference baseline (no GPU needed) to compare both VLM setups against.

For each sample: take the training structure with the same formula (else the same
reduced stoichiometry pattern, else the overall closest) whose lattice measured from
its image is closest to this image's measured lattice, and copy its answer.
Only the fit split is used as the lookup table.

  python baseline.py --split val --out runs/baseline/pred_val.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from common import load_jsonl


def stoich_pattern(formula):
    counts = sorted(int(n) if n else 1 for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))
    return tuple(counts)


def feat(r):
    m = r["measured"] or {"a": 0, "b": 0, "gamma": 0}
    return np.array([m["a"], m["b"], m["gamma"] / 30.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default="prepared")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-val", action="store_true", help="also use the val split as lookup table")
    args = ap.parse_args()

    fit = load_jsonl(Path(args.prepared) / "fit.jsonl")
    if args.include_val:
        if args.split == "val":
            raise SystemExit("--include-val with --split val would look up the answers themselves")
        fit += load_jsonl(Path(args.prepared) / "val.jsonl")
    recs = load_jsonl(Path(args.prepared) / f"{args.split}.jsonl")
    F = np.array([feat(r) for r in fit])
    by_formula, by_pattern = {}, {}
    for i, r in enumerate(fit):
        by_formula.setdefault(r["formula"], []).append(i)
        by_pattern.setdefault(stoich_pattern(r["formula"]), []).append(i)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    src = Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for r in recs:
            if r["formula"] in by_formula:
                cand, how = by_formula[r["formula"]], "formula"
            elif stoich_pattern(r["formula"]) in by_pattern:
                cand, how = by_pattern[stoich_pattern(r["formula"])], "pattern"
            else:
                cand, how = list(range(len(fit))), "any"
            src[how] += 1
            q = feat(r)
            j = cand[int(np.argmin(np.abs(F[cand] - q).sum(1)))]
            ans = fit[j]["answer"]
            if how != "formula":  # relabel elements in the copied structure to this formula's elements
                ans = relabel(ans, fit[j]["formula"], r["formula"])
            f.write(json.dumps({"id": r["id"], "prediction": ans}) + "\n")
    print("lookup source:", dict(src))


def relabel(answer, src_formula, dst_formula):
    """Map elements by matching stoichiometry rank (best effort)."""
    def ranked(fm):
        items = [(el, int(n) if n else 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", fm)]
        return [el for el, _ in sorted(items, key=lambda x: x[1])]
    s, d = ranked(src_formula), ranked(dst_formula)
    if len(s) != len(d):
        return answer
    mp = dict(zip(s, d))
    lines = answer.split("\n")
    out = []
    for l in lines:
        m = re.match(r"^([A-Z][a-z]?)(\s.*)$", l)
        out.append(mp.get(m.group(1), m.group(1)) + m.group(2) if m and m.group(1) in mp else l)
    return "\n".join(out)


if __name__ == "__main__":
    main()

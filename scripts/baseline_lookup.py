"""Non-ML reference baseline (port of ablotu's vlm-setup2 vlm/baseline.py to this repo's data).

For each test image: among the training structures with the same formula (else the same
stoichiometry pattern, else all), copy the answer of the one whose image-measured lattice
(data/lattice_hints.json, lattice_fft) is closest, relabelling elements when the formula differs.
The lookup table is ALL of HF train (train-on-all).

  python scripts/baseline_lookup.py --out-dir outputs/bench/lookup
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_formula_from_question
from src.vlm_data import load_hf_dataset


def formula_key(counts):
    return tuple(sorted(counts.items()))


def stoich_pattern(counts):
    return tuple(sorted(counts.values()))


def feat(h):
    return np.array([h.get("a_vis") or 0.0, h.get("b_vis") or 0.0, (h.get("gamma_vis") or 0.0) / 30.0])


def relabel(answer, src, dst):
    """Map elements by stoichiometry rank (best effort, as in ablotu's baseline)."""
    s = [el for el, _ in sorted(src.items(), key=lambda x: x[1])]
    d = [el for el, _ in sorted(dst.items(), key=lambda x: x[1])]
    if len(s) != len(d):
        return answer
    mp = dict(zip(s, d))
    out = []
    for line in answer.split("\n"):
        m = re.match(r"^([A-Z][a-z]?)(\s.*)$", line)
        out.append(mp[m.group(1)] + m.group(2) if m and m.group(1) in mp else line)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--hints", default="data/lattice_hints.json")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ds = load_hf_dataset(args.data_dir)
    hints = json.load(open(args.hints))
    train, test = ds["train"], ds["test"]
    assert len(hints["train"]) == len(train) and len(hints["test"]) == len(test), "hints do not match dataset"

    fit = [(parse_formula_from_question(r["question"]), r["answer"], feat(h))
           for r, h in zip(train, hints["train"])]
    F = np.array([f for _, _, f in fit])
    by_formula, by_pattern = {}, {}
    for i, (c, _, _) in enumerate(fit):
        by_formula.setdefault(formula_key(c), []).append(i)
        by_pattern.setdefault(stoich_pattern(c), []).append(i)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = Counter()
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for idx, (r, h) in enumerate(zip(test, hints["test"])):
            c = parse_formula_from_question(r["question"])
            if formula_key(c) in by_formula:
                cand, how = by_formula[formula_key(c)], "formula"
            elif stoich_pattern(c) in by_pattern:
                cand, how = by_pattern[stoich_pattern(c)], "pattern"
            else:
                cand, how = list(range(len(fit))), "any"
            src[how] += 1
            j = cand[int(np.argmin(np.abs(F[cand] - feat(h)).sum(1)))]
            ans = fit[j][1] if how == "formula" else relabel(fit[j][1], fit[j][0], c)
            f.write(json.dumps({"id": r["id"], "idx": idx, "prediction": ans, "source": how}) + "\n")
    print("lookup source:", dict(src), "->", out / "predictions.jsonl")


if __name__ == "__main__":
    main()

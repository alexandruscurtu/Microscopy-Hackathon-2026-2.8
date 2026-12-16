"""Write JARVIS-Leaderboard AtomGen csv.zip files from test predictions.

  python export_submission.py --pred runs/setup2/pred_test.jsonl --out-dir submission

Produces two files in the layout used by existing AtomGen contributions:
  <name>-test-rmse.csv.zip   id,target,prediction   (POSCAR strings, newlines written as \\n)
  <name>_a-test-mae.csv.zip  id,target,prediction   (lattice parameter a)
The benchmark file names are not published for this hackathon yet; set --name to
whatever the organizers specify. Unreadable predictions are taken from --fallback
(e.g. the baseline's predictions) if given, otherwise left out and reported.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

from common import load_jsonl, parse_structure


def jarvis_poscar(s) -> str:
    L = s.lattice_matrix()
    order = []
    for e in s.elements:
        if e not in order:
            order.append(e)
    lines = ["System", "1.0"] + [" ".join(repr(float(x)) for x in row) for row in L]
    lines += [" ".join(order) + " ", " ".join(str(s.elements.count(e)) for e in order) + " ", "direct"]
    for e in order:
        for el, f in zip(s.elements, s.frac):
            if el == e:
                lines.append(" ".join(repr(float(x)) for x in (f % 1.0)) + " " + el)
    return "\\n".join(lines) + "\\n"


def write_zip(path: Path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "target", "prediction"])
    w.writerows(rows)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.name[:-4], buf.getvalue())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--prepared", default="prepared")
    ap.add_argument("--out-dir", default="submission")
    ap.add_argument("--name", default="AI-AtomGen-stem_c2db")
    ap.add_argument("--fallback", default=None,
                    help="predictions to use where the model output is unreadable (e.g. the baseline)")
    args = ap.parse_args()

    test = {r["id"]: r for r in load_jsonl(Path(args.prepared) / "test.jsonl")}
    preds = {r["id"]: r["prediction"] for r in load_jsonl(args.pred)}
    fallback = {r["id"]: r["prediction"] for r in load_jsonl(args.fallback)} if args.fallback else {}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows_s, rows_a, bad = [], [], 0
    for sid, r in test.items():
        t = parse_structure(r["answer"])
        p = parse_structure(preds.get(sid, ""))
        if p is None and sid in fallback:
            p = parse_structure(fallback[sid])
        if p is None:
            bad += 1
            continue
        rows_s.append([sid, jarvis_poscar(t), jarvis_poscar(p)])
        rows_a.append([sid, "%.4f" % t.abc[0], "%.4f" % p.abc[0]])
    f1 = out / f"{args.name}-test-rmse.csv.zip"
    f2 = out / f"{args.name}_a-test-mae.csv.zip"
    write_zip(f1, rows_s)
    write_zip(f2, rows_a)
    print(f"wrote {f1} and {f2} ({len(rows_s)} rows, {bad} test ids left out (unreadable, no fallback))")


if __name__ == "__main__":
    main()

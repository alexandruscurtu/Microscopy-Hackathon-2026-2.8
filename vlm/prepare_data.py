"""Build the datasets for both setups.

Writes <out>/{fit,val,test}.jsonl and <out>/images/*.png. Each record holds:
  id, image (path relative to <out>), formula, answer,
  prompt_setup1  - the original dataset question (image -> text)
  prompt_setup2  - the same question + a, b, gamma measured from the image
  measured       - {a, b, gamma} from lattice.py (None if not measurable)

fit/val is the same 90/10 split as the team's forward-model repo (seed 42, blank
images removed). Measured lattice values are computed from the image for every
split, including fit, so train and test inputs look the same to the model.

Usage:  python prepare_data.py --data-dir ../data --out prepared
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from common import formula_from_question, internal_split, load_split
from lattice import measure_lattice


def prompt2(question: str, m) -> str:
    if m is None:
        extra = "The lattice could not be measured from the image."
    else:
        extra = ("Measured from the image (repeat unit of the projected pattern, which can be "
                 "a sub-cell of the true cell): a = %.2f A, b = %.2f A, gamma = %.1f deg."
                 % (m["a"], m["b"], m["gamma"]))
    return question.strip() + " " + extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out", default="prepared")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train = load_split(args.data_dir, "train")
    test = load_split(args.data_dir, "test")
    fit, val, blank = internal_split(train)
    print(f"train {len(train)} -> fit {len(fit)}, val {len(val)}, blank removed {len(blank)}; test {len(test)}")

    def write(name, rows):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                img_rel = f"images/{r['id']}.png"
                Image.fromarray(r["image"]).save(out / img_rel)
                m = measure_lattice(r["image"])
                rec = {
                    "id": r["id"], "image": img_rel,
                    "formula": formula_from_question(r["question"]),
                    "prompt_setup1": r["question"].strip(),
                    "prompt_setup2": prompt2(r["question"], m),
                    "measured": None if m is None else {k: round(m[k], 4) for k in ("a", "b", "gamma")},
                    "answer": r["answer"],
                }
                f.write(json.dumps(rec) + "\n")
        print(f"  wrote {name}.jsonl ({len(rows)} rows)  [{time.time() - t0:.0f}s]")

    write("fit", [train[i] for i in fit])
    write("val", [train[i] for i in val])
    write("test", test)


if __name__ == "__main__":
    main()

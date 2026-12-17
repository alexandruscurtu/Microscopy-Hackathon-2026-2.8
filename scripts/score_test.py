"""Score finished test predictions against the HF test answers, all runs side by side.

Each run is name=path/to/predictions.jsonl, optionally #field to score another field of the
records (e.g. #greedy for the VLM's plain greedy answer). Same metrics as the val reports
(src/metrics_3d.py): 2D/3D periodic RMSD, lattice MAE and the JARVIS-Leaderboard
StructureMatcher RMS. A missing or unparsable prediction counts as a failure (capped at 1 A).

  python scripts/score_test.py physics=outputs/retrieval_test/predictions.jsonl \
      vlm7b_greedy=outputs/final_7b_test/predictions.jsonl#greedy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_structure_text
from src.metrics_3d import evaluate_pair_3d, summarize_3d_results
from src.vlm_data import load_hf_dataset
from src.vlm_infer import try_parse

COLS = [("rmsd_2d_below_0.1A", "2D<0.1A", "{:.1%}"), ("score_capped_rmsd_2d", "capped2D", "{:.4f}"),
        ("rmsd_3d_below_0.1A", "3D<0.1A", "{:.1%}"), ("score_capped_rmsd_3d", "capped3D", "{:.4f}"),
        ("mae_a", "MAE(a)", "{:.4f}"), ("comp_match_rate", "comp", "{:.1%}"),
        ("pmg_match_rate", "LBmatch", "{:.1%}"), ("pmg_rms_norm_mean", "LBrms", "{:.4f}"),
        ("pmg_rms_norm_below_0.1", "LB<0.1", "{:.1%}")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/predictions.jsonl[#field]")
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--out", default="outputs/bench/test_scores.json")
    args = ap.parse_args()

    test = load_hf_dataset(args.data_dir)["test"]
    truth = {str(r["id"]): parse_structure_text(r["answer"], sample_id=str(r["id"])) for r in test}
    results, per_sample = {}, {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        path, _, field = path.partition("#")
        field = field or "prediction"
        if not Path(path).exists():
            print(f"  skip {name}: {path} not found")
            continue
        preds = {}
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                preds[str(r["id"])] = r.get(field) or ""
        rows = [evaluate_pair_3d(try_parse(preds.get(sid, "")), t) for sid, t in truth.items()]
        results[name] = summarize_3d_results(rows)
        results[name]["n_predicted"] = sum(1 for sid in truth if preds.get(sid))
        results[name]["source"] = spec
        per_sample[name] = {sid: r.get("rmsd_2d") for sid, r in zip(truth, rows)}
        print(f"  scored {name} ({results[name]['n_predicted']}/{len(truth)} predicted)", flush=True)

    print(f"\nTEST BENCHMARK (n={len(truth)}; 2D/3D = periodic RMSD in A, higher % / lower capped = better;"
          f" LB = JARVIS-Leaderboard StructureMatcher, LBrms lower = better)")
    print(f"  {'run':22s}" + "".join(f"{lbl:>10s}" for _, lbl, _ in COLS))
    for name, m in results.items():
        cells = "".join(f"{fmt.format(m[k]) if k in m else '-':>10s}" for k, _, fmt in COLS)
        print(f"  {name:22s}{cells}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": results, "rmsd_2d_per_sample": per_sample}, indent=1))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()

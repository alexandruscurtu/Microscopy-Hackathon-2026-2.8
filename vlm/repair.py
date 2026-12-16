"""Repair predictions that break the chemical formula (wrong elements or wrong ratio).

For every prediction that fails checks.py:
  A. resample: generate --n-samples answers with sampling; among those that pass the
     checks, keep the one the model finds most likely (highest total log-probability)
  B. fallback: if none passes, use the --fallback prediction (e.g. the baseline lookup,
     which always has the right composition)
Predictions that already pass are copied unchanged.

  python repair.py --adapter runs\\setup2_fast\\best --pred runs\\setup2_fast\\pred_val.jsonl ^
                   --fallback runs\\baseline\\pred_val.jsonl --split val ^
                   --out runs\\setup2_fast\\pred_val_repaired.jsonl
  python evaluate.py --pred runs\\setup2_fast\\pred_val_repaired.jsonl

Use --no-resample to run only step B (CPU, no model needed).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from checks import check_structure
from common import load_jsonl, parse_structure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--pred", required=True, help="greedy predictions from predict.py")
    ap.add_argument("--fallback", default=None, help="e.g. runs/baseline/pred_<split>.jsonl")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prepared", default=None)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--no-resample", action="store_true", help="skip step A (no GPU needed)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = None
    if args.adapter:
        cfg = json.loads((Path(args.adapter) / "train_config.json").read_text())
    prepared = args.prepared or (cfg["prepared"] if cfg else "prepared")
    recs = load_jsonl(Path(prepared) / f"{args.split}.jsonl")
    preds = {r["id"]: r["prediction"] for r in load_jsonl(args.pred)}
    fallback = {r["id"]: r["prediction"] for r in load_jsonl(args.fallback)} if args.fallback else {}

    failing = [r for r in recs if r["id"] in preds
               and check_structure(parse_structure(preds[r["id"]]), r["formula"], r["measured"])]
    print(f"{len(failing)} of {len(preds)} predictions break the formula")

    fixed = {}
    if failing and not args.no_resample:
        if not args.adapter:
            raise SystemExit("--adapter is needed for resampling (or pass --no-resample)")
        fixed = resample(failing, cfg, prepared, args)

    src = Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        failing_ids = {r["id"] for r in failing}
        for r in recs:
            sid = r["id"]
            if sid not in preds:
                continue
            if sid not in failing_ids:
                out, how = preds[sid], "greedy"
            elif sid in fixed:
                out, how = fixed[sid], "resampled"
            elif sid in fallback:
                out, how = fallback[sid], "fallback"
            else:
                out, how = preds[sid], "unfixed"
            src[how] += 1
            f.write(json.dumps({"id": sid, "prediction": out, "source": how}) + "\n")
    print("sources:", dict(src), "->", args.out)


def resample(failing, cfg, prepared, args):
    import torch
    from peft import PeftModel

    from vlm_common import load_base_model, load_image, load_processor, messages

    torch.manual_seed(args.seed)
    key = f"prompt_setup{cfg['setup']}"
    processor = load_processor(cfg["model"], cfg["image_size"])
    model = load_base_model(cfg["model"], cfg.get("load_4bit", False))
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    gen_model = model.get_base_model()
    pad_id = processor.tokenizer.pad_token_id

    def sample(inp, n):
        """n sampled answers with their total log-probabilities."""
        g = model.generate(**inp, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                           num_return_sequences=n, max_new_tokens=args.max_new_tokens,
                           return_dict_in_generate=True, output_scores=True)
        seqs = g.sequences[:, inp["input_ids"].shape[1]:]
        ts = gen_model.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)
        mask = seqs != pad_id
        ts = torch.where(mask & torch.isfinite(ts), ts, torch.zeros_like(ts))
        texts = processor.batch_decode(seqs, skip_special_tokens=True)
        return list(zip(texts, ts.sum(1).tolist()))

    fixed, t0 = {}, time.time()
    for i, r in enumerate(failing, 1):
        text = processor.apply_chat_template(messages(r[key]), tokenize=False, add_generation_prompt=True)
        img = load_image(prepared, r["image"], cfg["image_size"])
        inp = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
        with torch.no_grad():
            try:
                cands = sample(inp, args.n_samples)
            except Exception:  # some versions can't expand image inputs: one sample at a time
                cands = [c for _ in range(args.n_samples) for c in sample(inp, 1)]
        ok = [(lp, t) for t, lp in cands
              if not check_structure(parse_structure(t), r["formula"], r["measured"])]
        if ok:
            fixed[r["id"]] = max(ok)[1]
        print(f"  {i}/{len(failing)} {r['id']}: {len(ok)}/{len(cands)} samples pass"
              f"  ({(time.time() - t0) / i:.1f} s/image)", flush=True)
    return fixed


if __name__ == "__main__":
    main()

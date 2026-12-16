"""Generate structure predictions with a trained adapter.

  python predict.py --adapter runs/setup1/best --split val  --out runs/setup1/pred_val.jsonl
  python predict.py --adapter runs/setup1/best --split test --out runs/setup1/pred_test.jsonl

Setup, base model and image size are read from the adapter's train_config.json.
Resumes automatically if the output file already has some predictions.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel

from vlm_common import load_base_model, load_image, load_jsonl, load_processor, messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prepared", default=None, help="defaults to the one used in training")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads((Path(args.adapter) / "train_config.json").read_text())
    prepared = args.prepared or cfg["prepared"]
    key = f"prompt_setup{cfg['setup']}"
    recs = load_jsonl(Path(prepared) / f"{args.split}.jsonl")
    if args.limit:
        recs = recs[: args.limit]

    done = set()
    if Path(args.out).exists():
        done = {json.loads(l)["id"] for l in open(args.out, encoding="utf-8") if l.strip()}
    todo = [r for r in recs if r["id"] not in done]
    print(f"setup {cfg['setup']} | {args.split}: {len(recs)} samples, {len(todo)} to predict")

    processor = load_processor(cfg["model"], cfg["image_size"])
    processor.tokenizer.padding_side = "left"
    model = load_base_model(cfg["model"], cfg.get("load_4bit", False))
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i: i + args.batch_size]
            texts = [processor.apply_chat_template(messages(r[key]), tokenize=False, add_generation_prompt=True)
                     for r in batch]
            imgs = [load_image(prepared, r["image"], cfg["image_size"]) for r in batch]
            inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
            outs = processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, o in zip(batch, outs):
                f.write(json.dumps({"id": r["id"], "prediction": o}) + "\n")
            f.flush()
            n = i + len(batch)
            print(f"  {n}/{len(todo)}  ({(time.time() - t0) / n:.2f} s/sample)", flush=True)


if __name__ == "__main__":
    main()

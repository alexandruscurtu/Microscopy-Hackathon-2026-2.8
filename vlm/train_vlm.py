"""LoRA fine-tune a vision-language model for setup 1 or setup 2.

  setup 1: image + original question               -> answer text
  setup 2: image + question + measured a, b, gamma  -> answer text

Everything else (model, LoRA, epochs, lr, split, seed) is identical between setups,
so the only difference is the measured lattice in the prompt.

Batching: --batch-size images per forward pass, --grad-accum passes per update
(effective batch = batch-size x grad-accum, 8 by default).

Resume: a checkpoint is saved to <out>/last every --save-every updates and when you
press Ctrl+C. Rerunning the same command continues from there (use --fresh to start over).

Example (8 GB GPU):
  python train_vlm.py --setup 1 --out runs/setup1 --image-size 280 --epochs 2
  python train_vlm.py --setup 2 --out runs/setup2 --image-size 280 --epochs 2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from transformers import get_cosine_schedule_with_warmup

from vlm_common import LORA_TARGETS, load_base_model, load_image, load_jsonl, load_processor, messages


def encode_batch(processor, imgs, prompts, answers):
    """Right-padded batch; loss only on answer tokens."""
    tok = processor.tokenizer
    tok.padding_side = "right"
    p_texts, f_texts = [], []
    for p, a in zip(prompts, answers):
        pt = processor.apply_chat_template(messages(p), tokenize=False, add_generation_prompt=True)
        ft = processor.apply_chat_template(messages(p, a), tokenize=False)
        if not ft.startswith(pt):  # template quirk: build it by hand
            ft = pt + a.strip() + (tok.eos_token or "")
        p_texts.append(pt); f_texts.append(ft)
    full = processor(text=f_texts, images=imgs, padding=True, return_tensors="pt")
    n_prompt = processor(text=p_texts, images=imgs, padding=True, return_tensors="pt")["attention_mask"].sum(1)
    labels = full["input_ids"].clone()
    labels[full["attention_mask"] == 0] = -100
    for i, n in enumerate(n_prompt.tolist()):
        labels[i, :n] = -100
    full["labels"] = labels
    return full


def batches(recs, order, bs):
    return [[recs[j] for j in order[i:i + bs]] for i in range(0, len(order), bs)]


def run_batch(model, processor, batch, args):
    imgs = [load_image(args.prepared, r["image"], args.image_size) for r in batch]
    b = encode_batch(processor, imgs, [r[f"prompt_setup{args.setup}"] for r in batch],
                     [r["answer"] for r in batch]).to(model.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        return model(**b).loss


@torch.no_grad()
def eval_loss(model, processor, recs, args):
    model.eval()
    losses = [run_batch(model, processor, b, args).item() for b in batches(recs, list(range(len(recs))), args.batch_size)]
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def save_ckpt(model, opt, sched, state, out):
    tmp = out / "last_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), **state}, tmp / "trainer_state.pt")
    last = out / "last"
    if last.exists():
        shutil.rmtree(last)
    tmp.rename(last)


def load_ckpt(model, opt, sched, out):
    from safetensors.torch import load_file
    last = out / "last"
    set_peft_model_state_dict(model, load_file(str(last / "adapter_model.safetensors")))
    st = torch.load(last / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", type=int, choices=[1, 2], required=True)
    ap.add_argument("--prepared", default="prepared")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA, needed for >=3B models on 8 GB")
    ap.add_argument("--image-size", type=int, default=448, help="multiple of 28 for Qwen-VL")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4, help="lower to 2 or 1 if you run out of GPU memory")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="faster, but needs more GPU memory")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--val-subset", type=int, default=100, help="val samples for the per-epoch loss")
    ap.add_argument("--save-every", type=int, default=100, help="checkpoint every N updates")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint in <out>/last")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-val", action="store_true",
                    help="final model: also train on the val split (all 3,142 non-blank train images). "
                         "Val loss is then no longer a fair check, so the last epoch is saved as 'best'.")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    fit = load_jsonl(Path(args.prepared) / "fit.jsonl")
    val = load_jsonl(Path(args.prepared) / "val.jsonl")[: args.val_subset]
    if args.include_val:
        fit = fit + load_jsonl(Path(args.prepared) / "val.jsonl")
    if args.limit:
        fit = fit[: args.limit]
    print(f"setup {args.setup}: {len(fit)} training samples, {len(val)} val samples for loss, "
          f"batch {args.batch_size} x accum {args.grad_accum}")

    processor = load_processor(args.model, args.image_size)
    model = load_base_model(args.model, args.load_4bit)
    if args.load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_batches = math.ceil(len(fit) / args.batch_size)
    updates_per_epoch = math.ceil(n_batches / args.grad_accum)
    total = updates_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * total)), total)

    # resume
    start_epoch, start_batch, step, best = 1, 0, 0, float("inf")
    if (out / "last" / "trainer_state.pt").exists() and not args.fresh:
        st = load_ckpt(model, opt, sched, out)
        old = st.get("args", {})
        for k in ("setup", "model", "image_size", "batch_size", "grad_accum", "epochs", "limit", "include_val"):
            if old.get(k) != getattr(args, k):
                raise SystemExit(f"checkpoint in {out / 'last'} used {k}={old.get(k)}, now {getattr(args, k)}. "
                                 f"Use the same settings, a new --out folder, or --fresh.")
        start_epoch, start_batch, step, best = st["epoch"], st["next_batch"], st["step"], st["best"]
        print(f"resuming from epoch {start_epoch}, batch {start_batch}/{n_batches}, update {step}/{total}")
    (out / "train_config.json").write_text(json.dumps(vars(args), indent=2))

    log = open(out / "train_log.txt", "a", encoding="utf-8")
    t0, step0, run_loss, run_n = time.time(), step, 0.0, 0
    state = {}
    model.train()
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            order = list(range(len(fit)))
            random.Random(args.seed * 1000 + epoch).shuffle(order)  # same order on resume
            bl = batches(fit, order, args.batch_size)
            first = start_batch if epoch == start_epoch else 0
            for k in range(first, len(bl)):
                loss = run_batch(model, processor, bl[k], args)
                (loss / args.grad_accum).backward()
                run_loss += loss.item(); run_n += 1
                state = {"epoch": epoch, "next_batch": k + 1, "step": step, "best": best, "args": vars(args)}
                if (k + 1) % args.grad_accum == 0 or k + 1 == len(bl):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    step += 1
                    state["step"] = step
                    if step % 25 == 0:
                        el = time.time() - t0
                        rate = el / max(step - step0, 1)
                        msg = (f"epoch {epoch} update {step}/{total} loss {run_loss / run_n:.4f} "
                               f"lr {sched.get_last_lr()[0]:.2e} elapsed {el / 60:.1f} min "
                               f"eta {rate * (total - step) / 60:.1f} min")
                        print(msg, flush=True); log.write(msg + "\n"); log.flush()
                        run_loss, run_n = 0.0, 0
                    if step % args.save_every == 0:
                        save_ckpt(model, opt, sched, state, out)
            vl = eval_loss(model, processor, val, args)
            msg = f"== epoch {epoch} done: val loss {vl:.4f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            model.save_pretrained(out / f"epoch{epoch}")
            if vl < best or args.include_val:  # with --include-val: always keep the latest epoch
                best = vl
                model.save_pretrained(out / "best")
                (out / "best" / "train_config.json").write_text(json.dumps(vars(args), indent=2))
            state = {"epoch": epoch + 1, "next_batch": 0, "step": step, "best": best, "args": vars(args)}
            save_ckpt(model, opt, sched, state, out)
    except KeyboardInterrupt:
        if state:
            # an unfinished accumulation is dropped; resume restarts at the next full update
            k = state["next_batch"]
            state["next_batch"] = k - (k % args.grad_accum) if k % args.grad_accum else k
            opt.zero_grad(set_to_none=True)
            save_ckpt(model, opt, sched, state, out)
            print(f"\nstopped. checkpoint saved; rerun the same command to continue "
                  f"(epoch {state['epoch']}, update {state['step']}/{total}).")
        return
    print(f"done. best val loss {best:.4f}; adapter in {out / 'best'}")


if __name__ == "__main__":
    main()

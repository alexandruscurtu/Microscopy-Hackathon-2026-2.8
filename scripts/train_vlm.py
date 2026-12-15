"""LoRA fine-tuning of a Qwen-VL model as the inverse model: STEM image + formula + lattice hint -> structure.

Multi-GPU (DDP):
    torchrun --nproc_per_node=2 scripts/train_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct

Trains only on the internal `train_fit` part of the HF train split (add --train-on-all to also use
the internal val part for a final submission model). Every `--eval-every` epochs, greedy-decodes a
fixed val subset sharded across ranks, logs parse rate / lattice MAE / 2D RMSD, and keeps the best
adapter in <output-dir>/best (by capped mean RMSD, failures count as 1.0 A).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_structure_text
from src.vlm_data import (
    STEMStructureDataset,
    VLMTrainCollator,
    internal_split,
    load_hf_dataset,
    load_or_compute_hints,
)
from src.vlm_infer import generate_texts, load_processor, load_vlm, score_structure, summarize_scores, try_parse

VISION_EXCLUDED_LORA = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--processor", default=None, help="defaults to --model")
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--hints", default="data/lattice_hints.json")
    ap.add_argument("--output-dir", default="checkpoints/vlm_lora")
    ap.add_argument("--image-size", type=int, default=448, help="multiple of 28 (Qwen2.5) and 32 (Qwen3)")
    ap.add_argument("--no-hint", action="store_true", help="ablation: drop the lattice_fft hint from the prompt")
    ap.add_argument("--train-on-all", action="store_true", help="also train on internal val (final model)")
    ap.add_argument("--aug-flip", action="store_true", help="also use mirror augmentation")
    ap.add_argument("--no-augment", action="store_true")
    # optimisation
    ap.add_argument("--epochs", type=float, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--per-device-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true", help="QLoRA (needs bitsandbytes)")
    ap.add_argument("--resume", default=None, help="checkpoint dir, or 'auto' for the latest one")
    # LoRA
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-vision-lora", action="store_true", help="LoRA only on the language model")
    # in-training generation eval
    ap.add_argument("--eval-samples", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=1, help="epochs between generation evals (0 = off)")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--report-to", default="tensorboard", help="tensorboard | wandb | none")
    ap.add_argument("--limit-train", type=int, default=0, help="debug: use only N training samples")
    return ap.parse_args()


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def build_model(args):
    from peft import LoraConfig, get_peft_model

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    qcfg, device_map = None, None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        device_map = {"": local_rank}
    model = load_vlm(args.model, dtype=dtype, attn_impl=args.attn, device_map=device_map, quantization_config=qcfg)
    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    model.config.use_cache = False

    target = VISION_EXCLUDED_LORA if args.no_vision_lora else "all-linear"
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=target, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    if not args.no_grad_ckpt:
        model.enable_input_require_grads()
    if is_main():
        model.print_trainable_parameters()
    return model


class GenerationEvalCallback:
    """Greedy-decodes a fixed val subset (sharded over ranks) and tracks the best adapter."""

    def __init__(self, args, processor, val_ds: STEMStructureDataset, true_structs):
        self.args = args
        self.processor = processor
        self.val_ds = val_ds
        self.true = true_structs
        self.best = math.inf
        self.log_path = Path(args.output_dir) / "gen_eval.jsonl"

    def run(self, model, epoch: float):
        import torch.distributed as dist

        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        my_ids = list(range(rank, len(self.val_ds), world))
        was_training = model.training
        model.eval()
        rows, examples = [], []
        t0 = time.time()
        bs = self.args.eval_batch_size
        for s in range(0, len(my_ids), bs):
            items = [self.val_ds[i] for i in my_ids[s:s + bs]]
            outs = generate_texts(model, self.processor, [it["image"] for it in items],
                                  [it["prompt"] for it in items], max_new_tokens=self.args.max_new_tokens)
            for i, it, o in zip(my_ids[s:s + bs], items, outs):
                rows.append(score_structure(try_parse(o[0]), self.true[i]))
                if len(examples) < 2:
                    examples.append({"id": it["id"], "pred": o[0], "true": it["answer"]})
        if was_training:
            model.train()
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, rows)
            rows = [r for g in gathered for r in g]
        if rank == 0:
            m = summarize_scores(rows)
            m.update({"epoch": round(epoch, 2), "seconds": round(time.time() - t0, 1)})
            print(f"\n[gen-eval] epoch {epoch:.2f}: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                                   for k, v in m.items()}), flush=True)
            for ex in examples[:1]:
                print(f"[gen-eval] example {ex['id']}\n  pred: {ex['pred']!r}\n  true: {ex['true']!r}", flush=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(m) + "\n")
            if m["score_capped_rmsd"] < self.best:
                self.best = m["score_capped_rmsd"]
                best_dir = Path(self.args.output_dir) / "best"
                model.save_pretrained(str(best_dir))
                self.processor.save_pretrained(str(best_dir))
                with open(best_dir / "val_metrics.json", "w") as f:
                    json.dump(m, f, indent=2)
                print(f"[gen-eval] new best (score={self.best:.4f}) -> {best_dir}", flush=True)
        if world > 1:
            dist.barrier()


def main():
    args = parse_args()
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_hf_dataset(args.data_dir)
    hints = load_or_compute_hints(ds, args.hints)
    train_fit, val, dark = internal_split(hints)
    train_idx = train_fit + (val if args.train_on_all else [])
    if args.limit_train > 0:
        train_idx = train_idx[: args.limit_train]
    if is_main():
        print(f"train samples={len(train_idx)} (val={len(val)} {'INCLUDED' if args.train_on_all else 'held out'}, "
              f"dark excluded={len(dark)})")
        with open(out_dir / "run_config.json", "w") as f:
            json.dump({**vars(args), "n_train": len(train_idx), "n_val": len(val)}, f, indent=2)

    use_hint = not args.no_hint
    train_ds = STEMStructureDataset(ds["train"], hints["train"], train_idx, "train", image_size=args.image_size,
                                    use_hint=use_hint, augment=not args.no_augment, allow_flip=args.aug_flip,
                                    seed=args.seed)
    rng = np.random.default_rng(0)
    eval_idx = sorted(rng.choice(val, size=min(args.eval_samples, len(val)), replace=False).tolist())
    eval_ds = STEMStructureDataset(ds["train"], hints["train"], eval_idx, "train", image_size=args.image_size,
                                   use_hint=use_hint, augment=False)
    eval_true = [parse_structure_text(ds["train"][i]["answer"]) for i in eval_idx]

    processor = load_processor(args.processor or args.model)
    model = build_model(args)
    collator = VLMTrainCollator(processor)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    steps_per_epoch = math.ceil(len(train_ds) / (args.per_device_batch_size * world * args.grad_accum))
    total_steps = int(math.ceil(steps_per_epoch * args.epochs))
    use_cuda = torch.cuda.is_available()
    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(args.warmup_frac * total_steps)),
        max_grad_norm=args.max_grad_norm,
        bf16=use_cuda,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to=[] if args.report_to == "none" else [args.report_to],
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        dataloader_persistent_workers=args.num_workers > 0,
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        seed=args.seed,
        use_cpu=not use_cuda,
    )

    gen_cb = GenerationEvalCallback(args, processor, eval_ds, eval_true)

    class _CB(TrainerCallback):
        def on_epoch_end(self, a, state, control, model=None, **kw):
            ep = int(round(state.epoch or 0))
            if args.eval_every > 0 and ep > 0 and ep % args.eval_every == 0:
                gen_cb.run(model, state.epoch)

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, data_collator=collator, callbacks=[_CB()])
    if is_main():
        print(f"steps/epoch={steps_per_epoch} total_steps={total_steps} world={world}", flush=True)

    resume = args.resume
    if resume == "auto":
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume = str(ckpts[-1]) if ckpts else None
    trainer.train(resume_from_checkpoint=resume)

    # Final generation eval (if the last epoch was not already evaluated) + save final adapter.
    final_ep = int(round(args.epochs))
    if args.eval_every > 0 and final_ep % args.eval_every != 0:
        gen_cb.run(trainer.model, args.epochs)
    if is_main():
        trainer.model.save_pretrained(str(out_dir / "final"))
        processor.save_pretrained(str(out_dir / "final"))
        print(f"Saved final adapter -> {out_dir / 'final'}; best adapter -> {out_dir / 'best'}")


if __name__ == "__main__":
    main()

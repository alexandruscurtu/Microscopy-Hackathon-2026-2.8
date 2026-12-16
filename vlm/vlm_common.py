"""Model / prompt helpers shared by train_vlm.py and predict.py."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:  # older transformers
    from transformers import AutoModelForVision2Seq as AutoVLM
from transformers import AutoProcessor

from common import load_jsonl  # noqa: F401  (re-exported)

# LoRA on the language model only (skip anything in the vision tower)
LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def load_image(prepared_dir, rel_path, size):
    img = Image.open(Path(prepared_dir) / rel_path).convert("RGB")
    return img.resize((size, size), Image.BICUBIC) if size != img.width else img


def messages(prompt, answer=None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer.strip()}]})
    return m


def load_processor(model_name, image_size):
    # fix the pixel budget so the processor never rescales our (image_size x image_size) input
    px = image_size * image_size
    try:
        return AutoProcessor.from_pretrained(model_name, min_pixels=px, max_pixels=px)
    except TypeError:
        return AutoProcessor.from_pretrained(model_name)


def load_base_model(model_name, load_4bit=False):
    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa")
    if torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    try:  # newer transformers auto-load hub kernels that need triton (not on Windows)
        return AutoVLM.from_pretrained(model_name, use_kernels=False, **kw)
    except TypeError:
        return AutoVLM.from_pretrained(model_name, **kw)

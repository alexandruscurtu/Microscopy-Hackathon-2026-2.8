"""Data pipeline for fine-tuning a vision-language model (Qwen2.5-VL / Qwen3-VL) as the inverse model
STEM image (+ chemical formula + pure-image lattice hint) -> MicroscopyGPT structure text.

- Lattice hints come from `src.lattice_fft.extract_lattice_from_stem` (image only, no labels), so the
  exact same prompt can be built at test time.
- The internal 90/10 split reproduces `scripts/align_train_poses.py` (max_pixel >= 150 filter,
  numpy default_rng(42) permutation), so VLM val numbers are comparable with the forward-model / AbS
  numbers. The HF `test` split is only ever used for inference.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .lattice_fft import extract_lattice_from_stem

HF_DATASET_NAME = "knc6/microscopygpt-c2db-stem"
FOV_LINE = "The image field of view is 12.80 x 12.80 A (0.05 A/pixel)."
DARK_MAX_PIXEL = 150  # same corrupted-image criterion as scripts/align_train_poses.py


# --------------------------------------------------------------------------------------------
# Dataset loading + lattice hint cache
# --------------------------------------------------------------------------------------------
def load_hf_dataset(data_dir: str = "data/hf_dataset"):
    """Load the dataset from `data_dir` (save_to_disk format) or fall back to the HF Hub."""
    from datasets import load_dataset, load_from_disk

    if Path(data_dir).exists():
        return load_from_disk(data_dir)
    return load_dataset(HF_DATASET_NAME)


def _hint_worker(img_bytes: bytes) -> Dict:
    arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape(256, 256)
    est = extract_lattice_from_stem(arr)
    return {
        "max_pixel": int(arr.max()),
        "a_vis": round(est.a_vis, 4),
        "b_vis": round(est.b_vis, 4),
        "gamma_vis": round(est.gamma_vis, 3),
        "confidence": round(est.confidence, 4),
        "symmetry": est.symmetry_hint,
        "is_valid": bool(est.is_valid),
        "hint": est.format_vlm_hint(),
    }


def _image_to_gray_u8(img) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.shape != (256, 256):
        arr = np.asarray(Image.fromarray(arr).resize((256, 256), Image.BICUBIC))
    return np.ascontiguousarray(arr.astype(np.uint8))


def compute_hints(ds_dict, workers: int = 8) -> Dict:
    out: Dict = {"meta": {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "src/lattice_fft.py"}}
    for split in ds_dict.keys():
        split_ds = ds_dict[split]
        t0 = time.time()
        blobs = [_image_to_gray_u8(split_ds[i]["image"]).tobytes() for i in range(len(split_ds))]
        if workers > 1:
            with Pool(workers) as pool:
                rows = pool.map(_hint_worker, blobs, chunksize=16)
        else:
            rows = [_hint_worker(b) for b in blobs]
        for i, r in enumerate(rows):
            r["id"] = split_ds[i]["id"]
        out[split] = rows
        print(f"[hints] {split}: {len(rows)} images in {time.time() - t0:.1f}s", flush=True)
    return out


def load_or_compute_hints(ds_dict, cache_path: str, workers: int = 8) -> Dict:
    """Load the hint cache; compute it if missing. Under torchrun only local rank 0 computes."""
    p = Path(cache_path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if rank == 0:
        hints = compute_hints(ds_dict, workers=workers)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(hints, f)
        tmp.replace(p)
        return hints
    while not p.exists():
        time.sleep(2.0)
    time.sleep(1.0)
    with open(p) as f:
        return json.load(f)


def internal_split(hints: Dict, val_frac: float = 0.10, seed: int = 42) -> Tuple[List[int], List[int], List[int]]:
    """Reproduce the internal train_fit / val split of scripts/align_train_poses.py.

    Returns (train_fit_indices, val_indices, dark_indices) into the HF `train` split.
    """
    rows = hints["train"]
    clean = [i for i, r in enumerate(rows) if r["max_pixel"] >= DARK_MAX_PIXEL]
    dark = [i for i, r in enumerate(rows) if r["max_pixel"] < DARK_MAX_PIXEL]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(clean))
    n_val = max(1, int(round(len(clean) * val_frac)))
    val_pos = set(int(perm[i]) for i in range(n_val))
    train_fit = [idx for pos, idx in enumerate(clean) if pos not in val_pos]
    val = [idx for pos, idx in enumerate(clean) if pos in val_pos]
    return train_fit, val, dark


# --------------------------------------------------------------------------------------------
# Prompt / answer formatting
# --------------------------------------------------------------------------------------------
def build_prompt(question: str, hint: Optional[str]) -> str:
    parts = [question.strip(), FOV_LINE]
    if hint:
        parts.append(hint)
    return "\n".join(parts)


def build_messages(prompt: str, answer: Optional[str] = None) -> List[Dict]:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def format_answer(answer: str) -> str:
    return answer.strip()


def end_of_turn_text(tokenizer) -> str:
    vocab = tokenizer.get_vocab()
    return "<|im_end|>" if "<|im_end|>" in vocab else (tokenizer.eos_token or "")


_FORMULA_RE = re.compile(r"The chemical formula is ([A-Za-z0-9]+)\.")
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_from_question(question: str) -> Dict[str, int]:
    m = _FORMULA_RE.search(question)
    if not m:
        return {}
    counts: Counter = Counter()
    for el, n in _ELEM_RE.findall(m.group(1)):
        counts[el] += int(n) if n else 1
    return dict(counts)


def composition_matches_formula(elements: Sequence[str], formula: Dict[str, int]) -> bool:
    """True if the element multiset is an integer multiple of the (reduced) formula."""
    if not formula or not elements:
        return False
    c = Counter(elements)
    if set(c) != set(formula):
        return False
    ratios = {c[el] / formula[el] for el in formula}
    if len(ratios) != 1:
        return False
    k = ratios.pop()
    return abs(k - round(k)) < 1e-9 and round(k) >= 1


# --------------------------------------------------------------------------------------------
# Image preprocessing + augmentation
# --------------------------------------------------------------------------------------------
def preprocess_image(arr_u8: np.ndarray, size: int) -> Image.Image:
    img = Image.fromarray(np.ascontiguousarray(arr_u8, dtype=np.uint8))  # 2D uint8 -> mode "L"
    if size != arr_u8.shape[0]:
        img = img.resize((size, size), Image.BICUBIC)
    return img.convert("RGB")


def augment_gray(arr_u8: np.ndarray, rng: np.random.Generator, allow_flip: bool = False,
                 intensity_prob: float = 0.8) -> np.ndarray:
    """Label-preserving augmentations.

    Rotating the image by k*90 deg leaves lattice lengths, angles and fractional coordinates
    unchanged (in-plane orientation in the dataset is arbitrary anyway). Mirroring changes
    handedness, so it is opt-in. Intensity jitter mimics detector gain/contrast variation.
    """
    x = np.rot90(arr_u8, k=int(rng.integers(0, 4)))
    if allow_flip and rng.random() < 0.5:
        x = x[:, ::-1]
    x = np.ascontiguousarray(x)
    if rng.random() < intensity_prob:
        f = x.astype(np.float32) / 255.0
        f = np.power(np.clip(f, 0.0, 1.0), rng.uniform(0.85, 1.18))
        f = f * rng.uniform(0.9, 1.1) + rng.uniform(-0.03, 0.03)
        sigma = rng.uniform(0.0, 0.02)
        if sigma > 0:
            f = f + rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
        x = (np.clip(f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return x


# --------------------------------------------------------------------------------------------
# Torch dataset + collator
# --------------------------------------------------------------------------------------------
try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # allows hint precompute without torch
    torch = None  # type: ignore[assignment]
    _TorchDataset = object  # type: ignore[assignment,misc]


class STEMStructureDataset(_TorchDataset):
    """Yields dicts {image: PIL RGB, prompt: str, answer: str|None, id, split, idx}."""

    def __init__(self, split_ds, hint_rows: List[Dict], indices: Sequence[int], split_name: str,
                 image_size: int = 448, use_hint: bool = True, augment: bool = False,
                 allow_flip: bool = False, seed: int = 0, with_answer: bool = True):
        self.ds = split_ds
        self.hints = hint_rows
        self.indices = list(indices)
        self.split_name = split_name
        self.image_size = image_size
        self.use_hint = use_hint
        self.augment = augment
        self.allow_flip = allow_flip
        self.seed = seed
        self.with_answer = with_answer
        self._epoch_counter = 0

    def __len__(self) -> int:
        return len(self.indices)

    def get_raw(self, i: int) -> Tuple[np.ndarray, str, Optional[str], str, int]:
        idx = self.indices[i]
        row = self.ds[idx]
        arr = _image_to_gray_u8(row["image"])
        prompt = build_prompt(row["question"], self.hints[idx]["hint"] if self.use_hint else None)
        answer = format_answer(row["answer"]) if (self.with_answer and row.get("answer")) else None
        return arr, prompt, answer, row["id"], idx

    def __getitem__(self, i: int) -> Dict:
        arr, prompt, answer, sid, idx = self.get_raw(i)
        if self.augment:
            rng = np.random.default_rng((self.seed, idx, int.from_bytes(os.urandom(4), "little")))
            arr = augment_gray(arr, rng, allow_flip=self.allow_flip)
        return {
            "image": preprocess_image(arr, self.image_size),
            "prompt": prompt,
            "answer": answer,
            "id": sid,
            "split": self.split_name,
            "idx": idx,
        }


class VLMTrainCollator:
    """Builds chat-formatted inputs; loss only on assistant answer tokens (+ end-of-turn token)."""

    def __init__(self, processor, max_length: int = 1024):
        self.processor = processor
        self.max_length = max_length
        self.eot = end_of_turn_text(processor.tokenizer)

    def __call__(self, batch: List[Dict]) -> Dict:
        tok = self.processor.tokenizer
        tok.padding_side = "right"
        images = [b["image"] for b in batch]
        prompt_texts = [
            self.processor.apply_chat_template(build_messages(b["prompt"]), tokenize=False, add_generation_prompt=True)
            for b in batch
        ]
        full_texts = [p + b["answer"] + self.eot for p, b in zip(prompt_texts, batch)]

        enc = self.processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        # Prompt lengths after image-token expansion (one image per sample, fixed size).
        prompt_lens = []
        for p, img in zip(prompt_texts, images):
            pe = self.processor(text=[p], images=[img], return_tensors="pt")
            prompt_lens.append(int(pe["input_ids"].shape[1]))

        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for r, n in enumerate(prompt_lens):
            labels[r, :n] = -100
        enc["labels"] = labels
        if enc["input_ids"].shape[1] > self.max_length:
            raise ValueError(f"Sequence length {enc['input_ids'].shape[1]} > max_length {self.max_length}")
        return dict(enc)

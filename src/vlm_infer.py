"""Model loading, batched generation and structure metrics for the VLM inverse model."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .crystal import (
    CrystalStructure2D,
    compute_2d_structure_rmsd,
    compute_3d_structure_rmsd,
    parse_structure_text,
)
from .vlm_data import build_messages

RMSD_CAP_A = 1.0  # failures / mismatches count as this RMSD in the aggregate score


# --------------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------------
def load_vlm(model_name: str, dtype: torch.dtype = torch.bfloat16, attn_impl: str = "sdpa",
             device_map=None, quantization_config=None):
    from transformers import AutoModelForImageTextToText

    kwargs = dict(dtype=dtype, attn_implementation=attn_impl)
    if device_map is not None:
        kwargs["device_map"] = device_map
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    return AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)


def load_processor(name: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(name)


# --------------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def generate_texts(model, processor, images: Sequence, prompts: Sequence[str], max_new_tokens: int = 448,
                   num_samples: int = 0, temperature: float = 0.8, top_p: float = 0.95) -> List[List[str]]:
    """Return, per input, [greedy] + `num_samples` sampled completions."""
    tok = processor.tokenizer
    tok.padding_side = "left"
    texts = [processor.apply_chat_template(build_messages(p), tokenize=False, add_generation_prompt=True)
             for p in prompts]
    enc = processor(text=list(texts), images=list(images), padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}
    n_in = enc["input_ids"].shape[1]
    common = dict(max_new_tokens=max_new_tokens, use_cache=True, pad_token_id=tok.pad_token_id)

    out = model.generate(**enc, do_sample=False, num_beams=1, **common)
    results = [[s] for s in tok.batch_decode(out[:, n_in:], skip_special_tokens=True)]
    if num_samples > 0:
        out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                             num_return_sequences=num_samples, **common)
        dec = tok.batch_decode(out[:, n_in:], skip_special_tokens=True)
        for i in range(len(prompts)):
            results[i].extend(dec[i * num_samples:(i + 1) * num_samples])
    tok.padding_side = "right"
    return results


def try_parse(text: str, sample_id: str = "") -> Optional[CrystalStructure2D]:
    try:
        s = parse_structure_text(text, sample_id=sample_id)
    except Exception:
        return None
    if s.num_atoms == 0 or not all(np.isfinite([s.a, s.b, s.c, s.gamma])):
        return None
    if not (0.5 < s.a < 50 and 0.5 < s.b < 50 and 10 < s.gamma < 170):
        return None
    return s


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def score_structure(pred: Optional[CrystalStructure2D], true: CrystalStructure2D) -> Dict:
    if pred is None:
        return {
            "parsed": False,
            "comp_match": False,
            "err_a": None,
            "err_b": None,
            "err_c": None,
            "err_gamma": None,
            "rmsd": None,
            "rmsd_3d": None,
        }
    comp = sorted(pred.elements) == sorted(true.elements)
    rmsd = None
    rmsd_3d = None
    if comp:
        try:
            r = compute_2d_structure_rmsd(pred, true)
            rmsd = float(r) if math.isfinite(r) else None
        except Exception:
            rmsd = None
        try:
            r3 = compute_3d_structure_rmsd(pred, true)
            rmsd_3d = float(r3) if math.isfinite(r3) else None
        except Exception:
            rmsd_3d = None
    return {
        "parsed": True,
        "comp_match": comp,
        "err_a": abs(pred.a - true.a),
        "err_b": abs(pred.b - true.b),
        "err_c": abs(pred.c - true.c),
        "err_gamma": abs(pred.gamma - true.gamma),
        "rmsd": rmsd,
        "rmsd_3d": rmsd_3d,
    }


def summarize_scores(rows: List[Dict]) -> Dict[str, float]:
    n = max(len(rows), 1)
    parsed = [r for r in rows if r["parsed"]]
    rmsds = [r["rmsd"] for r in rows if r["rmsd"] is not None]
    rmsds_3d = [r["rmsd_3d"] for r in rows if r.get("rmsd_3d") is not None]
    capped = [min(r["rmsd"], RMSD_CAP_A) if r["rmsd"] is not None else RMSD_CAP_A for r in rows]

    def _mean(key):
        v = [r[key] for r in parsed if r.get(key) is not None]
        return float(np.mean(v)) if v else float("nan")

    return {
        "n": len(rows),
        "parse_rate": len(parsed) / n,
        "comp_match_rate": sum(r["comp_match"] for r in rows) / n,
        "mae_a": _mean("err_a"),
        "mae_b": _mean("err_b"),
        "mae_c": _mean("err_c"),
        "mae_gamma": _mean("err_gamma"),
        "lattice_a_within_0.3A": sum(1 for r in parsed if r["err_a"] is not None and r["err_a"] < 0.3) / n,
        "rmsd_mean": float(np.mean(rmsds)) if rmsds else float("nan"),
        "rmsd_median": float(np.median(rmsds)) if rmsds else float("nan"),
        "rmsd_below_0.1A": sum(1 for x in rmsds if x < 0.1) / n,
        "rmsd_3d_mean": float(np.mean(rmsds_3d)) if rmsds_3d else float("nan"),
        "rmsd_3d_median": float(np.median(rmsds_3d)) if rmsds_3d else float("nan"),
        "rmsd_3d_below_0.1A": sum(1 for x in rmsds_3d if x < 0.1) / n,
        "score_capped_rmsd": float(np.mean(capped)),  # lower is better; failures count as 1.0 A
    }

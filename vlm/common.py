"""Shared helpers: data loading, answer parsing/formatting, train/val split."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

PX_PER_A = 20.0  # 0.05 A per pixel, 256 px = 12.8 A field of view
MILLER_SUFFIX = " The miller index is (0 0 1). "


@dataclass
class Structure:
    abc: np.ndarray                      # (3,) lattice lengths in A
    angles: np.ndarray                   # (3,) alpha, beta, gamma in degrees
    elements: List[str] = field(default_factory=list)
    frac: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (N, 3)

    def lattice_matrix(self) -> np.ndarray:
        a, b, c = self.abc
        al, be, ga = np.radians(self.angles)
        ax = np.array([a, 0.0, 0.0])
        bx = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
        cx_ = c * np.cos(be)
        cy_ = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cz_ = np.sqrt(max(c * c - cx_ * cx_ - cy_ * cy_, 1e-12))
        return np.array([ax, bx, [cx_, cy_, cz_]])

    def to_text(self) -> str:
        """Format exactly like the dataset's `answer` column."""
        lines = ["", "%.2f %.2f %.2f" % tuple(self.abc),
                 " ".join("%d" % round(x) for x in self.angles)]
        for el, f in zip(self.elements, self.frac):
            lines.append("%s %.3f %.3f %.3f" % (el, *f))
        return "\n".join(lines) + "." + MILLER_SUFFIX

    def to_poscar(self, comment: str = "predicted") -> str:
        L = self.lattice_matrix()
        order: List[str] = []
        for e in self.elements:
            if e not in order:
                order.append(e)
        out = [comment, "1.0"] + ["  %.8f %.8f %.8f" % tuple(r) for r in L]
        out += [" ".join(order), " ".join(str(self.elements.count(e)) for e in order), "Direct"]
        for e in order:
            for el, f in zip(self.elements, self.frac):
                if el == e:
                    out.append("  %.8f %.8f %.8f" % tuple(f))
        return "\n".join(out) + "\n"


_num = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def parse_structure(text: str) -> Optional[Structure]:
    """Parse an answer string (dataset format or model output). Returns None if unusable."""
    try:
        body = text.split("The miller")[0]
        lines = [l.strip().rstrip(".").strip() for l in body.strip().splitlines() if l.strip()]
        abc = np.array([float(x) for x in re.findall(_num, lines[0])[:3]])
        ang = np.array([float(x) for x in re.findall(_num, lines[1])[:3]])
        if abc.size != 3 or ang.size != 3:
            return None
        els, fr = [], []
        for l in lines[2:]:
            m = re.match(r"([A-Z][a-z]?)\s+(%s)\s+(%s)\s+(%s)" % (_num, _num, _num), l)
            if m:
                els.append(m.group(1))
                fr.append([float(m.group(i)) for i in (2, 3, 4)])
        if not els:
            return None
        return Structure(abc, ang, els, np.array(fr))
    except Exception:
        return None


def formula_from_question(q: str) -> str:
    m = re.search(r"formula is (\S+?)\.", q)
    return m.group(1) if m else ""


def load_split(data_dir: str | Path, split: str) -> List[dict]:
    """Rows as dicts: id, image (uint8 256x256), question, answer."""
    t = pq.read_table(Path(data_dir) / f"{split}-00000-of-00001.parquet",
                      columns=["id", "image", "question", "answer"]).to_pylist()
    for r in t:
        r["image"] = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"))
    return t


def internal_split(train_rows: List[dict], val_frac: float = 0.10, seed: int = 42):
    """Same 90/10 split as the team's forward-model repo (align_train_poses.py):
    drop images with max < 150 (blank), permute with default_rng(42), first 10% -> val.
    Returns (fit_indices, val_indices, blank_indices) into train_rows."""
    clean = [i for i, r in enumerate(train_rows) if int(r["image"].max()) >= 150]
    blank = [i for i, r in enumerate(train_rows) if int(r["image"].max()) < 150]
    perm = np.random.default_rng(seed).permutation(len(clean))
    n_val = max(1, int(round(len(clean) * val_frac)))
    val_pos = set(int(p) for p in perm[:n_val])
    val = [clean[k] for k in range(len(clean)) if k in val_pos]
    fit = [clean[k] for k in range(len(clean)) if k not in val_pos]
    return fit, val, blank


def load_jsonl(path):
    import json
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

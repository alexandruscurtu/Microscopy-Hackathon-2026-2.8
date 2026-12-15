"""Export predicted 2D crystal structures to JARVIS-Leaderboard AtomGen csv.zip format."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from .crystal import CrystalStructure2D


def export_atomgen_csv_zip(
    predictions: Iterable[Tuple[str, CrystalStructure2D, Optional[CrystalStructure2D]]],
    out_zip_path: str | Path,
    csv_filename: Optional[str] = None,
) -> Path:
    """Write predicted crystal structures as POSCAR strings in JARVIS-Leaderboard csv.zip format.

    Args:
        predictions: iterable of (sample_id, predicted_structure, optional_target_structure)
        out_zip_path: destination `.csv.zip` archive path
        csv_filename: internal CSV filename (defaults to out_zip_path stem, e.g. `foo.csv`)
    """
    out_zip_path = Path(out_zip_path)
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_filename is None:
        name = out_zip_path.name
        csv_filename = name[:-4] if name.endswith(".zip") else f"{name}.csv"

    rows = list(predictions)
    include_target = any(t is not None for _, _, t in rows)

    buf = io.StringIO()
    writer = csv.writer(buf)
    if include_target:
        writer.writerow(["id", "target", "prediction"])
    else:
        writer.writerow(["id", "prediction"])

    for sample_id, pred_s, targ_s in rows:
        pred_poscar = pred_s.to_poscar(comment=f"{sample_id} predicted")
        if include_target:
            targ_poscar = targ_s.to_poscar(comment=f"{sample_id} target") if targ_s is not None else ""
            writer.writerow([sample_id, targ_poscar, pred_poscar])
        else:
            writer.writerow([sample_id, pred_poscar])

    with zipfile.ZipFile(out_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_filename, buf.getvalue())

    return out_zip_path

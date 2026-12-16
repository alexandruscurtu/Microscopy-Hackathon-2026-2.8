"""Sanity checks for a predicted structure, using only what is known at test time:
the chemical formula (from the question) and the lattice measured from the image.

  1. elements  - exactly the elements of the formula
  2. ratio     - element counts in the formula's ratio (any whole number of formula units)
  3. cell      - predicted in-plane cell area is close to 1x, 2x, 3x or 4x the measured
                 area (true for 96% of training structures; tolerance set on the fit split)
                 and the area per atom is within the range seen in training (0.8-9.5 A^2)

check_structure() returns a list of failed check names (empty list = passes).
Checks 1 and 2 are exact rules (on validation every flagged prediction was wrong).
Check 3 is only a diagnostic: it also flags 5% of true training answers and mostly
fine predictions, so it is off unless use_cell=True.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import reduce
from math import gcd

import numpy as np

AREA_MULTIPLES = (1, 2, 3, 4)
AREA_TOL = 0.15          # |area_pred / area_measured - k| < AREA_TOL for some k
AREA_PER_ATOM = (0.8, 9.5)  # A^2, ~1st-99th percentile of the fit split


def formula_counts(formula: str) -> Counter:
    c = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        c[el] += int(n) if n else 1
    return c


def _reduced(c: Counter):
    g = reduce(gcd, c.values())
    return {k: v // g for k, v in c.items()}


def inplane_area(a, b, gamma_deg):
    return a * b * np.sin(np.radians(gamma_deg))


def check_structure(s, formula: str, measured: dict | None, use_cell: bool = False) -> list:
    fails = []
    if s is None:
        return ["unreadable"]
    fc, pc = formula_counts(formula), Counter(s.elements)
    if set(fc) != set(pc):
        fails.append("elements")
    elif _reduced(fc) != _reduced(pc):
        fails.append("ratio")
    if not use_cell:
        return fails
    area = inplane_area(s.abc[0], s.abc[1], s.angles[2])
    if area <= 0:
        return fails + ["cell"]
    apa = area / len(s.elements)
    bad_cell = not (AREA_PER_ATOM[0] <= apa <= AREA_PER_ATOM[1])
    if measured:
        am = inplane_area(measured["a"], measured["b"], measured["gamma"])
        q = area / am
        if min(abs(q - k) for k in AREA_MULTIPLES) >= AREA_TOL:
            bad_cell = True
    if bad_cell:
        fails.append("cell")
    return fails

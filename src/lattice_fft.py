"""Pure image-based 2D Bravais lattice extractor (a, b, gamma) from 256x256 STEM images.

Uses zero ground-truth labels (100% valid at test time):
1. Light Gaussian denoising + unbiased zero-padded normalized 2D autocorrelation (ACF)
   and normalized squared-difference structure function D(dy, dx).
2. Sub-pixel 2D quadratic peak refinement on the exact physical scale (12.80 A / 256 px = 0.05 A/px).
3. Lattice-consistent primitive basis selection + 2D Gauss reduction + C2DB obtuse-angle convention
   (gamma in [85, 125] deg when near-hexagonal, else acute/obtuse canonical form).
4. Optional concise text hint formatter for Qwen2.5-VL prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


@dataclass
class LatticeEstimate2D:
    """Estimated visible 2D Bravais lattice from a single STEM image."""

    a_vis: float              # Shorter visible primitive lattice length in Angstroms
    b_vis: float              # Second visible primitive lattice length in Angstroms
    gamma_vis: float          # Angle between v1 and v2 in degrees (C2DB convention: ~90 or ~120)
    v1_A: Tuple[float, float] # Basis vector 1 (dx, dy) in Angstroms
    v2_A: Tuple[float, float] # Basis vector 2 (dx, dy) in Angstroms
    acf_v1: float             # Unbiased normalized ACF at v1
    acf_v2: float             # Unbiased normalized ACF at v2
    confidence: float         # Overall lattice extraction confidence in [0, 1]
    symmetry_hint: str        # 'hexagonal', 'square', 'rectangular', or 'oblique'
    is_valid: bool = True     # False if image is blank/corrupted dark noise

    @property
    def centered_diagonals(self) -> Tuple[float, float, float]:
        """Return (d_short, d_long, angle_deg) of the centered cell spanned by (v1+v2, v1-v2)."""
        u = np.array(self.v1_A, dtype=np.float64)
        v = np.array(self.v2_A, dtype=np.float64)
        dp = u + v
        dm = u - v
        lp = float(np.linalg.norm(dp))
        lm = float(np.linalg.norm(dm))
        if lp < 1e-8 or lm < 1e-8:
            return 0.0, 0.0, 90.0
        cos_a = float(np.clip(np.dot(dp, dm) / (lp * lm), -1.0, 1.0))
        ang = float(np.rad2deg(np.arccos(cos_a)))
        if ang < 88.0:
            ang = 180.0 - ang
        return (lp, lm, ang) if lp <= lm else (lm, lp, ang)

    def format_vlm_hint(self) -> str:
        """Format a compact, consistent physics hint string to append to VLM prompts.

        Includes:
          - primitive visible basis (a_vis, b_vis, gamma_vis)
          - centered/diagonal basis (|v1+v2|, |v1-v2|, angle) — covers centered square (sqrt(2)),
            centered rectangular (c2mm), and orthorhombic/sqrt(3) hexagonal relations
          - 2x supercell lengths (2*a_vis, 2*b_vis)
        """
        if not self.is_valid:
            return "STEM ACF lattice hint: low signal (dark/noisy image)."
        d1, d2, g_diag = self.centered_diagonals
        return (
            f"STEM ACF lattice hint: "
            f"primitive=({self.a_vis:.2f}, {self.b_vis:.2f} A, gamma={self.gamma_vis:.1f} deg, {self.symmetry_hint}); "
            f"centered=({d1:.2f}, {d2:.2f} A, gamma={g_diag:.1f} deg); "
            f"2x=({2.0 * self.a_vis:.2f}, {2.0 * self.b_vis:.2f} A); "
            f"conf={self.confidence:.2f}."
        )


def _unbiased_acf_and_diff(img: np.ndarray, smooth_sigma_px: float = 1.2) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unbiased normalized 2D autocorrelation C(dy, dx) and normalized L2 match S(dy, dx).

    Returns arrays centered at (H-1, W-1) of shape (2*H-1, 2*W-1) where index (H-1+dy, W-1+dx)
    corresponds to lag (dy, dx).
    """
    H, W = img.shape
    x = gaussian_filter(img.astype(np.float64), sigma=smooth_sigma_px)
    x0 = x - x.mean()
    var = float(np.mean(x0 * x0))
    if var < 1e-10:
        out_shape = (2 * H - 1, 2 * W - 1)
        return np.zeros(out_shape), np.zeros(out_shape)

    # Zero-padded FFT correlation (size 2*H x 2*W)
    nH, nW = 2 * H, 2 * W
    F_x = np.fft.rfft2(x0, s=(nH, nW))
    raw_corr = np.fft.irfft2(F_x * np.conj(F_x), s=(nH, nW))

    # Also compute exact local sum-of-squares in overlap window via FFT of x0^2 and mask=1
    ones = np.ones((H, W), dtype=np.float64)
    F_1 = np.fft.rfft2(ones, s=(nH, nW))
    F_x2 = np.fft.rfft2(x0 * x0, s=(nH, nW))
    overlap = np.fft.irfft2(F_1 * np.conj(F_1), s=(nH, nW))
    # sum_{overlap} x0(r)^2 and sum_{overlap} x0(r+lag)^2
    sum_sq_a = np.fft.irfft2(F_x2 * np.conj(F_1), s=(nH, nW))
    sum_sq_b = np.fft.irfft2(F_1 * np.conj(F_x2), s=(nH, nW))

    # Shift zero lag from (0,0) to center (H-1, W-1)
    def _center(arr: np.ndarray) -> np.ndarray:
        s = np.fft.fftshift(arr)
        # For even nH=2H, fftshift puts index 0 at H -> slice [1:2H, 1:2W] puts lag 0 at (H-1, W-1)
        return s[1:, 1:]

    corr_c = _center(raw_corr)
    ov_c = np.maximum(_center(overlap), 1.0)
    sq_a = np.maximum(_center(sum_sq_a), 1e-12)
    sq_b = np.maximum(_center(sum_sq_b), 1e-12)

    # Exact local Pearson correlation in the overlap region (immune to edge energy drop!)
    # Plus subtle mean subtraction approximation -> very accurate for periodic crystals
    local_ncc = corr_c / np.sqrt(sq_a * sq_b)
    # Exact normalized similarity 1 - E[(x(r) - x(r+lag))^2] / (E[x(r)^2] + E[x(r+lag)^2])
    # Notice: this equals 2 * corr / (sq_a + sq_b), penalizing amplitude mismatch AND zero-padded bias!
    sim = (2.0 * corr_c) / (sq_a + sq_b)
    # Suppress tiny unreliable overlaps near the extreme boundary (< 15% of image area)
    min_ov = 0.08 * H * W
    valid_mask = ov_c >= min_ov
    local_ncc = np.where(valid_mask, local_ncc, -1.0)
    sim = np.where(valid_mask, sim, -1.0)
    return local_ncc, sim


def _subpixel_refine_2d(field: np.ndarray, py: int, px: int) -> Tuple[float, float, float]:
    """Fit a 2D quadratic surface to the 3x3 neighborhood around (py, px) for sub-pixel peak."""
    H, W = field.shape
    if py <= 0 or py >= H - 1 or px <= 0 or px >= W - 1:
        return float(py), float(px), float(field[py, px])
    patch = field[py - 1 : py + 2, px - 1 : px + 2]
    # Derivatives on 3x3 grid
    fx = 0.5 * (patch[1, 2] - patch[1, 0])
    fy = 0.5 * (patch[2, 1] - patch[0, 1])
    fxx = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
    fyy = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
    fxy = 0.25 * (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0])
    det = fxx * fyy - fxy * fxy
    if det <= 1e-12 or fxx >= 0.0 or fyy >= 0.0:
        return float(py), float(px), float(patch[1, 1])
    dx = -(fyy * fx - fxy * fy) / det
    dy = -(fxx * fy - fxy * fx) / det
    # Clamp shift to within +/- 0.6 px for stability
    dx = float(np.clip(dx, -0.6, 0.6))
    dy = float(np.clip(dy, -0.6, 0.6))
    val = float(patch[1, 1] + 0.5 * (fx * dx + fy * dy))
    return float(py) + dy, float(px) + dx, val


def _gauss_reduce_2d(v1: np.ndarray, v2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """2D Lagrange-Gauss lattice basis reduction (shortest linearly independent basis)."""
    u = v1.astype(np.float64).copy()
    v = v2.astype(np.float64).copy()
    for _ in range(20):
        if np.dot(u, u) > np.dot(v, v):
            u, v = v, u
        uu = float(np.dot(u, u))
        if uu < 1e-12:
            break
        mu = round(float(np.dot(u, v)) / uu)
        if mu == 0:
            break
        v = v - mu * u
    # Ensure |u| <= |v|
    if np.dot(u, u) > np.dot(v, v):
        u, v = v, u
    return u, v


def _canonicalize_c2db(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Canonicalize reduced 2D basis (u, v) to C2DB angle convention (prefer obtuse ~120 deg over ~60 deg)."""
    a = float(np.linalg.norm(u))
    b = float(np.linalg.norm(v))
    cos_g = float(np.clip(np.dot(u, v) / max(a * b, 1e-12), -1.0, 1.0))
    gamma = float(np.rad2deg(np.arccos(cos_g)))

    # If acute (< 88 deg), flip v -> -v so gamma is in [90, 125] deg (C2DB uses 120 deg for hexagonal!)
    if gamma < 88.0:
        v = -v
        gamma = 180.0 - gamma

    # Keep a <= b (unless nearly equal)
    if a > b:
        u, v = v, u
        a, b = b, a
    return u, v, a, b, gamma


def _classify_symmetry(a: float, b: float, gamma: float) -> str:
    ratio = abs(a - b) / max(a, b, 1e-8)
    if ratio < 0.04 and abs(gamma - 120.0) < 4.5:
        return "hexagonal"
    if ratio < 0.04 and abs(gamma - 90.0) < 3.5:
        return "square"
    if abs(gamma - 90.0) < 3.5:
        return "rectangular"
    return "oblique"


def extract_lattice_from_stem(
    img: np.ndarray,
    fov_A: float = 12.80,
    min_r_A: float = 1.65,
    max_r_A: float = 10.60,
    smooth_sigma_px: float = 1.2,
    peak_tol_below_top: float = 0.075,
) -> LatticeEstimate2D:
    """Extract the visible 2D Bravais lattice (a_vis, b_vis, gamma_vis) purely from a STEM image.

    Args:
        img: 2D array (H, W), uint8 [0..255] or float [0..1]
        fov_A: physical field of view in Angstroms (12.80 A for knc6/microscopygpt-c2db-stem)
        min_r_A: minimum lattice vector length in Angstroms
        max_r_A: maximum lattice vector length in Angstroms
        smooth_sigma_px: Gaussian pre-smoothing sigma in pixels
        peak_tol_below_top: peaks within this margin of the top ACF peak qualify as true
            lattice translations (preferring shortest basis among true lattice translations).
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    H, W = arr.shape
    px_A = fov_A / float(W)

    # Detect blank/corrupted noise-only images
    max_raw = float(arr.max())
    if max_raw <= 1.0:
        is_dark = max_raw < (100.0 / 255.0) or float(arr.std()) < (10.0 / 255.0)
    else:
        is_dark = max_raw < 100.0 or float(arr.std()) < 10.0
    if is_dark:
        return LatticeEstimate2D(
            a_vis=0.0, b_vis=0.0, gamma_vis=90.0,
            v1_A=(0.0, 0.0), v2_A=(0.0, 0.0),
            acf_v1=0.0, acf_v2=0.0, confidence=0.0,
            symmetry_hint="unknown", is_valid=False,
        )

    ncc, sim = _unbiased_acf_and_diff(arr, smooth_sigma_px=smooth_sigma_px)
    cy, cx = H - 1, W - 1

    # Find local maxima in sim (size 9x9 ~ 0.45 A footprint prevents double-detecting same peak)
    local_max = (sim == maximum_filter(sim, size=9)) & (sim > 0.35)
    ys, xs = np.where(local_max)

    # Filter to upper half-plane & valid radius range, refine sub-pixel
    peaks: List[Tuple[float, float, float, float]] = []  # (sim_val, r_A, dx_A, dy_A)
    for py, px in zip(ys, xs):
        dy0 = py - cy
        dx0 = px - cx
        # Upper half-plane (avoid +v / -v duplicates)
        if dy0 < 0 or (dy0 == 0 and dx0 <= 0):
            continue
        ry, rx, val = _subpixel_refine_2d(sim, int(py), int(px))
        dx_A = (rx - cx) * px_A
        dy_A = -(ry - cy) * px_A  # Cartesian y up
        r_A = float(np.hypot(dx_A, dy_A))
        if min_r_A <= r_A <= max_r_A:
            peaks.append((val, r_A, dx_A, dy_A))

    if len(peaks) < 2:
        return LatticeEstimate2D(
            a_vis=0.0, b_vis=0.0, gamma_vis=90.0,
            v1_A=(0.0, 0.0), v2_A=(0.0, 0.0),
            acf_v1=0.0, acf_v2=0.0, confidence=0.0,
            symmetry_hint="unknown", is_valid=False,
        )

    # Helper to look up sim value at any vector (dx_A, dy_A)
    def _lookup_sim(vx: float, vy: float) -> Optional[float]:
        ix = int(round(cx + vx / px_A))
        iy = int(round(cy - vy / px_A))
        if 2 <= iy < sim.shape[0] - 2 and 2 <= ix < sim.shape[1] - 2:
            # Take local max in 5x5 neighborhood (handles tiny cumulative drift at 2*v)
            val = float(sim[iy - 2 : iy + 3, ix - 2 : ix + 3].max())
            return val if val > -0.5 else None
        return None

    # Score each peak using both its direct similarity AND harmonic consistency (2*v if in bounds)
    scored: List[Tuple[float, float, float, float, float]] = []  # (score, sim, r_A, dx_A, dy_A)
    for val, r_A, dx_A, dy_A in peaks:
        s2 = _lookup_sim(2.0 * dx_A, 2.0 * dy_A)
        # If 2*v is inside the reliable overlap window, a true lattice vector has sim(2v) ~ sim(v)
        if s2 is not None and 2.0 * r_A <= 9.2:
            score = 0.70 * val + 0.30 * s2
        else:
            score = val
        scored.append((score, val, r_A, dx_A, dy_A))

    scored.sort(key=lambda t: t[0], reverse=True)
    top_score = scored[0][0]

    # True lattice peaks are within `peak_tol_below_top` of the highest lattice peak
    thresh = max(0.50, top_score - peak_tol_below_top)
    lattice_peaks = [p for p in scored if p[0] >= thresh]

    # Sort true lattice peaks by LENGTH ascending to find shortest primitive basis (v1, v2)
    lattice_peaks.sort(key=lambda t: t[2])

    v1_rec = lattice_peaks[0]
    v1 = np.array([v1_rec[3], v1_rec[4]], dtype=np.float64)

    # Pick shortest linearly independent v2 (sin(angle) >= 0.45 => angle in ~[27, 153] deg)
    # Wait: first check among `lattice_peaks`, then relax threshold slightly if crystal is strongly anisotropic!
    v2_rec = None
    for pool_tol in [peak_tol_below_top, 0.14, 0.25, 0.50]:
        pool = [p for p in scored if p[0] >= max(0.35, top_score - pool_tol)]
        pool.sort(key=lambda t: t[2])
        for cand in pool:
            vc = np.array([cand[3], cand[4]], dtype=np.float64)
            cross = abs(v1[0] * vc[1] - v1[1] * vc[0])
            sin_ang = cross / max(float(np.linalg.norm(v1) * np.linalg.norm(vc)), 1e-12)
            if sin_ang >= 0.45:
                v2_rec = cand
                break
        if v2_rec is not None:
            break

    if v2_rec is None:
        return LatticeEstimate2D(
            a_vis=float(v1_rec[2]), b_vis=float(v1_rec[2]), gamma_vis=90.0,
            v1_A=(float(v1[0]), float(v1[1])), v2_A=(0.0, 0.0),
            acf_v1=float(v1_rec[1]), acf_v2=0.0, confidence=0.1,
            symmetry_hint="unknown", is_valid=False,
        )

    v2 = np.array([v2_rec[3], v2_rec[4]], dtype=np.float64)

    # Verify whether v1 + v2 or v1 - v2 is actually an even shorter valid reduced basis
    u, v = _gauss_reduce_2d(v1, v2)
    u, v, a_vis, b_vis, gamma_vis = _canonicalize_c2db(u, v)

    # Look up refined sub-pixel positions directly at reduced (u, v) for maximum accuracy!
    def _refine_vector(vec: np.ndarray) -> Tuple[np.ndarray, float]:
        vx, vy = float(vec[0]), float(vec[1])
        # Ensure upper half-plane lookup
        sign = 1.0
        if vy < 0 or (abs(vy) < 1e-9 and vx < 0):
            vx, vy = -vx, -vy
            sign = -1.0
        ix = int(round(cx + vx / px_A))
        iy = int(round(cy - vy / px_A))
        if 3 <= iy < sim.shape[0] - 3 and 3 <= ix < sim.shape[1] - 3:
            sub = sim[iy - 3 : iy + 4, ix - 3 : ix + 4]
            ly, lx = np.unravel_index(np.argmax(sub), sub.shape)
            py, px = iy - 3 + int(ly), ix - 3 + int(lx)
            ry, rx, val = _subpixel_refine_2d(sim, py, px)
            return sign * np.array([(rx - cx) * px_A, -(ry - cy) * px_A], dtype=np.float64), val
        return vec, float(_lookup_sim(vec[0], vec[1]) or 0.0)

    u_ref, sim_u = _refine_vector(u)
    v_ref, sim_v = _refine_vector(v)
    u_ref, v_ref, a_vis, b_vis, gamma_vis = _canonicalize_c2db(u_ref, v_ref)

    sym = _classify_symmetry(a_vis, b_vis, gamma_vis)
    conf = float(np.clip(min(sim_u, sim_v), 0.0, 1.0))

    return LatticeEstimate2D(
        a_vis=a_vis,
        b_vis=b_vis,
        gamma_vis=gamma_vis,
        v1_A=(float(u_ref[0]), float(u_ref[1])),
        v2_A=(float(v_ref[0]), float(v_ref[1])),
        acf_v1=float(sim_u),
        acf_v2=float(sim_v),
        confidence=conf,
        symmetry_hint=sym,
        is_valid=True,
    )

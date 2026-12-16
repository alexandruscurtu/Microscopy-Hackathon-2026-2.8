"""Measure in-plane lattice (a, b, gamma) directly from a STEM image.

Method: normalised (non-circular) autocorrelation of the image -> peaks at lattice
translations. Pick the two shortest strong non-collinear peaks, Gauss-reduce them,
then refine both vectors by least squares over every lattice peak in the ACF with
sub-pixel peak positions. Scale: 20 px per A (0.05 A/px).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from common import PX_PER_A

N = 256
P = 2 * N


def _norm_acf(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float64)
    x = ndimage.gaussian_filter(x, 1.0)
    x = (x - x.mean()) / (x.std() + 1e-9)
    F = np.fft.rfft2(x, s=(P, P))
    acf = np.fft.irfft2(F * np.conj(F), s=(P, P))
    ones = np.fft.rfft2(np.ones((N, N)), s=(P, P))
    ov = np.fft.irfft2(ones * np.conj(ones), s=(P, P))
    acf = np.fft.fftshift(acf / np.maximum(ov, 1.0))
    return acf / acf[N, N]


def _subpixel(acf: np.ndarray, y: int, x: int):
    def q(m1, c0, p1):
        d = m1 - 2 * c0 + p1
        return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))
    dy = q(acf[y - 1, x], acf[y, x], acf[y + 1, x])
    dx = q(acf[y, x - 1], acf[y, x], acf[y, x + 1])
    return y + dy, x + dx


def _reduce(v1, v2):
    """Lagrange-Gauss reduction of a 2D basis."""
    for _ in range(50):
        if v1 @ v1 > v2 @ v2:
            v1, v2 = v2, v1
        mu = round((v1 @ v2) / (v1 @ v1))
        if mu == 0:
            break
        v2 = v2 - mu * v1
    if v1 @ v1 > v2 @ v2:
        v1, v2 = v2, v1
    return v1, v2


def measure_lattice(img: np.ndarray, rel_height: float = 0.5, rmin_px: float = 40.0,
                    rmax_px: float = 230.0, refine_iters: int = 2):
    """Return dict(a, b, gamma, quality) in A/deg, or None if no lattice found.

    gamma is reported in [90, 180) (obtuse convention, like 120 for hexagonal)."""
    acf = _norm_acf(img)
    yy, xx = np.mgrid[-N:N, -N:N]
    rr = np.hypot(yy, xx)
    mx = ndimage.maximum_filter(acf, size=7)
    mask = (acf == mx) & (rr >= rmin_px) & (rr <= rmax_px) & (xx >= 0)  # half plane (ACF symmetric)
    pk = np.argwhere(mask)
    if len(pk) < 2:
        return None
    h = acf[pk[:, 0], pk[:, 1]]
    keep = h >= rel_height * h.max()
    pk, h = pk[keep], h[keep]
    vecs = np.array([[x - N, y - N] for y, x in pk], dtype=float)  # (dx, dy)
    order = np.argsort(np.hypot(vecs[:, 0], vecs[:, 1]))
    vecs, h = vecs[order], h[order]
    v1 = vecs[0]
    v2 = None
    for v in vecs[1:]:
        c = abs(v1 @ v) / (np.linalg.norm(v1) * np.linalg.norm(v))
        if c < np.cos(np.radians(25)):
            v2 = v
            break
    if v2 is None:
        # only one strong direction visible: fall back to any non-collinear peak
        return None
    v1, v2 = _reduce(v1, v2)

    # least-squares refinement over all lattice points inside the ACF window
    for _ in range(refine_iters):
        rows, pts, w = [], [], []
        nmax = int(rmax_px / min(np.linalg.norm(v1), np.linalg.norm(v2))) + 1
        for n1 in range(-nmax, nmax + 1):
            for n2 in range(-nmax, nmax + 1):
                if n1 == 0 and n2 == 0:
                    continue
                p = n1 * v1 + n2 * v2
                r = np.hypot(*p)
                if r > rmax_px or p[0] < -0.5:
                    continue
                x0, y0 = int(round(p[0])) + N, int(round(p[1])) + N
                win = acf[y0 - 3:y0 + 4, x0 - 3:x0 + 4]
                if win.shape != (7, 7):
                    continue
                dy, dx = np.unravel_index(np.argmax(win), win.shape)
                y1, x1 = y0 - 3 + dy, x0 - 3 + dx
                if not (1 <= dy <= 5 and 1 <= dx <= 5):
                    continue
                ys, xs = _subpixel(acf, y1, x1)
                wt = max(acf[y1, x1], 0.0) * (N - abs(p[0])) * (N - abs(p[1])) / N ** 2
                rows.append([n1, n2]); pts.append([xs - N, ys - N]); w.append(wt)
        if len(rows) < 2:
            break
        A, B, W = np.array(rows, float), np.array(pts), np.sqrt(np.array(w))[:, None]
        V, *_ = np.linalg.lstsq(A * W, B * W, rcond=None)
        v1, v2 = V[0], V[1]

    a = np.linalg.norm(v1) / PX_PER_A
    b = np.linalg.norm(v2) / PX_PER_A
    g = np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
    if g < 90:
        g = 180 - g
    return {"a": float(a), "b": float(b), "gamma": float(g), "quality": float(h.max()),
            "v1": v1.tolist(), "v2": v2.tolist()}

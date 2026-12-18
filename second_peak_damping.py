"""Competing second-peak detection and confidence damping for zalign.

Keeps zalign v1's two-pass peak positions (f1, f2, local_shift, conf) unchanged
and inspects pass-2 smoothed block profiles `sprof` around the chosen integer
peak `k_best` to detect competing neighbouring-wrap peaks (>= 5 raw 2.4 um
layers away within +-14 layers).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

try:
    from zalign.estimate import FieldParams, _smooth_weighted, block_profiles
except ImportError:

    @dataclass
    class FieldParams:
        block: int = 8
        sigma_xy: float = 1.5
        sigma_z: float = 1.5
        search: int = 16
        refine: int = 6
        sigma_field: float = 6.0
        min_valid: float = 0.9
        max_shift: int = 12

    def block_profiles(volume, block: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean of nonzero voxels per (layer, block)."""
        z, H, W = volume.shape
        h, w = -(-H // block), -(-W // block)
        prof = np.zeros((z, h, w), np.float32)
        nmin = None
        for k in range(z):
            layer = np.asarray(volume[k])
            v = np.zeros((h * block, w * block), np.float32)
            v[:H, :W] = layer
            v = v.reshape(h, block, w, block)
            s = v.sum(axis=(1, 3))
            n = (v > 0).sum(axis=(1, 3))
            prof[k] = np.where(n > 0, s / np.maximum(n, 1), 0.0)
            nmin = n if nmin is None else np.minimum(nmin, n)
        valid = (nmin / float(block * block)).astype(np.float32)
        return prof, valid

    def _smooth_weighted(values: np.ndarray, weights: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        """Normalised weighted Gaussian smoothing that fills gaps."""
        v = np.where(np.isfinite(values), values, 0.0) * weights
        num = gaussian_filter(v, sigma, mode="nearest")
        den = gaussian_filter(weights, sigma, mode="nearest")
        out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
        return out.astype(np.float32), den.astype(np.float32)


def _all_peaks_prom(
    sprof: np.ndarray,
    centre: np.ndarray,
    half: int,
    tau: float | None = None,
    min_prom: float = 0.0,
    neighbor_win: int = 14,
    min_sep: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find best peak pos, its prominence, and strongest competing 2nd peak (>= min_sep layers away)."""
    Z = sprof.shape[0]
    zz = np.arange(Z, dtype=np.float32)[:, None, None]
    lo = np.clip(np.floor(centre - half), 1, Z - 2).astype(np.int64)
    hi = np.clip(np.ceil(centre + half), 1, Z - 2).astype(np.int64)
    inner = sprof[1:-1]
    is_max = (inner > sprof[:-2]) & (inner >= sprof[2:])
    is_max = np.concatenate([np.zeros_like(is_max[:1]), is_max, np.zeros_like(is_max[:1])], axis=0)
    cand = is_max & (zz >= lo[None]) & (zz <= hi[None])

    prom_all = np.zeros_like(sprof, dtype=np.float32)
    for k in range(1, Z - 1):
        if not cand[k].any():
            continue
        k_lo = max(0, k - half)
        k_hi = min(Z - 1, k + half)
        below = sprof[k_lo:k].min(axis=0)
        above = sprof[k + 1 : k_hi + 1].min(axis=0)
        base = np.maximum(below, above)
        prom_all[k] = np.maximum(sprof[k] - base, 0.0)

    valid_cand = cand & (prom_all >= min_prom)
    if tau is None:
        score = np.where(valid_cand, -np.abs(zz - centre[None]), -np.inf)
    else:
        score = np.where(valid_cand, prom_all / (1.0 + ((zz - centre[None]) / tau) ** 2), -np.inf)

    k_best = score.argmax(axis=0)
    found = np.isfinite(score.max(axis=0))
    ii, jj = np.indices(k_best.shape)
    y0 = sprof[np.clip(k_best - 1, 0, Z - 1), ii, jj]
    y1 = sprof[k_best, ii, jj]
    y2 = sprof[np.clip(k_best + 1, 0, Z - 1), ii, jj]
    denom = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(denom) > 1e-6, 0.5 * (y0 - y2) / denom, 0.0)
    pos = np.where(found, k_best + np.clip(off, -0.5, 0.5), np.nan).astype(np.float32)
    prom1 = np.where(found, prom_all[k_best, ii, jj], 0.0).astype(np.float32)

    # Competing 2nd peak: strict local maximum at least `min_sep` layers away within +-neighbor_win
    lo2 = np.clip(k_best - neighbor_win, 1, Z - 2)[None]
    hi2 = np.clip(k_best + neighbor_win, 1, Z - 2)[None]
    far_cand = is_max & (zz >= lo2) & (zz <= hi2) & (np.abs(zz - k_best[None]) >= min_sep)
    prom_2nd = np.where(far_cand, prom_all, 0.0).max(axis=0).astype(np.float32)
    return pos, prom1, prom_2nd


def estimate_damped_field(
    vol: np.ndarray,
    params: FieldParams | None = None,
    neighbor_win: int = 14,
    min_sep: int = 5,
    damp_weight: float = 0.85,
) -> dict[str, np.ndarray]:
    """Compute zalign v1 shift, second-peak damped shift (v2_damp), and confidence maps."""
    p = params or FieldParams()
    Z, H, W = vol.shape
    mid = (Z - 1) / 2.0
    prof, valid = block_profiles(vol, p.block)
    ok = valid >= p.min_valid
    w = ok.astype(np.float32)
    num = gaussian_filter(prof * w[None], (p.sigma_z, p.sigma_xy, p.sigma_xy), mode="nearest")
    den = gaussian_filter(w, p.sigma_xy, mode="nearest")
    sprof = np.where(den[None] > 1e-3, num / np.maximum(den[None], 1e-3), 0.0)
    centre = np.full(ok.shape, mid, dtype=np.float32)

    # Pass 1 & Pass 2 identical to zalign v1
    pos1, prom1, _ = _all_peaks_prom(sprof, centre, p.search, tau=None, min_prom=0.0)
    w1 = np.where(ok & np.isfinite(pos1), prom1, 0.0).astype(np.float32)
    f1, _ = _smooth_weighted(pos1, w1, p.sigma_field)
    f1 = np.where(np.isfinite(f1), f1, mid)

    pos2, prom_1st_b, prom_2nd_b = _all_peaks_prom(
        sprof,
        f1,
        p.refine,
        tau=None,
        min_prom=0.0,
        neighbor_win=neighbor_win,
        min_sep=min_sep,
    )
    w2 = np.where(ok & np.isfinite(pos2), prom_1st_b, 0.0).astype(np.float32)
    f2, den2 = _smooth_weighted(pos2, w2, p.sigma_field / 2)
    f2 = np.where(np.isfinite(f2), f2, f1)

    sh_b = np.clip(f2 - mid, -p.max_shift, p.max_shift).astype(np.float32)
    med = float(np.median(sh_b[ok])) if ok.any() else 0.0
    local_b = sh_b - med

    scale = float(np.percentile(den2[ok], 90)) if ok.any() else 1.0
    conf_b = np.clip(den2 / max(scale, 1e-6), 0.0, 1.0).astype(np.float32) * ok
    ambig_b = np.clip(prom_2nd_b / np.maximum(prom_1st_b, 1e-3), 0.0, 1.0)
    sconf_b = (conf_b * (1.0 - damp_weight * ambig_b)).astype(np.float32)

    fy, fx = H / local_b.shape[0], W / local_b.shape[1]

    def up(arr: np.ndarray) -> np.ndarray:
        return zoom(arr, (fy, fx), order=1)[:H, :W].astype(np.float32)

    shift_v1 = up(local_b)
    conf_v1 = up(conf_b)
    sconf_v1 = up(sconf_b)
    shift_damped = (shift_v1 * sconf_v1).astype(np.float32)
    return {
        "shift_v1": shift_v1,
        "shift_damped": shift_damped,
        "conf_v1": conf_v1,
        "sconf_v1": sconf_v1,
        "prom_1st": up(prom_1st_b),
        "prom_2nd": up(prom_2nd_b),
    }


def spatial_both_blend(
    pred_official: np.ndarray,
    pred_damped: np.ndarray,
    local_shift_v1: np.ndarray,
    sconf_v1: np.ndarray,
) -> np.ndarray:
    """Confidence- and shift-magnitude-gated blend requiring zero extra inference over official+zalign."""
    alpha = 0.5 * sconf_v1 * np.clip(np.abs(local_shift_v1) / 3.0, 0.0, 1.0)
    return ((1.0 - alpha) * pred_official + alpha * pred_damped).astype(np.float32)

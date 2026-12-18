"""Score all cached predictions on the 5 unseen segments across directions, arms,
ensembles (both, D3o, D3z, D6), PR #1867 label-free direction keep-rule, and
64x64 spatial block-bootstrap 95% CIs.
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

LAB_ROOT = Path(os.environ.get("ZALIGN_LAB_ROOT", "./lab_workspace")).resolve()

import numpy as np
import tifffile

ZROOT = LAB_ROOT / "zalign"
DATA = LAB_ROOT / "data" / "heldout_new"
RUNS = LAB_ROOT / "runs_new"
OUT_JSON = LAB_ROOT / "results_new_segments.json"

sys.path.insert(0, str(ZROOT))
from experiments.eval_heldout import auc_ap  # noqa: E402

CKPTS_ALL = ["seed42_75k", "seed43_75k", "seed42_50k", "seed43_50k"]
CKPTS_75K = {"seed42_75k", "seed43_75k"}


def load_pred_masked(path: Path, roi: list[int], eval_mask: np.ndarray) -> np.ndarray:
    """Read ROI TIFF and return float32 [0..255] values inside eval_mask."""
    p = tifffile.imread(str(path))
    if p.ndim == 3:
        p = p[0]
    y0, y1, x0, x1 = roi
    sub_mask = eval_mask[y0:y1, x0:x1]
    if p.shape != sub_mask.shape:
        raise ValueError(f"{path}: shape {p.shape} != {sub_mask.shape}")
    return p[sub_mask].astype(np.float32)


def load_pred_full_roi(path: Path) -> np.ndarray:
    p = tifffile.imread(str(path))
    if p.ndim == 3:
        p = p[0]
    return p.astype(np.float32)


def separation_score(vals_u8: np.ndarray) -> float:
    """PR #1867 label-free direction keep-rule: mean(p | p > 0.5) - mean(p | p <= 0.5)."""
    p = vals_u8 / 255.0
    hi = p > 0.5
    lo = ~hi
    if hi.any() and lo.any():
        return float(p[hi].mean() - p[lo].mean())
    return float(np.abs(p - 0.5).mean())


def block_bootstrap_ci(
    ink_roi: np.ndarray,
    mask_roi: np.ndarray,
    scores_by_arm: dict[str, np.ndarray],
    baseline_arm: str = "official",
    block: int = 64,
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, dict[str, list[float]]]:
    """64x64 spatial block bootstrap 95% CIs for absolute AUC and delta vs baseline."""
    h, w = mask_roi.shape
    blocks = []
    for by in range(0, h, block):
        for bx in range(0, w, block):
            m = mask_roi[by : min(h, by + block), bx : min(w, bx + block)]
            if not m.any():
                continue
            y_b = ink_roi[by : min(h, by + block), bx : min(w, bx + block)][m]
            b_dict = {"y": y_b}
            for arm, arr in scores_by_arm.items():
                b_dict[arm] = arr[by : min(h, by + block), bx : min(w, bx + block)][m]
            blocks.append(b_dict)

    n_blk = len(blocks)
    rng = np.random.default_rng(seed)
    abs_samples = {arm: [] for arm in scores_by_arm}
    delta_samples = {arm: [] for arm in scores_by_arm if arm != baseline_arm}

    # Pre-bin scores into uint8 histogram (256 bins) per block for fast exact bootstrap AUC!
    pos_hists = {}
    neg_hists = {}
    for arm in scores_by_arm:
        ph = np.zeros((n_blk, 256), dtype=np.int64)
        nh = np.zeros((n_blk, 256), dtype=np.int64)
        for i, b in enumerate(blocks):
            q = np.clip(np.rint(b[arm]), 0, 255).astype(np.int64)
            y = b["y"]
            if y.any():
                ph[i] = np.bincount(q[y], minlength=256)
            if (~y).any():
                nh[i] = np.bincount(q[~y], minlength=256)
        pos_hists[arm] = ph
        neg_hists[arm] = nh

    def auc_from_hist(p_h: np.ndarray, n_h: np.ndarray) -> float:
        n_pos = int(p_h.sum())
        n_neg = int(n_h.sum())
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        # Exact Mann-Whitney AUC from 256-bin counts with tie mid-ranks
        cum_neg_below = np.cumsum(n_h) - n_h
        wins = (p_h * (cum_neg_below + 0.5 * n_h)).sum()
        return float(wins / (n_pos * n_neg))

    for _ in range(n_boot):
        idx = rng.integers(0, n_blk, size=n_blk)
        base_auc = None
        boot_aucs = {}
        for arm in scores_by_arm:
            a = auc_from_hist(pos_hists[arm][idx].sum(axis=0), neg_hists[arm][idx].sum(axis=0))
            boot_aucs[arm] = a
            abs_samples[arm].append(a)
        base_auc = boot_aucs.get(baseline_arm, float("nan"))
        for arm in delta_samples:
            delta_samples[arm].append(boot_aucs[arm] - base_auc)

    out = {"abs_ci95": {}, "delta_ci95": {}}
    for arm, vals in abs_samples.items():
        v = np.array(vals, dtype=np.float64)
        out["abs_ci95"][arm] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    for arm, vals in delta_samples.items():
        v = np.array(vals, dtype=np.float64)
        out["delta_ci95"][arm] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return out


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    results = {"segments": {}, "diagnostics": {}}

    for seg_name, info in manifest.items():
        seg_dir = DATA / seg_name
        out_dir = RUNS / seg_name
        roi = json.loads((out_dir / "roi.json").read_text())["roi"]
        diag = json.loads((out_dir / "sheet_diagnostics.json").read_text())
        results["diagnostics"][seg_name] = diag

        ink = np.load(seg_dir / "ink.npy")
        eval_mask = np.load(seg_dir / "eval_mask.npy")
        y0, y1, x0, x1 = roi
        ink_roi = ink[y0:y1, x0:x1]
        mask_roi = eval_mask[y0:y1, x0:x1]
        y_true = ink_roi[mask_roi]

        seg_res = {}
        for ck in CKPTS_ALL:
            seg_res[ck] = {"forward": {}, "reverse": {}, "kept": {}, "fwd_rev_mean": {}}
            roi_preds = {"forward": {}, "reverse": {}}

            base_variants = ["official", "zalign", "zalign_cal"]
            extra_variants = ["const_-4", "const_+4", "zalign_-4", "zalign_+4"] if ck in CKPTS_75K else []
            for d in ("forward", "reverse"):
                for v in base_variants + extra_variants:
                    p = load_pred_full_roi(out_dir / f"pred_{v}_{ck}_{d}.tif")
                    roi_preds[d][v] = p

                # Derived ensembles in this direction
                roi_preds[d]["both"] = 0.5 * (roi_preds[d]["official"] + roi_preds[d]["zalign"])
                roi_preds[d]["both_cal"] = 0.5 * (roi_preds[d]["official"] + roi_preds[d]["zalign_cal"])
                if ck in CKPTS_75K:
                    roi_preds[d]["D3o"] = (roi_preds[d]["const_-4"] + roi_preds[d]["official"] + roi_preds[d]["const_+4"]) / 3.0
                    roi_preds[d]["D3z"] = (roi_preds[d]["zalign_-4"] + roi_preds[d]["zalign"] + roi_preds[d]["zalign_+4"]) / 3.0
                    roi_preds[d]["D6"] = (
                        roi_preds[d]["const_-4"] + roi_preds[d]["official"] + roi_preds[d]["const_+4"]
                        + roi_preds[d]["zalign_-4"] + roi_preds[d]["zalign"] + roi_preds[d]["zalign_+4"]
                    ) / 6.0

                for arm, arr in roi_preds[d].items():
                    if arm in extra_variants:
                        continue
                    vals = arr[mask_roi]
                    auc, ap = auc_ap(vals, y_true)
                    sep = separation_score(vals)
                    seg_res[ck][d][arm] = {"auc": auc, "ap": ap, "sep": sep}

            # Label-free kept direction & fwd+rev mean per arm
            arms_to_eval = [a for a in roi_preds["forward"] if a not in extra_variants]
            kept_roi_arrays = {}
            for arm in arms_to_eval:
                sep_f = seg_res[ck]["forward"][arm]["sep"]
                sep_r = seg_res[ck]["reverse"][arm]["sep"]
                kept_d = "reverse" if sep_r > sep_f else "forward"
                kept_roi_arrays[arm] = roi_preds[kept_d][arm]
                seg_res[ck]["kept"][arm] = {
                    "kept_dir": kept_d,
                    "auc": seg_res[ck][kept_d][arm]["auc"],
                    "ap": seg_res[ck][kept_d][arm]["ap"],
                    "oracle_best_dir": "reverse" if seg_res[ck]["reverse"][arm]["auc"] > seg_res[ck]["forward"][arm]["auc"] else "forward",
                    "oracle_best_auc": max(seg_res[ck]["forward"][arm]["auc"], seg_res[ck]["reverse"][arm]["auc"]),
                }
                fr_arr = 0.5 * (roi_preds["forward"][arm] + roi_preds["reverse"][arm])
                auc_fr, ap_fr = auc_ap(fr_arr[mask_roi], y_true)
                seg_res[ck]["fwd_rev_mean"][arm] = {"auc": auc_fr, "ap": ap_fr}

            # Block bootstrap CIs on the kept-direction arrays for 75k checkpoints
            if ck in CKPTS_75K:
                seg_res[ck]["kept_bootstrap"] = block_bootstrap_ci(
                    ink_roi, mask_roi, kept_roi_arrays, baseline_arm="official"
                )

            o_k = seg_res[ck]["kept"]["official"]
            z_k = seg_res[ck]["kept"]["zalign"]
            b_k = seg_res[ck]["kept"]["both"]
            zc_k = seg_res[ck]["kept"]["zalign_cal"]
            extra_str = ""
            if ck in CKPTS_75K:
                d3o = seg_res[ck]["kept"]["D3o"]["auc"]
                d6 = seg_res[ck]["kept"]["D6"]["auc"]
                extra_str = f"  D3o={d3o:.4f} D6={d6:.4f} ({d6 - o_k['auc']:+.4f})"
            print(
                f"{seg_name:16s} {ck:10s} | kept({o_k['kept_dir'][0]}/{z_k['kept_dir'][0]}) "
                f"off={o_k['auc']:.4f} zalign={z_k['auc']:.4f} ({z_k['auc']-o_k['auc']:+.4f}) "
                f"zcal={zc_k['auc']:.4f} both={b_k['auc']:.4f} ({b_k['auc']-o_k['auc']:+.4f}){extra_str}",
                flush=True,
            )

        results["segments"][seg_name] = seg_res

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print("\nSaved full results to", OUT_JSON)


if __name__ == "__main__":
    main()

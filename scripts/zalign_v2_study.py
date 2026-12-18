"""Stage B: Full 14-checkpoint baseline parity + preregistered Tuning/Frozen-Test zalign v2 study.

Strict Tuning/Test separation:
  Tuning Split (3 segments): pherc0814-46527 (14 ckpts), pherc0139-w016 (14 ckpts), pherc0841-ag144 (4 ckpts)
  Frozen Test Split (5 segments): pherc1667-w029 (14 ckpts), pherc0009b-ag487 (4), pherc0500p2-seg1 (4),
                                  pherc0841-ag174 (4), pherc0841-w00 (4)
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import replace
import os
from pathlib import Path

LAB_ROOT = Path(os.environ.get("ZALIGN_LAB_ROOT", "./lab_workspace")).resolve()

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, median_filter, zoom

ZROOT = LAB_ROOT / "zalign"
DATA_NEW = LAB_ROOT / "data" / "heldout_new"
RUNS_NEW = LAB_ROOT / "runs_new"
RUNS_V2 = LAB_ROOT / "runs_v2"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ZROOT))

from fast_io import ensure_level3_pyramid  # noqa: E402
from experiments.eval_heldout import auc_ap, bbox, load_case  # noqa: E402
from zalign.estimate import FieldParams, block_profiles, _smooth_weighted  # noqa: E402
from zalign.io import open_level, write_input_zarr  # noqa: E402
from zalign.resample import pool_21  # noqa: E402
from vesuvius.ink_detection.inference.infer import (  # noqa: E402
    configure_model,
    infer_single_zarr,
    normalize_inference_paths,
    parse_args,
)
from vesuvius.ink_detection.inference.inference_runtime import prepare_model_for_inference  # noqa: E402

STEPS_14 = ["010000", "020000", "030000", "040000", "050000", "060000", "075000"]
CKPTS_14 = [(f"{s}_{st}", ZROOT / "data" / "ckpt" / s / f"step-{st}.pth") for s in ("seed42", "seed43") for st in STEPS_14]
CKPTS_4 = [(f"{s}_{st}", ZROOT / "data" / "ckpt" / s / f"step-{st}.pth") for s in ("seed42", "seed43") for st in ("050000", "075000")]

TUNING_SEGS = ["pherc0814-46527", "pherc0139-w016", "pherc0841-ag144"]
TEST_SEGS = ["pherc1667-w029", "pherc0009b-ag487", "pherc0500p2-seg1", "pherc0841-ag174", "pherc0841-w00"]


def _all_peaks_prom(sprof: np.ndarray, centre: np.ndarray, half: int, tau: float | None, min_prom: float = 0.0):
    """Peak finder returning best peak pos, its prominence, and strongest competing 2nd peak (>=5 layers away)."""
    Z = sprof.shape[0]
    zz = np.arange(Z, dtype=np.float32)[:, None, None]
    lo = np.clip(np.floor(centre - half), 1, Z - 2).astype(np.int64)
    hi = np.clip(np.ceil(centre + half), 1, Z - 2).astype(np.int64)
    inner = sprof[1:-1]
    is_max = (inner > sprof[:-2]) & (inner >= sprof[2:])
    is_max = np.concatenate([np.zeros_like(is_max[:1]), is_max, np.zeros_like(is_max[:1])], axis=0)
    cand = is_max & (zz >= lo[None]) & (zz <= hi[None])

    # Compute local prominence for all candidates
    # Fast vectorized prominence within +-half
    prof_pad = sprof
    # For each candidate z, approximate base using window min below and above
    prom_all = np.zeros_like(sprof)
    for k in range(1, Z - 1):
        if not cand[k].any():
            continue
        k_lo = max(0, k - half)
        k_hi = min(Z - 1, k + half)
        below = prof_pad[k_lo:k].min(axis=0)
        above = prof_pad[k + 1 : k_hi + 1].min(axis=0)
        base = np.maximum(below, above)
        prom_all[k] = np.maximum(prof_pad[k] - base, 0.0)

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

    # Competing 2nd peak at least 5 raw layers away within +-14 layers
    lo2 = np.clip(k_best - 14, 1, Z - 2)[None]
    hi2 = np.clip(k_best + 14, 1, Z - 2)[None]
    far_cand = is_max & (zz >= lo2) & (zz <= hi2) & (np.abs(zz - k_best[None]) >= 5)
    prom_2nd = np.where(far_cand, prom_all, 0.0).max(axis=0).astype(np.float32)
    return pos, prom1, prom_2nd


def estimate_v2_fields(vol: np.ndarray, p: FieldParams | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute v1, v2_prom, v2_damp, and v2_full local shifts and single-sheet confidence."""
    p = p or FieldParams()
    Z, H, W = vol.shape
    mid = (Z - 1) / 2.0
    prof, valid = block_profiles(vol, p.block)
    ok = valid >= p.min_valid
    w = ok.astype(np.float32)
    num = gaussian_filter(prof * w[None], (p.sigma_z, p.sigma_xy, p.sigma_xy), mode="nearest")
    den = gaussian_filter(w, p.sigma_xy, mode="nearest")
    sprof = np.where(den[None] > 1e-3, num / np.maximum(den[None], 1e-3), 0.0)
    centre = np.full(ok.shape, mid, dtype=np.float32)

    # 1. v1 exact field
    pos1_v1, prom1_v1, _ = _all_peaks_prom(sprof, centre, p.search, tau=None, min_prom=0.0)
    w1_v1 = np.where(ok & np.isfinite(pos1_v1), prom1_v1, 0.0).astype(np.float32)
    f1_v1, _ = _smooth_weighted(pos1_v1, w1_v1, p.sigma_field)
    f1_v1 = np.where(np.isfinite(f1_v1), f1_v1, mid)
    pos2_v1, prom2_v1, prom2nd_v1 = _all_peaks_prom(sprof, f1_v1, p.refine, tau=None, min_prom=0.0)
    w2_v1 = np.where(ok & np.isfinite(pos2_v1), prom2_v1, 0.0).astype(np.float32)
    f2_v1, den2_v1 = _smooth_weighted(pos2_v1, w2_v1, p.sigma_field / 2)
    f2_v1 = np.where(np.isfinite(f2_v1), f2_v1, f1_v1)
    sh_v1_b = np.clip(f2_v1 - mid, -p.max_shift, p.max_shift).astype(np.float32)
    med_v1 = float(np.median(sh_v1_b[ok])) if ok.any() else 0.0
    local_v1_b = sh_v1_b - med_v1

    scale_v1 = float(np.percentile(den2_v1[ok], 90)) if ok.any() else 1.0
    conf_v1_b = np.clip(den2_v1 / max(scale_v1, 1e-6), 0, 1).astype(np.float32) * ok
    ambig_v1_b = np.clip(prom2nd_v1 / np.maximum(prom2_v1, 1e-3), 0.0, 1.0)
    sconf_v1_b = conf_v1_b * (1.0 - 0.85 * ambig_v1_b)

    # 2. v2 prominence-weighted + 3x3 median outlier filter
    pos1_v2, prom1_v2, _ = _all_peaks_prom(sprof, centre, p.search, tau=8.0, min_prom=1.5)
    pos1_fill = np.where(np.isfinite(pos1_v2), pos1_v2, mid)
    pos1_med = np.where(np.isfinite(pos1_v2), median_filter(pos1_fill, size=3, mode="nearest"), np.nan)
    w1_v2 = np.where(ok & np.isfinite(pos1_med), prom1_v2, 0.0).astype(np.float32)
    f1_v2, _ = _smooth_weighted(pos1_med, w1_v2, p.sigma_field)
    f1_v2 = np.where(np.isfinite(f1_v2), f1_v2, mid)

    pos2_v2, prom2_v2, prom2nd_v2 = _all_peaks_prom(sprof, f1_v2, p.refine, tau=4.0, min_prom=1.0)
    pos2_fill = np.where(np.isfinite(pos2_v2), pos2_v2, f1_v2)
    pos2_med = np.where(np.isfinite(pos2_v2), median_filter(pos2_fill, size=3, mode="nearest"), np.nan)
    w2_v2 = np.where(ok & np.isfinite(pos2_med), prom2_v2, 0.0).astype(np.float32)
    f2_v2, den2_v2 = _smooth_weighted(pos2_med, w2_v2, p.sigma_field / 2)
    f2_v2 = np.where(np.isfinite(f2_v2), f2_v2, f1_v2)
    sh_v2_b = np.clip(f2_v2 - mid, -p.max_shift, p.max_shift).astype(np.float32)
    med_v2 = float(np.median(sh_v2_b[ok])) if ok.any() else 0.0
    local_v2_b = sh_v2_b - med_v2

    scale_v2 = float(np.percentile(den2_v2[ok], 90)) if ok.any() else 1.0
    conf_v2_b = np.clip(den2_v2 / max(scale_v2, 1e-6), 0, 1).astype(np.float32) * ok
    ambig_v2_b = np.clip(prom2nd_v2 / np.maximum(prom2_v2, 1e-3), 0.0, 1.0)
    sconf_v2_b = conf_v2_b * (1.0 - 0.85 * ambig_v2_b)

    fy, fx = H / sh_v1_b.shape[0], W / sh_v1_b.shape[1]
    def up(arr):
        return zoom(arr, (fy, fx), order=1)[:H, :W].astype(np.float32)

    sh_v1 = up(local_v1_b)
    sconf_v1 = up(sconf_v1_b)
    sh_v2 = up(local_v2_b)
    sconf_v2 = up(sconf_v2_b)

    return {
        "zalign": (sh_v1, sconf_v1),
        "v2_prom": (sh_v2, sconf_v2),
        "v2_damp": ((sh_v1 * sconf_v1).astype(np.float32), sconf_v1),
        "v2_full": ((sh_v2 * sconf_v2).astype(np.float32), sconf_v2),
    }


def load_segment_data(seg: str):
    """Return (vol_zyx, ink_crop, eval_crop, roi, ckpts_list, out_dir)."""
    out_dir = RUNS_V2 / seg
    out_dir.mkdir(parents=True, exist_ok=True)
    if seg in ("pherc0814-46527", "pherc0139-w016", "pherc1667-w029"):
        ink, eval_mask, win = load_case(seg)
        roi = bbox(eval_mask)
        sv_path = ZROOT / "data" / "sv" / f"{seg}.zarr"
        ckpts = CKPTS_14
        def get_vol():
            src = open_level(str(sv_path), "2")
            return np.asarray(src[:, win[0]:win[1], win[2]:win[3]])
    else:
        info = json.loads((DATA_NEW / "manifest.json").read_text())[seg]
        win = info["win"]
        ink = np.load(DATA_NEW / seg / "ink.npy")
        eval_mask = np.load(DATA_NEW / seg / "eval_mask.npy")
        roi = tuple(json.loads((RUNS_NEW / seg / "roi.json").read_text())["roi"])
        sv_path = DATA_NEW / seg / "sv.zarr"
        ckpts = CKPTS_4
        def get_vol():
            src = open_level(str(sv_path), "2")
            return np.asarray(src[:, win[0]:win[1], win[2]:win[3]])
    return get_vol, ink, eval_mask, roi, ckpts, out_dir


def ensure_inputs(seg: str, variants_to_build: list[str]) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], list, Path]:
    get_vol, ink, eval_mask, roi, ckpts, out_dir = load_segment_data(seg)
    need = [v for v in variants_to_build if not (out_dir / f"{v}.zarr").exists()]
    if need or not (out_dir / "sconf_v2.npy").exists():
        vol = get_vol()
        fields = estimate_v2_fields(vol)
        np.save(out_dir / "sconf_v1.npy", fields["zalign"][1])
        np.save(out_dir / "shift_v1.npy", fields["zalign"][0])
        np.save(out_dir / "sconf_v2.npy", fields["v2_full"][1])
        np.save(out_dir / "shift_v2.npy", fields["v2_full"][0])
        for v in need:
            if v == "official":
                data = pool_21(vol)
            elif v in fields:
                data = pool_21(vol, fields[v][0])
            elif v == "const_-4":
                data = pool_21(vol, np.full(vol.shape[1:], -4.0, np.float32))
            elif v == "const_+4":
                data = pool_21(vol, np.full(vol.shape[1:], +4.0, np.float32))
            elif v.endswith("_-4") or v.endswith("_+4"):
                base_v, off_s = v.rsplit("_", 1)
                data = pool_21(vol, (fields[base_v][0] + float(off_s)).astype(np.float32))
            else:
                raise ValueError(v)
            zp = out_dir / f"{v}.zarr"
            write_input_zarr(zp, data, {"format": "level2-zmean4-21slice-v1", "variant": v})
            ensure_level3_pyramid(zp)
            print(f"  [{seg}] wrote {v}.zarr {data.shape}", flush=True)
        del vol
    return ink, eval_mask, roi, ckpts, out_dir


class ModelCache:
    def __init__(self):
        self.cache = {}

    def get(self, ck_label: str, ck_path: Path, sample_zarr: Path, sample_out: Path):
        if ck_label not in self.cache:
            args = normalize_inference_paths(parse_args([
                str(sample_zarr), str(ck_path), str(sample_out),
                "--no-compile", "--device", "cuda", "--amp-dtype", "default",
                "--batch-size", "32", "--loader-threads", "4", "--num-workers", "0",
                "--layer-start", "2", "--layer-end", "19",
            ]))
            cfg = configure_model(args)
            prep, dev = prepare_model_for_inference(
                cfg.model, gpu_ids=args.gpu_ids, device_type=args.device,
                compile_model=False, compile_mode=args.compile_mode
            )
            self.cache[ck_label] = (replace(cfg, model=prep), dev)
        return self.cache[ck_label]


def run_cached_infer(mcache: ModelCache, out_dir: Path, roi: tuple[int, int, int, int],
                     variant: str, ck_label: str, ck_path: Path) -> np.ndarray:
    pred_path = out_dir / f"pred_{variant}_{ck_label}.tif"
    if not pred_path.exists():
        inp = out_dir / f"{variant}.zarr"
        ensure_level3_pyramid(inp)
        cfg, dev = mcache.get(ck_label, ck_path, inp, pred_path)
        args = normalize_inference_paths(parse_args([
            str(inp), str(ck_path), str(pred_path),
            "--roi", *map(str, roi),
            "--no-compile", "--device", "cuda", "--amp-dtype", "default",
            "--batch-size", "32", "--loader-threads", "4", "--num-workers", "0",
            "--layer-start", "2", "--layer-end", "19",
        ]))
        infer_single_zarr(args=args, input_zarr=inp, configured_model=cfg, device=dev, output_tiff=pred_path)
    arr = tifffile.imread(str(pred_path))
    if arr.ndim == 3:
        arr = arr[0]
    return arr.astype(np.float32)


def main() -> None:
    mcache = ModelCache()
    results = {"tuning": {}, "test": {}, "preregistered": {}}

    # --- STEP B.1 & B.2: TUNING SPLIT ONLY ---
    tuning_variants = ["official", "zalign", "v2_prom", "v2_damp", "v2_full"]
    print("=== TUNING SPLIT (3 segments) ===", flush=True)
    for seg in TUNING_SEGS:
        ink, eval_mask, roi, ckpts, out_dir = ensure_inputs(seg, tuning_variants)
        y0, y1, x0, x1 = roi
        m_roi = eval_mask[y0:y1, x0:x1]
        y_true = ink[y0:y1, x0:x1][m_roi]
        sconf = np.load(out_dir / "sconf_v2.npy")[y0:y1, x0:x1]
        sh_v2 = np.load(out_dir / "shift_v2.npy")[y0:y1, x0:x1]

        seg_scores = {}
        for ck_label, ck_path in ckpts:
            preds = {v: run_cached_infer(mcache, out_dir, roi, v, ck_label, ck_path) for v in tuning_variants}
            preds["both_v1"] = 0.5 * (preds["official"] + preds["zalign"])
            seg_scores[ck_label] = {}
            for arm, arr in preds.items():
                auc, ap = auc_ap(arr[m_roi], y_true)
                seg_scores[ck_label][arm] = {"auc": auc, "ap": ap}
        results["tuning"][seg] = seg_scores

    # Evaluate candidates strictly on Tuning Split
    cand_stats = {}
    for cand in ["zalign", "v2_prom", "v2_damp", "v2_full"]:
        deltas = []
        for seg in TUNING_SEGS:
            for ck, sc in results["tuning"][seg].items():
                deltas.append(sc[cand]["auc"] - sc["official"]["auc"])
        cand_stats[cand] = {
            "mean_delta": statistics.mean(deltas),
            "wins": sum(d > 0 for d in deltas),
            "n": len(deltas),
            "worst_delta": min(deltas),
        }
        print(f"Tuning {cand:10s}: mean_d={cand_stats[cand]['mean_delta']:+.4f} "
              f"wins={cand_stats[cand]['wins']}/{cand_stats[cand]['n']} worst={cand_stats[cand]['worst_delta']:+.4f}", flush=True)

    # Pick single best v2 input by mean_delta + 0.5*worst_delta balance (tiebreak simplicity)
    v2_cands = ["v2_prom", "v2_damp", "v2_full"]
    best_v2 = max(v2_cands, key=lambda c: cand_stats[c]["mean_delta"] + 0.25 * cand_stats[c]["worst_delta"])

    # Also test spatial_both on tuning using best_v2
    sb_deltas = []
    for seg in TUNING_SEGS:
        ink, eval_mask, roi, ckpts, out_dir = ensure_inputs(seg, [])
        y0, y1, x0, x1 = roi
        m_roi = eval_mask[y0:y1, x0:x1]
        y_true = ink[y0:y1, x0:x1][m_roi]
        sconf = np.load(out_dir / ("sconf_v1.npy" if best_v2 == "v2_damp" else "sconf_v2.npy"))[y0:y1, x0:x1]
        sh = np.load(out_dir / ("shift_v1.npy" if best_v2 == "v2_damp" else "shift_v2.npy"))[y0:y1, x0:x1]
        alpha = 0.5 * sconf * np.clip(np.abs(sh) / 3.0, 0.0, 1.0)
        for ck_label, ck_path in ckpts:
            p_off = run_cached_infer(mcache, out_dir, roi, "official", ck_label, ck_path)
            p_v2 = run_cached_infer(mcache, out_dir, roi, best_v2, ck_label, ck_path)
            p_both_v2 = 0.5 * (p_off + p_v2)
            p_sb = (1.0 - alpha) * p_off + alpha * p_v2
            results["tuning"][seg][ck_label]["both_v2"] = dict(zip(("auc", "ap"), auc_ap(p_both_v2[m_roi], y_true)))
            results["tuning"][seg][ck_label]["spatial_both_v2"] = dict(zip(("auc", "ap"), auc_ap(p_sb[m_roi], y_true)))
            sb_deltas.append(results["tuning"][seg][ck_label]["spatial_both_v2"]["auc"] - results["tuning"][seg][ck_label]["official"]["auc"])

    prereg = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tuning_stats": cand_stats,
        "locked_best_v2": best_v2,
        "spatial_both_v2_tuning_mean_delta": statistics.mean(sb_deltas),
    }
    (LAB_ROOT / "v2_preregistered_choice.json").write_text(json.dumps(prereg, indent=2))
    results["preregistered"] = prereg
    print(f"\n>>> LOCKED PREREGISTERED WINNER: {best_v2} (saved v2_preregistered_choice.json) <<<\n", flush=True)

    # --- STEP B.4: FROZEN HELD-OUT TEST SPLIT (5 segments) ---
    print(f"=== FROZEN HELD-OUT TEST SPLIT (5 segments, testing {best_v2}) ===", flush=True)
    test_base_vars = ["official", "zalign", best_v2]
    test_depth_vars = ["const_-4", "const_+4", f"{best_v2}_-4", f"{best_v2}_+4"]
    for seg in TEST_SEGS:
        ink, eval_mask, roi, ckpts, out_dir = ensure_inputs(seg, test_base_vars + test_depth_vars)
        y0, y1, x0, x1 = roi
        m_roi = eval_mask[y0:y1, x0:x1]
        y_true = ink[y0:y1, x0:x1][m_roi]
        sconf = np.load(out_dir / ("sconf_v1.npy" if best_v2 == "v2_damp" else "sconf_v2.npy"))[y0:y1, x0:x1]
        sh = np.load(out_dir / ("shift_v1.npy" if best_v2 == "v2_damp" else "shift_v2.npy"))[y0:y1, x0:x1]
        alpha = 0.5 * sconf * np.clip(np.abs(sh) / 3.0, 0.0, 1.0)

        seg_scores = {}
        for ck_label, ck_path in ckpts:
            preds = {v: run_cached_infer(mcache, out_dir, roi, v, ck_label, ck_path) for v in test_base_vars}
            preds["both_v1"] = 0.5 * (preds["official"] + preds["zalign"])
            preds["both_v2"] = 0.5 * (preds["official"] + preds[best_v2])
            preds["spatial_both_v2"] = (1.0 - alpha) * preds["official"] + alpha * preds[best_v2]
            if ck_label.endswith("075000"):
                d_preds = {v: run_cached_infer(mcache, out_dir, roi, v, ck_label, ck_path) for v in test_depth_vars}
                preds["D3o"] = (d_preds["const_-4"] + preds["official"] + d_preds["const_+4"]) / 3.0
                preds["D6_v2"] = (
                    d_preds["const_-4"] + preds["official"] + d_preds["const_+4"]
                    + d_preds[f"{best_v2}_-4"] + preds[best_v2] + d_preds[f"{best_v2}_+4"]
                ) / 6.0
            seg_scores[ck_label] = {}
            for arm, arr in preds.items():
                auc, ap = auc_ap(arr[m_roi], y_true)
                seg_scores[ck_label][arm] = {"auc": auc, "ap": ap}
        results["test"][seg] = seg_scores

        # Print quick summary for this test segment
        for arm in ["zalign", best_v2, "both_v1", "both_v2", "spatial_both_v2"]:
            diffs = [seg_scores[c][arm]["auc"] - seg_scores[c]["official"]["auc"] for c in seg_scores]
            print(f"  {seg:16s} {arm:15s}: mean_d={statistics.mean(diffs):+.4f} wins={sum(x>0 for x in diffs)}/{len(diffs)} worst={min(diffs):+.4f}", flush=True)

    LAB_ROOT / "results_stage_b_v2.json".write_text(json.dumps(results, indent=2))
    print("Saved results_stage_b_v2.json!", flush=True)


if __name__ == "__main__":
    main()

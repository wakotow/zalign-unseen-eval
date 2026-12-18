"""Stage C: Extend zalign to native ~9um surface volumes (zalign --native-9um) and
benchmark on PHerc. 1447 (w058 & w060) with bidirectional depth selection & 64px CIs.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
import os
from pathlib import Path

LAB_ROOT = Path(os.environ.get("ZALIGN_LAB_ROOT", "./lab_workspace")).resolve()

import numpy as np
import tifffile
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

ZROOT = LAB_ROOT / "zalign"
DATA_1447 = LAB_ROOT / "data" / "pherc1447"
RUNS_1447 = LAB_ROOT / "runs_1447"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ZROOT))

from fast_io import ensure_level3_pyramid  # noqa: E402
from experiments.eval_heldout import auc_ap, bbox  # noqa: E402
from score_new_segments import block_bootstrap_ci, separation_score  # noqa: E402
from zalign.estimate import block_profiles, _nearest_peak, _smooth_weighted  # noqa: E402
from zalign.io import write_input_zarr  # noqa: E402
from zalign.resample import centered_slice  # noqa: E402
from vesuvius.ink_detection.inference.infer import (  # noqa: E402
    configure_model,
    infer_single_zarr,
    normalize_inference_paths,
    parse_args,
)
from vesuvius.ink_detection.inference.inference_runtime import prepare_model_for_inference  # noqa: E402

CKPTS_4 = [(f"{s}_{st}", ZROOT / "data" / "ckpt" / s / f"step-{st}.pth") for s in ("seed42", "seed43") for st in ("050000", "075000")]


@dataclass
class Native9Params:
    block: int = 8
    sigma_xy: float = 1.5
    sigma_z: float = 0.55
    search: int = 4
    refine: int = 2
    sigma_field: float = 6.0
    min_valid: float = 0.9
    max_shift: int = 3


def estimate_native9_field(vol: np.ndarray, p: Native9Params | None = None):
    p = p or Native9Params()
    Z, H, W = vol.shape
    mid = (Z - 1) / 2.0
    prof, valid = block_profiles(vol, p.block)
    ok = valid >= p.min_valid
    w = ok.astype(np.float32)
    num = gaussian_filter(prof * w[None], (p.sigma_z, p.sigma_xy, p.sigma_xy), mode="nearest")
    den = gaussian_filter(w, p.sigma_xy, mode="nearest")
    sprof = np.where(den[None] > 1e-3, num / np.maximum(den[None], 1e-3), 0.0)

    centre = np.full(ok.shape, mid, dtype=np.float32)
    pos1, prom1 = _nearest_peak(sprof, centre, p.search)
    w1 = np.where(ok & np.isfinite(pos1), prom1, 0.0).astype(np.float32)
    f1, _ = _smooth_weighted(pos1, w1, p.sigma_field)
    f1 = np.where(np.isfinite(f1), f1, mid)

    pos2, prom2 = _nearest_peak(sprof, f1, p.refine)
    w2 = np.where(ok & np.isfinite(pos2), prom2, 0.0).astype(np.float32)
    f2, den2 = _smooth_weighted(pos2, w2, p.sigma_field / 2)
    f2 = np.where(np.isfinite(f2), f2, f1)

    sh_b = np.clip(f2 - mid, -p.max_shift, p.max_shift).astype(np.float32)
    med = float(np.median(sh_b[ok])) if ok.any() else 0.0
    local_b = sh_b - med
    scale = float(np.percentile(den2[ok], 90)) if ok.any() else 1.0
    conf_b = np.clip(den2 / max(scale, 1e-6), 0, 1).astype(np.float32) * ok

    fy, fx = H / sh_b.shape[0], W / sh_b.shape[1]
    shift_raw = zoom(sh_b, (fy, fx), order=1)[:H, :W].astype(np.float32)
    shift_local = zoom(local_b, (fy, fx), order=1)[:H, :W].astype(np.float32)
    conf = zoom(conf_b, (fy, fx), order=1)[:H, :W].astype(np.float32)
    return shift_local, shift_raw, conf


def prepare_native_21(vol: np.ndarray, shift: np.ndarray | None = None, interp: str = "cubic") -> np.ndarray:
    """Extract 21 centered layers from a native ~9um (Z>=21) stack with linear or Catmull-Rom cubic Z resampling."""
    Z, H, W = vol.shape
    z0, z1 = centered_slice(Z, 21)
    if shift is None:
        return np.ascontiguousarray(vol[z0:z1], dtype=np.uint8)

    out = np.empty((21, H, W), dtype=np.uint8)
    rows, cols = np.indices((H, W))
    for k, zc in enumerate(range(z0, z1)):
        zz = np.clip(zc + shift, 0.0, float(Z - 1))
        zi = np.floor(zz).astype(np.int64)
        t = (zz - zi).astype(np.float32)
        if interp == "linear":
            z_next = np.minimum(zi + 1, Z - 1)
            v = vol[zi, rows, cols].astype(np.float32) * (1.0 - t) + vol[z_next, rows, cols].astype(np.float32) * t
        elif interp == "cubic":
            zm1 = np.clip(zi - 1, 0, Z - 1)
            zp1 = np.clip(zi + 1, 0, Z - 1)
            zp2 = np.clip(zi + 2, 0, Z - 1)
            p0 = vol[zm1, rows, cols].astype(np.float32)
            p1 = vol[zi, rows, cols].astype(np.float32)
            p2 = vol[zp1, rows, cols].astype(np.float32)
            p3 = vol[zp2, rows, cols].astype(np.float32)
            # Catmull-Rom spline
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)
            )
        else:
            raise ValueError(interp)
        out[k] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return out


def fetch_winding(w: str) -> dict:
    wdir = DATA_1447 / w
    wdir.mkdir(parents=True, exist_ok=True)
    # Download labels and reference predictions
    for rel in [f"{w}/labels/inklabels.png", f"{w}/labels/mask.png", f"{w}/predictions/v8in.png", f"{w}/predictions/loo_{w}.png"]:
        hf_hub_download("YoussefMoNader/ink-8um-pherc1447-surfaces", rel, repo_type="dataset", local_dir=str(DATA_1447))
    for i in range(24):
        hf_hub_download("YoussefMoNader/ink-8um-pherc1447-surfaces", f"{w}/layers/{i:02d}.tif", repo_type="dataset", local_dir=str(DATA_1447))

    def to_2d(a: np.ndarray) -> np.ndarray:
        return a[..., 0] if a.ndim == 3 else a

    ink = to_2d(np.asarray(Image.open(wdir / "labels" / "inklabels.png"))) > 127
    mask = to_2d(np.asarray(Image.open(wdir / "labels" / "mask.png"))) > 0
    v8in = to_2d(np.asarray(Image.open(wdir / "predictions" / "v8in.png"))).astype(np.float32)
    loo = to_2d(np.asarray(Image.open(wdir / "predictions" / f"loo_{w}.png"))).astype(np.float32)
    v8_auc, v8_ap = auc_ap(v8in[mask], ink[mask])
    loo_auc, loo_ap = auc_ap(loo[mask], ink[mask])
    print(f"[{w}] Scorer gate: mask_px={int(mask.sum()):,} ink={ink[mask].mean():.3f} | v8in AUC={v8_auc:.4f} | loo AUC={loo_auc:.4f}", flush=True)

    ys, xs = np.nonzero(mask)
    h, wid = mask.shape
    pad = 256
    y0 = max(0, (int(ys.min()) - pad) // 128 * 128)
    x0 = max(0, (int(xs.min()) - pad) // 128 * 128)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x1 = min(wid, int(xs.max()) + 1 + pad)

    vol_crop = np.stack([
        tifffile.imread(str(wdir / "layers" / f"{i:02d}.tif"))[y0:y1, x0:x1]
        for i in range(24)
    ], axis=0).astype(np.uint8)
    ink_crop = ink[y0:y1, x0:x1]
    mask_crop = mask[y0:y1, x0:x1]
    roi = bbox(mask_crop, pad=64)

    return {
        "vol": vol_crop,
        "ink": ink_crop,
        "mask": mask_crop,
        "roi": roi,
        "v8in_auc": v8_auc,
        "loo_auc": loo_auc,
        "mask_px": int(mask.sum()),
        "ink_rate": float(ink[mask].mean()),
    }


def main() -> None:
    Image.MAX_IMAGE_PIXELS = None
    mcache = {}
    results = {"windings": {}}

    for w in ("w058", "w060"):
        info = fetch_winding(w)
        out_dir = RUNS_1447 / w
        out_dir.mkdir(parents=True, exist_ok=True)
        sh_local, sh_raw, conf = estimate_native9_field(info["vol"])
        ok = conf > 0
        diag = {
            "mask_px": info["mask_px"],
            "ink_rate": info["ink_rate"],
            "v8in_auc": info["v8in_auc"],
            "loo_auc": info["loo_auc"],
            "shift_raw_med": float(np.median(sh_raw[ok])) if ok.any() else 0.0,
            "shift_raw_p05": float(np.percentile(sh_raw[ok], 5)) if ok.any() else 0.0,
            "shift_raw_p95": float(np.percentile(sh_raw[ok], 95)) if ok.any() else 0.0,
            "shift_local_iqr": float(np.percentile(sh_local[ok], 75) - np.percentile(sh_local[ok], 25)) if ok.any() else 0.0,
        }
        print(f"  [{w}] CT wander (native 8.64um layers): med={diag['shift_raw_med']:+.2f} p05..p95=[{diag['shift_raw_p05']:+.2f}, {diag['shift_raw_p95']:+.2f}]", flush=True)

        # Build Zarr inputs
        specs = {
            "official": (None, "cubic"),
            "zalign_cubic": (sh_local, "cubic"),
            "zalign_linear": (sh_local, "linear"),
            "const_-1": (np.full(info["vol"].shape[1:], -1.0, np.float32), "linear"),
            "const_+1": (np.full(info["vol"].shape[1:], +1.0, np.float32), "linear"),
            "zalign_-1": (sh_local - 1.0, "cubic"),
            "zalign_+1": (sh_local + 1.0, "cubic"),
        }
        for vname, (sh, interp) in specs.items():
            zp = out_dir / f"{vname}.zarr"
            if not zp.exists():
                data = prepare_native_21(info["vol"], sh, interp=interp)
                write_input_zarr(zp, data, {"format": "native-9um-21slice-v1", "variant": vname})
                ensure_level3_pyramid(zp)

        roi = info["roi"]
        y0, y1, x0, x1 = roi
        ink_roi = info["ink"][y0:y1, x0:x1]
        mask_roi = info["mask"][y0:y1, x0:x1]
        y_true = ink_roi[mask_roi]

        w_res = {"diag": diag, "ckpts": {}}
        for ck_label, ck_path in CKPTS_4:
            if ck_label not in mcache:
                args = normalize_inference_paths(parse_args([
                    str(out_dir / "official.zarr"), str(ck_path), str(out_dir / "tmp.tif"),
                    "--no-compile", "--device", "cuda", "--amp-dtype", "default",
                    "--batch-size", "32", "--loader-threads", "4", "--num-workers", "0",
                    "--layer-start", "2", "--layer-end", "19",
                ]))
                cfg = configure_model(args)
                prep, dev = prepare_model_for_inference(
                    cfg.model, gpu_ids=args.gpu_ids, device_type=args.device,
                    compile_model=False, compile_mode=args.compile_mode
                )
                mcache[ck_label] = (replace(cfg, model=prep), dev)
            cfg, dev = mcache[ck_label]

            w_res["ckpts"][ck_label] = {"forward": {}, "reverse": {}, "kept": {}}
            roi_preds = {"forward": {}, "reverse": {}}
            base_vars = ["official", "zalign_cubic", "zalign_linear"]
            extra_vars = ["const_-1", "const_+1", "zalign_-1", "zalign_+1"] if ck_label.endswith("075000") else []
            for d in ("forward", "reverse"):
                for vname in base_vars + extra_vars:
                    p_path = out_dir / f"pred_{vname}_{ck_label}_{d}.tif"
                    if not p_path.exists():
                        inp = out_dir / f"{vname}.zarr"
                        args = normalize_inference_paths(parse_args([
                            str(inp), str(ck_path), str(p_path),
                            "--roi", *map(str, roi),
                            "--no-compile", "--device", "cuda", "--amp-dtype", "default",
                            "--batch-size", "32", "--loader-threads", "4", "--num-workers", "0",
                            "--layer-start", "2", "--layer-end", "19", "--direction", d,
                        ]))
                        infer_single_zarr(args=args, input_zarr=inp, configured_model=cfg, device=dev, output_tiff=p_path, layer_direction=d)
                    arr = tifffile.imread(str(p_path))
                    if arr.ndim == 3:
                        arr = arr[0]
                    roi_preds[d][vname] = arr.astype(np.float32)

                roi_preds[d]["both"] = 0.5 * (roi_preds[d]["official"] + roi_preds[d]["zalign_cubic"])
                if ck_label.endswith("075000"):
                    roi_preds[d]["D3o"] = (roi_preds[d]["const_-1"] + roi_preds[d]["official"] + roi_preds[d]["const_+1"]) / 3.0
                    roi_preds[d]["D3z"] = (roi_preds[d]["zalign_-1"] + roi_preds[d]["zalign_cubic"] + roi_preds[d]["zalign_+1"]) / 3.0
                    roi_preds[d]["D6"] = (
                        roi_preds[d]["const_-1"] + roi_preds[d]["official"] + roi_preds[d]["const_+1"]
                        + roi_preds[d]["zalign_-1"] + roi_preds[d]["zalign_cubic"] + roi_preds[d]["zalign_+1"]
                    ) / 6.0

                for arm, arr in roi_preds[d].items():
                    if arm in extra_vars:
                        continue
                    auc, ap = auc_ap(arr[mask_roi], y_true)
                    w_res["ckpts"][ck_label][d][arm] = {"auc": auc, "ap": ap, "sep": separation_score(arr[mask_roi])}

            kept_arrays = {}
            for arm in [a for a in roi_preds["forward"] if a not in extra_vars]:
                sf = w_res["ckpts"][ck_label]["forward"][arm]["sep"]
                sr = w_res["ckpts"][ck_label]["reverse"][arm]["sep"]
                kd = "reverse" if sr > sf else "forward"
                kept_arrays[arm] = roi_preds[kd][arm]
                w_res["ckpts"][ck_label]["kept"][arm] = {
                    "kept_dir": kd,
                    "auc": w_res["ckpts"][ck_label][kd][arm]["auc"],
                    "ap": w_res["ckpts"][ck_label][kd][arm]["ap"],
                }
            if ck_label.endswith("075000"):
                w_res["ckpts"][ck_label]["kept_bootstrap"] = block_bootstrap_ci(ink_roi, mask_roi, kept_arrays, baseline_arm="official")

            k = w_res["ckpts"][ck_label]["kept"]
            print(f"  [{w}] {ck_label}: dir={k['official']['kept_dir'][0]}/{k['zalign_cubic']['kept_dir'][0]} | "
                  f"off={k['official']['auc']:.4f} z_cub={k['zalign_cubic']['auc']:.4f} ({k['zalign_cubic']['auc']-k['official']['auc']:+.4f}) "
                  f"z_lin={k['zalign_linear']['auc']:.4f} both={k['both']['auc']:.4f}"
                  + (f" D3o={k['D3o']['auc']:.4f} D6={k['D6']['auc']:.4f}" if ck_label.endswith("075000") else ""), flush=True)
        results["windings"][w] = w_res

    LAB_ROOT / "results_stage_c_1447.json".write_text(json.dumps(results, indent=2))
    print("Saved results_stage_c_1447.json!", flush=True)


if __name__ == "__main__":
    main()

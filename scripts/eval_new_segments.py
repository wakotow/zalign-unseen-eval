"""Prepare official, zalign (local), zalign_cal (calibrated), and ±4-layer Zarr inputs
for all 5 unseen segments, record CT sheet-wander diagnostics, and run in-process GPU inference
for both forward and reverse Z-depth directions.
"""
from __future__ import annotations

import json
import sys
import time
import os
from pathlib import Path

LAB_ROOT = Path(os.environ.get("ZALIGN_LAB_ROOT", "./lab_workspace")).resolve()

import numpy as np
import zarr

ZROOT = LAB_ROOT / "zalign"
DATA = LAB_ROOT / "data" / "heldout_new"
RUNS = LAB_ROOT / "runs_new"
sys.path.insert(0, str(ZROOT))

from zalign.cli import save_preview  # noqa: E402
from zalign.estimate import FieldParams, estimate_field  # noqa: E402
from zalign.io import write_input_zarr  # noqa: E402
from zalign.resample import INPUT_Z, centered_slice, pool_21  # noqa: E402

from vesuvius.ink_detection.inference.infer import (  # noqa: E402
    configure_model,
    infer_single_zarr,
    normalize_inference_paths,
    parse_args,
)
from vesuvius.ink_detection.inference.inference_runtime import (  # noqa: E402
    prepare_model_for_inference,
)
from dataclasses import replace  # noqa: E402


CKPTS_ALL = [
    ("seed42_75k", ZROOT / "data/ckpt/seed42/step-075000.pth"),
    ("seed43_75k", ZROOT / "data/ckpt/seed43/step-075000.pth"),
    ("seed42_50k", ZROOT / "data/ckpt/seed42/step-050000.pth"),
    ("seed43_50k", ZROOT / "data/ckpt/seed43/step-050000.pth"),
]
CKPTS_75K = {"seed42_75k", "seed43_75k"}

VARIANTS_ALL = ["official", "zalign", "zalign_cal"]
VARIANTS_DEPTH = ["const_-4", "const_+4", "zalign_-4", "zalign_+4"]


def bbox_eval(mask: np.ndarray, pad: int = 64) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return (
        max(0, int(ys.min()) - pad),
        min(mask.shape[0], int(ys.max()) + 1 + pad),
        max(0, int(xs.min()) - pad),
        min(mask.shape[1], int(xs.max()) + 1 + pad),
    )


def prepare_inputs(seg_name: str, info: dict) -> tuple[Path, tuple[int, int, int, int]]:
    seg_dir = DATA / seg_name
    out_dir = RUNS / seg_name
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_mask = np.load(seg_dir / "eval_mask.npy")
    roi = bbox_eval(eval_mask, pad=64)
    (out_dir / "roi.json").write_text(json.dumps({"roi": list(roi)}))

    needed = VARIANTS_ALL + VARIANTS_DEPTH
    if all((out_dir / f"{v}.zarr").exists() for v in needed) and (out_dir / "sheet_diagnostics.json").exists():
        return out_dir, roi

    y0, y1, x0, x1 = info["win"]
    src = zarr.open_array(str(seg_dir / "sv.zarr" / "2"), mode="r")
    print(f"[{seg_name}] Loading cropped SV {info['win']} from {src.shape}...", flush=True)
    vol = np.asarray(src[:, y0:y1, x0:x1])

    field = estimate_field(vol, FieldParams())
    ok = field.confidence > 0
    ok_eval = ok & eval_mask
    shifts_ok = field.shift[ok] if ok.any() else field.shift.ravel()
    shifts_eval = field.shift[ok_eval] if ok_eval.any() else shifts_ok
    med = float(np.median(shifts_ok))
    local_shift = (field.shift - med).astype(np.float32)

    target_shift = float(
        json.loads((ZROOT / "zalign" / "calibration.json").read_text())["target_shift"]
    )
    cal_shift = (field.shift - target_shift).astype(np.float32)

    z0, z1 = centered_slice(vol.shape[0], INPUT_Z)
    room = min(z0, vol.shape[0] - z1)

    diag = {
        "segment": seg_name,
        "scroll": info["scroll"],
        "sv_depth": int(vol.shape[0]),
        "crop_shape_zyx": [int(v) for v in vol.shape],
        "eval_px": int(eval_mask.sum()),
        "ink_rate": float(info["ink_rate"]),
        "room_raw_layers": int(room),
        "target_shift": target_shift,
        "ct_valid_frac": float(ok.mean()),
        "shift_median_all": med,
        "shift_p05_all": float(np.percentile(shifts_ok, 5)),
        "shift_p95_all": float(np.percentile(shifts_ok, 95)),
        "shift_iqr_all": float(np.percentile(shifts_ok, 75) - np.percentile(shifts_ok, 25)),
        "shift_median_eval": float(np.median(shifts_eval)),
        "shift_p05_eval": float(np.percentile(shifts_eval, 5)),
        "shift_p95_eval": float(np.percentile(shifts_eval, 95)),
        "shift_iqr_eval": float(np.percentile(shifts_eval, 75) - np.percentile(shifts_eval, 25)),
        "local_clamped_frac": float((np.abs(local_shift[ok]) > room).mean()) if ok.any() else 0.0,
        "cal_clamped_frac": float((np.abs(cal_shift[ok]) > room).mean()) if ok.any() else 0.0,
        "zalign_stats": field.stats,
    }
    (out_dir / "sheet_diagnostics.json").write_text(json.dumps(diag, indent=2))
    np.save(out_dir / "field_shift.npy", field.shift.astype(np.float32))
    save_preview(out_dir / "shift_preview.png", field.shift, ok)

    specs = {
        "official": None,
        "zalign": local_shift,
        "zalign_cal": cal_shift,
        "const_-4": np.full(vol.shape[1:], -4.0, np.float32),
        "const_+4": np.full(vol.shape[1:], +4.0, np.float32),
        "zalign_-4": (local_shift - 4.0).astype(np.float32),
        "zalign_+4": (local_shift + 4.0).astype(np.float32),
    }
    for vname, sh in specs.items():
        zp = out_dir / f"{vname}.zarr"
        if zp.exists():
            continue
        data = pool_21(vol, sh)
        write_input_zarr(zp, data, {"format": "level2-zmean4-21slice-v1", "variant": vname})
        print(f"  wrote {zp.name} {data.shape}", flush=True)
    del vol
    return out_dir, roi


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    seg_meta = {}
    for seg_name, info in manifest.items():
        out_dir, roi = prepare_inputs(seg_name, info)
        seg_meta[seg_name] = (out_dir, roi)

    total_t0 = time.time()
    for ck_label, ck_path in CKPTS_ALL:
        variants = VARIANTS_ALL + (VARIANTS_DEPTH if ck_label in CKPTS_75K else [])
        # Check if all predictions for this checkpoint already exist
        todo_items = []
        for seg_name, (out_dir, roi) in seg_meta.items():
            for vname in variants:
                for direction in ("forward", "reverse"):
                    pred_path = out_dir / f"pred_{vname}_{ck_label}_{direction}.tif"
                    if not pred_path.exists():
                        todo_items.append((seg_name, out_dir, roi, vname, direction, pred_path))
        if not todo_items:
            print(f"[{ck_label}] All predictions already cached.", flush=True)
            continue

        # Configure model once on CUDA for this checkpoint
        dummy_args = normalize_inference_paths(
            parse_args([
                str(seg_meta[todo_items[0][0]][0] / "official.zarr"),
                str(ck_path),
                str(todo_items[0][5]),
                "--no-compile",
                "--device", "cuda",
                "--amp-dtype", "default",
                "--batch-size", "32",
                "--loader-threads", "4",
                "--num-workers", "0",
                "--layer-start", "2",
                "--layer-end", "19",
            ])
        )
        configured = configure_model(dummy_args)
        prepared, device = prepare_model_for_inference(
            configured.model,
            gpu_ids=dummy_args.gpu_ids,
            device_type=dummy_args.device,
            compile_model=False,
            compile_mode=dummy_args.compile_mode,
        )
        configured = replace(configured, model=prepared)
        print(f"\n=== Loaded {ck_label} onto {device} ({len(todo_items)} runs) ===", flush=True)

        for seg_name, out_dir, roi, vname, direction, pred_path in todo_items:
            t0 = time.time()
            run_args = normalize_inference_paths(
                parse_args([
                    str(out_dir / f"{vname}.zarr"),
                    str(ck_path),
                    str(pred_path),
                    "--roi", *map(str, roi),
                    "--no-compile",
                    "--device", "cuda",
                    "--amp-dtype", "default",
                    "--batch-size", "32",
                    "--loader-threads", "4",
                    "--num-workers", "0",
                    "--layer-start", "2",
                    "--layer-end", "19",
                    "--direction", direction,
                ])
            )
            infer_single_zarr(
                args=run_args,
                input_zarr=run_args.input_zarr,
                configured_model=configured,
                device=device,
                output_tiff=pred_path,
                layer_direction=direction,
            )
            print(f"  {seg_name:16s} {vname:10s} {direction:7s} -> {time.time() - t0:.1f}s", flush=True)

    print(f"\nAll inference complete in {time.time() - total_t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

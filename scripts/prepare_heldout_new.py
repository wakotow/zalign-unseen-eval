"""Fetch level-2 labels and ROI-cropped 2.4um surface volumes for 5 unseen segments across 3 scrolls."""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
import os
from pathlib import Path

LAB_ROOT = Path(os.environ.get("ZALIGN_LAB_ROOT", "./lab_workspace")).resolve()

import numpy as np
import zarr

S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
ZROOT = LAB_ROOT / "zalign"
DATA = LAB_ROOT / "data" / "heldout_new"

SEGMENTS = [
    {
        "name": "pherc0009b-ag487",
        "scroll": "PHerc. 0009B",
        "sv": "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339.zarr",
        "lbl": "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918",
    },
    {
        "name": "pherc0500p2-seg1",
        "scroll": "PHerc. 0500P2",
        "sv": "PHerc0500P2/segments/20250825181859--1/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718.zarr",
        "lbl": "PHerc0500P2/segments/20250825181859--1/ink-labels/2.215um-volume-20250526151718/20260918",
    },
    {
        "name": "pherc0841-ag144",
        "scroll": "PHerc. 0841",
        "sv": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr",
        "lbl": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-labels/2.403um-volume-20260319124803/20260918",
    },
    {
        "name": "pherc0841-ag174",
        "scroll": "PHerc. 0841",
        "sv": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr",
        "lbl": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-labels/2.403um-volume-20260319124803/20260918",
    },
    {
        "name": "pherc0841-w00",
        "scroll": "PHerc. 0841",
        "sv": "PHerc0841/segments/20260220213127-w00/surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr",
        "lbl": "PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918",
    },
]


def download_prefix(prefix: str, out_dir: Path) -> None:
    url = f"{S3}?prefix={prefix}"
    xml_bytes = urllib.request.urlopen(url, timeout=30).read()
    root = ET.fromstring(xml_bytes)
    keys = [el.text for el in root.findall(".//s3:Contents/s3:Key", NS)]
    for k in keys:
        # Only download root zarr.json or level 2 files
        rel = k[len(prefix) :].lstrip("/")
        if not (rel == "zarr.json" or rel.startswith("2/") or rel == "2"):
            continue
        dst = out_dir / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(S3 + k, timeout=60).read()
        dst.write_bytes(data)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for seg in SEGMENTS:
        name = seg["name"]
        seg_dir = DATA / name
        lbl_dir = seg_dir / "labels"
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for arr_name in ("inklabels.zarr", "supervision.zarr", "validation.zarr"):
            download_prefix(f"{seg['lbl']}/{arr_name}/", lbl_dir / arr_name)

        ink = np.asarray(zarr.open_array(str(lbl_dir / "inklabels.zarr" / "2"), mode="r")[:]) > 0
        sup = np.asarray(zarr.open_array(str(lbl_dir / "supervision.zarr" / "2"), mode="r")[:]) > 0
        val = np.asarray(zarr.open_array(str(lbl_dir / "validation.zarr" / "2"), mode="r")[:]) > 0

        # Evaluate on supervised pixels (intersected with validation if validation is a subset;
        # on unseen scrolls every supervised pixel is held out!)
        if val.any() and val.sum() < sup.sum():
            eval_mask = sup & val
        else:
            eval_mask = sup

        ys, xs = np.nonzero(eval_mask)
        h, w = eval_mask.shape
        pad = 256
        y0 = max(0, (int(ys.min()) - pad) // 128 * 128)
        x0 = max(0, (int(xs.min()) - pad) // 128 * 128)
        y1 = min(h, int(ys.max()) + 1 + pad)
        x1 = min(w, int(xs.max()) + 1 + pad)
        win = [y0, y1, x0, x1]

        print(
            f"{name:18s} shape={eval_mask.shape} sup={int(sup.sum()):,} val={int(val.sum()):,} "
            f"eval={int(eval_mask.sum()):,} ink_rate={ink[eval_mask].mean():.3f} win={win}",
            flush=True,
        )

        # Save compact numpy masks for fast scoring
        np.save(seg_dir / "ink.npy", ink[y0:y1, x0:x1])
        np.save(seg_dir / "eval_mask.npy", eval_mask[y0:y1, x0:x1])

        sv_out = seg_dir / "sv.zarr"
        cmd = [
            sys.executable,
            str(ZROOT / "scripts" / "fetch_zarr.py"),
            S3 + seg["sv"],
            str(sv_out),
            "--level",
            "2",
            "--workers",
            "32",
            "--roi",
            str(y0),
            str(y1),
            str(x0),
            str(x1),
        ]
        subprocess.run(cmd, check=True)
        manifest[name] = {
            "scroll": seg["scroll"],
            "sv_url": S3 + seg["sv"],
            "full_shape_hw": [int(h), int(w)],
            "win": win,
            "eval_px": int(eval_mask.sum()),
            "ink_px": int(ink[eval_mask].sum()),
            "ink_rate": float(ink[eval_mask].mean()),
        }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Saved manifest to", DATA / "manifest.json")


if __name__ == "__main__":
    main()

"""Shared helpers for fast Zarr level-3 occupancy pyramids and common evaluation."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import zarr


def ensure_level3_pyramid(zarr_group_path: Path) -> bool:
    """Create a lossless 8x8 max-pooled level '3' array inside a prepared 21-layer Zarr group."""
    root = zarr.open_group(str(zarr_group_path), mode="a")
    if "3" in root:
        return False
    arr0 = np.asarray(root["0"][:])
    z, h, w = arr0.shape
    h3 = math.ceil(h / 8)
    w3 = math.ceil(w / 8)
    pad_h = h3 * 8 - h
    pad_w = w3 * 8 - w
    if pad_h or pad_w:
        arr0 = np.pad(arr0, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0)
    # Collapse Z first or keep (1, h3, w3) / (z, h3, w3) - infer.py accepts rank-3 or rank-2
    # Keeping (z, h3, w3) matches standard OME-Zarr pyramid convention
    lvl3 = arr0.reshape(z, h3, 8, w3, 8).max(axis=(2, 4)).astype(np.uint8, copy=False)
    root.create_array("3", data=lvl3, chunks=(z, min(128, h3), min(128, w3)), overwrite=True)
    return True

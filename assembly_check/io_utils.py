"""Loading of the inspection inputs (real photo, CAD render, stencil mask, part map)."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Case:
    cad_path: str
    mask_path: str
    parts_path: str
    real_paths: list[str] = field(default_factory=list)


def read_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[..., :3].copy()
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def read_stencil(path: str) -> np.ndarray:
    """Return a single-channel label image.

    The stencil value of each part is stored in one channel of the mask
    (red for the sample data). The channel carrying the labels is picked
    automatically so BGR/RGB ordering does not matter.
    """
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 2:
        return m
    m = m[..., :3]
    counts = [(int(np.count_nonzero(m[..., c])), c) for c in range(m.shape[2])]
    return m[..., max(counts)[1]].copy()


def read_part_map(path: str) -> dict[int, str]:
    """Parse the part list JSON into {stencil_value: part_name}.

    Accepts the delivered format ``{"<mask file>": [{"Name":..., "StencilValue":...}, ...]}``
    as well as a bare list of such records or a flat ``{name: value}`` mapping.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)

    records = None
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if lists:
            records = [r for lst in lists for r in lst]
        elif all(isinstance(v, (int, float)) for v in data.values()):
            return {int(v): str(k) for k, v in data.items()}
    if records is None:
        raise ValueError(f"Unrecognised part map format: {path}")

    out: dict[int, str] = {}
    for r in records:
        value = r.get("StencilValue", r.get("PixelValue", r.get("value")))
        name = r.get("Name", r.get("name"))
        if value is None or name is None:
            continue
        out[int(value)] = str(name)
    return out


def _first(patterns: list[str], folder: str) -> str | None:
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(folder, p)))
        if hits:
            return hits[0]
    return None


def discover_case(folder: str) -> Case:
    """Locate the inputs of one inspection case inside ``folder``.

    Supports both naming schemes seen so far:
      * ``<id>_Real.jpeg / <id>_CAD.png / <id>_Mask.png / <id>_PartNamesToPixelMap.json``
      * ``BG_*.png`` (real) / ``FG_*.png`` (CAD) / ``Mask_*.bmp`` / ``*.json``
    Every real image found is inspected against the same CAD reference.
    """
    cad = _first(["*_CAD.*", "FG_*.*", "*cad*.*"], folder)
    mask = _first(["*_Mask.*", "Mask_*.*", "*mask*.*"], folder)
    parts = _first(["*PartNamesToPixelMap*.json", "*.json"], folder)

    real: list[str] = []
    for p in ["*_Real.*", "BG_*.*", "*real*.*"]:
        real += sorted(glob.glob(os.path.join(folder, p)))
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    real = [r for r in dict.fromkeys(real) if r.lower().endswith(exts) and r not in (cad, mask)]

    missing = [n for n, v in [("CAD image", cad), ("mask", mask), ("part map", parts)] if v is None]
    if missing or not real:
        raise FileNotFoundError(f"{folder}: could not find {', '.join(missing or ['real image'])}")
    return Case(cad, mask, parts, real)

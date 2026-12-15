"""Turning the raw stencil mask into clean per-part visibility masks."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

# Visibility states for parts that cannot be judged from this viewpoint.
NOT_IN_VIEW = "not_in_view"      # no pixel of the part is visible in the CAD view
OCCLUDED = "occluded"            # only a sliver is visible - too small to judge
VISIBLE = "visible"


@dataclass
class Part:
    stencil: int
    name: str
    raw_px: int                  # pixels carrying this stencil value in the mask
    visible_px: int              # pixels left after removing anti-aliasing debris
    bbox: tuple[int, int, int, int] | None  # y0, y1, x0, x1 (exclusive)
    visibility: str

    @property
    def type_key(self) -> str:
        return part_type(self.name)

    @property
    def center(self) -> tuple[float, float]:
        y0, y1, x0, x1 = self.bbox
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0

    @property
    def size(self) -> int:
        y0, y1, x0, x1 = self.bbox
        return max(y1 - y0, x1 - x0)


def part_type(name: str) -> str:
    """Normalise a part name to its type, e.g. ``large_washer_3`` -> ``large_washer``.

    Instance suffixes (``_3``, ``-1``, `` 2``, ``.019``) and CAD export tags
    (``_BRep_1.019``) are stripped so repeated fasteners share one key.
    """
    n = name.strip().lower()
    n = re.sub(r"_brep.*$", "", n)
    n = re.sub(r"[\s_\-.]*\d+$", "", n)
    n = re.sub(r"[\s\-]+", "_", n)
    return n


def clean_labels(stencil: np.ndarray, part_map: dict[int, str], min_visible_px: int):
    """Clean the stencil image and describe each listed part.

    Stencil renders are anti-aliased: pixels on the border between two parts
    get intermediate values that collide with the IDs of unrelated parts. These
    appear as 1-px lines and specks. A small opening plus a connected-component
    size filter removes them, leaving the true visible region of each part.

    Returns the cleaned label image and a list of Part records (one per JSON entry).
    """
    labels = np.zeros_like(stencil)
    parts: list[Part] = []
    kernel = np.ones((3, 3), np.uint8)

    for value, name in sorted(part_map.items()):
        raw = stencil == value
        raw_px = int(raw.sum())
        if raw_px == 0:
            parts.append(Part(value, name, 0, 0, None, NOT_IN_VIEW))
            continue

        ys, xs = np.nonzero(raw)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = raw[y0:y1, x0:x1].astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kernel)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        if n < 2:
            parts.append(Part(value, name, raw_px, 0, None, OCCLUDED))
            continue

        largest = stats[1:, cv2.CC_STAT_AREA].max()
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(30, 0.2 * largest)]
        sub = np.isin(lab, keep)
        visible_px = int(sub.sum())

        region = labels[y0:y1, x0:x1]
        region[sub] = value

        yy, xx = np.nonzero(sub)
        bbox = (int(y0 + yy.min()), int(y0 + yy.max() + 1), int(x0 + xx.min()), int(x0 + xx.max() + 1))
        state = VISIBLE if visible_px >= min_visible_px else OCCLUDED
        parts.append(Part(value, name, raw_px, visible_px, bbox, state))

    return labels, parts


def default_min_visible_px(shape: tuple[int, int]) -> int:
    """Smallest visible area we are willing to judge: 0.01 % of the image, at least 800 px."""
    return max(800, int(1e-4 * shape[0] * shape[1]))

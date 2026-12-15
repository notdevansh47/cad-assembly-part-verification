"""Alignment of the CAD render to the real photograph.

The CAD view is rendered from (approximately) the camera pose of the photo, so
a global homography refined coarse-to-fine is sufficient to bring the stencil
mask onto the real image. The two images look very different (render colours,
shading, background), so we do not align intensities. Instead we align
contrast-normalised gradient-magnitude images with the ECC criterion
(Evangelidis & Psarakis, 2008), which only cares about where the edges are.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Registration:
    H: np.ndarray        # 3x3, maps CAD pixel coordinates to real-image pixel coordinates
    score: float         # ECC correlation at the finest level (0..1, higher is better)
    ok: bool

    def warp_real_to_cad(self, real: np.ndarray, cad_shape) -> np.ndarray:
        h, w = cad_shape[:2]
        return cv2.warpPerspective(real, self.H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def warp_cad_to_real(self, img: np.ndarray, real_shape, nearest: bool = True) -> np.ndarray:
        h, w = real_shape[:2]
        flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, self.H, (w, h), flags=flag)

    def map_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)


def _edge_image(bgr: np.ndarray, scale: float) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    # Local contrast normalisation removes the global brightness/contrast gap
    # between the render and the photo.
    mag = mag / (cv2.GaussianBlur(mag, (0, 0), 15) + 1e-3)
    mag = np.clip(mag, 0, 4)
    return cv2.GaussianBlur(mag, (0, 0), 2)


def register(cad: np.ndarray, real: np.ndarray, cad_foreground: np.ndarray,
             scales=(0.125, 0.25, 0.5), min_score: float = 0.2) -> Registration:
    """Estimate the CAD->real homography.

    ``cad_foreground`` is a uint8 mask of the rendered object; the ECC objective
    is restricted to a band around it so the (empty) render background and the
    clutter in the photo do not drive the solution.
    """
    hc, wc = cad.shape[:2]
    hr, wr = real.shape[:2]
    # Bring the photo to the CAD resolution first; undo this at the end.
    to_real = np.diag([wr / wc, hr / hc, 1.0])
    real_rs = real if (hr, wr) == (hc, wc) else cv2.resize(real, (wc, hc), interpolation=cv2.INTER_AREA)

    H = np.eye(3, dtype=np.float64)
    score, ok = 0.0, False
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    for s in scales:
        a = _edge_image(cad, s)
        b = _edge_image(real_rs, s)
        m = cv2.resize(cad_foreground, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
        m = cv2.dilate(m, np.ones((int(40 * s) + 1,) * 2, np.uint8))
        S = np.diag([s, s, 1.0])
        Hs = (S @ H @ np.linalg.inv(S)).astype(np.float32)
        try:
            cc, Hs = cv2.findTransformECC(a, b, Hs, cv2.MOTION_HOMOGRAPHY, criteria, m, 5)
        except cv2.error:
            continue
        H = np.linalg.inv(S) @ Hs.astype(np.float64) @ S
        score, ok = float(cc), True

    ok = ok and score >= min_score and _plausible(H, (hc, wc))
    if not ok:
        H = np.eye(3)
    return Registration(to_real @ H, score, ok)


def _plausible(H: np.ndarray, shape) -> bool:
    """Reject degenerate solutions (large rotation/scale or strong perspective)."""
    h, w = shape
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    area = cv2.contourArea(warped.astype(np.float32))
    return 0.5 < area / (w * h) < 2.0 and cv2.isContourConvex(warped.astype(np.float32))

"""Re-run the inspection on photometrically / geometrically perturbed photos.

Checks that the decisions do not hinge on exposure, blur/compression,
resolution or a small change of camera pose.

    python eval/robustness.py data
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assembly_check.cli import _case_dirs  # noqa: E402
from assembly_check.io_utils import discover_case, read_bgr, read_part_map, read_stencil  # noqa: E402
from assembly_check.presence import Inspector  # noqa: E402


def perturb(img, kind):
    if kind == "dark_gamma":
        return np.clip(255 * ((img / 255.0) ** 1.6) * 0.8, 0, 255).astype(np.uint8)
    if kind == "blur_jpeg40":
        ok, enc = cv2.imencode(".jpg", cv2.GaussianBlur(img, (0, 0), 2.0), [cv2.IMWRITE_JPEG_QUALITY, 40])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if kind == "half_res":
        return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if kind == "rot3_scale_shift":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 3, 1.02)
        M[:, 2] += (40, -30)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return img


def main(root):
    extractor = None
    for d in _case_dirs(os.path.abspath(root)):
        case = discover_case(d)
        ins = Inspector(read_bgr(case.cad_path), read_stencil(case.mask_path), read_part_map(case.parts_path),
                        extractor=extractor)
        extractor = ins.extractor
        for real_path in case.real_paths:
            img = read_bgr(real_path)
            for kind in ("original", "dark_gamma", "blur_jpeg40", "half_res", "rot3_scale_shift"):
                reg, res = ins.inspect(perturb(img, kind))
                flagged = sorted(r.stencil for r in res if r.status in ("ABSENT", "MISPLACED", "UNCERTAIN"))
                print(f"{os.path.relpath(real_path, root):28s} {kind:18s} ECC {reg.score:.2f}  flagged {flagged}",
                      flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")

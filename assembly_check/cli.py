"""Command line entry point.

Examples
--------
Inspect every case folder below ``data/`` (each folder holds one CAD render,
one mask, one part JSON and one or more real photos)::

    python -m assembly_check --data data --out outputs

Inspect explicit files::

    python -m assembly_check --cad part_CAD.png --mask part_Mask.png \
        --parts part_PartNamesToPixelMap.json --real part_Real.jpeg --out outputs
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from .io_utils import Case, discover_case, read_bgr, read_part_map, read_stencil
from .presence import ABSENT, MISPLACED, PRESENT, UNCERTAIN, Config, Inspector
from .report import write_html, write_results
from .visualize import render_outputs

log = logging.getLogger("assembly_check")


def _case_dirs(root: str) -> list[str]:
    dirs = []
    for cur, _, _ in os.walk(root):
        try:
            discover_case(cur)
            dirs.append(cur)
        except FileNotFoundError:
            pass
    return sorted(dirs)


def run_case(case: Case, case_name: str, out_root: str, cfg: Config, extractor=None):
    t0 = time.time()
    cad = read_bgr(case.cad_path)
    inspector = Inspector(cad, read_stencil(case.mask_path), read_part_map(case.parts_path), cfg, extractor)
    log.info("%s: %d parts in JSON, %d verifiable from this view (%.1fs)", case_name, len(inspector.parts),
             len(inspector.evidence), time.time() - t0)

    entries = []
    for real_path in case.real_paths:
        t0 = time.time()
        real = read_bgr(real_path)
        reg, results = inspector.inspect(real)
        stem = os.path.splitext(os.path.basename(real_path))[0]
        out_dir = os.path.join(out_root, case_name, stem)
        images = render_outputs(out_dir, f"{case_name} / {stem}", cad, real, inspector.labels, reg, results)
        meta = {"case": case_name, "real_image": os.path.basename(real_path),
                "cad_image": os.path.basename(case.cad_path), "mask": os.path.basename(case.mask_path),
                "part_map": os.path.basename(case.parts_path)}
        payload = write_results(out_dir, meta, reg, results)
        entries.append({"title": f"{case_name} / {stem}", "payload": payload,
                        "images": {k: os.path.relpath(v, out_root) for k, v in images.items()}})

        flagged = [f"{r.stencil}:{r.name}={r.status}" for r in results if r.status in (ABSENT, MISPLACED, UNCERTAIN)]
        n_present = sum(r.status == PRESENT for r in results)
        log.info("  %-24s ECC %.2f | present %d | flagged: %s (%.1fs)", stem, reg.score, n_present,
                 ", ".join(flagged) or "none", time.time() - t0)
    return inspector.extractor, entries


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="assembly_check", description="Verify CAD parts are present in a real photo.")
    ap.add_argument("--data", help="folder containing one or more case folders")
    ap.add_argument("--cad")
    ap.add_argument("--mask")
    ap.add_argument("--parts", help="part-name-to-stencil JSON")
    ap.add_argument("--real", nargs="+", help="one or more real photos")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default=Config.model_name, help="Hugging Face id of the DINOv2 backbone")
    ap.add_argument("--min-visible-px", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    for noisy in ("transformers", "huggingface_hub", "urllib3", "filelock", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    cfg = Config(model_name=args.model, min_visible_px=args.min_visible_px)
    cases: list[tuple[str, Case]] = []
    if args.data:
        root = os.path.abspath(args.data)
        for d in _case_dirs(root):
            name = os.path.relpath(d, os.path.dirname(root)).replace(os.sep, "_")
            cases.append((name, discover_case(d)))
    elif args.cad and args.mask and args.parts and args.real:
        cases.append(("case", Case(args.cad, args.mask, args.parts, list(args.real))))
    else:
        ap.error("give --data, or all of --cad --mask --parts --real")
    if not cases:
        log.error("no complete case found under %s", args.data)
        return 1

    os.makedirs(args.out, exist_ok=True)
    extractor, entries = None, []
    for name, case in cases:
        extractor, e = run_case(case, name, args.out, cfg, extractor)
        entries += e
    write_html(os.path.join(args.out, "report.html"), entries)
    log.info("report: %s", os.path.join(args.out, "report.html"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

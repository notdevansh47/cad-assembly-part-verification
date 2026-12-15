"""Machine-readable results (JSON/CSV) and an HTML overview."""

from __future__ import annotations

import csv
import html
import json
import os

from .presence import ABSENT, MISPLACED, NOT_VERIFIABLE, PRESENT, UNCERTAIN, PartResult
from .registration import Registration


def write_results(out_dir: str, meta: dict, reg: Registration, results: list[PartResult]) -> dict:
    payload = {
        **meta,
        "registration": {"ok": reg.ok, "ecc_score": round(reg.score, 4), "H_cad_to_real": reg.H.round(6).tolist()},
        "summary": {s: sum(r.status == s for r in results) for s in (PRESENT, ABSENT, MISPLACED, UNCERTAIN,
                                                                     NOT_VERIFIABLE)},
        "present": [r.name for r in results if r.status == PRESENT],
        "absent": [r.name for r in results if r.status == ABSENT],
        "misplaced": [r.name for r in results if r.status == MISPLACED],
        "uncertain": [r.name for r in results if r.status == UNCERTAIN],
        "not_verifiable": [r.name for r in results if r.status == NOT_VERIFIABLE],
        "parts": [r.to_dict() for r in results],
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["stencil", "name", "type", "status", "visible_px", "cad_match", "contrast_ratio", "peer_sim",
                    "offset_dx", "offset_dy", "reason"])
        for r in results:
            s = r.scores
            off = r.offset_px or ["", ""]
            w.writerow([r.stencil, r.name, r.type, r.status, r.visible_px,
                        _f(s.get("cad_match")), _f(s.get("contrast_ratio")), _f(s.get("peer_sim")),
                        _f(off[0]), _f(off[1]), r.reason])
    return payload


def _f(v):
    return "" if v in (None, "") else f"{v:.3f}"


_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:32px auto;max-width:1400px;color:#222;padding:0 20px}
h1{font-size:24px;margin-bottom:4px} h2{font-size:19px;margin-top:40px;border-bottom:1px solid #ddd;padding-bottom:6px}
.meta{color:#666;font-size:13px} .pill{display:inline-block;padding:2px 9px;border-radius:10px;font-size:12px;color:#fff;margin-right:6px}
.PRESENT{background:#3cb43c}.ABSENT{background:#e12828}.MISPLACED{background:#ff8c00}.UNCERTAIN{background:#e6c800;color:#222}
.NOT_VERIFIABLE{background:#969696}
img{max-width:100%;border:1px solid #e5e5e5;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%} td,th{border-bottom:1px solid #eee;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f6f6f6} .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
details{margin:6px 0 14px} summary{cursor:pointer;color:#444}
"""


def write_html(path: str, entries: list[dict]) -> None:
    """``entries``: one dict per inspected photo with keys title, payload, images (relative paths)."""
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Part presence inspection</title>"
             f"<style>{_CSS}</style></head><body><h1>Part presence inspection</h1>"
             f"<p class='meta'>CAD render + stencil mask vs. real photograph. Green = present, red = absent, "
             f"orange = misplaced, yellow = needs review. Parts hidden in the CAD view are listed as not verifiable.</p>"]
    for e in entries:
        p = e["payload"]
        s = p["summary"]
        pills = "".join(f"<span class='pill {k}'>{k.replace('_', ' ').lower()}: {v}</span>" for k, v in s.items())
        parts.append(f"<h2>{html.escape(e['title'])}</h2><div>{pills}</div>"
                     f"<p class='meta'>real: {html.escape(p['real_image'])} &nbsp; cad: {html.escape(p['cad_image'])}"
                     f" &nbsp; registration ECC {p['registration']['ecc_score']:.2f}</p>")
        parts.append(f"<img src='{e['images']['summary']}'>")
        parts.append(f"<div class='grid'><img src='{e['images']['1_present_parts']}'>"
                     f"<img src='{e['images']['2_absent_parts']}'></div>")
        rows = "".join(
            f"<tr><td>{r['stencil']}</td><td>{html.escape(r['name'])}</td><td><span class='pill {r['status']}'>"
            f"{r['status'].replace('_', ' ').lower()}</span></td><td>{html.escape(r['reason'])}</td></tr>"
            for r in p["parts"])
        parts.append(f"<details><summary>All {len(p['parts'])} parts listed in the JSON</summary><table>"
                     f"<tr><th>ID</th><th>Part</th><th>Status</th><th>Evidence</th></tr>{rows}</table></details>")
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))

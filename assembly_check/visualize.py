"""Overlays and summary figures."""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .presence import ABSENT, MISPLACED, NOT_VERIFIABLE, PRESENT, UNCERTAIN, PartResult
from .registration import Registration

# BGR
COLORS = {
    PRESENT: (60, 180, 60),
    ABSENT: (40, 40, 225),
    MISPLACED: (0, 140, 255),
    UNCERTAIN: (0, 200, 230),
    NOT_VERIFIABLE: (150, 150, 150),
}
LABELS = {PRESENT: "Present", ABSENT: "Absent", MISPLACED: "Misplaced", UNCERTAIN: "Uncertain",
          NOT_VERIFIABLE: "Not verifiable"}

_FONT_CANDIDATES = [
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def _font(size: int):
    for f in _FONT_CANDIDATES:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _tags(img: np.ndarray, tags: list[tuple[tuple[int, int], str, tuple]], size: int) -> np.ndarray:
    """Draw small filled label boxes centred at the given points (PIL for clean text)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    font = _font(size)
    for (x, y), text, bgr in tags:
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        w, h = r - l, b - t
        pad = max(2, size // 5)
        x0, y0 = int(x - w / 2 - pad), int(y - h / 2 - pad)
        d.rectangle([x0, y0, x0 + w + 2 * pad, y0 + h + 2 * pad], fill=bgr[::-1], outline=(255, 255, 255))
        d.text((x0 + pad - l, y0 + pad - t), text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _paint(img: np.ndarray, labels: np.ndarray, results: list[PartResult], statuses, alpha=0.40,
           thickness=None, tag_size=None, dim_rest=False) -> np.ndarray:
    out = img.copy()
    if dim_rest:
        out = (out * 0.45).astype(np.uint8)
    th = thickness or max(2, img.shape[1] // 900)
    tsz = tag_size or max(14, img.shape[1] // 110)
    overlay = out.copy()
    contours_to_draw, tags = [], []
    object_px = max(1, int(np.count_nonzero(labels)))
    for r in results:
        if r.status not in statuses:
            continue
        m = (labels == r.stencil).astype(np.uint8)
        if not m.any():
            continue
        # Large structural parts (housing, plates) are outlined only so they do
        # not hide the small parts mounted on them.
        large = m.sum() > 0.2 * object_px
        if dim_rest:
            out[m > 0] = img[m > 0]
            overlay[m > 0] = img[m > 0]
        if not large:
            overlay[m > 0] = COLORS[r.status]
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_to_draw.append((cs, COLORS[r.status], 2 if large else 1))
        M = cv2.moments(max(cs, key=cv2.contourArea))
        if M["m00"] > 0:
            tags.append(((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])), str(r.stencil), COLORS[r.status]))
    a = alpha if not dim_rest else min(0.55, alpha + 0.15)
    out = cv2.addWeighted(overlay, a, out, 1 - a, 0)
    for cs, col, k in contours_to_draw:
        cv2.drawContours(out, cs, -1, (255, 255, 255), k * th + 2, cv2.LINE_AA)
        cv2.drawContours(out, cs, -1, col, k * th, cv2.LINE_AA)
    return _tags(out, tags, tsz)


def _draw_offsets(img, results, reg: Registration, labels_cad_centers, th):
    for r in results:
        if r.status != MISPLACED or r.offset_px is None:
            continue
        c = reg.map_points([labels_cad_centers[r.stencil]])[0]
        p0 = (int(c[0]), int(c[1]))
        p1 = (int(c[0] + r.offset_px[0]), int(c[1] + r.offset_px[1]))
        cv2.arrowedLine(img, p0, p1, COLORS[MISPLACED], th + 1, cv2.LINE_AA, tipLength=0.3)
    return img


def object_box(mask: np.ndarray, pad: float = 0.08):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    py, px = int((y1 - y0) * pad), int((x1 - x0) * pad)
    h, w = mask.shape[:2]
    return max(0, y0 - py), min(h, y1 + py), max(0, x0 - px), min(w, x1 + px)


def render_outputs(out_dir: str, title: str, cad: np.ndarray, real: np.ndarray, labels_cad: np.ndarray,
                   reg: Registration, results: list[PartResult]) -> dict[str, str]:
    """Write the overlay images for one inspected photo; returns {kind: path}."""
    os.makedirs(out_dir, exist_ok=True)
    labels_real = reg.warp_cad_to_real(labels_cad, real.shape, nearest=True)
    centers = {r.stencil: ((r.bbox_cad[2] + r.bbox_cad[3]) / 2, (r.bbox_cad[0] + r.bbox_cad[1]) / 2)
               for r in results if r.bbox_cad}
    judged = {PRESENT, ABSENT, MISPLACED, UNCERTAIN}

    cad_all = _paint(cad, labels_cad, results, judged)
    real_all = _paint(real, labels_real, results, judged)
    real_all = _draw_offsets(real_all, results, reg, centers, max(2, real.shape[1] // 900))

    cad_present = _paint(cad, labels_cad, results, {PRESENT})
    real_present = _paint(real, labels_real, results, {PRESENT})
    real_absent = _paint(real, labels_real, results, {ABSENT, MISPLACED, UNCERTAIN}, alpha=0.45, dim_rest=True)
    real_absent = _draw_offsets(real_absent, results, reg, centers, max(2, real.shape[1] // 900))
    cad_absent = _paint(cad, labels_cad, results, {ABSENT, MISPLACED, UNCERTAIN}, alpha=0.45, dim_rest=True)

    bc = object_box(labels_cad > 0)
    br = object_box(labels_real > 0)
    crop = lambda im, b: im[b[0]:b[1], b[2]:b[3]]

    paths = {}

    def save(name, img, max_side=2200):
        s = min(1.0, max_side / max(img.shape[:2]))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        p = os.path.join(out_dir, name)
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 90] if p.endswith(".jpg") else [])
        paths[name.split(".")[0]] = p

    save("overlay_cad.jpg", cad_all)
    save("overlay_real.jpg", real_all)
    save("1_present_parts.jpg", _side_by_side(crop(cad_present, bc), crop(real_present, br),
                                               "CAD - parts verified present", "Real - parts verified present"))
    save("2_absent_parts.jpg", _side_by_side(crop(cad_absent, bc), crop(real_absent, br),
                                              "CAD - where the missing parts belong", "Real - parts absent / flagged"))
    summary = _summary(title, crop(cad_all, bc), crop(real_all, br), results, reg)
    save("summary.png", summary, max_side=3000)
    return paths


def _side_by_side(a: np.ndarray, b: np.ndarray, ta: str, tb: str, height: int = 1100) -> np.ndarray:
    def fit(im):
        s = height / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * s), height), interpolation=cv2.INTER_AREA)
    a, b = fit(a), fit(b)
    gap = np.full((height, 16, 3), 255, np.uint8)
    body = np.hstack([a, gap, b])
    head = np.full((70, body.shape[1], 3), 255, np.uint8)
    pil = Image.fromarray(head)
    d = ImageDraw.Draw(pil)
    f = _font(34)
    d.text((10, 16), ta, font=f, fill=(30, 30, 30))
    d.text((a.shape[1] + 26, 16), tb, font=f, fill=(30, 30, 30))
    return np.vstack([np.array(pil), body])


def _summary(title, cad_img, real_img, results, reg) -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    judged = [r for r in results if r.status != NOT_VERIFIABLE]
    skipped = [r for r in results if r.status == NOT_VERIFIABLE]
    order = {ABSENT: 0, MISPLACED: 1, UNCERTAIN: 2, PRESENT: 3}
    judged.sort(key=lambda r: (order[r.status], r.stencil))

    n_rows = len(judged) + 1
    table_h = 0.26 * n_rows + 0.5
    fig_h = 0.8 + 7.5 + table_h
    fig = plt.figure(figsize=(16, fig_h), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[7.5, table_h], hspace=0.06, wspace=0.03,
                          left=0.02, right=0.98, top=1 - 1.0 / fig_h, bottom=0.01)
    for k, (img, t) in enumerate([(cad_img, "CAD reference (expected parts)"), (real_img, "Real photograph (CAD parts projected via registration)")]):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=12, loc="left")
        ax.axis("off")

    counts = {s: sum(r.status == s for r in results) for s in COLORS}
    head = (f"present {counts[PRESENT]}   ·   absent {counts[ABSENT]}   ·   misplaced {counts[MISPLACED]}   ·   "
            f"uncertain {counts[UNCERTAIN]}   ·   not verifiable {counts[NOT_VERIFIABLE]}   ·   registration ECC "
            f"{reg.score:.2f}{'' if reg.ok else ' (FAILED - identity used)'}")
    fig.text(0.02, 1 - 0.22 / fig_h, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.50 / fig_h, head, fontsize=10.5, color="#333333", va="top")
    fig.legend(handles=[Patch(color=np.array(COLORS[s][::-1]) / 255, label=LABELS[s])
                        for s in (PRESENT, ABSENT, MISPLACED, UNCERTAIN)],
               loc="upper right", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.98, 1 - 0.12 / fig_h))

    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    rows = [[str(r.stencil), r.name[:44], LABELS[r.status], _short_reason(r)] for r in judged]
    if rows:
        tab = ax.table(cellText=rows, colLabels=["ID", "Part", "Status", "Evidence"], loc="upper left",
                       colWidths=[0.04, 0.27, 0.08, 0.61], cellLoc="left")
        tab.auto_set_font_size(False)
        tab.set_fontsize(8.5)
        tab.scale(1, 1.2)
        for (i, j), cell in tab.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if i == 0:
                cell.set_text_props(fontweight="bold")
                cell.set_facecolor("#f2f2f2")
            elif j == 2:
                col = np.array(COLORS[judged[i - 1].status][::-1]) / 255
                cell.set_facecolor((*col, 0.30))
            cell.set_text_props(ha="left")
            cell.PAD = 0.02
    if skipped:
        txt = "Not verifiable from this viewpoint (hidden or only a sliver visible in the CAD view): " + \
              ", ".join(f"{r.stencil}" for r in skipped)
        ax.text(0, 0.02, txt, fontsize=8.5, color="#555555", transform=ax.transAxes, va="bottom", wrap=True)

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def _short_reason(r: PartResult) -> str:
    s = r.scores
    if r.status == PRESENT and "peer_sim" in s:
        return f"matches its peers (sim {s['peer_sim']:.2f}); CAD match {s['cad_match']:.2f}"
    if r.status == PRESENT:
        return f"CAD match {s['cad_match']:.2f}, contrast ratio {s['contrast_ratio']:.2f}"
    if r.status == ABSENT and "peer_sim" in s:
        return (f"unlike its peers (sim {s['peer_sim']:.2f} vs {s['peer_typical']:.2f}); CAD match "
                f"{s['cad_match']:.2f}; no displaced copy (best {s['displaced_sim']:.2f})")
    if r.status == MISPLACED:
        return f"found offset by ({r.offset_px[0]:+.0f}, {r.offset_px[1]:+.0f}) px, sim {s['displaced_sim']:.2f}"
    return r.reason[:110]

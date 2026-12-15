"""Per-part presence decision.

For every part that is visible in the CAD view we look at the same location in
the (registered) photo and collect three kinds of evidence, all from DINOv2
patch features:

* CAD agreement ``match``: cosine similarity between the part region in
  the photo and the same region in the CAD render. Cross-domain, so its absolute
  level varies by part type, but it is comparable between instances of a type.
* Relative contrast ``ratio``: how much the part stands out from its immediate
  surroundings in the photo, divided by how much it stands out in the render.
  Each side is compared within its own domain, so the render/photo gap cancels.
  A missing part tends to blend into the host surface (ratio << 1).
* Peer consistency: repeated parts (bolts, nuts, washers) of one type must
  look alike in the photo. Instances are clustered in the photo's own feature
  space. The cluster that agrees best with the CAD is the reference. Instances
  outside it are checked for being displaced before being called absent.

Unique parts with no peers are decided by the absolute ``match``/``ratio``
rule, which is deliberately conservative and returns UNCERTAIN in the grey zone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .features import PatchFeatureExtractor, square_crop, unit
from .parts import NOT_IN_VIEW, OCCLUDED, VISIBLE, Part, clean_labels, default_min_visible_px
from .registration import Registration, register

PRESENT = "PRESENT"
ABSENT = "ABSENT"
MISPLACED = "MISPLACED"
UNCERTAIN = "UNCERTAIN"
NOT_VERIFIABLE = "NOT_VERIFIABLE"


@dataclass
class Config:
    model_name: str = "facebook/dinov2-small"
    input_size: int = 560            # crop size fed to the ViT (40 x 40 patches)
    context_small: float = 4.0       # crop side / part size for small parts
    context_large: float = 1.25      # ... for large parts (housing, plates)
    large_part_frac: float = 0.15    # a part is "large" above this fraction of the image side
    min_visible_px: int | None = None

    cad_group_sim: float = 0.75      # same type AND CAD-look similarity -> peer group
    cluster_link: float = 0.60       # average-linkage threshold in the photo feature space
    peer_absent: float = 0.55        # outlier with peer similarity below this -> absent
    match_margin: float = 0.02       # ... or CAD agreement below the reference by this much
    found_ratio: float = 0.90        # displaced copy must reach this share of the typical peer level
    min_shift_patches: float = 1.5

    abs_present_match: float = 0.45
    abs_present_ratio: float = 0.80
    abs_absent_match: float = 0.35
    abs_absent_ratio: float = 0.50


@dataclass
class PartResult:
    stencil: int
    name: str
    type: str
    status: str
    reason: str
    visible_px: int
    bbox_cad: list[int] | None = None          # y0, y1, x0, x1 in CAD pixels
    group: int | None = None
    scores: dict = field(default_factory=dict)
    offset_px: list[float] | None = None       # dx, dy in real-image pixels (MISPLACED only)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["scores"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.scores.items()}
        if d["offset_px"] is not None:
            d["offset_px"] = [round(v, 1) for v in d["offset_px"]]
        return d


@dataclass
class _Evidence:
    part: Part
    crop: tuple[int, int, int]      # y, x, side in CAD pixels
    core: np.ndarray                # bool G x G
    ring: np.ndarray
    cad_core: np.ndarray            # feature vectors
    cad_ring: np.ndarray
    real_feats: np.ndarray | None = None
    real_core: np.ndarray | None = None
    match: float = 0.0
    ratio: float = 0.0


class Inspector:
    """Holds everything derived from the CAD side so several photos can be checked cheaply."""

    def __init__(self, cad: np.ndarray, stencil: np.ndarray, part_map: dict[int, str],
                 config: Config | None = None, extractor: PatchFeatureExtractor | None = None):
        self.cfg = config or Config()
        self.cad = cad
        self.stencil = stencil
        self.part_map = part_map
        self.extractor = extractor or PatchFeatureExtractor(self.cfg.model_name, self.cfg.input_size)
        G = self.extractor.grid

        min_px = self.cfg.min_visible_px or default_min_visible_px(stencil.shape)
        self.min_visible_px = min_px
        self.labels, self.parts = clean_labels(stencil, part_map, min_px)
        self.foreground = (stencil > 0).astype(np.uint8) * 255

        img_side = min(cad.shape[:2])
        self.evidence: list[_Evidence] = []
        crops = []
        for p in self.parts:
            if p.visibility != VISIBLE:
                continue
            ctx = self.cfg.context_large if p.size > self.cfg.large_part_frac * img_side else self.cfg.context_small
            side = max(int(p.size * ctx), 64)
            cx, cy = p.center
            y, x = int(cy - side / 2), int(cx - side / 2)

            pm = self._grid_mask(self.labels == p.stencil, y, x, side, G)
            fg = self._grid_mask(self.stencil > 0, y, x, side, G)
            core = pm > 0.75
            if core.sum() < 2:
                core = pm >= 0.6 * pm.max()
            near = cv2.dilate((pm > 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ring = (pm < 0.05) & near & (fg > 0.9)
            if ring.sum() < 4:
                ring = (pm < 0.05) & near
            self.evidence.append(_Evidence(p, (y, x, side), core, ring, None, None))
            crops.append(square_crop(cad, y, x, side, self.extractor.size))

        if crops:
            feats = self.extractor(crops)
            for ev, f in zip(self.evidence, feats):
                ev.cad_core = unit(f[ev.core].mean(0))
                ev.cad_ring = unit(f[ev.ring].mean(0))
        self.groups = self._peer_groups()

    @staticmethod
    def _grid_mask(mask: np.ndarray, y: int, x: int, side: int, G: int) -> np.ndarray:
        """Fraction of each ViT patch covered by ``mask`` inside the crop window."""
        crop = square_crop(mask.astype(np.float32), y, x, side, 8 * G)
        return cv2.resize(crop, (G, G), interpolation=cv2.INTER_AREA)

    def _peer_groups(self) -> list[list[int]]:
        """Indices into self.evidence: same normalised type name and similar CAD appearance."""
        by_type: dict[str, list[int]] = {}
        for i, ev in enumerate(self.evidence):
            by_type.setdefault(ev.part.type_key, []).append(i)
        groups = []
        for idx in by_type.values():
            # connected components on the "looks alike in CAD" graph
            unseen = set(idx)
            while unseen:
                stack = [unseen.pop()]
                comp = []
                while stack:
                    a = stack.pop()
                    comp.append(a)
                    for b in list(unseen):
                        if float(self.evidence[a].cad_core @ self.evidence[b].cad_core) >= self.cfg.cad_group_sim:
                            unseen.remove(b)
                            stack.append(b)
                groups.append(sorted(comp, key=lambda k: self.evidence[k].part.stencil))
        return groups

    # ------------------------------------------------------------------ per photo
    def inspect(self, real: np.ndarray):
        reg = register(self.cad, real, self.foreground)
        warped = reg.warp_real_to_cad(real, self.cad.shape)

        crops = [square_crop(warped, *ev.crop, self.extractor.size) for ev in self.evidence]
        feats = self.extractor(crops) if crops else []
        for ev, f in zip(self.evidence, feats):
            ev.real_feats = f
            ev.real_core = unit(f[ev.core].mean(0))
            real_ring = unit(f[ev.ring].mean(0))
            ev.match = float(ev.real_core @ ev.cad_core)
            d_real = 1.0 - float(ev.real_core @ real_ring)
            d_cad = 1.0 - float(ev.cad_core @ ev.cad_ring)
            ev.ratio = d_real / max(d_cad, 0.02)

        results: dict[int, PartResult] = {}
        for gid, group in enumerate(self.groups):
            if len(group) == 1:
                ev = self.evidence[group[0]]
                results[ev.part.stencil] = self._absolute(ev, None)
            else:
                for r in self._decide_group(group, gid, reg):
                    results[r.stencil] = r

        out = []
        for p in self.parts:
            if p.stencil in results:
                out.append(results[p.stencil])
                continue
            if p.visibility == NOT_IN_VIEW:
                why = "not visible from this viewpoint (fully hidden in the CAD view)"
            else:
                why = f"only {p.visible_px} px visible in the CAD view (< {self.min_visible_px}); cannot be judged from this viewpoint"
            out.append(PartResult(p.stencil, p.name, p.type_key, NOT_VERIFIABLE, why, p.visible_px,
                                  list(p.bbox) if p.bbox else None))
        return reg, out

    def _scores(self, ev: _Evidence, **extra) -> dict:
        return {"cad_match": ev.match, "contrast_ratio": ev.ratio, **extra}

    def _absolute(self, ev: _Evidence, gid: int | None, note: str = "") -> PartResult:
        c = self.cfg
        if ev.match >= c.abs_present_match or ev.ratio >= c.abs_present_ratio:
            status = PRESENT
            why = f"matches the CAD appearance (match {ev.match:.2f}, contrast ratio {ev.ratio:.2f})"
        elif ev.match < c.abs_absent_match and ev.ratio < c.abs_absent_ratio:
            status = ABSENT
            why = (f"region does not resemble the CAD part (match {ev.match:.2f}) and blends into its "
                   f"surroundings (contrast ratio {ev.ratio:.2f})")
        else:
            status = UNCERTAIN
            why = f"weak evidence either way (match {ev.match:.2f}, contrast ratio {ev.ratio:.2f})"
        p = ev.part
        return PartResult(p.stencil, p.name, p.type_key, status, note + why, p.visible_px, list(p.bbox), gid,
                          self._scores(ev))

    def _decide_group(self, group: list[int], gid: int, reg: Registration) -> list[PartResult]:
        c = self.cfg
        evs = [self.evidence[i] for i in group]
        clusters = _average_linkage([e.real_core for e in evs], c.cluster_link)
        mean_match = [float(np.mean([evs[k].match for k in cl])) for cl in clusters]
        ref = int(np.argmax([m + 1e-3 * len(cl) for m, cl in zip(mean_match, clusters)]))
        ref_members = clusters[ref]
        ref_match = mean_match[ref]
        ref_ratio = float(np.mean([evs[k].ratio for k in ref_members]))

        # The reference cluster itself must look like the CAD part; otherwise every
        # instance may be missing in the same way and we fall back to the absolute rule.
        if not (ref_match >= c.abs_present_match or ref_ratio >= c.abs_present_ratio):
            note = "no instance of this type clearly matches the CAD; "
            return [self._absolute(e, gid, note) for e in evs]

        ref_vec = unit(np.mean([evs[k].real_core for k in ref_members], 0))
        peer_of = {}
        for k in ref_members:
            others = [evs[j].real_core for j in ref_members if j != k]
            peer_of[k] = float(evs[k].real_core @ unit(np.mean(others, 0))) if others else 1.0
        ref_level = float(np.mean(list(peer_of.values()))) if len(ref_members) > 1 else 0.8
        tname = evs[0].part.type_key
        n_ref = len(ref_members)

        out = []
        for k, ev in enumerate(evs):
            p = ev.part
            if k in ref_members:
                peer = peer_of[k]
                why = (f"consistent with {n_ref - 1} other '{tname}' instance(s) (peer sim {peer:.2f}) "
                       f"and with the CAD (match {ev.match:.2f})") if n_ref > 1 else \
                      f"best CAD agreement among the '{tname}' instances (match {ev.match:.2f})"
                out.append(PartResult(p.stencil, p.name, p.type_key, PRESENT, why, p.visible_px, list(p.bbox), gid,
                                      self._scores(ev, peer_sim=peer)))
                continue

            peer = float(ev.real_core @ ref_vec)
            d_match = ref_match - ev.match
            best, shift = self._search_displaced(ev, ref_vec)
            scores = self._scores(ev, peer_sim=peer, peer_typical=ref_level, displaced_sim=best)
            shift_mag = float(np.hypot(*shift))

            if best >= c.found_ratio * ref_level and shift_mag >= c.min_shift_patches:
                px = ev.crop[2] / self.extractor.grid
                cx, cy = p.center
                a, b = reg.map_points([[cx, cy], [cx + shift[0] * px, cy + shift[1] * px]])
                off = [float(b[0] - a[0]), float(b[1] - a[1])]
                why = (f"not at its expected location; a matching '{tname}' was found offset by "
                       f"({off[0]:+.0f}, {off[1]:+.0f}) px (sim {best:.2f})")
                out.append(PartResult(p.stencil, p.name, p.type_key, MISPLACED, why, p.visible_px, list(p.bbox),
                                      gid, scores, off))
            elif peer < c.peer_absent or d_match >= c.match_margin:
                why = (f"does not look like the other '{tname}' instances (peer sim {peer:.2f} vs "
                       f"{ref_level:.2f} typical) and agrees less with the CAD (match {ev.match:.2f} vs "
                       f"{ref_match:.2f}); no displaced copy nearby (best {best:.2f})")
                out.append(PartResult(p.stencil, p.name, p.type_key, ABSENT, why, p.visible_px, list(p.bbox), gid,
                                      scores))
            else:
                why = (f"differs from the other '{tname}' instances (peer sim {peer:.2f}) but CAD agreement "
                       f"is similar (match {ev.match:.2f} vs {ref_match:.2f}); needs review")
                out.append(PartResult(p.stencil, p.name, p.type_key, UNCERTAIN, why, p.visible_px, list(p.bbox),
                                      gid, scores))
        return out

    def _search_displaced(self, ev: _Evidence, ref_vec: np.ndarray):
        """Slide the part footprint over the photo's similarity-to-peers map.

        Returns the best mean similarity within half a part size of the expected
        location and the shift (in patches) at which it occurs.
        """
        sim = (ev.real_feats @ ref_vec).astype(np.float32)
        ys, xs = np.nonzero(ev.core)
        k = ev.core[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
        k /= k.sum()
        resp = cv2.filter2D(sim, -1, k, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        y0, x0 = ys.min(), xs.min()
        R = max(2, int(round(0.5 * max(k.shape))))
        ya, xa = max(0, y0 - R), max(0, x0 - R)
        win = resp[ya:y0 + R + 1, xa:x0 + R + 1]
        # positions where the footprint would leave the crop are not valid
        valid = np.zeros_like(win, bool)
        hmax, wmax = sim.shape[0] - k.shape[0], sim.shape[1] - k.shape[1]
        for iy in range(win.shape[0]):
            for ix in range(win.shape[1]):
                valid[iy, ix] = (ya + iy) <= hmax and (xa + ix) <= wmax
        win = np.where(valid, win, -1.0)
        iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
        return float(win[iy, ix]), (float(xa + ix - x0), float(ya + iy - y0))


def _average_linkage(vectors: list[np.ndarray], threshold: float) -> list[list[int]]:
    """Agglomerative clustering on cosine similarity, average linkage, stop below ``threshold``."""
    V = np.stack(vectors)
    S = V @ V.T
    clusters = [[i] for i in range(len(vectors))]
    while len(clusters) > 1:
        best, pair = -2.0, None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                s = float(S[np.ix_(clusters[a], clusters[b])].mean())
                if s > best:
                    best, pair = s, (a, b)
        if best < threshold:
            break
        a, b = pair
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
    return clusters

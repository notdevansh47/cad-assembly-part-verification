# CAD-to-Real Part Presence Verification

Given a photograph of a physical assembly, a render of its CAD model from the same viewpoint, a stencil mask of the render, and the list of parts (stencil value → name), this tool decides for every listed part whether it is **present** or **absent** in the real assembly. It produces highlighted overlays on both the CAD image and the real image.

* **Problem Statement 1** (working code): this repository, described below.
* **Problem Statement 2** (position / dimension verification): high-level architecture in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Test 1: washer + bolt removed | TestCase 2: two plate bolts missing |
|---|---|
| ![](docs/images/tc1_test1_absent_parts.jpg) | ![](docs/images/tc2_absent_parts.jpg) |

---

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt

# inspect every case folder found below data/
python -m assembly_check --data data --out outputs

# or point at explicit files (several real photos can be given)
python -m assembly_check --cad X_CAD.png --mask X_Mask.png \
    --parts X_PartNamesToPixelMap.json --real X_Real.jpeg --out outputs

# score against the annotated ground truth / stress test
python eval/evaluate.py outputs
python eval/robustness.py data
```

The DINOv2-small backbone (~90 MB) is downloaded from Hugging Face on first use. Everything runs on CPU: about 20–30 s per 12 MP photo on a laptop, a few seconds on a GPU.

### Inputs

A case folder holds one CAD render, one mask, one part JSON and one or more real photos. Both naming schemes are recognised:

| | spec naming | naming in the shared data |
|---|---|---|
| Real photo(s) | `<id>_Real.jpeg` | `BG_00*.png` |
| CAD render | `<id>_CAD.png` | `FG_00.png` |
| Stencil mask | `<id>_Mask.png` | `Mask_00_00.bmp` |
| Part list | `<id>_PartNamesToPixelMap.json` | `0000.json` |

The stencil value is read from whichever mask channel carries it (red in the sample data).

### Outputs (per real photo)

| File | Content |
|---|---|
| `1_present_parts.jpg` | CAD and real image side by side, parts verified **present** highlighted in green (requirement 1) |
| `2_absent_parts.jpg` | Parts **absent** highlighted in red on the real image, and where they belong on the CAD image (requirement 2) |
| `summary.png` | Both views with every decision, plus a table of the evidence per part |
| `overlay_cad.jpg`, `overlay_real.jpg` | Full-resolution overlays |
| `results.json`, `results.csv` | Status, scores and reasoning for every part in the JSON; registration homography |
| `report.html` (top level) | All cases and photos in one page |

Each part gets one of these statuses:

| Status | Meaning |
|---|---|
| `PRESENT` | Part verified present at its expected location |
| `ABSENT` | Part missing, or not recognisable at its expected location |
| `MISPLACED` | A matching part was found near, but not at, the expected location |
| `UNCERTAIN` | Weak evidence either way; send to review |
| `NOT_VERIFIABLE` | Hidden, or only a sliver visible, from this viewpoint; no claim is made |

---

## 2. Method

### 2.1 What makes this harder than an image diff

* **Domain gap.** The CAD render (dark blue paint, black bolts, black background) looks nothing like the photo (grey paint, zinc-plated bolts, cluttered background). Pixel or colour comparison between the two is meaningless.
* **No golden image.** There is no photo of a known-good assembly to compare against, so the CAD is the only reference.
* **Imperfect alignment.** The render is close to the photo's viewpoint but not exact. A homography fixes most of it, but a 3D box still leaves some parallax.
* **Real-world variation.** Bolt heads are rotated differently than in the CAD and carry stamped markings.
* **Noisy stencil.** The mask is anti-aliased: pixels on part boundaries take intermediate values that collide with other part IDs, producing 1-px "ghost" parts.
* **Occlusion.** Many listed parts (inner nuts, hidden bolts) are not visible from this viewpoint at all.

### 2.2 Pipeline

```
CAD render + stencil ─┬─► stencil cleaning ─► visibility gate ─► peer groups (type + CAD look)
                      │                                                │
real photo ───────────┴─► ECC registration ─► warp photo to CAD frame  │
                                               │                       │
                                   DINOv2 patch features (CAD + photo crops per part)
                                               │
                    ┌──────────────────────────┼──────────────────────────┐
              CAD agreement            relative contrast            peer consistency
           (photo vs render)      (part vs. its surroundings,     (cluster same-type parts
                                    photo / render ratio)           in the photo's own space)
                    └──────────────────────────┼──────────────────────────┘
                                   decision + displacement search
                                               │
                         PRESENT / ABSENT / MISPLACED / UNCERTAIN / NOT_VERIFIABLE
```

1. **Stencil cleaning and visibility gate** ([parts.py](assembly_check/parts.py))
   * A 3×3 morphological opening and a connected-component size filter remove the anti-aliasing debris.
   * Parts with less than 0.01 % of the image visible (minimum 800 px) are reported as `NOT_VERIFIABLE` instead of being guessed. Here that covers 18/32 parts in TestCase1 and 24/32 in TestCase2.

2. **Registration** ([registration.py](assembly_check/registration.py))
   * The CAD-to-photo homography is estimated coarse-to-fine (1/8 → 1/4 → 1/2 resolution) with ECC maximisation.
   * ECC runs on *locally contrast-normalised gradient magnitude* images, so only edge geometry matters, not colour.
   * It is restricted to a band around the rendered object. A plausibility check rejects degenerate solutions.

3. **Features** ([features.py](assembly_check/features.py)). For every verifiable part, a square context crop (4× the part size; 1.25× for large housings) is cut from the CAD render and from the registered photo, then encoded with DINOv2 ViT-S/14 into a 40×40 grid of patch descriptors. The part's stencil footprint on that grid defines a *core* (inside the part) and a *ring* (immediately around it).

4. **Evidence** ([presence.py](assembly_check/presence.py))
   * **CAD agreement**: cosine similarity between the photo core and the CAD core. Its absolute level depends on the part type because of the domain gap, but it is comparable between instances of one type.
   * **Relative contrast**: how much the part differs from its ring in the photo, divided by the same quantity in the render. Each comparison stays inside one domain. A removed part blends into the host surface, so the ratio drops.
   * **Peer consistency**: parts of the same type (name with the instance suffix stripped) that also look alike in the CAD form a peer group, e.g. the five front washers or the five bolt heads. Within a group, instances are clustered by their photo descriptors (average linkage). This comparison is entirely within the photo, so the render/photo gap disappears.

5. **Decision**
   * **Peer groups.** The cluster with the best CAD agreement is the reference, and its members are `PRESENT`. Every other instance is an outlier. A dense similarity search over its neighbourhood looks for a displaced copy (`MISPLACED` if found). Otherwise the outlier is `ABSENT` if it is unlike its peers or agrees less with the CAD, and `UNCERTAIN` if not. If even the reference cluster does not resemble the CAD, the whole group falls back to the absolute rule.
   * **Unique parts** (housing, plate, inner nut). An absolute, deliberately conservative rule on CAD agreement and relative contrast, with an `UNCERTAIN` band in between.

Every decision carries a human-readable reason and its scores (in `results.json` and the summary table), so a reviewer can see *why* a part was flagged.

### 2.3 Why this design

* **Zero training data.** Only the CAD render and the photo are used, and the backbone is generic. New products need no training, just their render, mask and JSON.
* **Robust to the domain gap.** The strongest signals compare like with like: photo vs. photo (peers) and photo-contrast vs. render-contrast. Cross-domain similarity is only used *relatively*.
* **Honest about visibility.** Parts that cannot be seen are reported as such instead of being guessed.
* **Explainable.** Every decision comes with interpretable scores and overlays.

---

## 3. Results on the provided data

Ground truth was annotated by visual inspection of the photos ([eval/ground_truth.json](eval/ground_truth.json)).

| Photo | What was changed | Flagged by the tool | Verdict |
|---|---|---|---|
| TestCase1 `BG_00` | nothing (reference) | none, 14/14 verifiable parts present | ✓ |
| TestCase1 `BG_00_TestImage` | top-right washer + bolt removed | 10 `large_washer_1`, 24 `hex nut … 1.021` ABSENT | ✓ |
| TestCase1 `BG_00_TestImage2` | top-right washer + bolt re-pasted rotated, shifted and degraded | 10, 24 ABSENT (not found at the nominal pose; best displaced match 0.59 / 0.53 vs 0.85 typical) | ✓ |
| TestCase1 `BG_00_TestImage3` | top-left bolt head scribbled over, washer intact | 25 `hex nut … 1.017` ABSENT, washer 7 still PRESENT | ✓ |
| TestCase2 `BG_00` | upper two plate bolts missing (holes visible) | 30 `Bolts_M8_2`, 31 `Bolts_M8_1` ABSENT | ✓ |

**64/64 verifiable part decisions are correct, with no false alarms, no misses and nothing sent to review.**

The gap between the classes is wide. Every present instance in a peer group has peer similarity ≥ 0.76, and every flagged instance ≤ 0.62 (clean removals 0.40–0.45; the degraded re-paste in Test 2 is the closest case at 0.59–0.62).

**Robustness** ([eval/robustness.py](eval/robustness.py)). Each photo was re-run with:
* darker exposure (gamma 1.6, ×0.8);
* Gaussian blur σ = 2 plus JPEG quality 40;
* half resolution;
* 3° rotation, 2 % scale and a 40 px shift.

All 16 perturbed runs produce exactly the same decisions.

| Reference photo (all present) | Test 3: defaced bolt |
|---|---|
| ![](docs/images/tc1_reference_summary.jpg) | ![](docs/images/tc1_test3_summary.jpg) |

| Test 2: re-pasted, rotated fastener | TestCase 2 |
|---|---|
| ![](docs/images/tc1_test2_summary.jpg) | ![](docs/images/tc2_summary.jpg) |

---

## 4. Limitations and next steps

* **Small calibration set.** Thresholds were set on five photos of two assemblies, although the margins above are large. A labelled set, real plus synthetic variants rendered from the CAD with parts removed or shifted, is needed to calibrate them for production. See the architecture, §4.1.
* **Single view.** Parts hidden in this view are reported `NOT_VERIFIABLE`. Covering them needs more views (view planning from the CAD).
* **Planar alignment.** Registration is a 2D homography, which leaves parallax on deep objects. Re-rendering the CAD at an estimated 6-DoF pose removes it (architecture, §4.3–4.4).
* **Same-type confusion.** Peer consistency cannot tell a wrong part from a right part of the same look. That is a dimension check (M8 vs M10), part of Problem Statement 2.
* **MISPLACED is coarse.** The displacement search resolves offsets at about one ViT patch. Metric position checks are the subject of Problem Statement 2.

---

## 5. Repository layout

```
assembly_check/
  io_utils.py       input discovery and loading (mask channel / JSON format detection)
  parts.py          stencil cleaning, visibility gate, part-type normalisation
  registration.py   coarse-to-fine ECC homography on edge images
  features.py       DINOv2 patch features
  presence.py       evidence and decision logic
  visualize.py      overlays and summary figure
  report.py         JSON / CSV / HTML
  cli.py            command-line entry point (python -m assembly_check)
eval/
  ground_truth.json annotated expected-absent parts
  evaluate.py       scores an output folder against the ground truth
  robustness.py     perturbation stress test
docs/
  ARCHITECTURE.md   Problem Statement 2: position and dimension verification
  images/           figures used in this README
```

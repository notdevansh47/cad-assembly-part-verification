# Problem Statement 2: Position and Dimension Verification against CAD

## 1. Goal

Problem Statement 1 answers "is part *P* there?". This step extends it to:

| Question | Output per part | Typical tolerance (fasteners / brackets) |
|---|---|---|
| Is it where the CAD says it should be? | translation error Δx, Δy, Δz (mm) in the assembly frame | ±0.5 – 2 mm |
| Is it oriented correctly? | rotation error (deg), symmetry-aware | ±2 – 5° |
| Does it have the right dimensions? | measured key dimensions vs. nominal (mm), surface deviation map | ±0.2 – 1 mm |
| Is it the right part? | type/variant confirmation (e.g. M8 vs M10, washer present under bolt) | n/a |

Each check returns PASS, FAIL or REVIEW, together with the measured value, its uncertainty, and the overlays that justify it.

## 2. What changes compared to presence checking

1. **Pixels are not millimetres.** Presence can be decided in image space. Position and size need a *metric* model of the camera and the object pose. The camera must be calibrated (intrinsics + lens distortion), and the assembly's 6-DoF pose must be estimated, not just a 2D homography.
2. **The reference must be rendered at the measured pose.** In PS1 the CAD view was rendered once and aligned with a homography. That leaves residual parallax of tens of pixels on a 3D object (visible on the box rim). For metrology, the CAD is re-rendered (mask, depth, edges) from the *estimated* camera pose, so every pixel of the expected image has a known 3D point.
3. **A part has to be measured relative to its mating parts, not the image.** A bolt that is 1 mm off is judged against the hole/plate it sits in, i.e. in the assembly coordinate frame.
4. **Symmetry and occlusion.** Hex heads are 60° symmetric and washers are rotationally symmetric, so orientation error must be computed modulo the part's symmetry group. Parts hidden in one view need another view; PS1 already shows that 18 of 32 parts in TestCase1 are not verifiable from a single viewpoint.
5. **Uncertainty matters as much as the value.** A 0.4 mm deviation measured with ±0.5 mm uncertainty cannot be called a pass or a fail, so it goes to REVIEW.

## 3. Architecture overview

```mermaid
flowchart LR
  subgraph OFF["Offline: per product / CAD revision"]
    CAD["CAD assembly<br/>(STEP / glTF + BOM)"] --> KB["Part knowledge base<br/>IDs, nominal poses, symmetry,<br/>key dimensions + tolerances (PMI)"]
    CAD --> RND["Renderer<br/>(mask / depth / normals / edges)"]
    RND --> SYN["Synthetic data<br/>(missing / shifted / rotated /<br/>wrong-size variants)"]
    SYN --> TRN["Model training & threshold calibration"]
  end

  subgraph ON["Online: per inspection"]
    ACQ["Acquisition<br/>calibrated RGB (+ depth),<br/>1..N views"] --> GP["Global 6-DoF pose<br/>coarse retrieval -> render-and-compare refine"]
    KB --> GP
    GP --> EXP["Expected scene<br/>re-render CAD at measured pose"]
    EXP --> PRES["Presence (PS1 module)"]
    PRES --> SEG["Per-part segmentation<br/>(CAD-prompted)"]
    SEG --> LP["Per-part local pose<br/>+ dimension measurement"]
    LP --> DEV["Deviation in assembly frame<br/>symmetry-aware, with uncertainty"]
    KB --> DEV
    DEV --> DEC["Tolerance decision<br/>PASS / FAIL / REVIEW"]
    DEC --> REP["Report + overlays<br/>+ deviation heat-maps"]
  end

  TRN -.-> GP
  TRN -.-> SEG
  REP -.-> FB["Operator feedback<br/>-> data loop"]
  FB -.-> TRN
```

## 4. Components

### 4.1 Offline: CAD knowledge base and renderer

* **Assembly parsing.** Read the STEP/glTF assembly tree. For every instance, store its ID (the same ID as the stencil value used in PS1), part type, nominal 4×4 pose in the assembly frame, mating features (hole axis, contact plane), symmetry group (C6 for hex heads, SO(2) for washers, none for brackets), and key dimensions with tolerances. These come from PMI/GD&T if the CAD carries them, or from a small per-part-type tolerance table if not.
* **Renderer** (Blender/BlenderProc, pyrender or Open3D). Given intrinsics *K* and a pose, it produces the stencil mask, depth, normals and silhouette/crease edge maps. This is the same mechanism that produced the `*_Mask` and `*_CAD` images we received, now driven by the measured pose.
* **Synthetic variants** for training and threshold calibration: parts removed, shifted by ±0.5…5 mm, rotated, swapped for a neighbouring size (M8↔M10), plus domain randomisation of materials and lighting. Fully synthetic training has been shown to reach production-grade accuracy for assembly inspection [6–8].

### 4.2 Acquisition and calibration

* Fixed inspection cell (preferred) or guided handheld capture. Calibrate intrinsics and distortion with a ChArUco board and re-verify per shift.
* **Resolution budget.** In TestCase1 a large washer spans about 280 px. Assuming ISO 7093 M10 (Ø30 mm), that is roughly **0.1 mm per pixel** at the part plane. With sub-pixel edge fitting this supports ±0.3 mm position checks; tighter tolerances need a closer or telecentric lens or a depth sensor.
* **Optional depth** (structured light or active stereo) gives direct metric 3D for dimension checks and makes the pose estimate robust to texture-less paint.
* **View planning.** From the CAD, compute the minimum set of viewpoints in which every part has enough visible area (the PS1 visibility gate, evaluated in simulation), then capture those views.

### 4.3 Global 6-DoF pose of the assembly

1. **Coarse pose.** Retrieve the nearest rendered template using DINOv2 descriptors, or use a model-based novel-object pose estimator such as FoundationPose (RGB-D) [1], or GigaPose / MegaPose (RGB) [2, 3].
2. **Refinement.** Iterate render-and-compare: dense matches between the photo and the rendering (e.g. LightGlue / RoMa) are lifted to 3D using the rendered depth and solved with PnP + RANSAC, then polished with an edge/silhouette alignment cost. The PS1 ECC step is the 2D special case of this.
3. **Quality gate.** Reprojection error, silhouette IoU and number of inliers. If the gate fails, re-capture rather than measure.

Output: camera-from-assembly pose **T_ca** with covariance.

### 4.4 Expected scene and presence

Re-render stencil, depth and edges at **T_ca**, which gives pixel-accurate expected masks with no parallax. Run the PS1 presence module on them. Only parts that are present (or MISPLACED, see below) go on to measurement.

### 4.5 Per-part segmentation

Use the projected CAD mask/box as a prompt to SAM 2 [5], or to a detector trained on the synthetic data, to obtain the part's actual silhouette in the photo. The prompt is deliberately generous (dilated by the maximum expected displacement), so a shifted part is still captured.

### 4.6 Per-part local pose and dimensions

| Measurement | 2D path (RGB only) | 3D path (RGB-D / multi-view) |
|---|---|---|
| **Position** | Align the rendered part silhouette/edges to the observed ones within the ROI. Similarity search (tx, ty, θ, s) using chamfer distance on edges, or the DINOv2 dense-similarity search already used in PS1 for MISPLACED. Back-project with the depth of the mating surface to get mm. | Local render-and-compare / ICP of the part model, initialised at its nominal pose and constrained by its degrees of freedom (e.g. a bolt moves in the plate plane and along its axis). |
| **Orientation** | θ from the similarity fit, reduced modulo the symmetry group. | Full rotation error, symmetry-aware (minimum over the symmetry group). |
| **Dimensions** | Scale *s* of the silhouette fit vs. the rendered nominal gives the apparent size ratio. Sub-pixel edge fitting of key features (circle fit for washer Ø, hex across-flats) converted with the local mm/px from the depth map. | Fit primitives (cylinder, plane, circle) to the part's point cloud, and compute per-point distance to the CAD surface to produce a CMM-style deviation heat map. |
| **Wrong variant** | Compare measured key dimensions against the catalogue of variants, e.g. a washer Ø of 24 mm indicates M8 instead of M10. | Same, using the 3D measurements. |

### 4.7 Deviation, uncertainty and decision

* Express each part's measured pose in the assembly frame: **ΔT = T_nominal⁻¹ · T_measured**, giving Δt (mm) and Δr (°, minimised over the symmetry group). Also compute the deviation relative to the mating feature, e.g. bolt axis vs. hole axis.
* **Uncertainty budget**, propagated per measurement: calibration error + global pose covariance + edge localisation noise + depth noise.
* **Decision with guard bands** (ISO 14253-1 style):
  * PASS if |dev| + U ≤ tol
  * FAIL if |dev| − U > tol
  * otherwise REVIEW
* Thresholds of the learned components are calibrated on labelled data (synthetic + real) to a target false-reject rate. Repeatability is verified with a Gauge R&R study before production use.

### 4.8 Reporting and data loop

* Per part: status, measured vs. nominal values with uncertainty, an overlay of the expected vs. observed silhouette, an offset arrow, and a deviation heat map.
* The JSON/CSV schema extends the one PS1 already writes (`results.json`).
* Operator decisions on REVIEW cases are stored and fed back for re-training and threshold re-calibration (active learning). A new CAD revision automatically regenerates the knowledge base, renders and synthetic data.

## 5. Phased delivery

| Phase | Inputs needed | Delivers | Builds on PS1 |
|---|---|---|---|
| **1. 2D deviation (near term)** | Current data: RGB + CAD render + mask; one known reference dimension per face | Per-part offset (px → mm via a known CAD dimension on the same plane), in-plane rotation, apparent scale; MISPLACED / WRONG-SIZE flags | Registration, stencil cleaning, peer groups, DINOv2 displacement search |
| **2. Calibrated 6-DoF** | Calibrated camera, CAD geometry (STEP/glTF), renderer in the loop | Assembly pose, parallax-free expected masks, per-part 6-DoF deviation in mm/deg with uncertainty | Presence module runs on re-rendered masks |
| **3. Metrology grade** | Depth sensor or multi-view, PMI/tolerances | Dimension checks, deviation heat maps, guard-banded PASS/FAIL, Gauge R&R validated | — |

## 6. Technology choices

| Concern | Choice | Why |
|---|---|---|
| Rendering | BlenderProc / pyrender | Physically based, scriptable, same tool for synthetic data |
| Global pose | FoundationPose (RGB-D) or GigaPose + MegaPose refiner (RGB) | Zero-shot from CAD, no per-product training [1–4] |
| Matching render↔photo | DINOv2 features, LightGlue / RoMa | Robust across the render/photo domain gap |
| Segmentation | SAM 2 prompted by projected CAD masks | No training per part; prompt carries the identity |
| Presence | PS1 module (DINOv2 peer consistency + CAD agreement) | Training-free, explainable |
| Anomaly / damage (optional) | AnomalyDINO / PatchCore on golden samples [9] | Catches defects that the CAD does not describe |
| 3D measurement | Open3D (ICP, RANSAC primitives) | Mature, CPU/GPU |
| Serving | Python service on an edge GPU (e.g. Jetson Orin / RTX), ONNX/TensorRT for the backbones | Latency of a few seconds per view |

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Texture-less painted surfaces weaken RGB pose estimation | Use edge/silhouette costs and add a depth sensor in phase 3 |
| Reflective fasteners (specular highlights) | Diffuse lighting in the cell, polarising filter, multi-exposure |
| Occlusion by other parts or fixtures | View planning from the CAD; mark parts NOT VERIFIABLE instead of guessing (as PS1 does) |
| CAD vs. as-built cosmetic differences (paint colour, bolt markings, hex rotation) | Compare structure, not colour; symmetry-aware metrics; peer comparison within the photo |
| Threshold drift across products | Calibrate per part type on synthetic variants plus a small labelled real set; monitor the REVIEW rate |

## 8. References

1. B. Wen, W. Yang, J. Kautz, S. Birchfield. *FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects.* CVPR 2024. https://arxiv.org/abs/2312.08344
2. V. N. Nguyen et al. *GigaPose: Fast and Robust Novel Object Pose Estimation via One Correspondence.* CVPR 2024. https://arxiv.org/abs/2311.14155
3. Y. Labbé et al. *MegaPose: 6D Pose Estimation of Novel Objects via Render & Compare.* CoRL 2022.
4. J. Lin et al. *SAM-6D: Segment Anything Model Meets Zero-Shot 6D Object Pose Estimation.* CVPR 2024. https://arxiv.org/abs/2311.15707; BOP Challenge 2024 report: https://arxiv.org/abs/2504.02812
5. N. Ravi et al. *SAM 2: Segment Anything in Images and Videos.* 2024.
6. *A Synthetic Data Pipeline for Supporting Manufacturing SMEs in Visual Assembly Control.* 2025. https://arxiv.org/abs/2509.13089
7. *Fully-Synthetic Training for Visual Quality Inspection in Automotive Production.* 2025. https://arxiv.org/abs/2503.09354
8. IEEE Access (2024): CAD renders auto-labelled via edge extraction to train a Faster R-CNN, with multi-view reasoning for missing-part detection. https://doaj.org/article/73a8ace28ff147f8a1913fa0a8783c74
9. S. Damm et al. *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2.* WACV 2025. https://arxiv.org/abs/2405.14529
10. M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
11. G. Evangelidis, E. Psarakis. *Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization.* IEEE TPAMI 2008.
12. ISO 14253-1: *Decision rules for verifying conformity or nonconformity with specifications.*

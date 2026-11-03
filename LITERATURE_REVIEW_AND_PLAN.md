# Multi-camera millimetre-level object dimensioning: literature review and plan

*Project:* CV Distance multicam measurement · *Started:* 3–4 Nov 2026 · *Author:* B. Mohit Prasad
*Companion documents:* `report/report_v0.X.tex` (results), `notes/theory_notes_v0.X.tex` (theory from basics)

## 0. The problem as stated, and as it should be stated

**Setting.** One fixed camera in a room corner (CCTV, sees the whole room) and one hand-held camera
(Android phone or webcam) that the person moves around an object. **Goal:** length, breadth and depth
(height) of *any* object in the room, at millimetre accuracy.

**Stated intuition.** The CCTV gives global coordinates, the hand-held camera is imprecise but close,
and combining the two should give mm accuracy.

**What the geometry says (Section 2, proved in the theory notes and tested in the report):**

| Quantity | CCTV (4K, 95° HFOV, ~3.6 m) | Phone (1920×1440, 66°, ~0.7 m) |
|---|---|---|
| Size of one pixel on the object | ≈ 2 mm | ≈ 0.5 mm |
| Lateral precision of one well-detected corner (0.3 px) | ≈ 0.6 mm | ≈ 0.15 mm |
| Depth along the viewing ray | unobservable from one view | from motion (baseline) |
| Metric scale | yes, if calibrated in a metric world frame | **no** (SfM is scale-free) |

The roles are the **reverse** of the intuition. The phone gives shape (precision), the CCTV gives
**metric scale and the world frame** (accuracy). Scale is the hard part: any relative scale error ε
becomes an error ε·L on a dimension L, which is 3 mm on a 300 mm box at ε = 1 %. So the research
question becomes:

> **RQ.** How should a fixed, calibrated room camera be fused with a hand-held moving camera so that
> the *metric scale* of the hand-held reconstruction is known to ≲0.3 %, and which systematic errors
> then limit the dimension accuracy?

## 1. Literature review

### 1.1 Foundations: cameras, calibration, multi-view geometry
* **Pinhole model, epipolar geometry, triangulation, bundle adjustment:** Hartley & Zisserman,
  *Multiple View Geometry* (2004); Hartley & Sturm, "Triangulation" (CVIU 1997);
  Triggs, McLauchlan, Hartley & Fitzgibbon, "Bundle adjustment — a modern synthesis" (1999/2000).
* **Calibration:** Zhang, "A flexible new technique for camera calibration" (TPAMI 2000);
  Brown (1971) and Conrady lens-distortion model (used by OpenCV and COLMAP).
* **Similarity alignment:** Horn (1987) closed form; Umeyama, "Least-squares estimation of
  transformation parameters between two point patterns" (TPAMI 1991). Used here to align a scale-free
  SfM trajectory to CCTV-tracked positions.
* **Pose from a planar target and its ambiguity:** Schweighofer & Pinz (TPAMI 2006); Collins & Bartoli,
  IPPE (IJCV 2014). A single small square gives two nearly equal-cost poses. We hit this in practice
  (Section 4 of the report) and fix it with robust alignment.
* **Hand–eye calibration:** Tsai & Lenz (1989); **Andreff, Horaud & Espiau, "Robot hand-eye calibration
  using structure-from-motion" (IJRR 2001)**, which handles the *unknown SfM scale*. This is our
  "fixed camera tracks a marker on the moving camera" problem.

### 1.2 Two or more cameras for 3-D measurement (prior multi-camera work)
* **Stereo / two fixed cameras.** Depth precision of a rectified pair is
  σ_Z = Z²·σ_d / (f·B) (Z: distance, B: baseline, f: focal length in px, σ_d: disparity noise). Classic
  industrial stereo reports ≈0.5 % relative accuracy at 0.35–1.3 m (Fraunhofer, 1990). Error grows
  with distance (U. Regina thesis; Applied Sciences 2024, 20–70 cm). Implemented here as
  `cctv_stereo` (two CCTVs in opposite corners).
* **Convergent photogrammetric networks.** Fraser's design rule: σ_XYZ ≈ q·S·σ_img/√k (S: scale number
  = distance/focal length, k: images per point, q ≈ 0.4–0.8 for good convergent geometry);
  Luhmann et al., *Close-Range Photogrammetry and 3D Imaging*. Scale bars and coded targets are the
  standard way to fix scale. A rock-engineering smartphone study found **scale bars** better than
  individual markers or cubes.
* **Multi-camera self-calibration.** Svoboda, Martinec & Pajdla, laser-pointer self-calibration of
  ≥3 cameras (Presence 2005).
* **Optical motion capture** (many fixed cameras + retro-reflective markers) is the existence proof
  that fixed cameras *can* reach sub-mm. Vicon static mean absolute error 0.15 mm (Merriaux et al.,
  Sensors 2017); OptiTrack 0.24 mm for a single marker in a surgical volume (IEEE Access 2018),
  degrading to 1.65 mm with occlusion. **Lesson:** sub-mm from fixed cameras needs many cameras, short
  range and engineered, unbiased targets.
* **Hybrid fixed + mobile cameras.** Mishra et al., "Look Both Ways" (arXiv 2022): a mobile robot with
  an upward fisheye camera and a backlit ArUco marker registers ~40 ceiling cameras by *bidirectional*
  detection, the same structure as our CCTV-sees-phone-cube design. "Enabling Surveillance Cameras
  to Navigate" (ACM, doi:10.1145/3446633) fuses surveillance-camera observations with a user's phone
  camera for indoor localisation. Distributed static + mobile camera tracking (CVIU 2023).
  **None of these targets mm-level object dimensioning.** That is the gap here.
* **Markers seen by several cameras.** Sarmadi et al., simultaneous multi-view camera pose estimation
  with square planar markers (arXiv 2103.09141); MarkerMapper-style joint optimisation.

### 1.3 Hand-held (monocular) reconstruction and the scale problem
* **SfM / MVS:** Snavely et al., Photo Tourism (2006); Schönberger & Frahm, **COLMAP** (CVPR 2016);
  Pan et al., **GLOMAP**, "Global Structure-from-Motion Revisited" (ECCV 2024, comparable accuracy,
  much faster). We use COLMAP 4.x via pycolmap.
* **Scale is unobservable from a monocular camera alone.** Even a static extra camera adds nothing
  unless something metric is observed (arXiv 1808.06753). Ways to fix scale:
  * **IMU / visual-inertial:** Nützi et al. (JIRS 2011); VINS-Mono (2018); ORB-SLAM3 (2021). Phone
    AR frameworks (ARCore/ARKit) give metric scale, but published dimension accuracy is anecdotal
    ("within ⅛ in" to "several %"). ARCore drift was 3.4 cm after a walk-and-return (NSF-funded study).
    The Google Measure app was withdrawn for accuracy issues (secondary source, unverified).
  * **Known objects / object priors:** CubeSLAM; object-supplemented BA; Bayesian scale from object
    classes. These are cm-level, not mm-level.
  * **Range sensors:** 1-D laser rangefinder fusion (Sensors 2018); RGB-D / LiDAR (iPhone).
  * **Reference objects / scale bars / coded targets:** the photogrammetry standard. Smartphone +
    coded markers on a mannequin head: −1.15 ± 0.53 mm (S22) to −1.8 ± 0.45 mm (S22 Ultra)
    (Sensors 23(21):9008, 2023). Mesoscopic phone photogrammetry reached 26 µm with a reference of
    known separation (arXiv 2012.06044). Amateur phone photogrammetry is ~1:2000 relative precision
    (Measurement 2021).
* **Rolling shutter:** phone sensors read rows sequentially. Rolling-shutter BA (Hedborg et al.,
  CVPR 2012) and small-motion RS BA (Im et al., TPAMI 2019). Not yet modelled here (threat to validity).

### 1.4 Learned feed-forward 3-D reconstruction (2024–2026)
* **DUSt3R** (Wang et al., CVPR 2024): normalised scale. **MASt3R** (Leroy et al., ECCV 2024): metric
  head. **VGGT** (Wang et al., CVPR 2025): best pose/geometry accuracy among these (RealEstate10K
  pose AUC 85.3 vs 76.4 MASt3R), but normalised scale.
* **MapAnything** (Keetha et al., 3DV 2026; Apache-2.0): images plus *optional* intrinsics, poses and
  depth. It outputs metric geometry through a predicted metric scale factor. It can take CCTV-derived
  poses as input, which makes it a natural learned counterpart of our joint BA.
* **Depth Anything 3** (2025): any-view geometry; a separate metric model needs intrinsics.
* **Metric monocular depth:** UniDepth (2024), Metric3D v2 (2024). Typical absolute-relative depth
  error is a few %, which is cm-level at room scale. A 2025 benchmark notes that relative metrics
  are much more accurate than absolute ones.
  **Implication:** learned metric scale is ~1–5 %, so it is not a route to mm accuracy on its own.
  It is useful for initialisation and for segmentation.

### 1.5 Fiducial markers (how the CCTV sees the phone)
* ArUco (Garrido-Jurado et al., Pattern Recognition 2014), AprilTag (Olson 2011; Wang & Olson 2016).
* **Accuracy:** distance and viewing angle both matter (Abbas et al., Sensors 2019). At 1–3 m,
  50 %-recall translation errors were 39.7 mm (AprilTag) and 62.9 mm (ArUco) in one 2026 preprint.
  **FMAC** (arXiv 2509.17345) found a *systematic depth over-estimation for ArUco*. **We reproduce
  this bias** and trace it to inward corner bias of `cornerSubPix` on L-shaped corners
  (0.25–0.5 px). Edge-line refinement (AprilTag-style) removes it (|bias| < 0.1 px). See report §4.

### 1.6 Commercial dimensioning (what "mm-level" means in practice)
* Legal-for-trade parcel dimensioners (NTEP / NIST Handbook 44) work in **5 mm divisions** at
  1.2 m (e.g. Rice Lake iDimension Plus, 1920×1080 RGB + depth). Objects < 12 divisions (≈ 60 mm)
  are not legal-for-trade.
* Single-view metrology (Criminisi, Reid & Zisserman, IJCV 2000) and phone apps such as DimensionApp
  (arXiv 1609.07597) report ±5 mm with a known reference height.

**Summary of the state of the art.** Sub-mm is achieved only by (a) multi-camera mocap with
engineered targets, (b) close-range photogrammetry with scale bars and coded targets, or
(c) structured light / metrology scanners. Consumer phone measurement is 1–2 mm at best with
targets, and several mm to % without. **No prior work, to our knowledge, uses a room CCTV to supply
the metric scale of a hand-held reconstruction for object dimensioning.**

## 2. First-principles error budget (derivations in the theory notes)
1. **CCTV alone:** σ_lateral ≈ Z·σ_px / f = 3600 mm × 0.7 px / 1759 px ≈ 1.4 mm per corner. A box
   resting on a known plane can be measured to ≈1–4 mm (Level-A A1). Errors grow linearly with Z and
   with 1/resolution. Two CCTVs help only modestly.
2. **Phone SfM shape:** points on a face average down, σ_dim ≈ √2·σ_p/√n. Shape alone is sub-0.1 mm in
   the ideal simulation and ~0.3–1 mm on rendered images.
3. **Scale from CCTV tracking of the phone (N frames, trajectory spread r):**
   σ_s/s ≈ σ_eff / (r·√N), where σ_eff is the CCTV position noise projected on the trajectory's
   radial directions. The along-ray noise of single-marker PnP is ~10–30 mm, the lateral noise
   ≈0.6 mm. **Moving the phone across the CCTV's line of sight gives the scale; moving along it does
   not.** Joint BA weights this automatically.
4. **Systematic errors do not average out:** CCTV focal error, cube print size, marker corner bias,
   and hand–eye offset each scale the trajectory along the CCTV ray and feed straight into ε.

## 3. What was implemented (code in `src/`)
* `render.py`: exact renderer for planar textured scenes (homographies, analytic inverse depth,
  supersampling, Brown–Conrady distortion, blur, noise, vignetting, JPEG).
* `scene.py`: room, table, boxes, floor and table ArUco markers, a 5-face ArUco **tracking cube** on
  the phone, hand-held orbits with hand shake.
* `geometry.py`: projection, triangulation, Umeyama (+ robust variant), RANSAC planes.
* `ba2.py`: LM bundle adjustment with analytic sparse Jacobian and Schur complement. It jointly
  handles hand-held reprojections, **CCTV reprojections of the cube on the phone**, CCTV reprojections
  of object points, distance constraints (scale bar) and plane priors.
* `measure.py`: support-plane extraction, object segmentation, and three dimension estimators (extent,
  trimmed, **robust cuboid fit with a free-space constraint**).
* `levelA.py`: Monte-Carlo simulator (exact projections + noise) for eight methods.
* `e2e.py`: Level B, end to end on rendered images (COLMAP SIFT SfM, ArUco, PnP, joint BA).

## 4. Experiment plan
* **Level A (geometry, 30–200 MC trials per setting):** A0 all methods; A1 CCTV resolution, noise and
  calibration; A2 frames and orbit coverage; A3 cube noise, size, print error, hand–eye and sync;
  A4 object size; A5 phone noise and focal error; A6 scale-bar size and print error.
* **Level B (rendered images, COLMAP):** three box sizes × seeds; ablations on corner refinement
  (subpix vs apriltag), orbit coverage, low-texture objects, motion blur, phone self-calibration, and
  CCTV focal error.
* **Next:** learned feed-forward baselines (VGGT / MapAnything on GPU), non-box shapes (cylinders,
  freeform: OBB from mesh), rolling shutter, real capture protocol (printed cube on the phone, 4K
  CCTV, calibrated floor markers, a caliper-measured object set).

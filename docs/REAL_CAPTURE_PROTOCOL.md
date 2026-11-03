# Real-capture protocol (first hardware experiment)

Goal: test the simulated result (fusion within 1 mm) on real cameras, against caliper ground truth.
Every requirement below comes from a simulation finding (report v0.1/v0.2 section in brackets).

## 1. Equipment
| Item | Requirement | Why |
|---|---|---|
| Room camera | 4K (3840×2160) IP/USB camera, fixed focus, mounted high (≥2.5 m) or on the ceiling, looking at the work area | 1080p doubles fusion error (B9); a high or ceiling mount puts the phone's orbit across the camera's view (A7) |
| Phone or webcam | 12 MP phone or 1080p webcam; lock focus and zoom; turn off stabilisation (OIS/EIS) if possible | Stabilisation changes the intrinsics per frame |
| Tracking cube | 100–150 mm cube (3-D printed or rigid card), ArUco `DICT_4X4_100` ids 40–44 on five faces (`tools/make_markers.py`) | 50 mm cubes break two-step fusion (A3) |
| Phone clamp | Rigid mount: cube about 10 cm above the lens, no play | Hand–eye offset error of 3 mm costs about 0.4 mm (A3) |
| Floor markers | 6 × 200 mm ArUco (ids 0–5) taped flat; corner positions measured with tape and laser distance meter | They define the room frame and "up"; their error does not affect dimensions (A1) |
| Calipers | 0.02 mm digital calipers | Ground truth and cube size |
| ChArUco board | `charuco_9x12.png` printed flat on foam board | Intrinsic calibration |
| Test objects | about 10 objects: boxes 5–60 cm, cylinders, at least one plain (untextured) box, one shiny object | Covers the success and failure modes (B4, B11, v0.2 silhouettes) |

## 2. One-time calibration
1. **Print** markers at 100 % scale. **Measure every black square with calipers** (±0.05 mm) and write the sizes into `survey.json → cube.marker_mm`. A 0.25 % size error gives 0.5 mm on a 200 mm object (A3).
2. **CCTV intrinsics:** 30–40 images of the ChArUco board across the whole frame and at different tilts → `tools/calibrate_intrinsics.py --images calib_cctv/ --out calib/cctv_intrinsics.json`. Target RMS < 0.3 px.
3. **Phone intrinsics (optional):** the same with the phone, but the pipeline **self-calibrates the focal length in COLMAP**, which is as good as a perfect calibration (B7). Never pass a *fixed* focal length that you have not verified, because 1 % focal error costs about 2 mm (A5, B8).
4. **Floor survey:** for each floor marker, record its four black-square corners (TL, TR, BR, BL as seen from above, in ArUco order) in metres in a room frame with z up.
5. **Hand–eye offset:** measure the cube-centre-to-lens vector on the clamp in the phone camera frame (x right, y down, z forward) to about 1 mm → `survey.json → cube.t_cc`.

## 3. Capture (per object)
1. Put the object on the table or floor. Take one CCTV frame with nobody in view → `cctv_static.jpg`. Note the pixel on the object → `survey.json → roi_cctv_px`.
2. Start both streams with a **common clock** (NTP-synced devices, or a visible flash/clap in both to estimate `--sync-offset`). The offset must be within about 10 ms (A3).
3. Walk a **full orbit (≥ 300°)** at 0.3–1.2 m (closer for small objects), phone pointing at the object, moving smoothly (about 25 s per orbit). Keep the cube visible to the CCTV (do not cover it with your body). Partial orbits give errors of 6 mm or more (A2, B3).
4. Extract 40–60 sharp frames from the phone video (or take photos), and the CCTV frames at matching times; write `phone_times.csv` and `cctv_times.csv` (`name,t`).
5. Measure the object with calipers: 3 repeats per dimension; record mean and SD.

## 4. Processing
```
.venv/bin/python src/real_pipeline.py /path/to/capture --sync-offset 0.0
```
Output: `result.json` with dimensions from Umeyama and joint-BA fusion, the selected model (box/cylinder), per-face point counts (a face with < 30 points means that dimension is unreliable: re-capture), cube tracking RMS and inlier fraction.

## 5. Analysis
* Error = pipeline − caliper mean, per dimension; report MAE, worst error, and the share of objects with all three within 1 mm, as in the report.
* Baselines on the same data: a printed 80 mm table marker (`table_marker`), phone ARCore/ARKit measure app, and the CCTV alone.
* Expect worse than simulation: rolling shutter (v0.2 study), auto-exposure, specular surfaces, rounded box edges (which change what "length" means: define it as caliper outer dimension).

## 6. Known failure modes to log
Untextured objects (use the silhouette mode, v0.2), shiny or transparent objects, partial coverage, cube occluded in the CCTV view, motion blur > 6 px, phone stabilisation on.

# CV Distance multicam measurement

Millimetre-level object dimensioning with a fixed room camera (CCTV) and a hand-held phone or webcam.

**Key idea (from the analysis):** the phone gives precise *shape* but no scale. The CCTV, calibrated in a
metric room frame, gives *scale and frame* by tracking a marker cube on the phone. The two are fused in
one bundle adjustment. Simulation result: every dimension within 1 mm for 18/18 boxes, cylinders 0.2–0.3 mm,
and untextured objects 0.25 mm via silhouette fitting.

## Layout
| Path | What |
|---|---|
| `LITERATURE_REVIEW_AND_PLAN.md` | Scoping literature review, error budget, plan |
| `report/report_vX.Y.tex/.pdf` | Versioned research report (self-contained; figures in `report/figures/vX.Y/`) |
| `notes/theory_notes_vX.Y.tex/.pdf` | Theory notes from basics (minor version = report version) |
| `src/render.py` | Exact renderer for planar textured scenes (+ rolling shutter) |
| `src/scene.py` | Room, boxes, cylinders, markers, tracking cube, hand-held orbits |
| `src/geometry.py` | Projection, triangulation, Umeyama (robust), planes |
| `src/ba2.py` | LM bundle adjustment with Schur complement: phone + CCTV cube/point observations |
| `src/measure.py` | Support plane, segmentation, cuboid/cylinder fits, model selection |
| `src/silhouette.py` | Mask SDF, visual hull init, model-based silhouette fitting |
| `src/levelA.py` | Level A: Monte-Carlo geometry simulation (8 methods) |
| `src/e2e.py` | Level B: end to end on rendered images (COLMAP + ArUco + joint BA) |
| `src/real_pipeline.py` | **Run on a real capture** (see `docs/REAL_CAPTURE_PROTOCOL.md`) |
| `tools/` | Printable markers, ChArUco calibration, synthetic-capture exporter |
| `experiments/` | Sweep runners, corner-bias study, analysis/figures, report finaliser |
| `results/` | JSON results of every run |

## Reproduce
```
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python numpy scipy opencv-contrib-python matplotlib pycolmap scikit-learn
.venv/bin/python experiments/run_levelA.py            # Level A sweeps
NPROC=16 .venv/bin/python experiments/run_levelB.py   # Level B (renders + COLMAP), all groups
.venv/bin/python experiments/render_covers.py          # masks for the silhouette runs
.venv/bin/python experiments/corner_bias.py
.venv/bin/python experiments/analyze.py                # figures + tables into report/
```
Commit with `./commit.sh "message"`.

# Work log (between report versions)

## 4 Nov 2026, after report v0.2
* **Rolling-shutter BA (`src/ba_rs.py`), experimental, negative result so far.** Exact at zero readout;
  Jacobians verified. On synthetic rolling-shutter data with weak velocity priors it finds a degenerate
  solution (cost 5167 against 7840 at the truth, camera spread shrunk from 1.40 to 1.09 m). With
  continuity priors (sigma_v = 0.05 m/s, sigma_w = 0.1 rad/s) it over-corrects on Level-B rs50 scenes:
  medium_0 joint BA +1.33/+0.91/+0.76 -> -1.16/-0.74/-2.44 mm; medium_3 -> -0.28/-0.58/-2.58; rs25
  medium_0 -> -0.62/-0.15/-0.93. Not used in any report table.
* Insight from the unit test: a global-shutter BA keeps the *shape* almost intact on rolling-shutter
  images (0.32 mm after similarity alignment). The distortion goes mostly into the camera *poses*. That
  explains why CCTV-trajectory scale is biased under rolling shutter while the marker and silhouette
  methods are not.
* Next: a proper continuous-time trajectory (spline across frames) instead of independent per-frame
  velocities; readout known from the sensor; test on Level A first.

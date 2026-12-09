# Learned baselines (MapAnything)

Installed 4 Nov 2026 with the user's approval.
* Code: `third_party/map-anything` (facebookresearch/map-anything @ 3d10cf7, Apache-2.0 code), git-ignored.
* Weights: `facebook/map-anything` (CC-BY-NC 4.0, research use) from the Hugging Face cache.
* Env: `.venv_ma` (Python 3.12, torch 2.11+cu128, base install only, no `[all]` extras). Kept separate from `.venv`.
* DINOv2 hub repo pre-cloned into `~/.cache/torch/hub/facebookresearch_dinov2_main`: the GitHub API returns 403
  (rate limit), and the torch 2.11 hub retry path then crashes with `KeyError: 'Authorization'`.

Smoke test (`ma_smoke.py`, 12 views of synthetic capture_medium_1, GPU 1): 3.2 s inference, peak 9.6 GB.
The predicted camera orbit is about 2.5x larger than the true orbit (mean distance to centroid 1.79 m against about 0.7 m).
Its metric scale is unreliable on these renders, so it is not usable as a scale source without the CCTV. Not yet benchmarked.

## Benchmark results (4 Nov 2026), 26 rendered Level-B scenes
`ma_infer.py` (GPU) -> `ma_eval.py` (CPU, CCTV-cube Umeyama scale, noise-adaptive thresholds, dense segmentation) -> `ma_table.py`.
Results JSON: `results/learned/mapanything_main_f20_plain.json`, log `results/learned/ma_eval.log`.

| Scenes | merged | MapAnything+CCTV MAE (excl. merged) | relative | COLMAP Umeyama | COLMAP joint BA |
|---|---|---|---|---|---|
| small x6 | 0 | 3.1 mm | 4.0% | 0.28 | 0.25 |
| medium x6 | 0 | 12.0 mm | 6.4% | 0.34 | 0.33 |
| large x6 | 2 | 29.4 mm | 8.3% | 0.31 | 0.19 |
| medium, 20 frames x4 | 1 | 8.4 mm | 5.2% | 0.25 | 0.17 |
| medium, untextured x4 | 0 | 7.9 mm | 4.2% | fails (127-130) | fails |

(with calibrated intrinsics; images-only is within ~1 mm). CCTV scale error +0.05%; MapAnything's own metric scale 3.3x too large.
Shape bias: footprint too small, height too large, growing with size. "Merged" = segmentation joined box and neighbour (>100 mm).
Silhouette fitting gives 0.25 mm on the untextured boxes. Conclusion: helper (initialiser/masks/fallback), not a mm instrument.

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

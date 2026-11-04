"""Smoke test: MapAnything (image-only, metric) on a synthetic capture's phone frames."""
import os, sys, glob, time, json
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

cap = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
imgs = sorted(glob.glob(os.path.join(cap, 'phone', '*.jpg')))
imgs = imgs[::max(1, len(imgs) // n)][:n]
t0 = time.time()
model = MapAnything.from_pretrained("facebook/map-anything").to("cuda")
print('load', round(time.time() - t0, 1), 's')
views = load_images(imgs)
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
pred = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                   apply_mask=True, mask_edges=True)
print('infer', round(time.time() - t0, 1), 's  peak GPU', round(torch.cuda.max_memory_allocated() / 2**30, 2), 'GB')
C = np.array([p["cam_trans"][0].float().cpu().numpy() for p in pred])
K = pred[0]["intrinsics"][0].float().cpu().numpy()
print('views', len(pred), 'img', tuple(pred[0]["pts3d"].shape), 'fx', K[0, 0], 'metric scale', float(pred[0]["metric_scaling_factor"][0]))
print('camera centre spread (m):', np.ptp(C, 0).round(3), ' mean dist to centroid', np.linalg.norm(C - C.mean(0), axis=1).mean().round(3))

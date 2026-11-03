"""C1: radial bias of ArUco corner refinement vs marker size in pixels and blur.

Positive radial error = corner detected outside the true square (marker looks bigger).
Also reports the implied PnP depth bias  dZ/Z ~= -sqrt(2)*b/s  (eq. in theory notes)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, cv2
from scene import Room, Quad, add_marker, ARUCO_DICT
from render import Renderer, Camera, SensorModel
from geometry import K_from_hfov, look_at

METHODS = {'none': cv2.aruco.CORNER_REFINE_NONE, 'subpix': cv2.aruco.CORNER_REFINE_SUBPIX,
           'contour': cv2.aruco.CORNER_REFINE_CONTOUR, 'apriltag': cv2.aruco.CORNER_REFINE_APRILTAG}
rng = np.random.default_rng(0)
K = K_from_hfov(1600, 1200, 60)
rows = []
for side_px_target in (25, 40, 60, 100, 160):
    for blur in (0.4, 0.7, 1.0):
        room = Room()
        room.quads = [Quad(np.array([-3, 3, 0.]), np.array([6, 0, 0.]), np.array([0, -6, 0.]), np.full((64, 64, 3), 140, np.uint8))]
        add_marker(room, 7, (0, 0, 0.0005), 0.10, yaw=0)
        Z = K[0, 0] * 0.10 / side_px_target
        acc = {m: [] for m in METHODS}
        for trial in range(25):
            C = np.array([0.15 * Z * rng.standard_normal(), 0.15 * Z * rng.standard_normal(), Z])
            R, t = look_at(C, (0.01 * rng.standard_normal(), 0.01 * rng.standard_normal(), 0), roll_deg=rng.uniform(0, 90))
            cam = Camera(K, np.zeros(5), 1600, 1200, R, t)
            img, _ = Renderer(3).render(room.quads, cam, SensorModel(blur_sigma=blur, noise_shot=0.012, noise_read=1.5, vignette=0, jpeg_quality=92), rng)
            uv, _ = cam.project(room.markers[7])
            ctr = uv.mean(0)
            dirs = (uv - ctr) / np.linalg.norm(uv - ctr, axis=1, keepdims=True)
            s = np.mean([np.linalg.norm(uv[i] - uv[(i + 1) % 4]) for i in range(4)])
            for m, flag in METHODS.items():
                p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = flag
                c, ids, _ = cv2.aruco.ArucoDetector(ARUCO_DICT, p).detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                if ids is None or 7 not in ids.ravel():
                    continue
                e = c[list(ids.ravel()).index(7)].reshape(4, 2) - uv
                acc[m].append((float((e * dirs).sum(1).mean()), float(np.sqrt((e ** 2).sum(1).mean())), float(s)))
        for m, v in acc.items():
            if v:
                v = np.array(v)
                rows.append(dict(side_px=float(v[:, 2].mean()), blur=blur, method=m, n=len(v), radial_bias=float(v[:, 0].mean()),
                                 radial_se=float(v[:, 0].std() / np.sqrt(len(v))), rms=float(v[:, 1].mean()),
                                 depth_bias_pct=float(-np.sqrt(2) * v[:, 0].mean() / v[:, 2].mean() * 100)))
        print(side_px_target, blur, [(r['method'], round(r['radial_bias'], 3)) for r in rows[-4:]], flush=True)
os.makedirs('results/corner_bias', exist_ok=True)
json.dump(rows, open('results/corner_bias/C1.json', 'w'), indent=1)

"""Silhouette-based dimensioning for objects without texture.

When an object has no texture, SIFT finds no points on it, but the *scene* is
still textured, so the phone's poses (and, with the CCTV, their metric frame)
are still good.  The object's outline in each image then carries its size.

Model-based silhouette fitting: for a cuboid (cx, cy, yaw, L, W, H) or a vertical
cylinder (cx, cy, r, H) resting on the support plane, project the shape into every
frame (with lens distortion), take its convex outline, resample the outline to K
points, and minimise the mask's signed distance at those points over all frames
(robust loss).  At the optimum every projected outline lies on the observed mask
boundary.

Masks: here, the renderer's sub-pixel coverage of the target (a stand-in for a
segmentation model prompted by the CCTV ROI), optionally degraded with per-frame
random dilation/erosion and a systematic bias (in pixels).
"""
from __future__ import annotations

import os
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

from geometry import project, rodrigues
from measure import plane_frame


class MaskSDF:
    """Signed distance (px, + outside) of a coverage mask, sub-pixel via 4x upsampling of a crop."""

    def __init__(self, cover, up=4, margin=40):
        m = cover >= 128
        H, W = cover.shape
        ys, xs = np.nonzero(m)
        self.valid = len(xs) > 50
        if not self.valid:
            return
        x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, W)
        y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, H)
        self.touches_border = xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4
        crop = cover[y0:y1, x0:x1].astype(np.float32) / 255.0
        # upsample the soft coverage; the 0.5 iso-line is the sub-pixel boundary
        hu, wu = (y1 - y0) * up, (x1 - x0) * up
        upc = cv2.resize(crop, (wu, hu), interpolation=cv2.INTER_LINEAR)
        mu = (upc >= 0.5).astype(np.uint8)
        din = cv2.distanceTransform(mu, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform(1 - mu, cv2.DIST_L2, 5)
        self.sdf = (dout - din) / up
        self.x0, self.y0, self.up = x0, y0, up

    def __call__(self, uv):
        """Bilinear SDF at OpenCV pixel coordinates (N,2); far outside the crop -> large."""
        # crop pixel (i, j) in the upsampled grid has centre at original x0 + (j + 0.5)/up - 0.5
        jj = (uv[:, 0] - self.x0 + 0.5) * self.up - 0.5
        ii = (uv[:, 1] - self.y0 + 0.5) * self.up - 0.5
        return map_coordinates(self.sdf, [ii, jj], order=1, mode='nearest')


def _resample_closed(poly, K):
    """Resample a closed polygon (M,2) to K points equally spaced along its perimeter."""
    P = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, cum[-1], K, endpoint=False)
    k = np.searchsorted(cum, t, side='right') - 1
    k = np.clip(k, 0, len(seg) - 1)
    a = (t - cum[k]) / np.maximum(seg[k], 1e-12)
    return P[k] + a[:, None] * (P[k + 1] - P[k])


def box_surface_samples(theta, frame, n_per_edge=24):
    """Points along the 12 edges of the cuboid (world)."""
    o, B, _ = frame
    cx, cy, a, L, W, H = theta
    Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners2 = (Rz @ np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]).T).T + [cx, cy]
    C = []
    for z in (0.0, H):
        for c2 in corners2:
            C.append(o + c2[0] * B[0] + c2[1] * B[1] + z * B[2])
    C = np.array(C)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    s = np.linspace(0, 1, n_per_edge)[:, None]
    return np.vstack([C[i] + s * (C[j] - C[i]) for i, j in edges])


def cyl_surface_samples(theta, frame, n=96):
    o, B, _ = frame
    cx, cy, r, H = theta
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
    pts = [o + ring[:, :1] * B[0] + ring[:, 1:2] * B[1] + z * B[2] for z in (0.0, H)]
    return np.vstack(pts)


class SilhouetteFitter:
    def __init__(self, cams, covers, n, d, K_out=160, mask_noise_px=0.0, mask_bias_px=0.0, rng=None):
        """cams: list of dict(K, dist, R, t); covers: list of uint8 coverage images (same order)."""
        rng = np.random.default_rng(0) if rng is None else rng
        self.frame = plane_frame(n, d)
        self.items = []
        for cam, cov in zip(cams, covers):
            sdf = MaskSDF(cov)
            if not sdf.valid or sdf.touches_border:
                continue
            # a segmentation model's error: per-frame random dilation + systematic bias (px)
            off = mask_bias_px + (rng.uniform(-mask_noise_px, mask_noise_px) if mask_noise_px > 0 else 0.0)
            self.items.append((cam, sdf, off))
        self.K_out = K_out

    def residuals(self, theta, shape):
        out = []
        for cam, sdf, off in self.items:
            X = box_surface_samples(theta, self.frame) if shape == 'box' else cyl_surface_samples(theta, self.frame)
            uv, z = project(X, cam['K'], cam['R'], cam['t'], cam['dist'])
            if (z <= 0.05).any():
                out.append(np.full(self.K_out, 50.0))   # penalise, never reward, impossible shapes
                continue
            hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)
            pts = _resample_closed(hull, self.K_out)
            out.append(sdf(pts) - off)   # mask dilated by `off` px: observed SDF = true SDF - off
        return np.concatenate(out)

    def fit(self, theta0, shape='box', f_scale=1.0):
        if shape == 'box':
            lb = [-np.inf, -np.inf, -np.inf, 0.005, 0.005, 0.005]
            ub = [np.inf, np.inf, np.inf, 3.0, 3.0, 3.0]
        else:
            lb, ub = [-np.inf, -np.inf, 0.003, 0.005], [np.inf, np.inf, 1.5, 3.0]
        th0 = np.clip(np.asarray(theta0, float), np.array(lb) + 1e-6, np.array(ub) - 1e-6)
        sol = least_squares(lambda th: self.residuals(th, shape), th0, loss='soft_l1', bounds=(lb, ub),
                            f_scale=3 * f_scale, x_scale='jac', diff_step=1e-4)
        sol = least_squares(lambda th: self.residuals(th, shape), sol.x, loss='soft_l1', f_scale=f_scale,
                            bounds=(lb, ub), x_scale='jac', diff_step=1e-5)
        r = self.residuals(sol.x, shape)
        th = sol.x
        if shape == 'box':
            L, W, H = abs(th[3]), abs(th[4]), th[5]
            dims = np.array([max(L, W), min(L, W), H])
        else:
            dims = np.array([2 * abs(th[2]), 2 * abs(th[2]), th[3]])
        return dims, dict(theta=th.tolist(), rms_px=float(np.sqrt(np.mean(r ** 2))),
                          med_px=float(np.median(np.abs(r))), n_frames=len(self.items))


def visual_hull_init(cams, covers, n, d, roi, half=0.4, hmax=0.6, step=0.01, frac=0.9):
    """Coarse voxel carving around the ROI; returns occupied voxel centres (world)."""
    o, B, _ = plane_frame(n, d)
    q = (np.asarray(roi) - o) @ B.T
    us = np.arange(q[0] - half, q[0] + half, step)
    vs = np.arange(q[1] - half, q[1] + half, step)
    hs = np.arange(step / 2, hmax, step)
    G = np.stack(np.meshgrid(us, vs, hs, indexing='ij'), -1).reshape(-1, 3)
    Xw = o + G @ B
    votes = np.zeros(len(Xw))
    seen = np.zeros(len(Xw))
    for cam, cov in zip(cams, covers):
        uv, z = project(Xw, cam['K'], cam['R'], cam['t'], cam['dist'])
        H_, W_ = cov.shape
        inimg = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W_ - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H_ - 1)
        ui = np.round(uv[inimg]).astype(int)
        seen[inimg] += 1
        votes[np.where(inimg)[0]] += cov[ui[:, 1], ui[:, 0]] >= 128
    occ = (seen >= max(5, 0.5 * len(cams))) & (votes >= frac * seen)
    return Xw[occ], G[occ]


def init_from_hull(G, shape):
    if len(G) < 4:
        return None
    rect = cv2.minAreaRect((G[:, :2] * 1000).astype(np.float32))
    (cx, cy), (w, h), a = rect
    H = G[:, 2].max()
    if shape == 'box':
        return np.array([cx / 1000, cy / 1000, np.radians(a), w / 1000, h / 1000, H])
    r = 0.25 * (w + h) / 1000
    return np.array([cx / 1000, cy / 1000, r, H])

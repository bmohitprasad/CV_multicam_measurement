"""Core multi-view geometry used throughout the project.

Conventions
-----------
* World frame: metres, z up, floor at z = 0.
* Camera frame (OpenCV): x right, y down, z forward.
* Extrinsics map world -> camera: X_c = R @ X_w + t.  Camera centre C = -R.T @ t.
* Pixel coordinates: the centre of pixel (i, j) is at (u, v) = (i, j)  (OpenCV).
* Distortion: OpenCV Brown-Conrady (k1, k2, p1, p2, k3).
"""
from __future__ import annotations

import numpy as np
import cv2


# ----------------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------------
def rodrigues(rvec):
    """Axis-angle (3,) -> rotation matrix (3,3)."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R


def rvec_of(R):
    r, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return r.ravel()


def rot_angle_deg(R):
    """Rotation angle of R in degrees."""
    c = (np.trace(R) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def random_rotation(rng, sigma_deg):
    """Small random rotation with isotropic Gaussian axis-angle (deg)."""
    return rodrigues(np.radians(sigma_deg) * rng.standard_normal(3))


def look_at(C, target, up=(0.0, 0.0, 1.0), roll_deg=0.0):
    """World->camera (R, t) for a camera at C looking at target."""
    C = np.asarray(C, float)
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    x = np.cross(-up, f)
    if np.linalg.norm(x) < 1e-9:  # looking straight up/down
        x = np.cross(np.array([0.0, -1.0, 0.0]), f)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    R = np.stack([x, y, f])
    if roll_deg:
        R = rodrigues([0, 0, np.radians(roll_deg)]) @ R
    t = -R @ C
    return R, t


def centre(R, t):
    return -R.T @ t


def compose(Ra, ta, Rb, tb):
    """(Ra,ta) o (Rb,tb):  X -> Ra (Rb X + tb) + ta."""
    return Ra @ Rb, Ra @ tb + ta


def invert(R, t):
    return R.T, -R.T @ t


# ----------------------------------------------------------------------------
# Intrinsics / projection
# ----------------------------------------------------------------------------
def K_from_hfov(width, height, hfov_deg, cx=None, cy=None):
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    cx = (width - 1) / 2.0 if cx is None else cx
    cy = (height - 1) / 2.0 if cy is None else cy
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def project(X, K, R, t, dist=None):
    """Project world points X (N,3). Returns (uv (N,2), depth (N,))."""
    X = np.atleast_2d(X)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    xn = Xc[:, :2] / z[:, None]
    if dist is not None and np.any(np.asarray(dist) != 0):
        xn = distort_normalized(xn, dist)
    uv = xn * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    uv[:, 0] += K[0, 1] * xn[:, 1]
    return uv, z


def distort_normalized(xn, dist):
    k1, k2, p1, p2, k3 = (list(dist) + [0, 0, 0, 0, 0])[:5]
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], 1)


def undistort_pixels(uv, K, dist):
    """Distorted pixels -> undistorted pixels (same K)."""
    if dist is None or not np.any(np.asarray(dist) != 0):
        return np.asarray(uv, float)
    pts = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, np.asarray(dist, float),
                              P=K, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12))
    return pts.reshape(-1, 2)


def pixel_rays(uv, K, R, t, dist=None):
    """Back-project pixels to world rays. Returns (origin (3,), dirs (N,3) unit)."""
    uv = undistort_pixels(uv, K, dist)
    h = np.c_[uv, np.ones(len(uv))]
    d_c = h @ np.linalg.inv(K).T
    d_w = d_c @ R  # R.T @ d for each row
    d_w /= np.linalg.norm(d_w, axis=1, keepdims=True)
    return centre(R, t), d_w


def intersect_plane(origin, dirs, n, d):
    """Rays origin + s*dirs with plane n.X = d."""
    n = np.asarray(n, float)
    s = (d - n @ origin) / (dirs @ n)
    return origin + s[:, None] * dirs


# ----------------------------------------------------------------------------
# Triangulation
# ----------------------------------------------------------------------------
def triangulate_dlt(uvs, Ps):
    """Linear N-view triangulation. uvs: (M,2) undistorted px; Ps: list of 3x4."""
    A = []
    for (u, v), P in zip(uvs, Ps):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.asarray(A)
    # normalise rows for conditioning
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def triangulate_nview(uvs, Ks, Rs, ts, iters=10):
    """DLT followed by Gauss-Newton refinement of reprojection error."""
    Ps = [K @ np.c_[R, t] for K, R, t in zip(Ks, Rs, ts)]
    X = triangulate_dlt(uvs, Ps)
    for _ in range(iters):
        J, r = [], []
        for (u, v), K, R, t in zip(uvs, Ks, Rs, ts):
            Xc = R @ X + t
            z = Xc[2]
            fx, fy = K[0, 0], K[1, 1]
            pu = fx * Xc[0] / z + K[0, 2]
            pv = fy * Xc[1] / z + K[1, 2]
            r += [pu - u, pv - v]
            dpdXc = np.array([[fx / z, 0, -fx * Xc[0] / z ** 2], [0, fy / z, -fy * Xc[1] / z ** 2]])
            J.append(dpdXc @ R)
        J = np.vstack(J)
        r = np.asarray(r)
        dX = np.linalg.lstsq(J, -r, rcond=None)[0]
        X = X + dX
        if np.linalg.norm(dX) < 1e-12:
            break
    return X


# ----------------------------------------------------------------------------
# Similarity alignment (Umeyama 1991)
# ----------------------------------------------------------------------------
def umeyama(src, dst, with_scale=True, weights=None):
    """Find s, R, T minimising sum w_i || dst_i - (s R src_i + T) ||^2."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mu_s = w @ src
    mu_d = w @ dst
    xs = src - mu_s
    xd = dst - mu_d
    Sigma = (xd * w[:, None]).T @ xs
    U, D, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (w * (xs ** 2).sum(1)).sum()
    s = np.trace(np.diag(D) @ S) / var_s if with_scale else 1.0
    T = mu_d - s * R @ mu_s
    return s, R, T


def apply_sim(s, R, T, X):
    return s * (np.atleast_2d(X) @ R.T) + T


# ----------------------------------------------------------------------------
# Planes
# ----------------------------------------------------------------------------
def fit_plane(P):
    """Least-squares plane through points. Returns (n, d) with n.X = d, |n| = 1."""
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]
    return n, n @ c


def ransac_plane(P, thresh, iters=500, rng=None, normal_hint=None, max_angle_deg=None):
    rng = np.random.default_rng(0) if rng is None else rng
    best, best_inl = None, None
    N = len(P)
    if N < 3:
        return None, None, np.zeros(N, bool)
    for _ in range(iters):
        idx = rng.choice(N, 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if normal_hint is not None and max_angle_deg is not None:
            if abs(n @ normal_hint) < np.cos(np.radians(max_angle_deg)):
                continue
        d = n @ a
        inl = np.abs(P @ n - d) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best, best_inl = (n, d), inl
    if best is None:
        return None, None, np.zeros(N, bool)
    n, d = fit_plane(P[best_inl])
    inl = np.abs(P @ n - d) < thresh
    n, d = fit_plane(P[inl])
    return n, d, inl


def umeyama_robust(src, dst, iters=4, k=3.0, min_thresh=0.01):
    """Umeyama with iterative rejection of gross outliers (e.g. flipped single-marker PnP poses)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, T = umeyama(src[keep], dst[keep])
        r = np.linalg.norm(apply_sim(s, R, T, src) - dst, axis=1)
        new = r < max(k * np.median(r[keep]), min_thresh)
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    return s, R, T, keep

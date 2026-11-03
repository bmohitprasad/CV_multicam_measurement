"""From a metric point cloud to object dimensions (length, breadth, height).

Three estimators, from naive to model-based:
  * extent   - gravity-aligned minimum-area rectangle of the footprint + max height.
               Uses extreme points, so noise biases it outward (extreme-value bias).
  * trimmed  - same frame, but robust quantiles instead of min/max.
  * boxfit   - least-squares fit of a cuboid surface to all points (robust loss).
               Every point contributes, so the noise averages out as 1/sqrt(n).
All assume the object rests on a known support plane (table or floor).
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.optimize import least_squares

from geometry import ransac_plane, fit_plane


def plane_frame(n, d):
    """Orthonormal frame (origin on plane, e1, e2, n)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    if n[2] < 0:
        n, d = -n, -d
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    o = n * d
    return o, np.stack([e1, e2, n]), d


def to_plane_coords(P, n, d):
    o, B, _ = plane_frame(n, d)
    return (P - o) @ B.T  # columns: u, v, height


def _sort_dims(L, W, H):
    L, W = max(L, W), min(L, W)
    return np.array([L, W, H])


def extent(P, n, d):
    Q = to_plane_coords(P, n, d)
    rect = cv2.minAreaRect(Q[:, :2].astype(np.float32) * 1000)  # mm for numerical precision
    (w, h) = rect[1]
    return _sort_dims(w / 1000, h / 1000, Q[:, 2].max()), rect


def trimmed(P, n, d, q=0.5):
    Q = to_plane_coords(P, n, d)
    rect = cv2.minAreaRect(Q[:, :2].astype(np.float32) * 1000)
    ang = np.radians(rect[2])
    Rm = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    uv = Q[:, :2] @ Rm.T
    lo, hi = np.percentile(uv, [q, 100 - q], axis=0)
    return _sort_dims(*(hi - lo), np.percentile(Q[:, 2], 100 - q)), rect


def box_sdf(Qb, half):
    """Signed distance of points (box frame) to an axis-aligned box with half extents."""
    q = np.abs(Qb) - half
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(1), 0)
    return outside + inside


def boxfit(P, n, d, init=None, f_scale=0.002, free_bottom=False, support_pts=None, w_free=1.0):
    """Fit a cuboid resting on plane (n,d) to the object points.

    Robust (soft-L1) point-to-surface residuals.  Optional free-space term: points
    observed ON the support plane next to the object (support_pts) cannot lie under
    the box, which bounds a face that the camera never saw.
    Returns (dims sorted [L>=W, H], info with per-face inlier counts)."""
    Q = to_plane_coords(P, n, d)
    S = None if support_pts is None or len(support_pts) == 0 else to_plane_coords(support_pts, n, d)
    if init is None:
        dims0, rect = trimmed(P, n, d, q=1.0)
        (cx, cy), (w, h), a = rect
        x0 = np.array([cx / 1000, cy / 1000, np.radians(a), w / 1000, h / 1000, np.percentile(Q[:, 2], 99)])
    else:
        x0 = np.asarray(init, float)
    if free_bottom:
        x0 = np.r_[x0, 0.0]

    def local(x, A):
        cx, cy, a = x[:3]
        c, s_ = np.cos(a), np.sin(a)
        u, v = A[:, 0] - cx, A[:, 1] - cy
        return np.c_[c * u + s_ * v, -s_ * u + c * v]

    def res(x):
        L, W, H = x[3:6]
        z0 = x[6] if free_bottom else 0.0
        uv = local(x, Q)
        Qb = np.c_[uv, Q[:, 2] - (z0 + H) / 2]
        r = box_sdf(Qb, np.array([L / 2, W / 2, (H - z0) / 2]))
        if S is not None:
            q2 = np.abs(local(x, S)) - np.array([L / 2, W / 2])
            inside = np.minimum(q2.max(1), 0)        # < 0 when a seen table point is under the box
            r = np.r_[r, w_free * inside]
        return r

    sol = least_squares(res, x0, loss='soft_l1', f_scale=max(f_scale * 4, 0.004), x_scale='jac')
    sol = least_squares(res, sol.x, loss='soft_l1', f_scale=f_scale, x_scale='jac')
    cx, cy, a, L, W, H = sol.x[:6]
    r = res(sol.x)[:len(Q)]
    Hm = H - (sol.x[6] if free_bottom else 0.0)
    # per-face support (inliers within 3 f_scale, assigned to the nearest face)
    uv = local(sol.x, Q)
    qb = np.c_[uv, Q[:, 2]]
    inl = np.abs(r) < 3 * f_scale
    dists = np.c_[np.abs(qb[:, 0] - L / 2), np.abs(qb[:, 0] + L / 2), np.abs(qb[:, 1] - W / 2),
                  np.abs(qb[:, 1] + W / 2), np.abs(qb[:, 2] - H)]
    face = dists.argmin(1)
    counts = np.bincount(face[inl], minlength=5)
    # dims are reported L >= W; keep the face counts aligned with that order
    if abs(W) > abs(L):
        counts = counts[[2, 3, 0, 1, 4]]
    return _sort_dims(abs(L), abs(W), Hm), dict(x=sol.x, rms=float(np.sqrt(np.mean(r ** 2))),
                                                face_counts=counts.tolist())


def cylfit(P, n, d, f_scale=0.002):
    """Fit a vertical capped cylinder (centre, radius, height) resting on plane (n, d)."""
    Q = to_plane_coords(P, n, d)
    c0 = np.median(Q[:, :2], axis=0)
    r0 = np.percentile(np.linalg.norm(Q[:, :2] - c0, axis=1), 90)
    x0 = np.array([c0[0], c0[1], r0, np.percentile(Q[:, 2], 99)])

    def res(x):
        cx, cy, r, H = x
        rho = np.hypot(Q[:, 0] - cx, Q[:, 1] - cy)
        dd = np.c_[rho - r, np.abs(Q[:, 2] - H / 2) - H / 2]
        return np.linalg.norm(np.maximum(dd, 0), axis=1) + np.minimum(dd.max(1), 0)

    sol = least_squares(res, x0, loss='soft_l1', f_scale=max(4 * f_scale, 0.004), x_scale='jac')
    sol = least_squares(res, sol.x, loss='soft_l1', f_scale=f_scale, x_scale='jac')
    cx, cy, r, H = sol.x
    rr = res(sol.x)
    return np.array([2 * abs(r), 2 * abs(r), H]), dict(x=sol.x, rms=float(np.sqrt(np.mean(rr ** 2))),
                                                      robust=float(np.median(np.abs(rr))))


def fit_primitive(P, n, d, f_scale=0.002, support_pts=None):
    """Model selection between cuboid and cylinder by the median absolute surface residual."""
    db, ib = boxfit(P, n, d, f_scale=f_scale, support_pts=support_pts)
    Q = to_plane_coords(P, n, d)
    # robust residual of the box for a fair comparison
    cx, cy, a, L, W, H = ib['x'][:6]
    c_, s_ = np.cos(a), np.sin(a)
    u, v = Q[:, 0] - cx, Q[:, 1] - cy
    rb = box_sdf(np.c_[c_ * u + s_ * v, -s_ * u + c_ * v, Q[:, 2] - H / 2], np.array([L / 2, W / 2, H / 2]))
    ib['robust'] = float(np.median(np.abs(rb)))
    dc, ic = cylfit(P, n, d, f_scale=f_scale)
    if ic['robust'] < 0.7 * ib['robust']:
        return dc, dict(model='cylinder', box=db.tolist(), cyl=dc.tolist(), r_box=ib['robust'], r_cyl=ic['robust'],
                        face_counts=ib.get('face_counts'))
    return db, dict(model='box', box=db.tolist(), cyl=dc.tolist(), r_box=ib['robust'], r_cyl=ic['robust'],
                    face_counts=ib.get('face_counts'))


def refine_support_local(Xw, n, d, box_x, inner=0.015, outer=0.25, slab=0.004, max_tilt_deg=1.0):
    """Re-fit the support plane from table points in an annulus around the fitted footprint.

    Points within `inner` of the footprint are excluded (they include the bottoms of the
    side faces, which bias the plane upward); a Tukey-weighted fit with a tilt cap keeps
    sparse, one-sided table points from tilting the plane."""
    cx, cy, a, L, W = box_x[:5]
    Q = to_plane_coords(Xw, n, d)
    c_, s_ = np.cos(a), np.sin(a)
    u, v = Q[:, 0] - cx, Q[:, 1] - cy
    q2 = np.abs(np.c_[c_ * u + s_ * v, -s_ * u + c_ * v]) - np.array([L / 2, W / 2])
    dist2d = np.linalg.norm(np.maximum(q2, 0), axis=1) + np.minimum(q2.max(1), 0)
    m = (dist2d > inner) & (dist2d < outer) & (np.abs(Q[:, 2]) < slab)
    if m.sum() < 30:
        return n, d, int(m.sum())
    P = Xw[m]
    w = np.ones(len(P))
    n2, d2 = n.copy(), d
    for _ in range(10):
        c0 = (w[:, None] * P).sum(0) / w.sum()
        A = (P - c0) * np.sqrt(w)[:, None]
        nn = np.linalg.svd(A, full_matrices=False)[2][-1]
        if nn @ n < 0:
            nn = -nn
        ang = np.degrees(np.arccos(np.clip(nn @ n, -1, 1)))
        if ang > max_tilt_deg:   # cap the tilt: keep the prior normal, re-estimate the offset only
            nn = n
        dd = nn @ c0
        r = P @ nn - dd
        sc = 1.4826 * np.median(np.abs(r)) + 1e-5
        t = r / (4.685 * sc)
        w = np.where(np.abs(t) < 1, (1 - t ** 2) ** 2, 0.0) + 1e-6
        n2, d2 = nn, dd
    return n2, d2, int(m.sum())


def measure_all(P, n, d, f_scale=0.002):
    out = {}
    out['extent'], _ = extent(P, n, d)
    out['trimmed'], _ = trimmed(P, n, d)
    out['boxfit'], info = boxfit(P, n, d, f_scale=f_scale)
    return out, info


def segment_object(P, support_n, support_d, roi_centre=None, roi_radius=0.5, min_h=0.004, cell=0.005,
                   close_m=0.03, eps=None, min_samples=8):
    """Object = connected footprint component (above the support plane) at the ROI.

    Points higher than min_h are projected onto the support plane and rasterised
    (cell metres); a morphological closing of close_m bridges the gaps between
    texture-bound SIFT points on one object, while objects further apart than
    close_m stay separate.  The component under (or nearest to) the ROI wins."""
    Q = to_plane_coords(P, support_n, support_d)
    keep = Q[:, 2] > min_h
    if roi_centre is not None:
        roi = to_plane_coords(np.atleast_2d(roi_centre), support_n, support_d)[0]
        keep &= np.linalg.norm(Q[:, :2] - roi[:2], axis=1) < roi_radius
    idx = np.where(keep)[0]
    if len(idx) < min_samples:
        return idx
    uv = Q[idx, :2]
    o = uv.min(0) - 3 * close_m
    ij = np.floor((uv - o) / cell).astype(int)
    shape = ij.max(0) + int(np.ceil(3 * close_m / cell)) + 1
    occ = np.zeros((shape[1], shape[0]), np.uint8)
    np.add.at(occ, (ij[:, 1], ij[:, 0]), 1)
    occ = (occ >= 1).astype(np.uint8)
    k = int(np.ceil(close_m / cell)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    closed = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, ker)
    ncomp, lab = cv2.connectedComponents(closed, connectivity=8)
    plab = lab[ij[:, 1], ij[:, 0]]
    if roi_centre is None:
        best = np.bincount(plab[plab > 0]).argmax()
    else:
        rij = np.floor((roi[:2] - o) / cell).astype(int)
        best, best_score = 0, -np.inf
        for l in range(1, ncomp):
            m = plab == l
            if m.sum() < min_samples:
                continue
            dcen = np.linalg.norm(uv[m].mean(0) - roi[:2])
            contains = 0 <= rij[1] < lab.shape[0] and 0 <= rij[0] < lab.shape[1] and lab[rij[1], rij[0]] == l
            score = m.sum() / (1 + 20 * dcen) * (5 if contains else 1)
            if score > best_score:
                best, best_score = l, score
    return idx[plab == best]


def support_plane(P, near_point=None, radius=0.8, thresh=0.003, up=(0, 0, 1), min_inliers=60, min_span=0.25,
                  bin_w=0.002):
    """Support plane = the LOWEST strong, wide horizontal layer of points around a point.

    The frame is gravity-aligned (CCTV world frame, or IMU gravity), so candidate
    support heights are peaks of the height histogram.  The lowest peak with
    enough points spread over >= min_span metres is the table/floor; the plane is
    then refined by iterative least squares on a +-thresh slab (small tilt allowed).
    A textured box top can hold more points than a weakly textured table, which is
    why "largest plane" is the wrong rule."""
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    Pq = P
    if near_point is not None:
        Pq = P[np.linalg.norm(P[:, :2] - np.asarray(near_point)[:2], axis=1) < radius]
    if len(Pq) < min_inliers:
        return None, None
    h = Pq @ up
    lo, hi = np.percentile(h, [0.5, 99.5])
    bins = np.arange(lo - bin_w, hi + 2 * bin_w, bin_w)
    cnt, edges = np.histogram(h, bins)
    sm = np.convolve(cnt, np.ones(3), 'same')
    order = np.argsort(edges[:-1])
    for k in order:
        if sm[k] < min_inliers / 2:
            continue
        if k > 0 and sm[k] < sm[k - 1] or k + 1 < len(sm) and sm[k] < sm[k + 1]:
            continue  # not a local maximum
        z0 = edges[k] + bin_w / 2
        m = np.abs(h - z0) < thresh
        if m.sum() < min_inliers:
            continue
        pts = Pq[m]
        e = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2]
        span = np.ptp((pts - pts.mean(0)) @ e[:2].T, axis=0).min()
        if span < min_span:
            continue
        n, d = up.copy(), float(np.median(h[m]))
        for _ in range(5):
            m = np.abs(Pq @ n - d) < thresh
            n2, d2 = fit_plane(Pq[m])
            if n2 @ up < 0:
                n2, d2 = -n2, -d2
            if np.degrees(np.arccos(np.clip(n2 @ up, -1, 1))) > 5:
                break  # keep the gravity normal if the fit tilts away
            n, d = n2, d2
        return n, d
    return None, None

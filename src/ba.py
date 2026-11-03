"""Joint bundle adjustment of a hand-held camera with a fixed (CCTV) camera.

Unknowns (all in the metric world frame of the calibrated CCTV):
  * pose of every hand-held frame i: rvec_i, t_i (world -> camera)
  * every 3-D point X_j
  * optionally the shared hand-held intrinsics (f, cx, cy, k1, k2)

Residual blocks (each divided by its standard deviation, so the cost is a
Mahalanobis / maximum-likelihood cost under Gaussian noise):
  1. hand-held reprojection          ->  shape (precise, but scale-free)
  2. CCTV reprojection of the tracking-cube corners rigidly attached to the
     phone (known hand-eye transform)   ->  metric scale + world frame
  3. CCTV reprojection of 3-D points (e.g. object corners)  -> metric + frame
  4. known distances between points (e.g. a printed marker's side) -> scale
  5. point-on-plane priors (object resting on a calibrated support plane)

Without blocks 2-5 the problem has a 7-DoF similarity gauge freedom; the
caller must then fix the gauge (we fix pose 0 and the distance between two
camera centres) and align afterwards.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from geometry import rodrigues, project


def _rotate(rvecs, X):
    """Rotate points X (N,3) by axis-angle rvecs (N,3) (Rodrigues formula, vectorised)."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(theta > 1e-12, rvecs / theta, 0.0)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(X * v, axis=1)[:, None]
    return cos * X + sin * np.cross(v, X) + dot * (1 - cos) * v


def _proj(Xc, f, cx, cy, k1, k2, fy=None):
    fy = f if fy is None else fy
    x = Xc[:, :2] / Xc[:, 2:3]
    r2 = (x ** 2).sum(1)
    d = 1 + k1 * r2 + k2 * r2 ** 2
    x = x * d[:, None]
    return np.c_[f * x[:, 0] + cx, fy * x[:, 1] + cy]


class JointBA:
    def __init__(self, K_h, dist_h, poses0, X0, obs_h,
                 cctv=None, cube_obs=None, cube_local=None, R_cc=None, t_cc=None,
                 cctv_point_obs=None, dist_cons=None, plane_cons=None,
                 sigma_h=0.5, sigma_c=0.3, sigma_cp=0.7, sigma_d=1e-4, sigma_pl=2e-4,
                 refine_intr=False, gauge=None, loss='huber', f_scale=2.0):
        """
        K_h, dist_h : hand-held intrinsics (dist uses k1, k2 only here)
        poses0      : list of (R, t) initial world->camera poses
        X0          : (M,3) initial points
        obs_h       : (n,4) array [frame i, point j, u, v]
        cctv        : dict(K, dist, R, t) fixed CCTV camera
        cube_obs    : (m,4) [frame i, cube corner k, u, v] observed by CCTV
        cube_local  : (Kc,3) cube corner coordinates in the cube frame
        R_cc, t_cc  : cube->phone-camera transform (hand-eye)
        cctv_point_obs : (p,3) [point j, u, v] observed by CCTV
        dist_cons   : list of (j1, j2, length_m)
        plane_cons  : list of (j, n(3,), d) point-on-plane priors
        gauge       : None or (i0, i1, baseline) to fix pose i0 and |C_i1 - C_i0|
        """
        self.K_h, self.dist_h = K_h, np.asarray(dist_h, float)
        self.n_f, self.n_p = len(poses0), len(X0)
        self.obs_h = np.asarray(obs_h, float)
        self.cctv = cctv
        self.cube_obs = None if cube_obs is None else np.asarray(cube_obs, float)
        self.cube_local, self.R_cc, self.t_cc = cube_local, R_cc, t_cc
        self.cctv_point_obs = None if cctv_point_obs is None or len(cctv_point_obs) == 0 else np.asarray(cctv_point_obs, float)
        self.dist_cons = dist_cons or []
        self.plane_cons = plane_cons or []
        self.s = dict(h=sigma_h, c=sigma_c, cp=sigma_cp, d=sigma_d, pl=sigma_pl)
        self.refine_intr = refine_intr
        self.gauge = gauge
        self.loss, self.f_scale = loss, f_scale
        r0 = np.array([cv_rvec(R) for R, _ in poses0])
        t0 = np.array([t for _, t in poses0])
        self.x0 = np.concatenate([np.c_[r0, t0].ravel(), np.asarray(X0, float).ravel()])
        if refine_intr:
            self.x0 = np.concatenate([self.x0, [K_h[0, 0], K_h[0, 2], K_h[1, 2], self.dist_h[0], self.dist_h[1]]])
        if gauge is not None:
            self.fixed_pose = (r0[gauge[0]].copy(), t0[gauge[0]].copy())

    # --------------------------------------------------------------
    def unpack(self, x):
        nf, npnt = self.n_f, self.n_p
        P = x[:6 * nf].reshape(nf, 6).copy()
        X = x[6 * nf:6 * nf + 3 * npnt].reshape(npnt, 3)
        if self.refine_intr:
            f, cx, cy, k1, k2 = x[6 * nf + 3 * npnt:]
            fy = f * self.K_h[1, 1] / self.K_h[0, 0]
        else:
            f, cx, cy = self.K_h[0, 0], self.K_h[0, 2], self.K_h[1, 2]
            fy = self.K_h[1, 1]
            k1, k2 = self.dist_h[0], self.dist_h[1]
        if self.gauge is not None:
            P[self.gauge[0], :3], P[self.gauge[0], 3:] = self.fixed_pose
        return P, X, (f, cx, cy, k1, k2, fy)

    def residuals(self, x):
        P, X, (f, cx, cy, k1, k2, fy) = self.unpack(x)
        res = []
        # 1. hand-held reprojection
        i = self.obs_h[:, 0].astype(int)
        j = self.obs_h[:, 1].astype(int)
        Xc = _rotate(P[i, :3], X[j]) + P[i, 3:]
        uv = _proj(Xc, f, cx, cy, k1, k2, fy)
        res.append(((uv - self.obs_h[:, 2:4]) / self.s['h']).ravel())
        C = self.cctv
        # 2. CCTV observations of the cube rigidly attached to the phone
        if self.cube_obs is not None and len(self.cube_obs):
            i = self.cube_obs[:, 0].astype(int)
            k = self.cube_obs[:, 1].astype(int)
            Yc = self.cube_local[k] @ self.R_cc.T + self.t_cc          # cube corner in phone-camera frame
            Xw = _rotate(-P[i, :3], Yc - P[i, 3:])                     # -> world  (R^T (Y - t))
            uv, _ = project(Xw, C['K'], C['R'], C['t'], C['dist'])
            res.append(((uv - self.cube_obs[:, 2:4]) / self.s['c']).ravel())
        # 3. CCTV observations of reconstructed points
        if self.cctv_point_obs is not None:
            j = self.cctv_point_obs[:, 0].astype(int)
            uv, _ = project(X[j], C['K'], C['R'], C['t'], C['dist'])
            res.append(((uv - self.cctv_point_obs[:, 1:3]) / self.s['cp']).ravel())
        # 4. distance constraints
        if self.dist_cons:
            a = np.array([[j1, j2, L] for j1, j2, L in self.dist_cons])
            d = np.linalg.norm(X[a[:, 0].astype(int)] - X[a[:, 1].astype(int)], axis=1)
            res.append((d - a[:, 2]) / self.s['d'])
        # 5. plane priors
        if self.plane_cons:
            res.append(np.array([(n @ X[j] - dd) for j, n, dd in self.plane_cons]) / self.s['pl'])
        # gauge: fix baseline between two cameras (only for scale-free problems)
        if self.gauge is not None and self.gauge[1] is not None:
            i0, i1, b = self.gauge
            c0 = -_rotate(-P[i0:i0 + 1, :3], P[i0:i0 + 1, 3:])[0]
            c1 = -_rotate(-P[i1:i1 + 1, :3], P[i1:i1 + 1, 3:])[0]
            res.append(np.array([(np.linalg.norm(c1 - c0) - b) * 1e4]))
        return np.concatenate(res)

    def sparsity(self):
        nf, npnt = self.n_f, self.n_p
        n_par = len(self.x0)
        R_, C_ = [], []
        r = 0
        intr0 = 6 * nf + 3 * npnt

        def add_block(ii, jj, intr):
            nonlocal r
            n = len(ii) if ii is not None else len(jj)
            for c in range(2):
                rr = r + 2 * np.arange(n) + c
                if ii is not None:
                    for s in range(6):
                        R_.append(rr); C_.append(6 * ii + s)
                if jj is not None:
                    for s in range(3):
                        R_.append(rr); C_.append(6 * nf + 3 * jj + s)
                if intr:
                    for s in range(5):
                        R_.append(rr); C_.append(np.full(n, intr0 + s))
            r += 2 * n

        add_block(self.obs_h[:, 0].astype(int), self.obs_h[:, 1].astype(int), self.refine_intr)
        if self.cube_obs is not None and len(self.cube_obs):
            add_block(self.cube_obs[:, 0].astype(int), None, False)
        if self.cctv_point_obs is not None:
            add_block(None, self.cctv_point_obs[:, 0].astype(int), False)
        for j1, j2, _ in self.dist_cons:
            for jj in (j1, j2):
                R_.append(np.full(3, r)); C_.append(6 * nf + 3 * jj + np.arange(3))
            r += 1
        for jj, _, _ in self.plane_cons:
            R_.append(np.full(3, r)); C_.append(6 * nf + 3 * jj + np.arange(3))
            r += 1
        if self.gauge is not None and self.gauge[1] is not None:
            i0, i1, _ = self.gauge
            for ii in (i0, i1):
                R_.append(np.full(6, r)); C_.append(6 * ii + np.arange(6))
            r += 1
        m = self.residuals(self.x0).size
        assert r == m, (r, m)
        rows = np.concatenate([np.atleast_1d(x) for x in R_])
        cols = np.concatenate([np.atleast_1d(x) for x in C_])
        return coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(m, n_par)).tocsr()

    def solve(self, max_nfev=200, verbose=0):
        A = self.sparsity()
        sol = least_squares(self.residuals, self.x0, jac_sparsity=A, method='trf', x_scale='jac',
                            loss=self.loss, f_scale=self.f_scale, max_nfev=max_nfev, verbose=verbose,
                            ftol=1e-10, xtol=1e-10, gtol=1e-10)
        P, X, intr = self.unpack(sol.x)
        poses = [(rodrigues(p[:3]), p[3:].copy()) for p in P]
        self.result = sol
        return poses, X, intr


def cv_rvec(R):
    import cv2
    r, _ = cv2.Rodrigues(np.asarray(R, float))
    return r.ravel()

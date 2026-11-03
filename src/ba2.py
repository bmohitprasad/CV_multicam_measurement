"""Levenberg-Marquardt bundle adjustment with an analytic sparse Jacobian.

Same model as ba.JointBA (see its docstring), but solved with a hand-written
LM loop (sparse normal equations, direct solve) instead of scipy's trust-region
LSMR, which is slow and inaccurate for ill-conditioned BA problems.

Pose update is left-multiplicative: R <- exp([dw]x) R, t <- t + dt
(world -> camera, X_c = R X + t).  So
   dX_c/d(dw) = -[R X]x ,  dX_c/d(dt) = I ,  dX_c/dX = R.

Gauge freedom (7-DoF similarity when nothing metric is observed) is left
in the problem; LM damping keeps the normal equations non-singular and the
solution is aligned afterwards if needed.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from geometry import rodrigues, project


def skew(v):
    """Batched skew matrices (N,3) -> (N,3,3)."""
    v = np.atleast_2d(v)
    O = np.zeros((len(v), 3, 3))
    O[:, 0, 1], O[:, 0, 2] = -v[:, 2], v[:, 1]
    O[:, 1, 0], O[:, 1, 2] = v[:, 2], -v[:, 0]
    O[:, 2, 0], O[:, 2, 1] = -v[:, 1], v[:, 0]
    return O


def proj_and_jac(Xc, K, dist):
    """Project camera-frame points; return uv (N,2) and d(uv)/d(Xc) (N,2,3).

    Full Brown-Conrady model (k1,k2,p1,p2,k3), derivative by central differences
    in X_c (vectorised; exact to ~1e-9 relative)."""
    I = np.eye(3)
    R0, t0 = I, np.zeros(3)
    uv, _ = project(Xc, K, R0, t0, dist)
    J = np.zeros((len(Xc), 2, 3))
    h = 1e-7 * np.maximum(np.abs(Xc[:, 2:3]), 1e-3)
    for k in range(3):
        d = np.zeros_like(Xc)
        d[:, k] = h[:, 0]
        up, _ = project(Xc + d, K, R0, t0, dist)
        um, _ = project(Xc - d, K, R0, t0, dist)
        J[:, :, k] = (up - um) / (2 * h)
    return uv, J


class BA:
    def __init__(self, K_h, dist_h, poses0, X0, obs_h,
                 cctv=None, cube_obs=None, cube_local=None, R_cc=None, t_cc=None,
                 cctv_point_obs=None, dist_cons=None, plane_cons=None,
                 sigma_h=0.5, sigma_c=0.3, sigma_cp=0.7, sigma_d=1e-4, sigma_pl=2e-4,
                 huber=2.0, fix_points=None, **kw):
        self.K_h, self.dist_h = np.asarray(K_h, float), np.asarray(dist_h, float)
        self.R = np.array([R for R, _ in poses0], float)
        self.t = np.array([t for _, t in poses0], float)
        self.X = np.array(X0, float)
        self.F, self.M = len(self.R), len(self.X)
        self.obs_h = np.asarray(obs_h, float)
        self.cctv = cctv
        self.cube_obs = None if cube_obs is None or len(cube_obs) == 0 else np.asarray(cube_obs, float)
        self.cube_local, self.R_cc, self.t_cc = cube_local, R_cc, t_cc
        self.cp_obs = None if cctv_point_obs is None or len(cctv_point_obs) == 0 else np.asarray(cctv_point_obs, float)
        self.dist_cons = dist_cons or []
        self.plane_cons = plane_cons or []
        self.sig = dict(h=sigma_h, c=sigma_c, cp=sigma_cp, d=sigma_d, pl=sigma_pl)
        self.huber = huber
        self.n_par = 6 * self.F + 3 * self.M

    # ------------------------------------------------------------------
    def _blocks(self, R, t, X, need_jac=True):
        """Return list of (residuals (n,), rows-col-val triplets) per residual type."""
        F = self.F
        res, rows, cols, vals = [], [], [], []
        r0 = 0

        def add(rr, J2, colbase, ncol):
            # J2: (n, m, ncol) jacobian blocks for residual rows rr (n, m)
            n, m = rr.shape
            rows.append(np.repeat(rr[:, :, None], ncol, 2).ravel())
            cols.append(np.repeat(colbase[:, None, :], m, 1).ravel())
            vals.append(J2.ravel())

        # 1. hand-held reprojection ---------------------------------
        o = self.obs_h
        i = o[:, 0].astype(int)
        j = o[:, 1].astype(int)
        RX = np.einsum('nab,nb->na', R[i], X[j])
        Xc = RX + t[i]
        uv, Juv = proj_and_jac(Xc, self.K_h, self.dist_h)
        s = self.sig['h']
        e = (uv - o[:, 2:4]) / s
        res.append(e.ravel())
        n = len(o)
        rr = r0 + np.arange(2 * n).reshape(n, 2)
        if need_jac:
            Jw = -np.einsum('nab,nbc->nac', Juv, skew(RX)) / s     # d/d(dw)
            Jt = Juv / s                                            # d/d(dt)
            JX = np.einsum('nab,nbc->nac', Juv, R[i]) / s           # d/dX
            add(rr, np.concatenate([Jw, Jt], 2), (6 * i)[:, None] + np.arange(6)[None], 6)
            add(rr, JX, (6 * F + 3 * j)[:, None] + np.arange(3)[None], 3)
        r0 += 2 * n
        kinds = [('h', n)]
        C = self.cctv
        # 2. CCTV sees the cube on the phone --------------------------
        if self.cube_obs is not None:
            o = self.cube_obs
            i = o[:, 0].astype(int)
            k = o[:, 1].astype(int)
            Y = self.cube_local[k] @ self.R_cc.T + self.t_cc        # phone-camera frame
            v = Y - t[i]
            Xw = np.einsum('nba,nb->na', R[i], v)                   # R^T v
            Xcc = Xw @ C['R'].T + C['t']
            uv, Juv = proj_and_jac(Xcc, C['K'], C['dist'])
            s = self.sig['c']
            res.append(((uv - o[:, 2:4]) / s).ravel())
            n = len(o)
            rr = r0 + np.arange(2 * n).reshape(n, 2)
            if need_jac:
                JXw = np.einsum('nab,bc->nac', Juv, C['R'])          # d uv / d Xw
                RT = np.transpose(R[i], (0, 2, 1))
                Jw = np.einsum('nab,nbc->nac', JXw, np.einsum('nab,nbc->nac', RT, skew(v))) / s
                Jt = -np.einsum('nab,nbc->nac', JXw, RT) / s
                add(rr, np.concatenate([Jw, Jt], 2), (6 * i)[:, None] + np.arange(6)[None], 6)
            r0 += 2 * n
            kinds.append(('c', n))
        # 3. CCTV sees reconstructed points ----------------------------
        if self.cp_obs is not None:
            o = self.cp_obs
            j = o[:, 0].astype(int)
            Xcc = X[j] @ C['R'].T + C['t']
            uv, Juv = proj_and_jac(Xcc, C['K'], C['dist'])
            s = self.sig['cp']
            res.append(((uv - o[:, 1:3]) / s).ravel())
            n = len(o)
            rr = r0 + np.arange(2 * n).reshape(n, 2)
            if need_jac:
                JX = np.einsum('nab,bc->nac', Juv, C['R']) / s
                add(rr, JX, (6 * F + 3 * j)[:, None] + np.arange(3)[None], 3)
            r0 += 2 * n
            kinds.append(('cp', n))
        # 4. distances -------------------------------------------------
        for j1, j2, L in self.dist_cons:
            dv = X[j1] - X[j2]
            dn = np.linalg.norm(dv)
            s = self.sig['d']
            res.append(np.array([(dn - L) / s]))
            if need_jac:
                g = dv / dn / s
                rows.append(np.full(6, r0)); cols.append(np.r_[6 * F + 3 * j1 + np.arange(3), 6 * F + 3 * j2 + np.arange(3)])
                vals.append(np.r_[g, -g])
            r0 += 1
        # 5. plane priors -----------------------------------------------
        for jj, nn, dd in self.plane_cons:
            s = self.sig['pl']
            res.append(np.array([(nn @ X[jj] - dd) / s]))
            if need_jac:
                rows.append(np.full(3, r0)); cols.append(6 * F + 3 * jj + np.arange(3)); vals.append(np.asarray(nn) / s)
            r0 += 1
        r = np.concatenate(res)
        J = None
        if need_jac:
            J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(r0, self.n_par))
        return r, J, kinds

    def _weights(self, r, kinds):
        """Huber IRLS weights per residual (applied per 2-D observation)."""
        w = np.ones_like(r)
        p = 0
        for kind, n in kinds:
            e = r[p:p + 2 * n].reshape(n, 2)
            nrm = np.linalg.norm(e, axis=1)
            ww = np.where(nrm <= self.huber, 1.0, self.huber / np.maximum(nrm, 1e-12))
            w[p:p + 2 * n] = np.repeat(ww, 2)
            p += 2 * n
        return w

    def _cost(self, r, kinds):
        c = 0.0
        p = 0
        for kind, n in kinds:
            e = r[p:p + 2 * n].reshape(n, 2)
            nrm = np.linalg.norm(e, axis=1)
            k = self.huber
            c += np.sum(np.where(nrm <= k, 0.5 * nrm ** 2, k * nrm - 0.5 * k * k))
            p += 2 * n
        c += 0.5 * np.sum(r[p:] ** 2)
        return c

    def _apply(self, dx, R, t, X):
        F = self.F
        d = dx[:6 * F].reshape(F, 6)
        Rn = np.array([rodrigues(d[k, :3]) @ R[k] for k in range(F)])
        tn = t + d[:, 3:]
        Xn = X + dx[6 * F:].reshape(-1, 3)
        return Rn, tn, Xn

    def solve(self, max_iter=60, lam0=1e-3, tol=1e-10, verbose=False):
        R, t, X = self.R, self.t, self.X
        r, J, kinds = self._blocks(R, t, X)
        cost = self._cost(r, kinds)
        lam = lam0
        for it in range(max_iter):
            w = self._weights(r, kinds)
            JtW = J.T.multiply(w[None, :]).tocsr()
            H = (JtW @ J).tocsc()
            g = JtW @ r
            diag = H.diagonal()
            improved = False
            for _ in range(10):
                dx = self._schur_solve(H, g, lam * np.maximum(diag, 1e-9) + 1e-12)
                Rn, tn, Xn = self._apply(dx, R, t, X)
                rn, _, _ = self._blocks(Rn, tn, Xn, need_jac=False)
                cn = self._cost(rn, kinds)
                if cn < cost:
                    rel = (cost - cn) / max(cost, 1e-12)
                    R, t, X, cost = Rn, tn, Xn, cn
                    lam = max(lam / 5, 1e-9)
                    improved = True
                    break
                lam *= 8
            if verbose:
                print(f'it {it} cost {cost:.6g} lam {lam:.2g}')
            if not improved or rel < tol:
                break
            r, J, kinds = self._blocks(R, t, X)
        self.R, self.t, self.X = R, t, X
        self.final_cost = cost
        self.n_iter = it + 1
        return [(R[k], t[k]) for k in range(self.F)], X, None

    def _schur_solve(self, H, g, damp):
        """Solve (H + diag(damp)) dx = -g by eliminating the 3x3 point blocks.

        Points that take part in point-point constraints (distances) are kept in
        the reduced system together with the poses."""
        F, M = self.F, self.M
        special = sorted({j for c in self.dist_cons for j in c[:2]})
        red = np.r_[np.arange(6 * F), (6 * F + 3 * np.array(special, int)[:, None] + np.arange(3)).ravel()] \
            if special else np.arange(6 * F)
        elim_pts = np.setdiff1d(np.arange(M), special)
        elim = (6 * F + 3 * elim_pts[:, None] + np.arange(3)).ravel()
        Hd = H + sp.diags(damp)
        Hd = Hd.tocsr()
        A = Hd[red][:, red].toarray()
        B = Hd[red][:, elim].tocsr()
        Ce = Hd[elim][:, elim].tocsr()
        ne = len(elim_pts)
        # extract 3x3 diagonal blocks of the (block-diagonal) point matrix
        blocks = np.zeros((ne, 3, 3))
        for k in range(3):
            for l in range(3):
                off = l - k
                dg = Ce.diagonal(off)
                start = min(k, l)
                blocks[:, k, l] = dg[start::3][:ne] if off >= 0 else dg[start::3][:ne]
        Cinv = np.linalg.inv(blocks)
        Bd = B.toarray().reshape(len(red), ne, 3)
        BCi = np.einsum('rnk,nkl->rnl', Bd, Cinv)
        S = A - BCi.reshape(len(red), -1) @ Bd.reshape(len(red), -1).T
        gr, ge = g[red], g[elim]
        rhs = -(gr - BCi.reshape(len(red), -1) @ ge)
        try:
            dred = np.linalg.solve(S, rhs)
        except np.linalg.LinAlgError:
            dred = np.linalg.lstsq(S, rhs, rcond=None)[0]
        t = (-ge - Bd.reshape(len(red), -1).T @ dred).reshape(ne, 3)
        delim = np.einsum('nkl,nl->nk', Cinv, t).ravel()
        dx = np.zeros(self.n_par)
        dx[red] = dred
        dx[elim] = delim
        return dx

    def point_covariance_scale(self):
        """sigma-normalised RMS of residuals (should be ~1 if the noise model is right)."""
        r, _, kinds = self._blocks(self.R, self.t, self.X, need_jac=False)
        return float(np.sqrt(np.mean(r ** 2)))

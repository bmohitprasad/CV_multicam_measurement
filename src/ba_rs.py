"""Rolling-shutter-aware joint bundle adjustment (extends ba2.BA).  ** EXPERIMENTAL - NOT VALIDATED **

Status (4 Nov 2026): exact at zero readout (matches ba2.BA to 1e-7 m); Jacobians checked numerically.
But with weak velocity priors it converges to a degenerate solution (cost below the noise floor, camera
trajectory shrunk), and with continuity priors it over-corrects on Level-B scenes (e.g. +1.33 -> -2.44 mm).
Known issue in the literature (rolling-shutter BA degeneracies, Ito & Okatani; Hedborg et al.).
Do not use for results until constrained properly (smooth-motion model across frames, fixed/known
readout, better initial velocities from video neighbours).

Each phone frame i gets, besides its mid-exposure pose (R_i, t_i), a linear velocity v_i (world, m/s)
and an angular velocity w_i (rad/s, applied on the left).  An observation at image row v is exposed at
    tau = (v / H - 1/2) * T_ro            (T_ro: sensor readout time)
with camera pose
    R(tau) = exp([w tau]x) R_i ,   C(tau) = C_i + v_i tau.
Hence  X_c = E (R_i X + t_i - tau R_i v_i),  E = exp([w_i tau]x).

CCTV observations of the cube use the mid-exposure pose (the CCTV is treated as global shutter and
synchronised to the phone frame's mid-exposure).  Weak Gaussian priors keep velocities bounded.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ba2 import BA, proj_and_jac, skew
from geometry import rodrigues


def _rot_batch(w):
    """Rodrigues for many small rotation vectors (N,3) -> (N,3,3)."""
    th = np.linalg.norm(w, axis=1)
    K = skew(w / np.maximum(th, 1e-12)[:, None])
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    E = np.eye(3)[None] + s * K + (1 - c) * K @ K
    small = th < 1e-9
    E[small] = np.eye(3) + skew(w[small])
    return E


class BARS(BA):
    def __init__(self, *args, readout=0.025, img_h=1440, sigma_v=0.05, sigma_w=0.1, frame_dt=None,
                 prior='forward', **kw):
        super().__init__(*args, **kw)
        self.T_ro, self.img_h = readout, img_h
        self.sig_v, self.sig_w = sigma_v, sigma_w
        # continuous-motion prior: velocity of frame i ~ motion between its neighbours / time
        self.V0 = np.zeros((self.F, 3))
        self.W0 = np.zeros((self.F, 3))
        if frame_dt:
            from geometry import rvec_of
            C = np.array([-Rk.T @ tk for Rk, tk in zip(self.R, self.t)])
            for k in range(self.F):
                if prior == 'forward':   # piecewise-linear motion towards the next frame (simulator's model)
                    a, b = (k, k + 1) if k + 1 < self.F else (k - 1, k)
                else:                    # central difference (smooth motion; e.g. neighbouring video frames)
                    a, b = max(k - 1, 0), min(k + 1, self.F - 1)
                if b == a:
                    continue
                dt = (b - a) * frame_dt
                self.V0[k] = (C[b] - C[a]) / dt
                self.W0[k] = rvec_of(self.R[b] @ self.R[a].T) / dt
        self.V = self.V0.copy()            # linear velocities (world)
        self.W = self.W0.copy()            # angular velocities (left, world-to-camera convention)
        self.n_par = 12 * self.F + 3 * self.M
        self.tau = (self.obs_h[:, 3] / self.img_h - 0.5) * self.T_ro

    # parameter layout: [pose 6F][vel 6F: (v, w) per frame][points 3M]
    def _blocks(self, R, t, X, need_jac=True, V=None, Wv=None):
        V = self.V if V is None else V
        Wv = self.W if Wv is None else Wv
        F = self.F
        P0 = 12 * F
        res, rows, cols, vals = [], [], [], []
        r0 = 0

        def add(rr, J2, colbase, ncol):
            n, m = rr.shape
            rows.append(np.repeat(rr[:, :, None], ncol, 2).ravel())
            cols.append(np.repeat(colbase[:, None, :], m, 1).ravel())
            vals.append(J2.ravel())

        o = self.obs_h
        i = o[:, 0].astype(int)
        j = o[:, 1].astype(int)
        tau = self.tau
        RX = np.einsum('nab,nb->na', R[i], X[j])
        Rv = np.einsum('nab,nb->na', R[i], V[i])
        Y = RX + t[i] - tau[:, None] * Rv
        E = _rot_batch(Wv[i] * tau[:, None])
        Xc = np.einsum('nab,nb->na', E, Y)
        uv, Juv = proj_and_jac(Xc, self.K_h, self.dist_h)
        s = self.sig['h']
        res.append(((uv - o[:, 2:4]) / s).ravel())
        n = len(o)
        rr = r0 + np.arange(2 * n).reshape(n, 2)
        if need_jac:
            JE = np.einsum('nab,nbc->nac', Juv, E)                       # d uv / d Y
            Jw = -np.einsum('nab,nbc->nac', JE, skew(RX - tau[:, None] * Rv)) / s
            Jt = JE / s
            JX = np.einsum('nab,nbc->nac', JE, R[i]) / s
            Jv = -tau[:, None, None] * np.einsum('nab,nbc->nac', JE, R[i]) / s
            Jom = -tau[:, None, None] * np.einsum('nab,nbc->nac', Juv, skew(Xc)) / s
            add(rr, np.concatenate([Jw, Jt], 2), (6 * i)[:, None] + np.arange(6)[None], 6)
            add(rr, np.concatenate([Jv, Jom], 2), (6 * F + 6 * i)[:, None] + np.arange(6)[None], 6)
            add(rr, JX, (P0 + 3 * j)[:, None] + np.arange(3)[None], 3)
        r0 += 2 * n
        kinds = [('h', n)]
        C = self.cctv
        if self.cube_obs is not None:
            o = self.cube_obs
            i = o[:, 0].astype(int)
            k = o[:, 1].astype(int)
            Yc = self.cube_local[k] @ self.R_cc.T + self.t_cc
            v = Yc - t[i]
            Xw = np.einsum('nba,nb->na', R[i], v)
            Xcc = Xw @ C['R'].T + C['t']
            uv, Juv = proj_and_jac(Xcc, C['K'], C['dist'])
            s = self.sig['c']
            res.append(((uv - o[:, 2:4]) / s).ravel())
            n = len(o)
            rr = r0 + np.arange(2 * n).reshape(n, 2)
            if need_jac:
                JXw = np.einsum('nab,bc->nac', Juv, C['R'])
                RT = np.transpose(R[i], (0, 2, 1))
                Jw = np.einsum('nab,nbc->nac', JXw, np.einsum('nab,nbc->nac', RT, skew(v))) / s
                Jt = -np.einsum('nab,nbc->nac', JXw, RT) / s
                add(rr, np.concatenate([Jw, Jt], 2), (6 * i)[:, None] + np.arange(6)[None], 6)
            r0 += 2 * n
            kinds.append(('c', n))
        # velocity priors (zero-mean, weak)
        pr = np.concatenate([((V - self.V0) / self.sig_v), ((Wv - self.W0) / self.sig_w)], 1).ravel()
        res.append(pr)
        if need_jac:
            idx = np.arange(6 * F)
            rows.append(r0 + idx)
            cols.append(6 * F + idx)
            vals.append(np.tile(np.r_[np.full(3, 1 / self.sig_v), np.full(3, 1 / self.sig_w)], F))
        r0 += 6 * F
        r = np.concatenate(res)
        J = None
        if need_jac:
            J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(r0, self.n_par))
        return r, J, kinds

    def _apply(self, dx, R, t, X):
        F = self.F
        d = dx[:6 * F].reshape(F, 6)
        Rn = np.array([rodrigues(d[k, :3]) @ R[k] for k in range(F)])
        tn = t + d[:, 3:]
        dv = dx[6 * F:12 * F].reshape(F, 6)
        self._pending = (self.V + dv[:, :3], self.W + dv[:, 3:])
        Xn = X + dx[12 * F:].reshape(-1, 3)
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
                dx = self._schur_solve_rs(H, g, lam * np.maximum(diag, 1e-9) + 1e-12)
                Rn, tn, Xn = self._apply(dx, R, t, X)
                Vn, Wn = self._pending
                rn, _, _ = self._blocks(Rn, tn, Xn, need_jac=False, V=Vn, Wv=Wn)
                cn = self._cost(rn, kinds)
                if cn < cost:
                    rel = (cost - cn) / max(cost, 1e-12)
                    R, t, X, cost = Rn, tn, Xn, cn
                    self.V, self.W = Vn, Wn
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
        return [(R[k], t[k]) for k in range(self.F)], X, dict(V=self.V, W=self.W)

    def _schur_solve_rs(self, H, g, damp):
        F, M = self.F, self.M
        red = np.arange(12 * F)
        elim = 12 * F + np.arange(3 * M)
        Hd = (H + sp.diags(damp)).tocsr()
        A = Hd[red][:, red].toarray()
        B = Hd[red][:, elim].tocsr()
        Ce = Hd[elim][:, elim].tocsr()
        blocks = np.zeros((M, 3, 3))
        for k in range(3):
            for l in range(3):
                dg = Ce.diagonal(l - k)
                blocks[:, k, l] = dg[min(k, l)::3][:M]
        Cinv = np.linalg.inv(blocks)
        Bd = B.toarray().reshape(len(red), M, 3)
        BCi = np.einsum('rnk,nkl->rnl', Bd, Cinv)
        S = A - BCi.reshape(len(red), -1) @ Bd.reshape(len(red), -1).T
        gr, ge = g[red], g[elim]
        try:
            dred = np.linalg.solve(S, -(gr - BCi.reshape(len(red), -1) @ ge))
        except np.linalg.LinAlgError:
            dred = np.linalg.lstsq(S, -(gr - BCi.reshape(len(red), -1) @ ge), rcond=None)[0]
        tt = (-ge - Bd.reshape(len(red), -1).T @ dred).reshape(M, 3)
        dx = np.zeros(self.n_par)
        dx[red] = dred
        dx[elim] = np.einsum('nkl,nl->nk', Cinv, tt).ravel()
        return dx

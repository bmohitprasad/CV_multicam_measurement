"""Level A: geometric Monte-Carlo simulation (exact projections + controlled noise).

Level A isolates the *estimation geometry*: which camera information fixes
which part of the answer, and how the error scales with distance, resolution,
number of frames, etc.  Image formation, feature detection and matching are
replaced by exact projections with Gaussian pixel noise.  Level B
(e2e.py) repeats the key configurations on rendered images with a real SIFT +
COLMAP + ArUco pipeline.

Methods compared (all measure a box resting on a table):
  cctv_mono     : one fixed CCTV, box corners detected in its image, table plane known
  cctv_stereo   : two fixed CCTVs at opposite corners, triangulated corners (no plane prior)
  hand_oracle   : hand-held SfM/BA with *perfect* scale (shape-only error floor)
  hand_imu      : hand-held SfM with a scale from phone VIO/AR (relative error sigma_imu)
  hand_marker   : hand-held SfM, scale from a printed ArUco marker of known side
  fuse_umeyama  : hand-held SfM + CCTV tracks a marker cube on the phone (PnP per frame),
                  similarity alignment of camera centres (two-step)
  fuse_jointba  : one bundle adjustment with hand-held features + CCTV cube-corner pixels
  fuse_objcorner: one bundle adjustment with hand-held features + CCTV pixels of the
                  object's own corners (the "CCTV gives global coordinates" idea, literally)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import cv2
from scipy.optimize import least_squares

from geometry import (umeyama_robust, look_at, K_from_hfov, project, centre, invert, umeyama, apply_sim, rodrigues,
                      fit_plane, random_rotation)
from ba2 import BA as JointBA
from measure import boxfit, extent, trimmed
from scene import TrackerCube, handheld_trajectory


@dataclass
class Config:
    # object
    dims: tuple = (0.30, 0.20, 0.15)
    yaw: float = 25.0
    obj_xy: tuple = (2.5, 2.0)
    table_z: float = 0.75
    # CCTV
    cctv_pos: tuple = (0.15, 0.15, 2.6)
    cctv_res: tuple = (3840, 2160)
    cctv_hfov: float = 95.0
    cctv_corner_sigma: float = 0.7      # px, detection of object corners in CCTV
    cctv_cube_sigma: float = 0.25       # px, ArUco corners (sub-pixel refined)
    cctv_f_err: float = 0.0             # relative focal-length calibration error of CCTV
    cctv_rot_err_deg: float = 0.0       # CCTV extrinsic rotation error
    cctv_pos_err: float = 0.0           # CCTV extrinsic position error (m)
    cube_side: float = 0.10
    cube_size_err: float = 0.0          # relative error of the printed cube marker size
    handeye_err: float = 0.0            # m, error of the known cube->camera offset
    sync_dt: float = 0.0                # s, time offset between CCTV and phone
    # hand-held
    n_frames: int = 60
    radius: tuple = (0.55, 0.85)
    arc: tuple = (300, 360)
    height: tuple = (0.25, 0.65)
    hand_res: tuple = (1920, 1440)
    hand_hfov: float = 66.0
    hand_sigma: float = 0.5             # px, feature localisation
    hand_f_err: float = 0.0             # relative error of the phone focal length used in BA (fixed intrinsics)
    det_prob: float = 0.6
    obj_density: float = 8000.0         # features per m^2 on the object
    table_density: float = 2500.0
    table_radius: float = 0.6
    speed: float = 0.25                 # m/s of the phone (for the sync model)
    # scale sources
    imu_sigma: float = 0.01             # relative scale error of phone VIO
    marker_side: float = 0.08           # m (black square)
    marker_print_err: float = 0.0       # relative
    marker_sigma: float = 0.15          # px
    # second CCTV
    cctv2_pos: tuple = (4.85, 3.85, 2.6)


def cctv_cam(cfg, pos=None, target=None):
    pos = cfg.cctv_pos if pos is None else pos
    target = (cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z) if target is None else target
    W, H = cfg.cctv_res
    K = K_from_hfov(W, H, cfg.cctv_hfov)
    R, t = look_at(pos, target)
    return dict(K=K, dist=np.zeros(5), R=R, t=t, W=W, H=H)


def box_corners(cfg):
    L, W, H = cfg.dims
    Rz = rodrigues([0, 0, np.radians(cfg.yaw)])
    c = np.array([cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z])
    out = []
    for z in (0, H):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            out.append(c + Rz @ np.array([sx * L / 2, sy * W / 2, 0]) + [0, 0, z])
    return np.array(out)


def box_faces(cfg):
    """(centre, normal, u-axis, v-axis, half-u, half-v) for 5 visible faces (no bottom)."""
    L, W, H = cfg.dims
    Rz = rodrigues([0, 0, np.radians(cfg.yaw)])
    ex, ey, ez = Rz[:, 0], Rz[:, 1], np.array([0, 0, 1.0])
    c = np.array([cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z + H / 2])
    return [
        (c + ez * H / 2, ez, ex, ey, L / 2, W / 2),
        (c + ex * L / 2, ex, ey, ez, W / 2, H / 2),
        (c - ex * L / 2, -ex, ey, ez, W / 2, H / 2),
        (c + ey * W / 2, ey, ex, ez, L / 2, H / 2),
        (c - ey * W / 2, -ey, ex, ez, L / 2, H / 2),
    ]


def sample_points(cfg, rng):
    pts, nrm, lab = [], [], []
    for (c, n, u, v, hu, hv) in box_faces(cfg):
        k = rng.poisson(cfg.obj_density * 4 * hu * hv)
        a = rng.uniform(-hu, hu, k)
        b = rng.uniform(-hv, hv, k)
        pts.append(c + a[:, None] * u + b[:, None] * v)
        nrm.append(np.repeat(n[None], k, 0))
        lab.append(np.ones(k, int))
    # table annulus
    k = rng.poisson(cfg.table_density * np.pi * cfg.table_radius ** 2)
    r = cfg.table_radius * np.sqrt(rng.uniform(0, 1, k))
    th = rng.uniform(0, 2 * np.pi, k)
    tp = np.c_[cfg.obj_xy[0] + r * np.cos(th), cfg.obj_xy[1] + r * np.sin(th), np.full(k, cfg.table_z)]
    # remove points under the box footprint
    Rz = rodrigues([0, 0, np.radians(cfg.yaw)])
    q = (tp - [cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z]) @ Rz
    keep = (np.abs(q[:, 0]) > cfg.dims[0] / 2) | (np.abs(q[:, 1]) > cfg.dims[1] / 2)
    tp = tp[keep]
    pts.append(tp)
    nrm.append(np.repeat(np.array([[0, 0, 1.0]]), len(tp), 0))
    lab.append(np.zeros(len(tp), int))
    return np.vstack(pts), np.vstack(nrm), np.concatenate(lab)


def ray_hits_box(o, P, cfg):
    """True where the segment o->P passes through the box interior (occlusion)."""
    L, W, H = cfg.dims
    Rz = rodrigues([0, 0, np.radians(cfg.yaw)])
    c = np.array([cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z + H / 2])
    half = np.array([L / 2, W / 2, H / 2]) - 1e-4
    ob = Rz.T @ (o - c)
    pb = (P - c) @ Rz
    d = pb - ob
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (-half - ob) / d
        t2 = (half - ob) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    return (tmax >= np.maximum(tmin, 0)) & (tmin < 1 - 1e-6)


def observe(X, nrm, K, R, t, W, H, sigma, rng, det_prob=1.0, cfg=None, max_inc=80):
    uv, z = project(X, K, R, t)
    C = centre(R, t)
    v = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    to_cam = C - X
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    v &= (np.sum(to_cam * nrm, 1) > np.cos(np.radians(max_inc)))
    if cfg is not None and v.any():
        idx = np.where(v)[0]
        occ = ray_hits_box(C, X[idx], cfg)
        v[idx[occ]] = False
    v &= rng.random(len(X)) < det_prob
    idx = np.where(v)[0]
    return idx, uv[idx] + sigma * rng.standard_normal((len(idx), 2))


def gt_dims(cfg):
    L, W, H = cfg.dims
    return np.array([max(L, W), min(L, W), H])


# ----------------------------------------------------------------------------
def simulate(cfg: Config, seed: int, methods=None):
    rng = np.random.default_rng(seed)
    methods = methods or ['cctv_mono', 'cctv_stereo', 'hand_oracle', 'hand_imu', 'hand_marker',
                          'fuse_umeyama', 'fuse_jointba', 'fuse_objcorner']
    out = {}
    gt = gt_dims(cfg)
    corners = box_corners(cfg)
    cam1 = cctv_cam(cfg)
    # what the system *believes* about the CCTV (calibration errors)
    cam1_b = dict(cam1)
    cam1_b['K'] = cam1['K'].copy()
    cam1_b['K'][0, 0] *= 1 + cfg.cctv_f_err
    cam1_b['K'][1, 1] *= 1 + cfg.cctv_f_err
    if cfg.cctv_rot_err_deg or cfg.cctv_pos_err:
        dR = random_rotation(rng, cfg.cctv_rot_err_deg)
        C1 = centre(cam1['R'], cam1['t']) + cfg.cctv_pos_err * rng.standard_normal(3) / np.sqrt(3)
        cam1_b['R'] = dR @ cam1['R']
        cam1_b['t'] = -cam1_b['R'] @ C1

    # ---------------- CCTV only ----------------------------------------
    def cctv_corner_obs(cam):
        uv, z = project(corners, cam['K'], cam['R'], cam['t'])
        # a corner is visible unless it is the hidden bottom corner (occluded by the box itself)
        C = centre(cam['R'], cam['t'])
        vis = []
        for k, X in enumerate(corners):
            d = X - C
            # nudge the target point towards the camera to avoid self-hit at the corner
            hit = ray_hits_box(C, (X - 2e-3 * d / np.linalg.norm(d))[None], cfg)[0]
            vis.append(not hit)
        vis = np.array(vis)
        return np.where(vis)[0], uv[vis] + cfg.cctv_corner_sigma * rng.standard_normal((vis.sum(), 2))

    def fit_box_to_corners(obs_list, plane_z=None):
        """obs_list: [(cam_belief, idx, uv)]. Params cx, cy, yaw, L, W, H (+ z0 if no plane)."""
        L0, W0, H0 = np.array(cfg.dims) * (1 + 0.1 * rng.standard_normal(3))
        x0 = [cfg.obj_xy[0] + 0.03 * rng.standard_normal(), cfg.obj_xy[1] + 0.03 * rng.standard_normal(),
              np.radians(cfg.yaw) + 0.05 * rng.standard_normal(), L0, W0, H0]
        if plane_z is None:
            x0.append(cfg.table_z + 0.03 * rng.standard_normal())

        def model(x):
            cx, cy, a, L, W, H = x[:6]
            z0 = plane_z if plane_z is not None else x[6]
            Rz = rodrigues([0, 0, a])
            c = np.array([cx, cy, z0])
            return np.array([c + Rz @ np.array([sx * L / 2, sy * W / 2, 0]) + [0, 0, z]
                             for z in (0, H) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

        def res(x):
            X = model(x)
            r = []
            for cam, idx, uv in obs_list:
                p, _ = project(X[idx], cam['K'], cam['R'], cam['t'])
                r.append((p - uv).ravel())
            return np.concatenate(r)

        sol = least_squares(res, np.array(x0), x_scale='jac')
        L, W, H = sol.x[3:6]
        return np.array([max(abs(L), abs(W)), min(abs(L), abs(W)), H])

    if 'cctv_mono' in methods:
        idx, uv = cctv_corner_obs(cam1)
        out['cctv_mono'] = fit_box_to_corners([(cam1_b, idx, uv)], plane_z=cfg.table_z) - gt
    if 'cctv_stereo' in methods:
        cam2 = cctv_cam(cfg, pos=cfg.cctv2_pos)
        idx1, uv1 = cctv_corner_obs(cam1)
        idx2, uv2 = cctv_corner_obs(cam2)
        out['cctv_stereo'] = fit_box_to_corners([(cam1_b, idx1, uv1), (cam2, idx2, uv2)], plane_z=None) - gt

    hand_methods = [m for m in methods if m.startswith('hand') or m.startswith('fuse')]
    if not hand_methods:
        return out

    # ---------------- hand-held sweep ------------------------------------
    target = np.array([cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z + cfg.dims[2] / 2])
    poses = handheld_trajectory(rng, target, n=cfg.n_frames, radius=cfg.radius, arc_deg=cfg.arc,
                                height=cfg.height)
    Wh, Hh = cfg.hand_res
    Kh = K_from_hfov(Wh, Hh, cfg.hand_hfov)
    Kh_b = Kh.copy()
    Kh_b[0, 0] *= 1 + cfg.hand_f_err
    Kh_b[1, 1] *= 1 + cfg.hand_f_err
    X, nrm, lab = sample_points(cfg, rng)
    # marker corners on the table (for hand_marker) and box corners (for fuse_objcorner)
    mk_c = np.array([cfg.obj_xy[0] + 0.32, cfg.obj_xy[1] + 0.22, cfg.table_z])
    Rm = rodrigues([0, 0, 0.3])
    s = cfg.marker_side / 2
    mk = np.array([mk_c + Rm @ np.array([a, b, 0]) for a, b in ((-s, -s), (s, -s), (s, s), (-s, s))])
    n_feat = len(X)
    Xall = np.vstack([X, mk, corners])
    nall = np.vstack([nrm, np.repeat([[0, 0, 1.0]], 4, 0), np.repeat([[0, 0, 1.0]], 8, 0)])
    # corners: use an outward diagonal normal so the visibility test is permissive
    cc = np.array([cfg.obj_xy[0], cfg.obj_xy[1], cfg.table_z + cfg.dims[2] / 2])
    nall[-8:] = (corners - cc) / np.linalg.norm(corners - cc, axis=1, keepdims=True)
    labs = np.r_[lab, np.full(4, 2), np.full(8, 3)]

    obs = []
    for i, (R, t) in enumerate(poses):
        idx, uv = observe(Xall[:n_feat], nall[:n_feat], Kh, R, t, Wh, Hh, cfg.hand_sigma, rng,
                          cfg.det_prob, cfg)
        obs += [(i, j, u, v) for j, (u, v) in zip(idx, uv)]
        idx, uv = observe(Xall[n_feat:n_feat + 4], nall[n_feat:n_feat + 4], Kh, R, t, Wh, Hh,
                          cfg.marker_sigma, rng, 1.0, cfg, max_inc=75)
        obs += [(i, n_feat + j, u, v) for j, (u, v) in zip(idx, uv)]
        idx, uv = observe(Xall[n_feat + 4:], nall[n_feat + 4:], Kh, R, t, Wh, Hh, cfg.hand_sigma * 1.5, rng,
                          0.9, cfg, max_inc=89)
        obs += [(i, n_feat + 4 + j, u, v) for j, (u, v) in zip(idx, uv)]
    obs = np.array(obs, float)
    # keep points seen at least twice
    cnt = np.bincount(obs[:, 1].astype(int), minlength=len(Xall))
    good = cnt >= 2
    remap = -np.ones(len(Xall), int)
    remap[good] = np.arange(good.sum())
    obs = obs[good[obs[:, 1].astype(int)]]
    obs[:, 1] = remap[obs[:, 1].astype(int)]
    Xg, labg = Xall[good], labs[good]
    marker_ids = remap[n_feat:n_feat + 4]
    corner_ids = remap[n_feat + 4:]

    # initial values: GT perturbed (Level A tests precision, not initialisation)
    poses0 = []
    for R, t in poses:
        dR = random_rotation(rng, 0.5)
        C = centre(R, t) + 0.01 * rng.standard_normal(3)
        R2 = dR @ R
        poses0.append((R2, -R2 @ C))
    X0 = Xg + 0.005 * rng.standard_normal(Xg.shape)

    def measure(Xr, labr):
        obj = Xr[labr == 1]
        tab = Xr[labr == 0]
        n, d = fit_plane(tab)
        if n[2] < 0:
            n, d = -n, -d
        dims, _ = boxfit(obj, n, d, f_scale=0.002, support_pts=tab)
        return dims

    Cgt = np.array([centre(R, t) for R, t in poses])

    # ----- hand-held, scale-free BA with gauge = GT pose 0 + GT baseline (oracle scale) -----
    need_free = any(m in methods for m in ('hand_oracle', 'hand_imu', 'fuse_umeyama'))
    if need_free:
        ba = JointBA(Kh_b, np.zeros(5), poses0, X0, obs, sigma_h=cfg.hand_sigma)
        P_free, X_free, _ = ba.solve()
        # oracle similarity: align the (gauge-free) reconstruction to the true camera centres
        Cf = np.array([centre(R, t) for R, t in P_free])
        so, Ro, To = umeyama(Cf, Cgt)
        out['_so'] = so
        dims_or = measure(apply_sim(so, Ro, To, X_free), labg)
        if 'hand_oracle' in methods:
            out['hand_oracle'] = dims_or - gt
        if 'hand_imu' in methods:
            out['hand_imu'] = dims_or * (1 + cfg.imu_sigma * rng.standard_normal()) - gt

    if 'hand_marker' in methods and (marker_ids >= 0).all():
        side = cfg.marker_side * (1 + cfg.marker_print_err)
        cons = [(marker_ids[a], marker_ids[(a + 1) % 4], side) for a in range(4)]
        ba = JointBA(Kh_b, np.zeros(5), poses0, X0, obs, sigma_h=cfg.hand_sigma, dist_cons=cons,
                     sigma_d=1e-5)
        _, Xm, _ = ba.solve()
        out['hand_marker'] = measure(Xm, labg) - gt

    # ----- CCTV observations of the tracker cube --------------------------------------------
    if 'fuse_umeyama' in methods or 'fuse_jointba' in methods:
        cube = TrackerCube(side=cfg.cube_side)
        loc = cube.marker_corners_local()
        mids = sorted(loc)
        cube_pts = np.vstack([loc[m] for m in mids])          # (20,3) cube frame
        cube_nrm = np.vstack([np.repeat(_face_normal(loc[m])[None], 4, 0) for m in mids])
        cube_obs = []
        for i, (R, t) in enumerate(poses):
            Rcw, tcw = invert(R, t)
            # sync error: CCTV sees the phone where it was dt earlier (along the path)
            off = np.zeros(3)
            if cfg.sync_dt:
                j = min(i + 1, len(poses) - 1)
                k = max(i - 1, 0)
                vdir = Cgt[j] - Cgt[k]
                vdir /= np.linalg.norm(vdir) + 1e-12
                off = -cfg.speed * cfg.sync_dt * vdir
            Yw = (cube_pts @ cube.R_cc.T + cube.t_cc) @ Rcw.T + tcw + off
            Nw = (cube_nrm @ cube.R_cc.T) @ Rcw.T
            uv, z = project(Yw, cam1['K'], cam1['R'], cam1['t'])
            C1 = centre(cam1['R'], cam1['t'])
            tc = C1 - Yw
            tc /= np.linalg.norm(tc, axis=1, keepdims=True)
            vis = (np.sum(tc * Nw, 1) > np.cos(np.radians(72)))
            # whole markers only (ArUco needs the full square)
            for m in range(len(mids)):
                if vis[4 * m:4 * m + 4].all():
                    for k in range(4 * m, 4 * m + 4):
                        u, v = uv[k] + cfg.cctv_cube_sigma * rng.standard_normal(2)
                        cube_obs.append((i, k, u, v))
        cube_obs = np.array(cube_obs, float)
        # believed cube geometry / hand-eye (with errors)
        cube_pts_b = cube_pts * (1 + cfg.cube_size_err)
        t_cc_b = cube.t_cc + cfg.handeye_err * rng.standard_normal(3) / np.sqrt(3)

        if 'fuse_umeyama' in methods:
            Cw, Cs, Ct = [], [], []
            for i in range(len(poses)):
                o = cube_obs[cube_obs[:, 0] == i]
                if len(o) < 4:
                    continue
                ok, rv, tv = cv2.solvePnP(cube_pts_b[o[:, 1].astype(int)], o[:, 2:4].astype(np.float64),
                                          cam1_b['K'], None, flags=cv2.SOLVEPNP_IPPE if len(o) == 4 else cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    continue
                Rcube = rodrigues(rv.ravel())  # cube -> CCTV camera
                tcube = tv.ravel()
                # phone camera centre in the cube frame: X_cam = R_cc Y + t_cc = 0  -> Y = -R_cc^T t_cc
                Yc = -cube.R_cc.T @ t_cc_b
                Xc1 = Rcube @ Yc + tcube                              # in CCTV camera frame
                Cw.append(cam1_b['R'].T @ (Xc1 - cam1_b['t']))        # -> world
                R, t = P_free[i]
                Cs.append(centre(R, t))
                Ct.append(Cgt[i])
            if len(Cw) >= 3:
                s_, R_, T_, keep = umeyama_robust(np.array(Cs), np.array(Cw))
                # theory check (notes eq. scalevar): sigma_s/s ~ sigma_rad / (r_rms sqrt(N))
                Cw_, Ct_ = np.array(Cw)[keep], np.array(Ct)[keep]
                dc = Ct_ - Ct_.mean(0)
                rr = np.linalg.norm(dc, axis=1)
                e_rad = np.sum((Cw_ - Ct_) * dc / rr[:, None], 1)
                e_rad = e_rad - e_rad.mean()
                out['scale_eps'] = float(s_ / so - 1)
                out['scale_pred'] = float(np.sqrt(np.mean(e_rad ** 2)) / (np.sqrt(np.mean(rr ** 2)) * np.sqrt(len(rr))))
                out['track_err_ray_mm'] = float(np.sqrt(np.mean(np.sum((Cw_ - Ct_) ** 2, 1))) * 1000)
                out['fuse_umeyama'] = measure(apply_sim(s_, R_, T_, X_free), labg) - gt

        if 'fuse_jointba' in methods:
            cctv_b = dict(K=cam1_b['K'], dist=np.zeros(5), R=cam1_b['R'], t=cam1_b['t'])
            ba = JointBA(Kh_b, np.zeros(5), poses0, X0, obs, cctv=cctv_b, cube_obs=cube_obs,
                         cube_local=cube_pts_b, R_cc=cube.R_cc, t_cc=t_cc_b,
                         sigma_h=cfg.hand_sigma, sigma_c=cfg.cctv_cube_sigma)
            _, Xj, _ = ba.solve()
            out['fuse_jointba'] = measure(Xj, labg) - gt

    if 'fuse_objcorner' in methods:
        idx, uv = cctv_corner_obs(cam1)
        cp = [(corner_ids[k], u, v) for k, (u, v) in zip(idx, uv) if corner_ids[k] >= 0]
        cctv_b = dict(K=cam1_b['K'], dist=np.zeros(5), R=cam1_b['R'], t=cam1_b['t'])
        ba = JointBA(Kh_b, np.zeros(5), poses0, X0, obs, cctv=cctv_b, cctv_point_obs=np.array(cp, float),
                     sigma_h=cfg.hand_sigma, sigma_cp=cfg.cctv_corner_sigma)
        _, Xo, _ = ba.solve()
        out['fuse_objcorner'] = measure(Xo, labg) - gt
    return out


def _face_normal(c4):
    n = np.cross(c4[3] - c4[0], c4[1] - c4[0])  # V x U  (visible side)
    return n / np.linalg.norm(n)


# ----------------------------------------------------------------------------
def run_many(cfg, seeds, methods=None, procs=32):
    from multiprocessing import Pool
    with Pool(procs) as p:
        res = p.starmap(_safe_sim, [(cfg, s, methods) for s in seeds])
    return res


def _safe_sim(cfg, seed, methods):
    try:
        return simulate(cfg, seed, methods)
    except Exception as e:  # keep a sweep alive; failures are counted
        return {'error': repr(e)}


def summarise(res):
    keys = sorted({k for r in res for k in r if k != 'error' and not k.startswith('_') and not np.isscalar(r[k])})
    out = {}
    for k in keys:
        E = np.array([r[k] for r in res if k in r]) * 1000  # mm
        if len(E) == 0:
            continue
        out[k] = dict(n=len(E), mae=float(np.abs(E).mean()), rmse=float(np.sqrt((E ** 2).mean())),
                      bias=E.mean(0).round(3).tolist(), p95=float(np.percentile(np.abs(E).max(1), 95)),
                      within1mm=float((np.abs(E).max(1) <= 1.0).mean()))
    out['_errors'] = sum('error' in r for r in res)
    return out

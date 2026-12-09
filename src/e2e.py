"""Level B: end-to-end measurement on rendered images.

Real pipeline on synthetic-but-rendered images (exact ground truth):
  1. CCTV calibration: intrinsics from a (simulated) lab calibration, extrinsics
     from floor ArUco markers whose world positions are known (PnP).
  2. Hand-held sweep: images -> COLMAP (SIFT, exhaustive matching, incremental SfM).
  3. CCTV frames: ArUco detection of the tracking cube on the phone.
  4. Scale/frame recovery: marker, Umeyama on cube-tracked centres, joint BA.
  5. Support plane (RANSAC), object segmentation (DBSCAN in a CCTV-given ROI),
     dimensions (extent / trimmed / cuboid fit).

Pixel conventions: OpenCV (pixel centre at integer) everywhere in our code;
COLMAP uses +0.5, converted at the boundary.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import cv2

from geometry import (umeyama_robust, look_at, centre, invert, umeyama, apply_sim, rodrigues, project, pixel_rays,
                      intersect_plane, fit_plane, triangulate_nview, undistort_pixels)
from render import Renderer, Camera, SensorModel, StaticCamera
from scene import (ObjectSpec, build_room, cctv_camera, phone_intrinsics, handheld_trajectory, TrackerCube,
                   ARUCO_DICT)
from measure import boxfit, trimmed, extent, segment_object, support_plane, fit_primitive, refine_support_local
from ba2 import BA

SIZES = {'small': (0.12, 0.08, 0.06), 'medium': (0.30, 0.20, 0.15), 'large': (0.50, 0.35, 0.30)}
CYL = {'small': (0.07, 0.07, 0.10), 'medium': (0.16, 0.16, 0.22), 'large': (0.30, 0.30, 0.40)}


@dataclass
class E2EConfig:
    size: str = 'medium'
    n_frames: int = 50
    hand_res: tuple = (1920, 1440)
    hand_hfov: float = 66.0
    hand_sensor: dict = field(default_factory=lambda: dict(noise_shot=0.012, noise_read=1.5, blur_sigma=0.6,
                                                             vignette=0.25, jpeg_quality=92))
    motion_px: float = 0.0
    cctv_res: tuple = (3840, 2160)
    cctv_hfov: float = 95.0
    cctv_f_err: float = 0.0            # error of CCTV focal length in the calibration we believe
    cube_side: float = 0.10
    texture: str = 'printed'           # printed | plain
    self_calib: bool = False           # COLMAP refines the phone intrinsics instead of using the calibration
    phone_f_err: float = 0.0           # error in the phone calibration we pass (fixed intrinsics)
    table_marker: float = 0.08         # printed ArUco side (m) on the table, 0 = none
    refine: str = 'apriltag'           # ArUco corner refinement used for the CCTV cube / markers
    arc: tuple = (300, 360)            # hand-held orbit coverage (deg)
    free_space: bool = True            # use seen table points to bound unseen faces
    shape: str = 'box'                 # box | cylinder
    silhouette: bool = False           # also run silhouette-based dimensioning (needs cover masks)
    rs_readout: float = 0.0            # rolling-shutter readout time (s), 0 = global shutter
    frame_dt: float = 0.5              # time between the kept frames (s): a 300-degree orbit in ~25 s
    rs_ba: float = 0.0                 # if > 0: also run rolling-shutter joint BA with this readout time (s)
    imu_sigma: float = 0.01
    ss: int = 2


REFINE = {'subpix': cv2.aruco.CORNER_REFINE_SUBPIX, 'apriltag': cv2.aruco.CORNER_REFINE_APRILTAG,
          'contour': cv2.aruco.CORNER_REFINE_CONTOUR}


def _detector(method='apriltag'):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = REFINE[method]
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMinAccuracy = 0.01
    p.cornerRefinementMaxIterations = 60
    return cv2.aruco.ArucoDetector(ARUCO_DICT, p)


def detect_markers(img, det=None):
    det = det or _detector()
    c, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): cc.reshape(4, 2).astype(np.float64) for cc, i in zip(c, ids.ravel())}


# ----------------------------------------------------------------------------
def build_scenario(cfg: E2EConfig, seed: int, workdir: str):
    rng = np.random.default_rng(seed)
    if cfg.shape == 'cylinder':
        dd = np.array(CYL[cfg.size]) * rng.uniform(0.9, 1.1, 3)
        dims = np.array([dd[0], dd[0], dd[2]])
    else:
        dims = np.array(SIZES[cfg.size]) * rng.uniform(0.9, 1.1, 3)
    yaw = rng.uniform(0, 90)
    target = ObjectSpec('target', tuple(dims), (2.45 + rng.uniform(-0.1, 0.1), 2.0 + rng.uniform(-0.1, 0.1), None),
                        yaw, 1, texture=cfg.texture, shape=cfg.shape)
    # a distractor object on the table, away from the target
    distr = ObjectSpec('distractor', (0.15, 0.10, 0.22), (2.95, 2.25, None), rng.uniform(0, 90), 2)
    mk = None
    if cfg.table_marker > 0:
        r = max(dims[:2]) / 2 + 0.12
        mk = (target.centre[0] - r * 0.7, target.centre[1] + r * 0.7, cfg.table_marker)
    room = build_room(rng, [target, distr], table_marker=mk, px_per_mm_obj=3.0 if cfg.size != 'large' else 2.0,
                      plain_objects=False)
    return rng, room, target


def render_all(cfg: E2EConfig, seed: int, workdir: str, keep_cctv_example=True):
    rng, room, target = build_scenario(cfg, seed, workdir)
    os.makedirs(os.path.join(workdir, 'images'), exist_ok=True)
    r = Renderer(ss=cfg.ss)
    # cameras
    cc = cctv_camera(res=cfg.cctv_res, hfov=cfg.cctv_hfov, target=(2.5, 2.0, 0.8))
    K, dist, W, H = phone_intrinsics(res=cfg.hand_res, hfov=cfg.hand_hfov)
    size = max(target.dims)
    rad = {'small': (0.32, 0.45), 'medium': (0.55, 0.80), 'large': (0.85, 1.15)}[cfg.size]
    tc = np.array([target.centre[0], target.centre[1], target.centre[2] + target.dims[2] / 2])
    poses = handheld_trajectory(rng, tc, n=cfg.n_frames, radius=rad, arc_deg=cfg.arc,
                                height=(0.25 * rad[1] / 0.8, 0.65 * rad[1] / 0.8))
    cube = TrackerCube(side=cfg.cube_side)
    sensor_h = SensorModel(**cfg.hand_sensor)
    sensor_c = SensorModel(noise_shot=0.015, noise_read=2.0, blur_sigma=0.7, vignette=0.2, jpeg_quality=88)
    t0 = time.time()
    static = StaticCamera(r, room.quads, cc)
    dets_by = {m: _detector(m) for m in ('subpix', 'apriltag')}
    cube_det = {m: [] for m in dets_by}
    for i, (R, t) in enumerate(poses):
        hc = Camera(K, dist, W, H, R, t)
        s = SensorModel(**cfg.hand_sensor)
        if cfg.motion_px > 0:
            s.motion_px = cfg.motion_px * rng.uniform(0.5, 1.5)
            s.motion_angle = rng.uniform(0, 180)
        if cfg.rs_readout > 0:
            from render import render_rolling_shutter, interp_pose
            nb = poses[i + 1] if i + 1 < len(poses) else poses[i]
            pv = poses[i - 1] if i + 1 >= len(poses) else poses[i]
            frac = cfg.rs_readout / cfg.frame_dt
            if i + 1 < len(poses):
                # row tau is exposed at time (tau - 0.5) * readout around the frame's mid-exposure pose
                fn = lambda tau, i=i: interp_pose(poses[i], poses[i + 1], (tau - 0.5) * frac)
            else:
                fn = lambda tau, i=i: interp_pose(poses[i - 1], poses[i], 1 + (tau - 0.5) * frac)
            img, cov = render_rolling_shutter(r, room.quads, hc, fn, sensor=s, rng=rng, cover_label=1)
            lab = None
        else:
            img, lab, cov = r.render(room.quads, hc, s, rng, cover_label=1)
        cv2.imwrite(os.path.join(workdir, 'images', f'{i:04d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
        os.makedirs(os.path.join(workdir, 'cover'), exist_ok=True)
        cv2.imwrite(os.path.join(workdir, 'cover', f'{i:04d}.png'), cov)
        if i == 0 and lab is not None:
            np.save(os.path.join(workdir, 'label0.npy'), lab)
        Rcw, tcw = invert(R, t)
        cimg, clab = static.render(cube.quads_world(Rcw, tcw), sensor_c, rng)
        for m, dd in dets_by.items():
            cube_det[m].append({k: v.tolist() for k, v in detect_markers(cimg, dd).items()})
        if keep_cctv_example and i == len(poses) // 2:
            cv2.imwrite(os.path.join(workdir, 'cctv_example.jpg'), cimg)
            np.save(os.path.join(workdir, 'cctv_label.npy'), clab)
    meta = dict(seed=seed, cfg=asdict(cfg), target_dims=list(target.dims), target_centre=list(target.centre),
                target_yaw=target.yaw_deg, table_top=room.table_top,
                poses=[(R.tolist(), t.tolist()) for R, t in poses], K=K.tolist(), dist=dist.tolist(), W=W, H=H,
                cctv=dict(K=cc.K.tolist(), dist=cc.dist.tolist(), R=cc.R.tolist(), t=cc.t.tolist(),
                          W=cc.width, H=cc.height),
                markers={int(k): v.tolist() for k, v in room.markers.items()},
                cube=dict(side=cube.side, t_cc=cube.t_cc.tolist(), R_cc=cube.R_cc.tolist()),
                cube_det=cube_det, render_s=time.time() - t0)
    json.dump(meta, open(os.path.join(workdir, 'meta.json'), 'w'))
    return meta


# ----------------------------------------------------------------------------
def calibrate_cctv(meta, f_err=0.0, refine='apriltag'):
    """CCTV extrinsics from floor markers (known world corners) via PnP on the static frame."""
    c = meta['cctv']
    K = np.array(c['K'])
    K_b = K.copy()
    K_b[0, 0] *= 1 + f_err
    K_b[1, 1] *= 1 + f_err
    dist = np.array(c['dist'])
    img = cv2.imread(os.path.join(meta['_dir'], 'cctv_example.jpg'))
    dets = detect_markers(img, _detector(refine))
    obj, imgp = [], []
    for k, uv in dets.items():
        if k < 30:  # floor markers 0..5 (world-surveyed)
            obj.append(np.array(meta['markers'][str(k)] if str(k) in meta['markers'] else meta['markers'][k]))
            imgp.append(uv)
    obj, imgp = np.vstack(obj), np.vstack(imgp)
    ok, rv, tv = cv2.solvePnP(obj, imgp, K_b, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    rv, tv = cv2.solvePnPRefineLM(obj, imgp, K_b, dist, rv, tv)
    R = rodrigues(rv.ravel())
    t = tv.ravel()
    Rt, tt = np.array(c['R']), np.array(c['t'])
    err_C = np.linalg.norm(centre(R, t) - centre(Rt, tt))
    return dict(K=K_b, dist=dist, R=R, t=t, n_markers=len(obj) // 4, pos_err_m=float(err_C))


def run_colmap(workdir, meta, self_calib=False, phone_f_err=0.0, threads=8):
    import pycolmap
    tag = f"{'self' if self_calib else 'fixed'}_{phone_f_err:g}"
    db = os.path.join(workdir, f'db_{tag}.db')
    out = os.path.join(workdir, f'sparse_run_{tag}')
    for p in (db,):
        if os.path.exists(p):
            os.remove(p)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    K = np.array(meta['K'])
    dist = np.array(meta['dist'])
    f = K[0, 0] * (1 + phone_f_err)
    # OpenCV -> COLMAP principal point (+0.5)
    params = [f, f, K[0, 2] + 0.5, K[1, 2] + 0.5, dist[0], dist[1], dist[2], dist[3]]
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = 'OPENCV'
    ro.camera_params = ','.join(str(x) for x in params)
    eo = pycolmap.FeatureExtractionOptions()
    eo.num_threads = threads
    eo.use_gpu = False
    eo.sift.max_num_features = 12000
    pycolmap.extract_features(db, os.path.join(workdir, 'images'), camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=ro, extraction_options=eo, device=pycolmap.Device.cpu)
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = threads
    mo.use_gpu = False
    pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    opts.ba_refine_focal_length = self_calib
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = self_calib
    opts.random_seed = 0
    recs = pycolmap.incremental_mapping(db, os.path.join(workdir, 'images'), out, opts)
    if not recs:
        return None
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    return rec


def rec_to_arrays(rec, min_track=3):
    """COLMAP reconstruction -> per-frame poses (dict frame->(R,t)), points, observations (OpenCV px)."""
    names = {}
    poses = {}
    for iid, im in rec.images.items():
        if not im.has_pose:
            continue
        fr = int(os.path.splitext(im.name)[0])
        T = im.cam_from_world()
        poses[fr] = (np.array(T.rotation.matrix()), np.array(T.translation))
        names[iid] = fr
    pts, obs, pids = [], [], []
    for pid, p in rec.points3D.items():
        if p.track.length() < min_track:
            continue
        j = len(pts)
        pts.append(np.array(p.xyz))
        pids.append(pid)
        for el in p.track.elements:
            if el.image_id not in names:
                continue
            xy = np.array(rec.images[el.image_id].points2D[el.point2D_idx].xy) - 0.5  # COLMAP -> OpenCV
            obs.append((names[el.image_id], j, xy[0], xy[1]))
    cam = next(iter(rec.cameras.values()))
    prm = np.array(cam.params)
    K = np.array([[prm[0], 0, prm[2] - 0.5], [0, prm[1], prm[3] - 0.5], [0, 0, 1]])
    dist = np.array([prm[4], prm[5], prm[6], prm[7], 0.0])
    return poses, np.array(pts), np.array(obs, float), K, dist


# ----------------------------------------------------------------------------
def analyse(workdir, cfg: E2EConfig, seed: int, rec=None):
    meta = json.load(open(os.path.join(workdir, 'meta.json')))
    meta['_dir'] = workdir
    rng = np.random.default_rng(seed + 777)
    gt = np.array(meta['target_dims'])
    gt_sorted = np.array([max(gt[:2]), min(gt[:2]), gt[2]])
    poses_gt = [(np.array(R), np.array(t)) for R, t in meta['poses']]
    Cgt = np.array([centre(R, t) for R, t in poses_gt])
    res = dict(seed=seed, size=cfg.size, gt=gt_sorted.tolist())
    t0 = time.time()
    if rec is None:
        import pycolmap
        key = f"sparse_{'self' if cfg.self_calib else 'fixed'}_{cfg.phone_f_err:g}"
        mdir = os.path.join(workdir, key)
        if os.path.exists(os.path.join(mdir, 'images.bin')):
            rec = pycolmap.Reconstruction(mdir)
        else:
            rec = run_colmap(workdir, meta, self_calib=cfg.self_calib, phone_f_err=cfg.phone_f_err)
            if rec is not None:
                os.makedirs(mdir, exist_ok=True)
                rec.write(mdir)
    res['colmap_s'] = time.time() - t0
    if rec is None:
        res['fail'] = 'colmap'
        return res
    poses, X, obs, Kc, distc = rec_to_arrays(rec)
    frames = sorted(poses)
    res['n_reg'] = len(frames)
    res['n_pts'] = len(X)
    fidx = {f: k for k, f in enumerate(frames)}
    obs = obs[np.isin(obs[:, 0], frames)]
    obs[:, 0] = [fidx[int(f)] for f in obs[:, 0]]
    P_sfm = [poses[f] for f in frames]
    C_sfm = np.array([centre(R, t) for R, t in P_sfm])
    C_gt = Cgt[frames]

    # CCTV calibration (extrinsics from floor markers)
    cal = calibrate_cctv(meta, f_err=cfg.cctv_f_err, refine=cfg.refine)
    res['cctv_pos_err_mm'] = cal['pos_err_m'] * 1000
    res['cctv_n_markers'] = cal['n_markers']
    # ROI from CCTV: centroid of the target's pixels -> ray -> table plane
    clab = np.load(os.path.join(workdir, 'cctv_label.npy'))
    vv, uu = np.nonzero(clab == 1)
    o, d = pixel_rays(np.array([[uu.mean(), vv.mean()]]), cal['K'], cal['R'], cal['t'], cal['dist'])
    roi = intersect_plane(o, d, np.array([0, 0, 1.0]), meta['table_top'] + gt[2] / 2)[0]
    res['roi_err_mm'] = float(np.linalg.norm(roi[:2] - np.array(meta['target_centre'][:2])) * 1000)

    def measure_world(Xw, tag):
        n, dpl = support_plane(Xw, near_point=roi, radius=0.6, thresh=0.003)
        if n is None:
            return None
        idx = segment_object(Xw, n, dpl, roi_centre=roi, roi_radius=0.45, min_h=0.005, eps=None)
        if len(idx) < 30:
            return None
        Po = Xw[idx]
        out = {}
        out['extent'] = extent(Po, n, dpl)[0]
        out['trimmed'] = trimmed(Po, n, dpl)[0]
        sup = None
        if cfg.free_space:
            Qa = (Xw - n * dpl) @ n
            near_sup = (np.abs(Qa) < 0.002) & (np.linalg.norm(Xw[:, :2] - Po[:, :2].mean(0), axis=1) < 0.6)
            sup = Xw[near_sup]
        out['boxfit_global'], info0 = boxfit(Po, n, dpl, f_scale=0.0015, support_pts=sup)
        # second pass: local support plane from an annulus around the fitted footprint
        n, dpl, nsup = refine_support_local(Xw, n, dpl, info0['x'])
        res.setdefault('n_support_local', {})[tag] = nsup
        if cfg.free_space:
            Qa = (Xw - n * dpl) @ n
            near_sup = (np.abs(Qa) < 0.002) & (np.linalg.norm(Xw[:, :2] - Po[:, :2].mean(0), axis=1) < 0.6)
            sup = Xw[near_sup]
        out['boxfit'], info = boxfit(Po, n, dpl, f_scale=0.0015, support_pts=sup)
        res.setdefault('face_counts', {})[tag] = info['face_counts']
        out['primitive'], pinfo = fit_primitive(Po, n, dpl, f_scale=0.0015, support_pts=sup)
        res.setdefault('model', {})[tag] = pinfo['model']
        res.setdefault('n_obj_pts', {})[tag] = int(len(idx))
        res.setdefault('fit_rms_mm', {})[tag] = info['rms'] * 1000
        return {k: (v - gt_sorted).tolist() for k, v in out.items()}

    # --- oracle + IMU-like scale -----------------------------------------------------
    so, Ro, To = umeyama(C_sfm, C_gt)
    X_or = apply_sim(so, Ro, To, X)
    res['hand_oracle'] = measure_world(X_or, 'oracle')
    eps = cfg.imu_sigma * rng.standard_normal()
    X_imu = apply_sim(so * (1 + eps), Ro, To, X)
    # keep the frame centred on the trajectory so the ROI still applies
    X_imu += apply_sim(so, Ro, To, C_sfm).mean(0) - apply_sim(so * (1 + eps), Ro, To, C_sfm).mean(0)
    res['hand_imu'] = measure_world(X_imu, 'imu')
    res['imu_eps'] = eps
    res['traj_rmse_oracle_mm'] = float(np.sqrt(np.mean(np.sum((apply_sim(so, Ro, To, C_sfm) - C_gt) ** 2, 1))) * 1000)

    # --- printed marker on the table (known side) --------------------------------------
    if cfg.table_marker > 0:
        det = _detector(cfg.refine)
        mobs = {k: [] for k in range(4)}
        for k_f, f in enumerate(frames):
            img = cv2.imread(os.path.join(workdir, 'images', f'{f:04d}.jpg'))
            d_ = detect_markers(img, det)
            if 30 in d_:
                for c in range(4):
                    mobs[c].append((k_f, d_[30][c]))
        if min(len(v) for v in mobs.values()) >= 3:
            Xm = []
            for c in range(4):
                uvs = undistort_pixels(np.array([u for _, u in mobs[c]]), Kc, distc)
                Ks = [Kc] * len(uvs)
                Rs = [P_sfm[k][0] for k, _ in mobs[c]]
                ts = [P_sfm[k][1] for k, _ in mobs[c]]
                Xm.append(triangulate_nview(uvs, Ks, Rs, ts))
            Xm = np.array(Xm)
            side = np.mean([np.linalg.norm(Xm[c] - Xm[(c + 1) % 4]) for c in range(4)])
            s_m = cfg.table_marker / side
            res['marker_scale_err'] = float(s_m / so - 1)
            # frame from the oracle rotation/translation (dims are frame-invariant), scale from the marker
            X_m = apply_sim(s_m, Ro, To, X)
            X_m += apply_sim(so, Ro, To, C_sfm).mean(0) - apply_sim(s_m, Ro, To, C_sfm).mean(0)
            res['hand_marker'] = measure_world(X_m, 'marker')
            res['marker_n_views'] = int(min(len(v) for v in mobs.values()))

    # --- CCTV cube tracking -------------------------------------------------------------
    cube = meta['cube']
    tc = TrackerCube(side=cube['side'])
    tc.t_cc = np.array(cube['t_cc'])
    loc = tc.marker_corners_local()
    cube_obs, Cw, Cs = [], [], []
    for k_f, f in enumerate(frames):
        cd = meta['cube_det'][cfg.refine] if isinstance(meta['cube_det'], dict) else meta['cube_det']
        dets = {int(k): np.array(v) for k, v in cd[f].items()}
        o3, o2 = [], []
        for mid, uv in dets.items():
            if mid in loc:
                for c in range(4):
                    cube_obs.append((k_f, list(sorted(loc)).index(mid) * 4 + c, uv[c, 0], uv[c, 1]))
                o3.append(loc[mid])
                o2.append(uv)
        if o3:
            o3, o2 = np.vstack(o3), np.vstack(o2)
            flag = cv2.SOLVEPNP_IPPE if len(o3) == 4 else cv2.SOLVEPNP_ITERATIVE
            ok, rv, tv = cv2.solvePnP(o3, o2, cal['K'], cal['dist'], flags=flag)
            if ok:
                rv, tv = cv2.solvePnPRefineLM(o3, o2, cal['K'], cal['dist'], rv, tv)
                Rq, tq = rodrigues(rv.ravel()), tv.ravel()
                Yc = -tc.R_cc.T @ tc.t_cc
                Cw.append(cal['R'].T @ (Rq @ Yc + tq - cal['t']))
                Cs.append(C_sfm[k_f])
    cube_obs = np.array(cube_obs, float)
    res['cube_frames'] = len(Cw)
    if len(Cw) >= 5:
        Cw, Cs = np.array(Cw), np.array(Cs)
        # robust: iterate Umeyama with residual-based rejection
        su, Ru, Tu, keep = umeyama_robust(Cs, Cw)
        r_ = np.linalg.norm(apply_sim(su, Ru, Tu, Cs) - Cw, axis=1)
        res['cube_inlier_frac'] = float(keep.mean())
        res['umeyama_scale_err'] = float(su / so - 1)
        res['cube_track_rmse_mm'] = float(np.median(r_) * 1000)
        X_u = apply_sim(su, Ru, Tu, X)
        res['fuse_umeyama'] = measure_world(X_u, 'umeyama')
        # --- joint BA: hand-held tracks + CCTV cube pixels, all in the CCTV world frame ---
        cube_local = np.vstack([loc[m] for m in sorted(loc)])
        P0 = []
        for R, t in P_sfm:
            # transform pose by the similarity: X_w = s R X + T  ->  camera: R_c (X - ...)
            Rw = R @ Ru.T
            Cw0 = apply_sim(su, Ru, Tu, centre(R, t)[None])[0]
            P0.append((Rw, -Rw @ Cw0))
        # subsample points for speed: all object-ROI points + random others
        Xw0 = X_u
        near = np.linalg.norm(Xw0[:, :2] - roi[:2], axis=1) < 0.5
        sel = np.where(near)[0]
        others = np.where(~near)[0]
        if len(others) > 3000:
            others = rng.choice(others, 3000, replace=False)
        sel = np.sort(np.r_[sel, others])
        rm = -np.ones(len(X), int)
        rm[sel] = np.arange(len(sel))
        ob = obs[rm[obs[:, 1].astype(int)] >= 0].copy()
        ob[:, 1] = rm[ob[:, 1].astype(int)]
        t1 = time.time()
        cctv = dict(K=cal['K'], dist=cal['dist'], R=cal['R'], t=cal['t'])
        ba = BA(Kc, distc, P0, Xw0[sel], ob, cctv=cctv, cube_obs=cube_obs, cube_local=cube_local,
                R_cc=tc.R_cc, t_cc=tc.t_cc, sigma_h=0.7, sigma_c=0.35, huber=2.5)
        Pj, Xj, _ = ba.solve(max_iter=40)
        res['jointba_s'] = time.time() - t1
        Cj = np.array([centre(R, t) for R, t in Pj])
        res['jointba_traj_rmse_mm'] = float(np.sqrt(np.mean(np.sum((Cj - C_gt) ** 2, 1))) * 1000)
        res['fuse_jointba'] = measure_world(Xj, 'jointba')
        if cfg.rs_ba > 0:
            from ba_rs import BARS
            t3 = time.time()
            bars = BARS(Kc, distc, P0, Xw0[sel], ob, cctv=cctv, cube_obs=cube_obs, cube_local=cube_local,
                        R_cc=tc.R_cc, t_cc=tc.t_cc, sigma_h=0.7, sigma_c=0.35, huber=2.5,
                        readout=cfg.rs_ba, img_h=cfg.hand_res[1],
                        frame_dt=cfg.frame_dt if len(frames) == cfg.n_frames else None)
            Prs, Xrs, vel = bars.solve(max_iter=40)
            res['rsba_s'] = time.time() - t3
            res['rsba_mean_w_deg_s'] = float(np.degrees(np.linalg.norm(vel['W'], axis=1).mean()))
            res['fuse_jointba_rs'] = measure_world(Xrs, 'jointba_rs')
        if cfg.silhouette:
            t2 = time.time()
            res['sil_jointba'] = silhouette_measure(workdir, frames, Pj, Kc, distc, Xj, roi, cfg.shape, gt_sorted, rng)
            res['sil_s'] = time.time() - t2
    if cfg.silhouette:
        P_or = []
        for R, t in P_sfm:
            Rw = R @ Ro.T
            Cw0 = apply_sim(so, Ro, To, centre(R, t)[None])[0]
            P_or.append((Rw, -Rw @ Cw0))
        res['sil_oracle'] = silhouette_measure(workdir, frames, P_or, Kc, distc, X_or, roi, cfg.shape, gt_sorted, rng)
    return res


def render_covers_only(cfg: E2EConfig, seed: int, workdir: str, tmp_root: str):
    """Re-run the (deterministic) render into a temp dir to recover the target coverage masks,
    and check that the re-rendered images are identical to the stored ones."""
    tmp = os.path.join(tmp_root, os.path.basename(workdir))
    shutil.rmtree(tmp, ignore_errors=True)
    render_all(cfg, seed, tmp, keep_cctv_example=True)
    a = cv2.imread(os.path.join(tmp, 'images', '0007.jpg'))
    b = cv2.imread(os.path.join(workdir, 'images', '0007.jpg'))
    same = a is not None and b is not None and float(np.abs(a.astype(int) - b.astype(int)).mean()) < 1e-6
    if same:
        shutil.rmtree(os.path.join(workdir, 'cover'), ignore_errors=True)
        shutil.move(os.path.join(tmp, 'cover'), os.path.join(workdir, 'cover'))
    shutil.rmtree(tmp, ignore_errors=True)
    return same


SIL_VARIANTS = {'clean': (0.0, 0.0), 'noise1px': (1.0, 0.0), 'bias+0.5px': (0.0, 0.5)}


def silhouette_measure(workdir, frames, P_world, K, dist, Xw, roi, shape, gt_sorted, rng, variants=SIL_VARIANTS):
    """Model-based silhouette dimensioning with metric poses; returns {variant: err (3,)} and info."""
    from silhouette import SilhouetteFitter, visual_hull_init, init_from_hull
    cdir = os.path.join(workdir, 'cover')
    if not os.path.isdir(cdir):
        return None
    cams, covers = [], []
    for k, f in enumerate(frames):
        cov = cv2.imread(os.path.join(cdir, f'{f:04d}.png'), cv2.IMREAD_GRAYSCALE)
        if cov is None:
            continue
        R, t = P_world[k]
        cams.append(dict(K=K, dist=dist, R=R, t=t))
        covers.append(cov)
    n, d = support_plane(Xw, near_point=roi, radius=0.6, thresh=0.003)
    if n is None:
        return None
    _, G = visual_hull_init(cams, covers, n, d, roi)
    th0 = init_from_hull(G, shape)
    if th0 is None:
        return None
    out, info = {}, {}
    # visual-hull voxel baseline (1 cm voxels): extent of occupied voxel centres + one voxel
    if len(G):
        rect = cv2.minAreaRect((G[:, :2] * 1000).astype(np.float32))
        w, h = rect[1]
        vh = np.array([max(w, h) / 1000 + 0.01, min(w, h) / 1000 + 0.01, G[:, 2].max() + 0.005])
        out['visual_hull_1cm'] = (vh - gt_sorted).tolist()
    for name, (noise, bias) in variants.items():
        fitter = SilhouetteFitter(cams, covers, n, d, mask_noise_px=noise, mask_bias_px=bias,
                                  rng=np.random.default_rng(int(rng.integers(1 << 30))))
        dims, inf = fitter.fit(th0, shape=shape)
        # second pass with a local support plane from the fitted footprint
        if shape == 'box':
            n2, d2, _ = refine_support_local(Xw, n, d, np.asarray(inf['theta']))
            fitter = SilhouetteFitter(cams, covers, n2, d2, mask_noise_px=noise, mask_bias_px=bias,
                                      rng=np.random.default_rng(int(rng.integers(1 << 30))))
            dims, inf = fitter.fit(inf['theta'], shape=shape)
        out[name] = (dims - gt_sorted).tolist()
        info[name] = inf
    return dict(err=out, info=info)


def run_one(cfg: E2EConfig, seed: int, root: str, rerender=False):
    wd = os.path.join(root, f'{cfg.size}_{seed}' if cfg.shape == 'box' else f'{cfg.shape}_{cfg.size}_{seed}')
    if rerender or not os.path.exists(os.path.join(wd, 'meta.json')):
        shutil.rmtree(wd, ignore_errors=True)
        render_all(cfg, seed, wd)
    return analyse(wd, cfg, seed)

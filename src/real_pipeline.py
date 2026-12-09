"""Run the CCTV + phone dimensioning pipeline on a real (or exported synthetic) capture.

Capture folder layout
---------------------
capture/
  phone/            phone frames (jpg/png), any names
  phone_times.csv   "name,t" seconds (same clock as the CCTV, or use --sync-offset)
  cctv/             CCTV frames
  cctv_times.csv    "name,t"
  cctv_static.jpg   one CCTV frame without people (for extrinsic calibration and the ROI)
  calib/cctv_intrinsics.json   {"K": 3x3, "dist": [k1,k2,p1,p2,k3]}   (tools/calibrate_intrinsics.py)
  calib/phone_intrinsics.json  optional; otherwise COLMAP self-calibrates (recommended anyway)
  survey.json
    {
     "floor_markers": {"0": [[x,y,z] x4 corners TL,TR,BR,BL in metres], ...}   (optional)
     "cube": {"marker_mm": {"40": 80.02, ...}, "side_mm": 100.0,
              "t_cc": [0, -0.11, -0.02], "R_cc": [[1,0,0],[0,1,0],[0,0,1]]},
     "roi_cctv_px": [u, v]          pixel on the target object in cctv_static.jpg
     "table_marker": {"id": 30, "side_mm": 80.0}   (optional scale-bar baseline)
     "shape": "auto" | "box" | "cylinder"
    }
  masks/            optional per-phone-frame target masks (same names, png, 255 = object)

Output: JSON with dimensions from every available method, scale diagnostics, per-face coverage.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time

import numpy as np
import cv2

from geometry import (centre, umeyama, umeyama_robust, apply_sim, rodrigues, pixel_rays, intersect_plane,
                      triangulate_nview, undistort_pixels)
from e2e import detect_markers, _detector, rec_to_arrays
from scene import TrackerCube
from ba2 import BA
from measure import (support_plane, segment_object, boxfit, trimmed, extent, fit_primitive,
                     refine_support_local)


def read_times(p):
    out = {}
    with open(p) as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0] != 'name':
                out[row[0]] = float(row[1])
    return out


def cube_geometry(survey):
    c = survey['cube']
    side = c.get('side_mm', 100.0) / 1000
    mm = {int(k): v / 1000 for k, v in c['marker_mm'].items()}
    tc = TrackerCube(side=side)
    tc.t_cc = np.array(c.get('t_cc', [0, -0.11, -0.02]), float)
    tc.R_cc = np.array(c.get('R_cc', np.eye(3)), float)
    faces = tc.faces_local()
    loc = {}
    for mid, (P0, U, V) in faces.items():
        m = mm.get(mid, np.mean(list(mm.values()))) / side    # measured black-square fraction of the face
        a = (1 - m) / 2
        tl = P0 + a * U + a * V
        loc[mid] = np.array([tl, tl + m * U, tl + m * U + m * V, tl + m * V])
    return tc, loc


def calibrate_cctv_extrinsics(img, K, dist, survey, refine='apriltag'):
    fm = survey.get('floor_markers') or {}
    dets = detect_markers(img, _detector(refine))
    obj, ip = [], []
    for k, uv in dets.items():
        if str(k) in fm:
            obj.append(np.array(fm[str(k)], float)); ip.append(uv)
    if len(obj) < 1:
        return None
    obj, ip = np.vstack(obj), np.vstack(ip)
    ok, rv, tv = cv2.solvePnP(obj, ip, K, dist, flags=cv2.SOLVEPNP_ITERATIVE if len(obj) > 4 else cv2.SOLVEPNP_IPPE)
    rv, tv = cv2.solvePnPRefineLM(obj, ip, K, dist, rv, tv)
    return dict(R=rodrigues(rv.ravel()), t=tv.ravel(), n_markers=len(obj) // 4)


def run_colmap_folder(img_dir, work, phone_calib=None, self_calib=True, threads=16):
    import pycolmap
    db = os.path.join(work, 'db.db')
    out = os.path.join(work, 'sparse')
    if os.path.exists(db):
        os.remove(db)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = 'OPENCV'
    if phone_calib is not None:
        K, d = np.array(phone_calib['K']), np.array(phone_calib['dist'] + [0] * 5)[:4]
        ro.camera_params = ','.join(str(x) for x in [K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5, *d])
    eo = pycolmap.FeatureExtractionOptions(); eo.num_threads = threads; eo.use_gpu = False
    eo.sift.max_num_features = 12000
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = threads; mo.use_gpu = False
    pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu)
    opts = pycolmap.IncrementalPipelineOptions(); opts.num_threads = threads
    opts.ba_refine_focal_length = self_calib or phone_calib is None
    opts.ba_refine_extra_params = self_calib or phone_calib is None
    opts.ba_refine_principal_point = False
    recs = pycolmap.incremental_mapping(db, img_dir, out, opts)
    return max(recs.values(), key=lambda r: r.num_reg_images()) if recs else None


def main(cap, out_json, sync_offset=0.0, max_dt=0.02, refine='apriltag', self_calib=True):
    t0 = time.time()
    survey = json.load(open(os.path.join(cap, 'survey.json')))
    ccal = json.load(open(os.path.join(cap, 'calib', 'cctv_intrinsics.json')))
    Kc_cctv, dist_cctv = np.array(ccal['K']), np.array(ccal['dist'], float)
    pcal_p = os.path.join(cap, 'calib', 'phone_intrinsics.json')
    pcal = json.load(open(pcal_p)) if os.path.exists(pcal_p) else None
    res = dict(capture=cap)
    # ---- CCTV extrinsics and ROI ---------------------------------------------------------
    static = cv2.imread(os.path.join(cap, 'cctv_static.jpg'))
    ext = calibrate_cctv_extrinsics(static, Kc_cctv, dist_cctv, survey, refine)
    if ext is None:
        raise SystemExit('no surveyed floor markers visible in cctv_static.jpg; add survey.floor_markers')
    cctv = dict(K=Kc_cctv, dist=dist_cctv, R=ext['R'], t=ext['t'])
    res['cctv_floor_markers'] = ext['n_markers']
    # ---- phone SfM -------------------------------------------------------------------------
    work = os.path.join(cap, '_work')
    os.makedirs(work, exist_ok=True)
    rec = run_colmap_folder(os.path.join(cap, 'phone'), work, pcal, self_calib=self_calib)
    if rec is None:
        raise SystemExit('COLMAP failed')
    # map image names to frame indices
    names = sorted(os.listdir(os.path.join(cap, 'phone')))
    name2f = {n: i for i, n in enumerate(names)}
    poses, X, obs, Kp, distp = rec_to_arrays_named(rec, name2f)
    frames = sorted(poses)
    fidx = {f: k for k, f in enumerate(frames)}
    obs = obs[np.isin(obs[:, 0], frames)]
    obs[:, 0] = [fidx[int(f)] for f in obs[:, 0]]
    P_sfm = [poses[f] for f in frames]
    C_sfm = np.array([centre(R, t) for R, t in P_sfm])
    res.update(n_images=len(names), n_registered=len(frames), n_points=len(X),
               phone_focal_px=float(Kp[0, 0]))
    # ---- CCTV cube tracking, synchronised by timestamps ------------------------------------
    pt = read_times(os.path.join(cap, 'phone_times.csv'))
    ct = read_times(os.path.join(cap, 'cctv_times.csv'))
    cnames = sorted(ct, key=ct.get)
    ctimes = np.array([ct[n] for n in cnames])
    tc, loc = cube_geometry(survey)
    mids = sorted(loc)
    cube_local = np.vstack([loc[m] for m in mids])
    det = _detector(refine)
    cube_obs, Cw, Cs = [], [], []
    for k_f, f in enumerate(frames):
        tp = pt.get(names[f])
        if tp is None:
            continue
        j = int(np.argmin(np.abs(ctimes - (tp + sync_offset))))
        if abs(ctimes[j] - (tp + sync_offset)) > max_dt:
            continue
        img = cv2.imread(os.path.join(cap, 'cctv', cnames[j]))
        dets = detect_markers(img, det)
        o3, o2 = [], []
        for mid, uv in dets.items():
            if mid in loc:
                for c in range(4):
                    cube_obs.append((k_f, mids.index(mid) * 4 + c, uv[c, 0], uv[c, 1]))
                o3.append(loc[mid]); o2.append(uv)
        if o3:
            o3, o2 = np.vstack(o3), np.vstack(o2)
            ok, rv, tv = cv2.solvePnP(o3, o2, Kc_cctv, dist_cctv,
                                      flags=cv2.SOLVEPNP_IPPE if len(o3) == 4 else cv2.SOLVEPNP_ITERATIVE)
            if ok:
                rv, tv = cv2.solvePnPRefineLM(o3, o2, Kc_cctv, dist_cctv, rv, tv)
                Yc = -tc.R_cc.T @ tc.t_cc
                Cw.append(cctv['R'].T @ (rodrigues(rv.ravel()) @ Yc + tv.ravel() - cctv['t']))
                Cs.append(C_sfm[k_f])
    res['cube_frames'] = len(Cw)
    if len(Cw) < 5:
        raise SystemExit('too few synchronised CCTV frames with the cube visible')
    su, Ru, Tu, keep = umeyama_robust(np.array(Cs), np.array(Cw))
    res['cube_inlier_frac'] = float(keep.mean())
    res['cube_track_rms_mm'] = float(np.sqrt(np.mean(np.sum((apply_sim(su, Ru, Tu, np.array(Cs)) - np.array(Cw))[keep] ** 2, 1))) * 1000)
    X_u = apply_sim(su, Ru, Tu, X)
    # ---- joint BA ---------------------------------------------------------------------------
    P0 = []
    for R, t in P_sfm:
        Rw = R @ Ru.T
        Cw0 = apply_sim(su, Ru, Tu, centre(R, t)[None])[0]
        P0.append((Rw, -Rw @ Cw0))
    ba = BA(Kp, distp, P0, X_u, obs, cctv=cctv, cube_obs=np.array(cube_obs, float), cube_local=cube_local,
            R_cc=tc.R_cc, t_cc=tc.t_cc, sigma_h=0.7, sigma_c=0.35, huber=2.5)
    Pj, Xj, _ = ba.solve(max_iter=40)
    # ---- ROI from the CCTV pixel ---------------------------------------------------------------
    # ray picking: the first reconstructed surface along the CCTV ray through the clicked pixel
    o, d = pixel_rays(np.array([survey['roi_cctv_px']], float), Kc_cctv, cctv['R'], cctv['t'], dist_cctv)
    v = Xj - o
    s_ = v @ d[0]
    perp = np.linalg.norm(v - s_[:, None] * d[0], axis=1)
    near = np.where((perp < 0.02) & (s_ > 0))[0]
    roi = Xj[near[np.argsort(s_[near])[:20]]].mean(0) if len(near) >= 5 else None
    res['roi_world'] = None if roi is None else roi.tolist()
    shape = survey.get('shape', 'auto')
    for tag, Xw in (('umeyama', X_u), ('jointba', Xj)):
        n, dpl = support_plane(Xw, near_point=roi, radius=0.6, thresh=0.003)
        idx = segment_object(Xw, n, dpl, roi_centre=roi, roi_radius=0.45, min_h=0.005)
        if len(idx) < 30:
            res[tag] = None
            continue
        Po = Xw[idx]
        dims0, info0 = boxfit(Po, n, dpl, f_scale=0.0015)
        n, dpl, _ = refine_support_local(Xw, n, dpl, info0['x'])
        dims, pinfo = fit_primitive(Po, n, dpl, f_scale=0.0015)
        if shape in ('box', 'cylinder'):
            dims = np.array(pinfo['box' if shape == 'box' else 'cyl'])
            pinfo['model'] = shape
        res[tag] = dict(dims_mm=(dims * 1000).round(2).tolist(), model=pinfo['model'],
                        face_counts=pinfo.get('face_counts'), n_object_points=int(len(idx)))
    res['scale_umeyama_vs_jointba_pct'] = None
    res['runtime_s'] = time.time() - t0
    json.dump(res, open(out_json, 'w'), indent=1)
    return res


def rec_to_arrays_named(rec, name2f, min_track=3):
    """Like e2e.rec_to_arrays but maps image names through name2f."""
    poses, names = {}, {}
    for iid, im in rec.images.items():
        if not im.has_pose:
            continue
        fr = name2f[im.name]
        T = im.cam_from_world()
        poses[fr] = (np.array(T.rotation.matrix()), np.array(T.translation))
        names[iid] = fr
    pts, obs = [], []
    for pid, p in rec.points3D.items():
        if p.track.length() < min_track:
            continue
        j = len(pts)
        pts.append(np.array(p.xyz))
        for el in p.track.elements:
            if el.image_id in names:
                xy = np.array(rec.images[el.image_id].points2D[el.point2D_idx].xy) - 0.5
                obs.append((names[el.image_id], j, xy[0], xy[1]))
    cam = next(iter(rec.cameras.values()))
    prm = np.array(cam.params)
    K = np.array([[prm[0], 0, prm[2] - 0.5], [0, prm[1], prm[3] - 0.5], [0, 0, 1]])
    return poses, np.array(pts), np.array(obs, float), K, np.array([prm[4], prm[5], prm[6], prm[7], 0.0])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('capture'); ap.add_argument('--out', default=None)
    ap.add_argument('--sync-offset', type=float, default=0.0, help='seconds added to phone times')
    ap.add_argument('--fixed-intrinsics', action='store_true', help='do not self-calibrate the phone')
    a = ap.parse_args()
    r = main(a.capture, a.out or os.path.join(a.capture, 'result.json'), a.sync_offset, self_calib=not a.fixed_intrinsics)
    print(json.dumps({k: v for k, v in r.items() if k in ('umeyama', 'jointba', 'cube_frames', 'n_registered',
                                                          'cube_track_rms_mm')}, indent=1))

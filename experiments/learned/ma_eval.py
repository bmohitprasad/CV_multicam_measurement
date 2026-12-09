"""Stage 2 (CPU, .venv): dimension a MapAnything reconstruction with the CCTV cube as scale/frame source.

Same chain as the COLMAP pipeline (src/e2e.py analyse), with MapAnything replacing COLMAP:
  CCTV calibration from floor markers -> cube PnP per frame -> robust Umeyama (MapAnything camera centres ->
  CCTV-tracked centres) -> dense points into the room frame -> support plane, segmentation, cuboid fit.
Joint BA is not possible (no feature tracks), so the fair COLMAP comparison is its Umeyama result; the
COLMAP joint-BA result is listed as well.
Oracle alignment (Umeyama to the true camera centres) isolates MapAnything's shape error from the scale error.

usage: .venv/bin/python experiments/learned/ma_eval.py main f20 plain
"""
import os, sys, json, glob
import numpy as np, cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from geometry import umeyama, umeyama_robust, apply_sim, centre, rodrigues, pixel_rays, intersect_plane
from scene import TrackerCube
from measure import boxfit, trimmed, extent, segment_object, support_plane, refine_support_local, to_plane_coords
from e2e import calibrate_cctv

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
COLMAP_RES = {'main': 'B1_main', 'f20': 'B10_frames20', 'plain': 'B4_lowtexture'}


def segment_dense(P, n, d, roi, roi_radius=0.45, min_h=0.005, cell=0.005, min_count=3, open_m=0.01, close_m=0.01):
    """Dense-cloud variant of measure.segment_object: a cell is occupied only with >= min_count points, and a
    morphological opening (open_m) cuts thin bridges of smeared points before the connected components.
    The component under the ROI (else the nearest large one) is the object."""
    Q = to_plane_coords(P, n, d)
    r = to_plane_coords(np.atleast_2d(roi), n, d)[0]
    keep = (Q[:, 2] > min_h) & (np.linalg.norm(Q[:, :2] - r[:2], axis=1) < roi_radius)
    idx = np.where(keep)[0]
    if len(idx) < 30:
        return idx
    uv = Q[idx, :2]
    o = uv.min(0) - 0.05
    ij = np.floor((uv - o) / cell).astype(int)
    shape = ij.max(0) + int(0.05 / cell) + 2
    cnt = np.zeros((shape[1], shape[0]), np.int32)
    np.add.at(cnt, (ij[:, 1], ij[:, 0]), 1)
    occ = (cnt >= min_count).astype(np.uint8)
    ko = int(round(open_m / cell))
    kc = int(round(close_m / cell))
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ko + 1, 2 * ko + 1)))
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kc + 1, 2 * kc + 1)))
    ncomp, lab = cv2.connectedComponents(occ, connectivity=8)
    plab = lab[ij[:, 1], ij[:, 0]]
    best, best_score = 0, -np.inf
    for l in range(1, ncomp):
        m = plab == l
        if m.sum() < 30:
            continue
        dcen = np.linalg.norm(uv[m].mean(0) - r[:2])
        score = m.sum() / (1 + 20 * dcen)
        if score > best_score:
            best, best_score = l, score
    return idx[plab == best]


def estimate_noise(Xw, roi):
    """Point scatter (robust sigma, m) on the table around the ROI, from a loose plane fit."""
    n, dpl = support_plane(Xw, near_point=roi, radius=0.6, thresh=0.015)
    if n is None:
        return None, None, None
    Qa = (Xw - n * dpl) @ n
    ring = (np.abs(Qa) < 0.015) & (np.linalg.norm(Xw[:, :2] - roi[:2], axis=1) < 0.6)
    q = Qa[ring]
    return float(1.4826 * np.median(np.abs(q - np.median(q)))), n, dpl


def measure_world(Xw, roi, gt_sorted, res, tag, rng, max_obj=60000, adaptive=True):
    """Mirror of e2e.analyse.measure_world (free_space=True). With adaptive=True the noise-dependent
    thresholds (tuned for sub-mm SfM points) are scaled to the measured table scatter sigma:
    plane inlier band max(3 mm, 2.5 sigma), object min height max(5 mm, 4 sigma), Huber scale max(1.5 mm, sigma)."""
    sig, _, _ = estimate_noise(Xw, roi)
    if sig is None:
        return None
    res.setdefault('table_sigma_mm', {})[tag] = sig * 1000
    k = sig if adaptive else 0.0
    thr, min_h, fs, slab = max(0.003, 2.5 * k), max(0.005, 4 * k), max(0.0015, k), max(0.002, 2 * k)
    n, dpl = support_plane(Xw, near_point=roi, radius=0.6, thresh=thr)
    if n is None:
        return None
    idx = segment_dense(Xw, n, dpl, roi, min_h=min_h)
    if len(idx) < 30:
        return None
    if len(idx) > max_obj:
        idx = rng.choice(idx, max_obj, replace=False)
    Po = Xw[idx]
    out = {'extent': extent(Po, n, dpl)[0], 'trimmed': trimmed(Po, n, dpl)[0]}

    def support(n, dpl):
        Qa = (Xw - n * dpl) @ n
        near = (np.abs(Qa) < slab) & (np.linalg.norm(Xw[:, :2] - Po[:, :2].mean(0), axis=1) < 0.6)
        S = Xw[near]
        return S[rng.choice(len(S), min(len(S), 60000), replace=False)]

    _, info0 = boxfit(Po, n, dpl, f_scale=fs, support_pts=support(n, dpl))
    n, dpl, _ = refine_support_local(Xw, n, dpl, info0['x'], slab=max(0.004, 3 * k))
    out['boxfit'], info = boxfit(Po, n, dpl, f_scale=fs, support_pts=support(n, dpl))
    res.setdefault('fit_rms_mm', {})[tag] = info['rms'] * 1000
    res.setdefault('n_obj_pts', {})[tag] = int(len(idx))
    res.setdefault('dims_mm', {})[tag] = (np.asarray(out['boxfit']) * 1000).tolist()
    return {k_: (np.asarray(v) - gt_sorted).tolist() for k_, v in out.items()}


def cube_centres(meta, cal, frames, refine='apriltag'):
    cube = meta['cube']
    tc = TrackerCube(side=cube['side'])
    tc.t_cc = np.array(cube['t_cc'])
    loc = tc.marker_corners_local()
    cd = meta['cube_det'][refine]
    ks, Cw = [], []
    for k_f, f in enumerate(frames):
        dets = {int(k): np.array(v) for k, v in cd[f].items()}
        o3 = [loc[m] for m in dets if m in loc]
        o2 = [dets[m] for m in dets if m in loc]
        if not o3:
            continue
        o3, o2 = np.vstack(o3), np.vstack(o2)
        flag = cv2.SOLVEPNP_IPPE if len(o3) == 4 else cv2.SOLVEPNP_ITERATIVE
        ok, rv, tv = cv2.solvePnP(o3, o2, cal['K'], cal['dist'], flags=flag)
        if not ok:
            continue
        rv, tv = cv2.solvePnPRefineLM(o3, o2, cal['K'], cal['dist'], rv, tv)
        Rq, tq = rodrigues(rv.ravel()), tv.ravel()
        Yc = -tc.R_cc.T @ tc.t_cc
        Cw.append(cal['R'].T @ (Rq @ Yc + tq - cal['t']))
        ks.append(k_f)
    return np.array(ks), np.array(Cw)


def evaluate(scene, npz, seed):
    meta = json.load(open(os.path.join(scene, 'meta.json')))
    meta['_dir'] = scene
    rng = np.random.default_rng(seed + 777)
    gt = np.array(meta['target_dims'])
    gt_sorted = np.array([max(gt[:2]), min(gt[:2]), gt[2]])
    frames = list(range(len(meta['poses'])))
    C_gt = np.array([centre(np.array(R), np.array(t)) for R, t in meta['poses']])
    d = np.load(npz)
    C_ma = d['poses'][:, :3, 3].astype(float)
    res = dict(scene=os.path.basename(scene), gt=gt_sorted.tolist(), n_views=len(C_ma),
               infer_s=float(d['infer_s']), peak_gb=float(d['peak_gb']))
    fx_true = float(d['K_in'][0, 0])
    res['focal_err'] = float(np.median(d['K'][:, 0, 0]) / fx_true - 1)

    cal = calibrate_cctv(meta, refine='apriltag')
    clab = np.load(os.path.join(scene, 'cctv_label.npy'))
    vv, uu = np.nonzero(clab == 1)
    o, dd = pixel_rays(np.array([[uu.mean(), vv.mean()]]), cal['K'], cal['R'], cal['t'], cal['dist'])
    roi = intersect_plane(o, dd, np.array([0, 0, 1.0]), meta['table_top'] + gt[2] / 2)[0]

    # dense points: drop the lowest-confidence 10 %, cap the count for the CPU fits
    keep = d['conf'] >= np.percentile(d['conf'], 10)
    P = d['pts'][keep].astype(float)
    if len(P) > 3_000_000:
        P = P[rng.choice(len(P), 3_000_000, replace=False)]

    so, Ro, To = umeyama(C_ma, C_gt)
    res['traj_rmse_oracle_mm'] = float(np.sqrt(np.mean(np.sum((apply_sim(so, Ro, To, C_ma) - C_gt) ** 2, 1))) * 1000)
    res['metric_scale_ratio'] = float(1 / so)    # MapAnything's own metric scale / true scale

    def crop(Xw):
        return Xw[np.linalg.norm(Xw[:, :2] - roi[:2], axis=1) < 0.8]

    res['oracle'] = measure_world(crop(apply_sim(so, Ro, To, P)), roi, gt_sorted, res, 'oracle', rng)
    ks, Cw = cube_centres(meta, cal, frames)
    res['cube_frames'] = int(len(ks))
    if len(ks) >= 5:
        su, Ru, Tu, keep = umeyama_robust(C_ma[ks], Cw)
        res['cube_inlier_frac'] = float(keep.mean())
        res['umeyama_scale_err'] = float(su / so - 1)
        res['fuse_umeyama'] = measure_world(crop(apply_sim(su, Ru, Tu, P)), roi, gt_sorted, res, 'umeyama', rng)
    return res


def main():
    groups = sys.argv[1:] or ['main', 'f20', 'plain']
    allres = {}
    for g in groups:
        for npz in sorted(glob.glob(os.path.join(ROOT, 'data', 'work', 'ma', g, '*.npz'))):
            name, mode = os.path.basename(npz)[:-4].rsplit('_', 1)
            scene = os.path.join(ROOT, 'data', 'renders', g, name)
            seed = int(name.split('_')[1])
            r = evaluate(scene, npz, seed)
            r['mode'], r['group'] = mode, g
            cj = os.path.join(ROOT, 'results', 'levelB', COLMAP_RES[g], f'{name}.json')
            if os.path.exists(cj):
                c = json.load(open(cj))
                r['colmap'] = {k: (c.get(k) or {}).get('boxfit') for k in ('fuse_umeyama', 'fuse_jointba', 'hand_oracle')}
                r['colmap']['fail'] = c.get('fail')
            allres[f'{g}/{name}_{mode}'] = r
            um = r.get('fuse_umeyama')
            print(f"{g}/{name} {mode}: scale x{r['metric_scale_ratio']:.3f} f_err {100*r['focal_err']:+.1f}% "
                  f"oracle {np.round(1000*np.array(r['oracle']['boxfit']), 1) if r['oracle'] else None} "
                  f"umeyama {np.round(1000*np.array(um['boxfit']), 1) if um else None} mm, table sigma {r.get('table_sigma_mm', {}).get('oracle', float('nan')):.1f} mm, "
                  f"traj {r['traj_rmse_oracle_mm']:.1f} mm",
                  flush=True)
    os.makedirs(os.path.join(ROOT, 'results', 'learned'), exist_ok=True)
    out = os.path.join(ROOT, 'results', 'learned', 'mapanything_' + '_'.join(groups) + '.json')
    json.dump(allres, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()

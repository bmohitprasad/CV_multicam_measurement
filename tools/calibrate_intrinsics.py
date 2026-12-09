"""ChArUco intrinsic calibration (phone or CCTV).

  python tools/calibrate_intrinsics.py --images calib_phone/ --sq-mm 30 --mk-mm 22 --out phone_intrinsics.json
Take 25-40 photos of the flat board from different angles (tilted 20-50 deg), covering the whole frame,
with the SAME zoom/focus/resolution that will be used for capture. Lock focus if the phone allows it.
"""
import argparse, glob, json, os
import numpy as np, cv2

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sq-mm', type=float, default=30.0); ap.add_argument('--mk-mm', type=float, default=22.0)
    ap.add_argument('--cols', type=int, default=9); ap.add_argument('--rows', type=int, default=12)
    a = ap.parse_args()
    board = cv2.aruco.CharucoBoard((a.cols, a.rows), a.sq_mm / 1000, a.mk_mm / 1000,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    det = cv2.aruco.CharucoDetector(board)
    objs, imgs, size = [], [], None
    for p in sorted(glob.glob(os.path.join(a.images, '*'))):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        size = g.shape[::-1]
        cc, ci, _, _ = det.detectBoard(g)
        if ci is None or len(ci) < 12:
            print('skip', p); continue
        o, i = board.matchImagePoints(cc, ci)
        objs.append(o); imgs.append(i)
    print('usable images', len(objs))
    rms, K, dist, rv, tv = cv2.calibrateCamera(objs, imgs, size, None, None,
                                               flags=cv2.CALIB_RATIONAL_MODEL * 0)
    print('RMS reprojection (px):', rms)
    json.dump(dict(K=K.tolist(), dist=dist.ravel()[:5].tolist(), width=size[0], height=size[1], rms_px=rms,
                   n_images=len(objs)), open(a.out, 'w'), indent=1)
    print('saved', a.out, '\nNote: the pipeline can also self-calibrate the phone focal length in COLMAP (recommended).')

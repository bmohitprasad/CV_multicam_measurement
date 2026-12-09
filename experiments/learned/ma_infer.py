"""Stage 1 (GPU, .venv_ma): MapAnything reconstruction of the rendered Level-B phone sweeps.

For each scene: undistort the phone frames with the known calibration (MapAnything assumes a pinhole camera),
resize to 518x392 (fixed size, so the intrinsics scale exactly), and run MapAnything in two modes:
  img : images only (the model estimates intrinsics, poses, metric depth)
  K   : images + known (calibrated) intrinsics
Saves cam2world poses, intrinsics and the valid dense points (float32) with their confidence.

usage: CUDA_VISIBLE_DEVICES=1 .venv_ma/bin/python experiments/learned/ma_infer.py data/renders/main data/renders/f20 ...
"""
import os, sys, glob, json, time
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, cv2, torch
from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs

W2, H2 = 518, 392
OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'work', 'ma')


def prep(scene):
    meta = json.load(open(os.path.join(scene, 'meta.json')))
    K, dist = np.array(meta['K']), np.array(meta['dist'])
    sx, sy = W2 / meta['W'], H2 / meta['H']
    # pixel-centre convention: u' = (u + 0.5) s - 0.5
    K2 = np.array([[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5],
                   [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]])
    files = sorted(glob.glob(os.path.join(scene, 'images', '*.jpg')))
    imgs = []
    for f in files:
        im = cv2.undistort(cv2.imread(f), K, dist)               # same K, distortion removed
        im = cv2.resize(im, (W2, H2), interpolation=cv2.INTER_AREA)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return files, imgs, K2


def run(model, imgs, K2, mode):
    views = []
    for im in imgs:
        v = {"img": torch.from_numpy(im)}
        if mode == 'K':
            v["intrinsics"] = torch.from_numpy(K2.astype(np.float32))
        views.append(v)
    views = preprocess_inputs(views, resize_mode="fixed_size", size=(W2, H2))
    with torch.no_grad():
        pred = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                           apply_mask=True, mask_edges=True)
    poses = np.array([p["camera_poses"][0].float().cpu().numpy() for p in pred])
    Ks = np.array([p["intrinsics"][0].float().cpu().numpy() for p in pred])
    pts, conf, vid = [], [], []
    for k, p in enumerate(pred):
        m = p["mask"][0, ..., 0].bool().cpu().numpy()
        pts.append(p["pts3d"][0].float().cpu().numpy()[m])
        conf.append(p["conf"][0].float().cpu().numpy()[m])
        vid.append(np.full(m.sum(), k, np.int16))
    return dict(poses=poses, K=Ks, pts=np.concatenate(pts).astype(np.float32), conf=np.concatenate(conf).astype(np.float32),
                vid=np.concatenate(vid), K_in=K2)


def main():
    t0 = time.time()
    model = MapAnything.from_pretrained("facebook/map-anything").to("cuda").eval()
    print('model load', round(time.time() - t0, 1), 's', flush=True)
    for group_dir in sys.argv[1:]:
        group = os.path.basename(os.path.normpath(group_dir))
        for scene in sorted(glob.glob(os.path.join(group_dir, '*'))):
            if not os.path.exists(os.path.join(scene, 'meta.json')):
                continue
            name = os.path.basename(scene)
            files, imgs, K2 = prep(scene)
            for mode in ('img', 'K'):
                out = os.path.join(OUT, group, f'{name}_{mode}.npz')
                if os.path.exists(out):
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                r = run(model, imgs, K2, mode)
                r['infer_s'] = time.time() - t1
                r['peak_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
                np.savez(out, **r)
                print(f'{group}/{name} {mode}: {len(files)} views, {len(r["pts"])} pts, '
                      f'{r["infer_s"]:.1f} s, {r["peak_gb"]:.1f} GB', flush=True)


if __name__ == '__main__':
    main()

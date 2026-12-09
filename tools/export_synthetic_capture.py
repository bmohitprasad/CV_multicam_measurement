"""Export a rendered Level-B scene in the real-capture folder format (to test src/real_pipeline.py)."""
import os, sys, json, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, cv2
from dataclasses import replace
from e2e import E2EConfig, build_scenario
from render import Renderer, StaticCamera, SensorModel, Camera
from scene import cctv_camera, TrackerCube
from geometry import invert

scene_dir, out = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(scene_dir, 'meta.json')))
cfg = replace(E2EConfig(), **{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta['cfg'].items()})
rng, room, target = build_scenario(cfg, meta['seed'], scene_dir)
os.makedirs(os.path.join(out, 'phone'), exist_ok=True); os.makedirs(os.path.join(out, 'cctv'), exist_ok=True)
os.makedirs(os.path.join(out, 'calib'), exist_ok=True)
c = meta['cctv']
cam = Camera(np.array(c['K']), np.array(c['dist']), c['W'], c['H'], np.array(c['R']), np.array(c['t']))
r = Renderer(2); sc = StaticCamera(r, room.quads, cam); cube = TrackerCube(side=meta['cube']['side'])
sens = SensorModel(noise_shot=0.015, noise_read=2.0, blur_sigma=0.7, vignette=0.2, jpeg_quality=88)
rr = np.random.default_rng(5)
cv2.imwrite(os.path.join(out, 'cctv_static.jpg'), sc.render([room.quads[0]][:0] or cube.quads_world(np.eye(3), np.array([0, 0, -5.0])), sens, rr)[0])
with open(os.path.join(out, 'phone_times.csv'), 'w') as fp, open(os.path.join(out, 'cctv_times.csv'), 'w') as fc:
    fp.write('name,t\n'); fc.write('name,t\n')
    for i, (R, t) in enumerate(meta['poses']):
        name = f'IMG_{i:04d}.jpg'
        shutil.copy(os.path.join(scene_dir, 'images', f'{i:04d}.jpg'), os.path.join(out, 'phone', name))
        fp.write(f'{name},{i * 0.5:.3f}\n')
        Rcw, tcw = invert(np.array(R), np.array(t))
        img, _ = sc.render(cube.quads_world(Rcw, tcw), sens, rr)
        cname = f'cctv_{i:04d}.jpg'
        cv2.imwrite(os.path.join(out, 'cctv', cname), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        fc.write(f'{cname},{i * 0.5 + 0.004:.3f}\n')
json.dump(dict(K=c['K'], dist=c['dist']), open(os.path.join(out, 'calib', 'cctv_intrinsics.json'), 'w'))
lab = np.load(os.path.join(scene_dir, 'cctv_label.npy'))
vv, uu = np.nonzero(lab == 1)
survey = dict(floor_markers={k: v for k, v in meta['markers'].items() if int(k) < 30},
              cube=dict(marker_mm={str(m): 80.0 for m in range(40, 45)}, side_mm=100.0, t_cc=meta['cube']['t_cc'],
                        R_cc=meta['cube']['R_cc']),
              roi_cctv_px=[float(uu.mean()), float(vv.mean())], shape='auto')
json.dump(survey, open(os.path.join(out, 'survey.json'), 'w'), indent=1)
json.dump(dict(gt_dims_mm=(np.array(meta['target_dims']) * 1000).tolist()), open(os.path.join(out, 'GROUND_TRUTH.json'), 'w'))
print('exported', out)

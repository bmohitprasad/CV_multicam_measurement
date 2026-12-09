"""Level-B (rendered images, COLMAP) experiments."""
import os, sys, json, time, traceback
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from dataclasses import replace, asdict
import numpy as np
from e2e import E2EConfig, run_one

ROOT = os.path.join(os.path.dirname(__file__), '..')
REN = os.path.join(ROOT, 'data', 'renders')
OUT = os.path.join(ROOT, 'results', 'levelB')

# group -> (render-group, config overrides, sizes, seeds)
JOBS = {
    'B1_main':       ('main',   {}, ['small', 'medium', 'large'], range(6)),
    'B2_subpix':     ('main',   {'refine': 'subpix'}, ['small', 'medium', 'large'], range(6)),
    'B7_selfcalib':  ('main',   {'self_calib': True}, ['medium'], range(6)),
    'B8_cctv_ferr1': ('main',   {'cctv_f_err': 0.01}, ['medium'], range(6)),
    'B8_phone_ferr1':('main',   {'phone_f_err': 0.01}, ['medium'], range(6)),
    'B3_arc_partial':('arc',    {'arc': (200, 250)}, ['medium'], range(4)),
    'B3_arc_partial_nofree': ('arc', {'arc': (200, 250), 'free_space': False}, ['medium'], range(4)),
    'B4_lowtexture': ('plain',  {'texture': 'plain'}, ['medium'], range(4)),
    'B5_motionblur': ('blur',   {'motion_px': 4.0}, ['medium'], range(4)),
    'B6_webcam':     ('webcam', {'hand_res': (1280, 720), 'hand_hfov': 70.0,
                                 'hand_sensor': dict(noise_shot=0.02, noise_read=3.0, blur_sigma=0.9, vignette=0.35, jpeg_quality=80)},
                     ['medium'], range(4)),
    'B9_cctv1080':   ('c1080',  {'cctv_res': (1920, 1080)}, ['medium'], range(4)),
    'B10_frames20':  ('f20',    {'n_frames': 20}, ['medium'], range(4)),
    'B11_cylinder':  ('cyl',    {'shape': 'cylinder'}, ['small', 'medium', 'large'], range(4)),
    # v0.2: silhouette-based dimensioning (needs cover masks from experiments/render_covers.py)
    'B12_sil_main':   ('main',  {'silhouette': True}, ['small', 'medium', 'large'], range(6)),
    'B12_sil_lowtex': ('plain', {'silhouette': True, 'texture': 'plain'}, ['medium'], range(4)),
    'B13_rs25':       ('rs25',  {'rs_readout': 0.025, 'silhouette': True}, ['medium'], range(4)),
    'B13_rs50':       ('rs50',  {'rs_readout': 0.050, 'silhouette': True}, ['medium'], range(4)),
    'B12_sil_cyl':    ('cyl',   {'silhouette': True, 'shape': 'cylinder'}, ['small', 'medium', 'large'], range(4)),
}


def task(args):
    group, rgroup, over, size, seed = args
    out = os.path.join(OUT, group, f'{size}_{seed}.json')
    if os.path.exists(out):
        return out
    try:
        cfg = replace(E2EConfig(size=size), **over)
        t0 = time.time()
        res = run_one(cfg, seed, os.path.join(REN, rgroup))
        res['wall_s'] = time.time() - t0
        res['cfg'] = asdict(cfg)
    except Exception as e:
        res = dict(fail=repr(e), tb=traceback.format_exc())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), default=lambda x: np.asarray(x).tolist())
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    groups = sys.argv[1:] or list(JOBS)
    # render-producing groups first; analysis-only variants of 'main' after B1
    tasks = []
    for g in groups:
        rg, over, sizes, seeds = JOBS[g]
        tasks += [(g, rg, over, s, sd) for s in sizes for sd in seeds]
    with Pool(int(os.environ.get('NPROC', 12))) as p:
        for o in p.imap_unordered(task, tasks):
            print('done', o, flush=True)

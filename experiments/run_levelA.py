"""Level-A Monte-Carlo sweeps (one-factor-at-a-time around the default Config)."""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from dataclasses import replace, asdict
import numpy as np
from levelA import Config, run_many, summarise

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'levelA')
ALL = ['cctv_mono', 'cctv_stereo', 'hand_oracle', 'hand_imu', 'hand_marker', 'fuse_umeyama', 'fuse_jointba', 'fuse_objcorner']
FUSE = ['hand_oracle', 'fuse_umeyama', 'fuse_jointba']
CCTV = ['cctv_mono', 'cctv_stereo']

SWEEPS = {
    # name: (param, values, methods, n_seeds)
    'A0_baseline': (None, [None], ALL, 60),
    'A1_cctv_res': ('cctv_res', [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)], CCTV, 200),
    'A1_cctv_sigma': ('cctv_corner_sigma', [0.3, 0.7, 1.5, 3.0], CCTV, 200),
    'A1_cctv_ferr': ('cctv_f_err', [0.0, 0.005, 0.01, 0.02], CCTV + ['fuse_jointba', 'fuse_umeyama', 'fuse_objcorner'], 30),
    'A1_cctv_roterr': ('cctv_rot_err_deg', [0.0, 0.1, 0.3, 1.0], CCTV + ['fuse_jointba', 'fuse_objcorner'], 30),
    'A2_nframes': ('n_frames', [10, 20, 40, 80], FUSE + ['hand_marker'], 30),
    'A2_arc': ('arc', [(30, 45), (80, 100), (170, 190), (260, 280), (330, 350)], FUSE, 30),
    'A3_cube_sigma': ('cctv_cube_sigma', [0.1, 0.25, 0.5, 1.0], ['fuse_umeyama', 'fuse_jointba'], 30),
    'A3_cube_side': ('cube_side', [0.05, 0.08, 0.10, 0.15], ['fuse_umeyama', 'fuse_jointba'], 30),
    'A3_cube_size_err': ('cube_size_err', [0.0, 0.0025, 0.005, 0.01], ['fuse_umeyama', 'fuse_jointba'], 30),
    'A3_handeye_err': ('handeye_err', [0.0, 0.001, 0.003, 0.01], ['fuse_umeyama', 'fuse_jointba'], 30),
    'A3_sync': ('sync_dt', [0.0, 0.01, 0.033, 0.066], ['fuse_umeyama', 'fuse_jointba'], 30),
    'A4_size': ('dims', [(0.10, 0.06, 0.04), (0.30, 0.20, 0.15), (0.60, 0.40, 0.45)], ALL, 30),
    'A5_hand_sigma': ('hand_sigma', [0.3, 0.5, 1.0, 2.0], FUSE + ['hand_marker'], 30),
    'A5_hand_ferr': ('hand_f_err', [0.0, 0.005, 0.01, 0.02], FUSE + ['hand_marker'], 30),
    'A6_marker_side': ('marker_side', [0.04, 0.08, 0.15], ['hand_marker'], 30),
    'A7_scale_theory': ('cctv_cube_sigma', [0.25, 0.5, 1.0, 2.0], ['fuse_umeyama'], 40),
    'A7_cctv_mount': ('cctv_pos', [(0.15, 0.15, 1.0), (0.15, 0.15, 1.8), (0.15, 0.15, 2.6), (2.2, 1.7, 2.75)],
                      ['cctv_mono', 'fuse_umeyama', 'fuse_jointba'], 30),
    'A6_marker_print': ('marker_print_err', [0.0, 0.0025, 0.005, 0.01], ['hand_marker'], 30),
}


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        param, values, methods, n = SWEEPS[name]
        path = os.path.join(OUT, name + '.json')
        if os.path.exists(path):
            print('skip', name); continue
        rows = []
        for v in values:
            cfg = Config() if param is None else replace(Config(), **{param: v})
            t0 = time.time()
            res = run_many(cfg, range(1000, 1000 + n), methods, procs=48)
            summ = summarise(res)
            rows.append(dict(param=param, value=v, summary=summ,
                             raw={k: [np.asarray(r[k]).tolist() for r in res if k in r] for k in methods},
                             diag={k: [r[k] for r in res if k in r] for k in ('scale_eps', 'scale_pred', 'track_err_ray_mm', '_so')},
                             errors=[r['error'] for r in res if 'error' in r]))
            print(name, v, f'{time.time()-t0:.0f}s', {k: (round(s['mae'], 3), round(s['p95'], 3)) for k, s in summ.items() if k != '_errors'}, 'err', summ['_errors'], flush=True)
        json.dump(dict(name=name, param=param, methods=methods, rows=rows, config=asdict(Config())), open(path, 'w'), default=str)


if __name__ == '__main__':
    main(sys.argv[1:] if len(sys.argv) > 1 else list(SWEEPS))

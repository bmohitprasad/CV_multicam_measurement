"""Recover per-frame target coverage masks for existing Level-B scenes (deterministic re-render)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from dataclasses import replace
from multiprocessing import Pool
from e2e import E2EConfig, render_covers_only
ROOT = os.path.join(os.path.dirname(__file__), '..', 'data')
JOBS = [('plain', dict(texture='plain'), 'medium', s) for s in range(4)] + \
       [('main', {}, sz, s) for sz in ('small', 'medium', 'large') for s in range(6)] + \
       [('cyl', dict(shape='cylinder'), sz, s) for sz in ('small', 'medium', 'large') for s in range(4)]

def job(a):
    g, over, size, seed = a
    cfg = replace(E2EConfig(size=size), **over)
    name = f'{size}_{seed}' if cfg.shape == 'box' else f'{cfg.shape}_{size}_{seed}'
    wd = os.path.join(ROOT, 'renders', g, name)
    if os.path.exists(os.path.join(wd, 'cover', '0049.png')):
        return wd, 'exists'
    return wd, render_covers_only(cfg, seed, wd, os.path.join(ROOT, 'work', 'tmp', g))

if __name__ == '__main__':
    with Pool(17) as p:
        for r in p.imap_unordered(job, JOBS):
            print(r, flush=True)

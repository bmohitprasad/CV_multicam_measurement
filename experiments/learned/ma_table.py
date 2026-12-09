"""Summarise the MapAnything vs COLMAP comparison (box-fit dimension errors, mm)."""
import os, sys, json, glob
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
R = {}
for f in glob.glob(os.path.join(ROOT, 'results', 'learned', 'mapanything_*.json')):
    R.update(json.load(open(f)))


def stats(errs, n_total):
    """errs: list of 3-vectors (m) for successful runs; failures count as misses."""
    if not errs:
        return dict(n=f'0/{n_total}', mae='-', worst='-', w1='0%', w5='0%')
    e = np.abs(np.array(errs)) * 1000
    worst = e.max(1)
    return dict(n=f'{len(errs)}/{n_total}', mae=f'{e.mean():.2f}', worst=f'{worst.max():.1f}',
                w1=f'{100 * (worst <= 1).sum() / n_total:.0f}%', w5=f'{100 * (worst <= 5).sum() / n_total:.0f}%')


rows = []
groups = [('main', 'all 18 boxes, 50 frames'), ('f20', 'medium, 20 frames'), ('plain', 'medium, untextured')]
for g, desc in groups:
    keys = sorted(k for k in R if k.startswith(g + '/'))
    scenes = sorted({k.split('/')[1].rsplit('_', 1)[0] for k in keys})
    n = len(scenes)
    if not n:
        continue
    for mode, label in (('img', 'MapAnything (images only)'), ('K', 'MapAnything (+ calibration)')):
        rr = [R[f'{g}/{s}_{mode}'] for s in scenes if f'{g}/{s}_{mode}' in R]
        rows.append((desc, label + ' + CCTV scale', stats([r['fuse_umeyama']['boxfit'] for r in rr if r.get('fuse_umeyama')], n)))
        rows.append((desc, label + ', true scale', stats([r['oracle']['boxfit'] for r in rr if r.get('oracle')], n)))
    rr = [R[f'{g}/{s}_K'] for s in scenes if f'{g}/{s}_K' in R]
    for key, label in (('fuse_umeyama', 'COLMAP + CCTV scale (Umeyama)'), ('fuse_jointba', 'COLMAP + CCTV joint BA')):
        rows.append((desc, label, stats([r['colmap'][key] for r in rr if r.get('colmap') and r['colmap'].get(key)], n)))

hdr = ('Scenes', 'Method', 'ok', 'MAE mm', 'worst mm', '<=1 mm', '<=5 mm')
print('| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr))
for d, m, s in rows:
    print(f"| {d} | {m} | {s['n']} | {s['mae']} | {s['worst']} | {s['w1']} | {s['w5']} |")

# diagnostics
for g, _ in groups:
    for mode in ('img', 'K'):
        rr = [v for k, v in R.items() if k.startswith(g + '/') and v['mode'] == mode]
        if not rr:
            continue
        f = lambda key: np.median([r[key] for r in rr if key in r])
        sig = np.median([r['table_sigma_mm']['oracle'] for r in rr if 'table_sigma_mm' in r])
        bias = np.mean([np.array(r['oracle']['boxfit']) * 1000 for r in rr if r.get('oracle')], 0)
        print(f"{g} {mode}: median traj RMSE {f('traj_rmse_oracle_mm'):.1f} mm, own metric scale x{f('metric_scale_ratio'):.2f}, "
              f"focal err {100 * f('focal_err'):+.1f}%, table sigma {sig:.1f} mm, CCTV scale err {100 * f('umeyama_scale_err'):+.2f}%, "
              f"mean signed err (L,W,H) {np.round(bias, 1)} mm, {f('infer_s'):.0f} s/scene, {f('peak_gb'):.0f} GB")

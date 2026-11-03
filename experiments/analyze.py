"""Figures and LaTeX tables for the report from results/ (skips missing inputs)."""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), '..')
RA = os.path.join(ROOT, 'results', 'levelA')
RB = os.path.join(ROOT, 'results', 'levelB')
FIG = os.path.join(ROOT, 'report', 'figures')
TAB = os.path.join(ROOT, 'report', 'tables')
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# Fixed categorical colour per method (colour follows the entity in every figure)
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
METHODS = ['cctv_mono', 'cctv_stereo', 'hand_oracle', 'hand_imu', 'hand_marker', 'fuse_umeyama', 'fuse_jointba', 'fuse_objcorner']
COL = dict(zip(METHODS, PAL))
LABEL = {'cctv_mono': 'CCTV only (1 cam + plane)', 'cctv_stereo': 'Two CCTVs (stereo)',
         'hand_oracle': 'Phone SfM, oracle scale', 'hand_imu': 'Phone SfM + IMU scale (1%)',
         'hand_marker': 'Phone SfM + printed marker', 'fuse_umeyama': 'Fusion: CCTV cube + Umeyama',
         'fuse_jointba': 'Fusion: joint BA (CCTV cube)', 'fuse_objcorner': 'Fusion: CCTV object corners'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 2, 'lines.markersize': 6, 'savefig.bbox': 'tight', 'savefig.dpi': 200})


def loadA(name):
    p = os.path.join(RA, name + '.json')
    return json.load(open(p)) if os.path.exists(p) else None


def errs(row, m):
    return np.array(row['raw'].get(m, [])) * 1000  # (n,3) mm


def mae(E):
    return float(np.abs(E).mean()) if len(E) else np.nan


def p95(E):
    return float(np.percentile(np.abs(E).max(1), 95)) if len(E) else np.nan


def w1(E):
    return float((np.abs(E).max(1) <= 1).mean() * 100) if len(E) else np.nan


def tex(s):
    return (s.replace('%', '\\%').replace('×', '$\\times$').replace('–', '--').replace('°', '$^\\circ$')
             .replace('σ', '$\\sigma$'))


def fmt(x, d=2):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


# ----------------------------------------------------------------------------- A0
def fig_A0():
    d = loadA('A0_baseline')
    if not d:
        return
    row = d['rows'][0]
    ms = [m for m in METHODS if m in row['raw'] and len(row['raw'][m])]
    vals = [mae(errs(row, m)) for m in ms]
    order = np.argsort(vals)[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for k, i in enumerate(order):
        m = ms[i]
        ax.barh(k, vals[i], color=COL[m], height=0.62)
        ax.text(vals[i] * 1.08, k, f'{vals[i]:.3g} mm', va='center', color=INK, fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[ms[i]] for i in order])
    ax.set_xscale('log')
    ax.axvline(1.0, color=MUTED, lw=1, ls='--')
    ax.text(1.02, len(order) - 0.4, '1 mm', color=MUTED, fontsize=8)
    ax.set_xlabel('Mean absolute dimension error (mm, log scale)')
    ax.set_title('Level A baseline: 300×200×150 mm box, 60 Monte-Carlo trials', loc='left', fontsize=9, color=INK)
    ax.grid(axis='y', visible=False)
    fig.savefig(os.path.join(FIG, 'A0_baseline.pdf'))
    plt.close(fig)
    with open(os.path.join(TAB, 'A0.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}lrrrrr@{}}\\toprule\nMethod & MAE & RMSE & bias $(L,W,H)$ & p95 worst & $\\le$1\\,mm\\\\\n & mm & mm & mm & mm & \\%\\\\\\midrule\n')
        for i in np.argsort(vals):
            m = ms[i]
            E = errs(row, m)
            b = E.mean(0)
            f.write(f"{tex(LABEL[m])} & {fmt(mae(E))} & {fmt(float(np.sqrt((E**2).mean())))} & "
                    f"{b[0]:+.2f}, {b[1]:+.2f}, {b[2]:+.2f} & {fmt(p95(E))} & {fmt(w1(E),0)}\\\\\n")
        f.write('\\bottomrule\\end{tabular}\n')


# ----------------------------------------------------------------------------- generic sweep
def sweep_fig(name, xlabel, xfun=lambda v: v, logx=False, logy=True, methods=None, ref=None, fname=None, ax=None,
              title=None, legend=True):
    d = loadA(name)
    if not d:
        return None
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ms = methods or d['methods']
    xs = [xfun(r['value']) for r in d['rows']]
    for m in ms:
        ys = [mae(errs(r, m)) for r in d['rows']]
        if np.all(np.isnan(ys)):
            continue
        ax.plot(xs, ys, marker='o', color=COL[m], label=LABEL[m])
    if ref is not None:
        rx, ry, rl = ref(xs, d)
        ax.plot(rx, ry, color=MUTED, lw=1, ls='--', label=rl)
    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('MAE (mm)')
    if title:
        ax.set_title(title, loc='left', fontsize=9, color=INK)
    if legend:
        ax.legend(fontsize=7)
    if own:
        fig.savefig(os.path.join(FIG, (fname or name) + '.pdf'))
        plt.close(fig)
    return d


def sweep_table(name, label_fmt=str, methods=None):
    d = loadA(name)
    if not d:
        return
    ms = [m for m in (methods or d['methods'])]
    with open(os.path.join(TAB, name + '.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}l' + 'r' * len(ms) + '@{}}\\toprule\n')
        f.write(d['param'].replace('_', ' ') + ' & ' + ' & '.join(tex(LABEL[m].replace('Fusion: ', '')) for m in ms) + '\\\\\\midrule\n')
        for r in d['rows']:
            f.write(label_fmt(r['value']) + ' & ' + ' & '.join(f"{fmt(mae(errs(r, m)))} / {fmt(p95(errs(r, m)),1)}" for m in ms) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}\n')


def figs_A():
    fig_A0()
    # A1 resolution
    def ref_res(xs, d):
        r0 = d['rows'][-1]
        y0 = mae(errs(r0, 'cctv_mono'))
        x = np.array(xs, float)
        return x, y0 * xs[-1] / x, '∝ 1/resolution (theory)'
    sweep_fig('A1_cctv_res', 'CCTV horizontal resolution (px)', xfun=lambda v: v[0], logx=True, ref=ref_res)
    def ref_sig(xs, d):
        y0 = mae(errs(d['rows'][1], 'cctv_mono'))
        x = np.array(xs, float)
        return x, y0 * x / xs[1], '∝ σ (theory)'
    sweep_fig('A1_cctv_sigma', 'Corner detection noise σ in CCTV (px)', logx=True, ref=ref_sig)
    sweep_fig('A1_cctv_ferr', 'CCTV focal-length calibration error (%)', xfun=lambda v: 100 * v,
              methods=['cctv_mono', 'fuse_objcorner', 'fuse_umeyama', 'fuse_jointba'])
    sweep_fig('A1_cctv_roterr', 'CCTV rotation calibration error (deg)', methods=['cctv_mono', 'fuse_objcorner', 'fuse_jointba'])
    def ref_n(xs, d):
        y0 = mae(errs(d['rows'][0], 'fuse_umeyama'))
        x = np.array(xs, float)
        return x, y0 * np.sqrt(xs[0] / x), '∝ 1/√N (theory)'
    sweep_fig('A2_nframes', 'Number of hand-held frames N', logx=True, ref=ref_n,
              methods=['hand_oracle', 'hand_marker', 'fuse_umeyama', 'fuse_jointba'])
    sweep_fig('A2_arc', 'Orbit coverage (deg, centre of range)', xfun=lambda v: (v[0] + v[1]) / 2,
              methods=['hand_oracle', 'fuse_umeyama', 'fuse_jointba'])
    # A3 small multiples
    names = [('A3_cube_sigma', 'Cube corner noise (px)', lambda v: v), ('A3_cube_side', 'Cube side (mm)', lambda v: 1000 * v),
             ('A3_cube_size_err', 'Cube print-size error (%)', lambda v: 100 * v), ('A3_handeye_err', 'Hand–eye offset error (mm)', lambda v: 1000 * v),
             ('A3_sync', 'CCTV–phone time offset (ms)', lambda v: 1000 * v)]
    if any(loadA(n) for n, _, _ in names):
        fig, axs = plt.subplots(1, 5, figsize=(13, 2.8))
        for ax, (n, xl, xf) in zip(axs, names):
            sweep_fig(n, xl, xfun=xf, ax=ax, methods=['fuse_umeyama', 'fuse_jointba'], legend=(n == 'A3_cube_sigma'))
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'A3_tracking.pdf'))
        plt.close(fig)
    sweep_fig('A5_hand_sigma', 'Phone feature noise σ (px)', methods=['hand_oracle', 'hand_marker', 'fuse_umeyama', 'fuse_jointba'])
    sweep_fig('A5_hand_ferr', 'Phone focal-length error (%)', xfun=lambda v: 100 * v,
              methods=['hand_oracle', 'hand_marker', 'fuse_umeyama', 'fuse_jointba'])
    sweep_fig('A6_marker_side', 'Printed marker side (mm)', xfun=lambda v: 1000 * v, methods=['hand_marker'])
    sweep_fig('A6_marker_print', 'Marker print-size error (%)', xfun=lambda v: 100 * v, methods=['hand_marker'], logy=False)
    for n in ['A1_cctv_res', 'A1_cctv_sigma', 'A1_cctv_ferr', 'A1_cctv_roterr', 'A2_nframes', 'A2_arc', 'A3_cube_sigma',
              'A3_cube_side', 'A3_cube_size_err', 'A3_handeye_err', 'A3_sync', 'A4_size', 'A5_hand_sigma', 'A5_hand_ferr',
              'A6_marker_side', 'A6_marker_print']:
        sweep_table(n, label_fmt=lambda v: str(v).replace('_', ' ').replace('[', '(').replace(']', ')'))


# ----------------------------------------------------------------------------- corner bias
def fig_corner():
    p = os.path.join(ROOT, 'results', 'corner_bias', 'C1.json')
    if not os.path.exists(p):
        return
    rows = json.load(open(p))
    cm = {'none': PAL[0], 'subpix': PAL[1], 'contour': PAL[2], 'apriltag': PAL[6]}
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for m, c in cm.items():
        rr = sorted([r for r in rows if r['method'] == m and r['blur'] == 0.7], key=lambda r: r['side_px'])
        axs[0].errorbar([r['side_px'] for r in rr], [r['radial_bias'] for r in rr], yerr=[2 * r['radial_se'] for r in rr],
                        marker='o', color=c, label=m, capsize=2, lw=2)
        axs[1].plot([r['side_px'] for r in rr], [r['depth_bias_pct'] for r in rr], marker='o', color=c, label=m)
    axs[0].axhline(0, color=MUTED, lw=1)
    axs[1].axhline(0, color=MUTED, lw=1)
    axs[0].set_xscale('log'); axs[1].set_xscale('log')
    axs[0].set_xlabel('Marker side in image (px)'); axs[1].set_xlabel('Marker side in image (px)')
    axs[0].set_ylabel('Radial corner bias (px, + = outward)')
    axs[1].set_ylabel('Implied PnP depth bias (%)')
    axs[0].legend(fontsize=7, title='refinement', title_fontsize=7)
    axs[0].set_title('Corner bias (blur σ = 0.7 px)', loc='left', fontsize=9)
    axs[1].set_title('Depth bias  ≈ −√2·b/s', loc='left', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'C1_corner_bias.pdf'))
    plt.close(fig)
    with open(os.path.join(TAB, 'C1.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}rr' + 'r' * 4 + '@{}}\\toprule\nside (px) & blur (px) & none & subpix & contour & apriltag\\\\\\midrule\n')
        keys = sorted({(round(r['side_px']), r['blur']) for r in rows})
        for s, b in keys:
            vals = []
            for m in ['none', 'subpix', 'contour', 'apriltag']:
                rr = [r for r in rows if r['method'] == m and r['blur'] == b and round(r['side_px']) == s]
                vals.append(f"{rr[0]['radial_bias']:+.2f}" if rr else '--')
            f.write(f'{s} & {b} & ' + ' & '.join(vals) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}\n')


# ----------------------------------------------------------------------------- Level B
BM = ['hand_oracle', 'hand_imu', 'hand_marker', 'fuse_umeyama', 'fuse_jointba']


def loadB(group):
    out = []
    for p in sorted(glob.glob(os.path.join(RB, group, '*.json'))):
        r = json.load(open(p))
        r['_file'] = os.path.basename(p)
        out.append(r)
    return out


def B_err(runs, m, est='boxfit', size=None):
    E = [np.array(r[m][est]) * 1000 for r in runs if r.get(m) and (size is None or r.get('size') == size)]
    return np.array(E)


def tables_B():
    main = loadB('B1_main')
    if not main:
        return
    sizes = ['small', 'medium', 'large']
    # main table: per size, per method, boxfit MAE / worst
    with open(os.path.join(TAB, 'B1_main.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}l' + 'r' * 3 + 'r@{}}\\toprule\nMethod & small & medium & large & $\\le$1\\,mm (all)\\\\\\midrule\n')
        for m in BM:
            cells = []
            for s in sizes:
                E = B_err(main, m, size=s)
                cells.append(f"{fmt(mae(E))} ({fmt(np.abs(E).max() if len(E) else np.nan,1)})")
            Ea = B_err(main, m)
            f.write(tex(LABEL[m]) + ' & ' + ' & '.join(cells) + f" & {fmt(w1(Ea),0)}\\%\\\\\n")
        f.write('\\bottomrule\\end{tabular}\n')
    # estimator comparison
    with open(os.path.join(TAB, 'B1_estimators.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}lrrrrr@{}}\\toprule\nMethod & extent & trimmed & cuboid, global plane & cuboid, local plane & auto primitive\\\\\\midrule\n')
        for m in BM:
            f.write(tex(LABEL[m]) + ' & ' + ' & '.join(fmt(mae(B_err(main, m, est=e))) for e in ['extent', 'trimmed', 'boxfit_global', 'boxfit', 'primitive']) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}\n')
    # diagnostics
    def med(key):
        v = [r[key] for r in main if key in r]
        return np.median(v) if v else np.nan
    diag = dict(n_reg=med('n_reg'), n_pts=med('n_pts'), colmap_s=med('colmap_s'), cctv_pos_err_mm=med('cctv_pos_err_mm'),
                roi_err_mm=med('roi_err_mm'), traj_rmse_oracle_mm=med('traj_rmse_oracle_mm'),
                umeyama_scale_err_pct=100 * np.median(np.abs([r['umeyama_scale_err'] for r in main if 'umeyama_scale_err' in r])),
                marker_scale_err_pct=100 * np.median(np.abs([r['marker_scale_err'] for r in main if 'marker_scale_err' in r])),
                cube_track_rmse_mm=med('cube_track_rmse_mm'), jointba_traj_rmse_mm=med('jointba_traj_rmse_mm'),
                n_fail=sum('fail' in r for r in main), n_runs=len(main))
    json.dump(diag, open(os.path.join(TAB, 'B1_diag.json'), 'w'), indent=1)
    # ablations
    groups = [('B1_main', 'Default (medium boxes)'), ('B2_subpix', 'cornerSubPix refinement (CCTV)'),
              ('B3_arc_partial', 'Partial orbit 200--250°'), ('B3_arc_partial_nofree', 'Partial orbit, no free-space term'),
              ('B4_lowtexture', 'Low-texture object'), ('B5_motionblur', 'Motion blur 2--6 px'),
              ('B6_webcam', 'Webcam 1280×720, noisier'), ('B7_selfcalib', 'COLMAP self-calibration'),
              ('B8_phone_ferr1', 'Phone focal error 1% (fixed)'), ('B8_cctv_ferr1', 'CCTV focal error 1%'),
              ('B9_cctv1080', 'CCTV 1080p'), ('B10_frames20', '20 frames')]
    with open(os.path.join(TAB, 'B_ablation.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}lr' + 'r' * 4 + '@{}}\\toprule\nCondition & measured & oracle & marker & Umeyama & joint BA\\\\\\midrule\n')
        for g, lab in groups:
            runs = loadB(g)
            if g == 'B1_main' or g == 'B2_subpix':
                runs = [r for r in runs if r.get('size') == 'medium']
            if not runs:
                continue
            ok = [r for r in runs if 'fail' not in r and r.get('fuse_jointba')]
            cells = [fmt(mae(B_err(ok, m))) for m in ['hand_oracle', 'hand_marker', 'fuse_umeyama', 'fuse_jointba']]
            f.write(f"{tex(lab)} & {len(ok)}/{len(runs)} & " + ' & '.join(cells) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}\n')
    # figure: per-run worst error per method, by size
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for k, m in enumerate(BM):
        for j, s in enumerate(sizes):
            E = B_err(main, m, size=s)
            if not len(E):
                continue
            w = np.abs(E).max(1)
            x = k + (j - 1) * 0.22 + np.random.default_rng(k * 3 + j).uniform(-0.05, 0.05, len(w))
            ax.scatter(x, w, s=18, color=COL[m], edgecolor='white', linewidth=0.8, marker=['o', 's', '^'][j],
                       label=s if k == 0 else None)
    ax.set_yscale('log')
    ax.axhline(1, color=MUTED, ls='--', lw=1)
    ax.set_xticks(range(len(BM)))
    ax.set_xticklabels([LABEL[m].replace('Phone SfM', 'SfM').replace('Fusion: ', '') for m in BM], rotation=20, ha='right', fontsize=7)
    ax.set_ylabel('Worst of L, W, H error per run (mm)')
    ax.legend(title='box size', fontsize=7, title_fontsize=7)
    ax.set_title('Level B: rendered images, COLMAP + ArUco, cuboid fit', loc='left', fontsize=9)
    ax.grid(axis='x', visible=False)
    fig.savefig(os.path.join(FIG, 'B1_main.pdf'))
    plt.close(fig)


def tables_cyl():
    runs = loadB('B11_cylinder')
    if not runs:
        return
    with open(os.path.join(TAB, 'B11_cylinder.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}lrrrr@{}}\\toprule\nMethod & small & medium & large & model = cylinder\\\\\\midrule\n')
        for m in BM:
            cells = [fmt(mae(B_err(runs, m, est='primitive', size=sz))) for sz in ['small', 'medium', 'large']]
            tag = {'hand_oracle': 'oracle', 'hand_imu': 'imu', 'hand_marker': 'marker', 'fuse_umeyama': 'umeyama', 'fuse_jointba': 'jointba'}[m]
            sel = [r.get('model', {}).get(tag) for r in runs if 'fail' not in r]
            acc = np.mean([x == 'cylinder' for x in sel if x]) * 100 if any(sel) else np.nan
            f.write(tex(LABEL[m]) + ' & ' + ' & '.join(cells) + f' & {fmt(acc,0)}\\%\\\\\n')
        f.write('\\bottomrule\\end{tabular}\n')
    main = loadB('B1_main')
    sel = [r.get('model', {}).get('jointba') for r in main]
    json.dump(dict(box_selected_pct=float(np.mean([x == 'box' for x in sel if x]) * 100)), open(os.path.join(TAB, 'B1_modelsel.json'), 'w'))


def fig_renders():
    import cv2
    d = os.path.join(ROOT, 'data', 'renders', 'main', 'medium_1')
    if not os.path.exists(os.path.join(d, 'cctv_example.jpg')):
        return
    c = cv2.cvtColor(cv2.imread(os.path.join(d, 'cctv_example.jpg')), cv2.COLOR_BGR2RGB)
    h = cv2.cvtColor(cv2.imread(os.path.join(d, 'images', '0010.jpg')), cv2.COLOR_BGR2RGB)
    h2 = cv2.cvtColor(cv2.imread(os.path.join(d, 'images', '0030.jpg')), cv2.COLOR_BGR2RGB)
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.6), gridspec_kw=dict(width_ratios=[1.78, 1.2, 1.33, 1.33]))
    axs[0].imshow(c); axs[0].set_title('CCTV (4K, corner, 2.6 m high)', fontsize=8, loc='left')
    H, W = c.shape[:2]
    y0, x0 = int(H * 0.38), int(W * 0.38)
    axs[1].imshow(c[y0:y0 + int(H * 0.25), x0:x0 + int(W * 0.25)]); axs[1].set_title('CCTV crop (table, cube on phone)', fontsize=8, loc='left')
    axs[2].imshow(h); axs[2].set_title('Phone frame 10', fontsize=8, loc='left')
    axs[3].imshow(h2); axs[3].set_title('Phone frame 30', fontsize=8, loc='left')
    for a in axs:
        a.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'renders.pdf'))
    fig.savefig(os.path.join(FIG, 'renders.png'), dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    figs_A()
    fig_corner()
    tables_B()
    tables_cyl()
    fig_renders()
    print('figures:', sorted(os.listdir(FIG)))
    print('tables:', sorted(os.listdir(TAB)))


# ----------------------------------------------------------------------------- v0.2 additions
def S_err(runs, key, variant, size=None):
    E = [np.array(r[key]['err'][variant]) * 1000 for r in runs
         if r.get(key) and variant in r[key]['err'] and (size is None or r.get('size') == size)]
    return np.array(E)


def tables_v02():
    groups = [('B12_sil_lowtex', 'Low-texture box (medium)', None, 'boxfit'),
              ('B12_sil_main', 'Textured boxes, small', 'small', 'boxfit'),
              ('B12_sil_main', 'Textured boxes, medium', 'medium', 'boxfit'),
              ('B12_sil_main', 'Textured boxes, large', 'large', 'boxfit'),
              ('B12_sil_cyl', 'Cylinders, small', 'small', 'primitive'),
              ('B12_sil_cyl', 'Cylinders, medium', 'medium', 'primitive'),
              ('B12_sil_cyl', 'Cylinders, large', 'large', 'primitive')]
    rows = []
    for g, lab, size, est in groups:
        runs = [r for r in loadB(g) if 'fail' not in r and (size is None or r.get('size') == size)]
        if not runs:
            continue
        feat = B_err(runs, 'fuse_jointba', est=est)
        nfeat = f"{len(feat)}/{len(runs)}"
        cells = [fmt(mae(feat)) + (f" ({nfeat})" if len(feat) < len(runs) else ''),
                 fmt(mae(S_err(runs, 'sil_jointba', 'visual_hull_1cm')), 1),
                 fmt(mae(S_err(runs, 'sil_oracle', 'clean'))),
                 fmt(mae(S_err(runs, 'sil_jointba', 'clean'))),
                 fmt(np.abs(S_err(runs, 'sil_jointba', 'clean')).max() if len(S_err(runs, 'sil_jointba', 'clean')) else np.nan),
                 fmt(mae(S_err(runs, 'sil_jointba', 'noise1px'))),
                 fmt(mae(S_err(runs, 'sil_jointba', 'bias+0.5px')))]
        rows.append(f"{tex(lab)} & {len(runs)} & " + ' & '.join(cells) + '\\\\\n')
    if rows:
        with open(os.path.join(TAB, 'B12_silhouette.tex'), 'w') as f:
            f.write('\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule\n'
                    ' & & features & \\multicolumn{6}{c}{silhouettes}\\\\\\cmidrule(lr){3-3}\\cmidrule(l){4-9}\n'
                    'Objects & scenes & joint BA & voxel hull & oracle & joint BA & worst & $\\pm$1\\,px & +0.5\\,px\\\\\\midrule\n')
            f.writelines(rows)
            f.write('\\bottomrule\\end{tabular}\n')
    # rolling shutter
    rs = [('B1_main', 'global shutter (0 ms)'), ('B13_rs25', '25 ms readout'), ('B13_rs50', '50 ms readout')]
    lines = []
    for g, lab in rs:
        runs = [r for r in loadB(g) if 'fail' not in r and r.get('size', 'medium') == 'medium']
        if g == 'B1_main':
            runs = runs[:4]
        if not runs:
            continue
        sil = S_err(runs, 'sil_jointba', 'clean')
        cells = [fmt(mae(B_err(runs, m))) for m in ['hand_oracle', 'hand_marker', 'fuse_umeyama', 'fuse_jointba']]
        cells.append(fmt(mae(sil)) if len(sil) else '--')
        worst = np.abs(B_err(runs, 'fuse_jointba')).max() if len(B_err(runs, 'fuse_jointba')) else np.nan
        bias = B_err(runs, 'fuse_jointba').mean() if len(B_err(runs, 'fuse_jointba')) else np.nan
        lines.append(f"{lab} & {len(runs)} & " + ' & '.join(cells) + f" & {fmt(worst)} & {bias:+.2f}\\\\\n")
    if lines:
        with open(os.path.join(TAB, 'B13_rolling.tex'), 'w') as f:
            f.write('\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule\nShutter & scenes & oracle & marker & Umeyama & joint BA & silhouette & worst (JBA) & mean signed (JBA)\\\\\\midrule\n')
            f.writelines(lines)
            f.write('\\bottomrule\\end{tabular}\n')


if __name__ == '__main__':
    tables_v02()
    print('v0.2 tables written')

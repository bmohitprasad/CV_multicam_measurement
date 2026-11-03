"""Make a report version self-contained: inline \\input{...} files and snapshot figures."""
import os, re, sys, shutil
ver = sys.argv[1]                     # e.g. 0.1
R = os.path.join(os.path.dirname(__file__), '..', 'report')
src = os.path.join(R, f'report_v{ver}.tex')
s = open(src).read()
def inline(m):
    p = os.path.join(R, m.group(1) if m.group(1).endswith('.tex') else m.group(1) + '.tex')
    return '%% --- inlined from ' + m.group(1) + '\n' + open(p).read().rstrip() + '\n'
for _ in range(3):
    s = re.sub(r'\\input\{([^}]+)\}', inline, s)
snap = os.path.join(R, 'figures', f'v{ver}')
os.makedirs(snap, exist_ok=True)
for f in os.listdir(os.path.join(R, 'figures')):
    if f.endswith(('.pdf', '.png')):
        shutil.copy(os.path.join(R, 'figures', f), snap)
s = s.replace('\\graphicspath{{figures/}}', '\\graphicspath{{figures/v' + ver + '/}}')
open(src, 'w').write(s)
print('inlined and snapshotted', src)

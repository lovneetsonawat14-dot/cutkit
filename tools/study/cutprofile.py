"""for every cut: what the frames do around it (blur dip, motion peak, zoom, flash) -> classifies transition style"""
import json, sys, numpy as np
d = sys.argv[1]
A = np.load(f'{d}/frames.npz'); C = json.load(open(f'{d}/cuts.json'))
fps = float(A['fps']); sh = A['sharp']; fm = A['flowmag']; zm = A['zoom']; L = A['luma']; tx=A['tx']; ty=A['ty']
cuts = [e['f'] for e in C['events'] if e['kind'] == 'cut']
k = max(2, int(round(fps * 0.1)))  # ~0.1 s window
med_sh = np.median(sh)
rows = []
for f in cuts:
    a, b = max(1, f - 3 * k), min(len(sh) - 1, f + 3 * k)
    pre = slice(max(1, f - 2 * k), f); post = slice(f + 1, min(len(sh), f + 1 + 2 * k))
    blur = float(min(sh[a:b].min() / (med_sh + 1e-6), 9))
    mpre = float(fm[pre].max()) if f - 2 * k > 0 else 0; mpost = float(fm[post].max()) if f + 1 < len(fm) else 0
    zpre = float(zm[pre].sum()); zpost = float(zm[post].sum())
    dirpre = float(np.degrees(np.arctan2(ty[pre].sum(), tx[pre].sum()))); 
    rows.append((round(f / fps, 2), round(blur, 2), round(mpre, 3), round(mpost, 3), round(zpre, 3), round(zpost, 3), round(float(L[f] - L[f - 1]), 2)))
print('t | sharp_min/median | motion pre | motion post | zoom pre (log) | zoom post | luma jump')
for r in rows: print(r)
fast = [r for r in rows if max(r[2], r[3]) > 0.02]
print(f'cuts {len(rows)}; with camera/subject motion >2% width/frame at the cut: {len(fast)}; with blur dip <0.5x median: {sum(1 for r in rows if r[1] < 0.5)}; zoom >3% across cut: {sum(1 for r in rows if abs(r[4])+abs(r[5])>0.03)}')

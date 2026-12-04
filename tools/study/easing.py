"""find camera moves (pan / zoom) inside shots and fit their easing: normalised progress vs normalised time,
compared with standard curves and a fitted cubic-bezier (x1,y1,x2,y2) like CSS / AE speed graphs"""
import json, sys, numpy as np
from scipy.optimize import least_squares
d = sys.argv[1]
A = np.load(f'{d}/frames.npz'); C = json.load(open(f'{d}/cuts.json')); fps = float(A['fps'])
cuts = sorted([e['f'] for e in C['events'] if e['kind'] == 'cut'])
bounds = [0] + cuts + [len(A['t'])]
def bez(p, x):
    x1, y1, x2, y2 = p
    t = np.linspace(0, 1, 400)
    bx = 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t ** 2 * x2 + t ** 3
    by = 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3
    return np.interp(x, bx, by)
STD = {'linear': lambda x: x, 'easeInOutCubic': lambda x: np.where(x < .5, 4 * x ** 3, 1 - (-2 * x + 2) ** 3 / 2),
       'easeOutCubic': lambda x: 1 - (1 - x) ** 3, 'easeOutExpo': lambda x: 1 - 2 ** (-10 * x), 'easeInOutQuint': lambda x: np.where(x < .5, 16 * x ** 5, 1 - (-2 * x + 2) ** 5 / 2),
       'easeInOutExpo': lambda x: np.where(x < .5, 2 ** (20 * x - 10) / 2, (2 - 2 ** (-20 * x + 10)) / 2), 'AE easy-ease 33%': lambda x: bez((0.33, 0, 0.67, 1), x)}
moves = []
for a, b in zip(bounds[:-1], bounds[1:]):
    if b - a < 8: continue
    for ch in ['tx', 'ty', 'zoom']:
        v = A[ch][a + 1:b].astype(float)
        sp = np.abs(v)
        thr = 0.0015 if ch != 'zoom' else 0.002
        on = sp > thr
        # contiguous runs of same-sign motion
        i = 0
        while i < len(v):
            if not on[i]: i += 1; continue
            j = i; sgn = np.sign(v[i])
            while j < len(v) and on[j] and np.sign(v[j]) == sgn: j += 1
            # extend to where speed falls to 10% of peak on both sides
            pk = sp[i:j].max(); s0, s1 = i, j
            while s0 > 0 and sp[s0 - 1] > 0.1 * pk and np.sign(v[s0 - 1]) == sgn: s0 -= 1
            while s1 < len(v) and sp[s1] > 0.1 * pk and np.sign(v[s1]) == sgn: s1 += 1
            n = s1 - s0
            if n >= 6:
                prog = np.cumsum(sp[s0:s1]); prog = np.r_[0, prog] / prog[-1]
                x = np.linspace(0, 1, len(prog))
                fit = least_squares(lambda p: bez(p, x) - prog, x0=[0.4, 0, 0.6, 1], bounds=([0, -1, 0, 0], [1, 2, 1, 2]))
                errs = {k: float(np.sqrt(np.mean((f(x) - prog) ** 2))) for k, f in STD.items()}
                best = min(errs, key=errs.get)
                peak_pos = float(np.argmax(sp[s0:s1]) / max(n - 1, 1))
                moves.append(dict(t=round((a + 1 + s0) / fps, 2), dur=round(n / fps, 2), ch=ch, total=round(float(sp[s0:s1].sum()), 3),
                                  bezier=[round(float(q), 2) for q in fit.x], bez_rmse=round(float(np.sqrt(np.mean(fit.fun ** 2))), 3),
                                  best_std=best, std_rmse=round(errs[best], 3), peak_at=round(peak_pos, 2)))
            i = max(j, s1)
moves = [m for m in moves if m['total'] > (0.05 if m['ch'] != 'zoom' else 0.04)]
json.dump(moves, open(f'{d}/moves.json', 'w'), indent=1)
for m in moves: print(m)
if moves:
    pk = np.array([m['peak_at'] for m in moves]); dur = np.array([m['dur'] for m in moves])
    from collections import Counter
    print(f"{len(moves)} moves | duration median {np.median(dur):.2f}s | speed peak at {np.median(pk):.2f} of the move (0.5 = symmetric) | best standard curve: {Counter(m['best_std'] for m in moves).most_common(3)}")
    B = np.array([m['bezier'] for m in moves]); print('median fitted bezier', np.round(np.median(B, 0), 2))

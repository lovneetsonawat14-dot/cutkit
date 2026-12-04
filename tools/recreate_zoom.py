"""Recreate the r03 zoom-through transition and score it against held-out reference cuts.
1. fit the zoom-speed model on the even-indexed cuts (train)
2. for each odd-indexed cut (test): rebuild the transition from two reference stills (frame -13 and +11) with cutkit
3. measure our render with the SAME extractor (cutkit.study.video) and compare per-frame zoom speed + blur + SSIM
usage: python tools/recreate_zoom.py REF.mp4 REF_OUT_DIR WORK_DIR
"""
import json, os, subprocess, sys
import numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from cutkit.transitions import zoom_schedule, zoom_through
from cutkit import study

REF, OUT, WORK = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(WORK, exist_ok=True)
P = np.load(os.path.join(OUT, 'zoom_profile.npz'))
R, S, cuts, dirs = P['R'], P['S'], P['cuts'], P['dirs']
K = 12; off = np.arange(-K, K + 1)
gap = np.minimum(np.diff(np.r_[-99, cuts]), np.diff(np.r_[cuts, 1e9]))
clean = gap > K + 2
idx_clean = np.where(clean)[0]
tr = np.zeros(len(cuts), bool); tr[idx_clean[::2]] = True
te = np.zeros(len(cuts), bool); te[idx_clean[1::2]] = True
print('clean cuts', clean.sum(), 'of', len(cuts), '-> train', tr.sum(), 'test', te.sum())

# ---- 1. fit ----
def model(p):
    drift, op, og, ip, idd = p
    so, si, ro, ri = zoom_schedule(K, K, drift, op, og, ip, idd)
    return np.concatenate([ro, ri[1:]])        # offsets -12..-1 and +1..+11 (offset 0 is the cut itself: no flow)
mask = (off != 0) & (off <= 11)
target = np.median(R[tr][:, mask], 0)
fit = least_squares(lambda p: model(p) - target, x0=[0.009, 0.057, 0.69, 0.037, 0.72],
                    bounds=([0, 0, 0.3, 0, 0.3], [0.05, 0.3, 0.99, 0.3, 0.99]))
p = fit.x
names = ['drift', 'out_peak', 'out_g', 'in_peak', 'in_d']
print('fitted', dict(zip(names, np.round(p, 4))), 'train rmse', round(float(np.sqrt(np.mean(fit.fun ** 2))), 5))

# ---- 2/3. recreate held-out cuts ----
fps = study.probe(REF)[2]
def grab(f):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{f / fps:.5f}', '-i', REF, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True).stdout
    W, H = study.probe(REF)[:2]
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()

def sharp_small(img):
    W0, H0 = img.shape[1], img.shape[0]; h = int(round(H0 * study.AW / W0 / 2)) * 2
    g = cv2.cvtColor(cv2.resize(img, (study.AW, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())
train_stills = []
for ci in np.where(tr)[0][:6]:
    f = int(cuts[ci]); train_stills.append((ci, int(dirs[ci]), None, None))
best = None
cache = {}
for G in [3, 6, 10, 16]:
  for cc in [0.5, 1.0, 1.5]:
    for wd in [0.5, 0.7, 1.2]:
        err = []
        for ci, d, _, _ in train_stills:
            f = int(cuts[ci])
            if f not in cache: cache[f] = (grab(f - 13), grab(f + 3))
            A0, B0 = cache[f]
            fr = zoom_through([A0] * K, [B0] * K, direction=d, samples=7, pulse=(G, wd, cc), drift=p[0], out_peak=p[1], out_g=p[2], in_peak=p[3], in_d=p[4])
            ours = np.log(np.array([sharp_small(x) for x in fr]) / sharp_small(A0) + 1e-3)
            ref = np.log(S[ci][:2 * K] / max(S[ci][0], 1e-6) + 1e-3)
            err.append(np.mean((ours - ref)[11:16] ** 2))         # offsets -1..+3: the cut neighbourhood
        e = float(np.mean(err))
        if best is None or e < best[0]: best = (e, G, wd, cc)
print('blur pulse fit (train):', dict(gain=best[1], width=best[2], centre=best[3], log_mse=round(best[0], 3)))
PULSE = (best[1], best[2], best[3])
if os.environ.get('NOPULSE'): PULSE = (0.0, 1.0, 0.5); print('pulse disabled')
def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    C1, C2 = 6.5025, 58.5225
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5); mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 ** 2; s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 ** 2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    return float((((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))).mean())

results = []
test_idx = np.where(te)[0]
for ci in test_idx:
    f = int(cuts[ci]); d = int(dirs[ci])
    A, B = grab(f - 13), grab(f + 3)
    frames = zoom_through([A] * K, [B] * K, direction=d, pulse=PULSE, drift=p[0], out_peak=p[1], out_g=p[2], in_peak=p[3], in_d=p[4])
    pad_pre = [A] * 4
    seq = pad_pre + frames
    H, W = A.shape[:2]
    vid = os.path.join(WORK, f'ours_{f}.mp4')
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                            '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', vid], stdin=subprocess.PIPE)
    for im in seq: enc.stdin.write(im.tobytes())
    enc.stdin.close(); enc.wait()
    od = os.path.join(WORK, f'm_{f}')
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()): study.video(vid, od)
    M = np.load(os.path.join(od, 'frames.npz'))
    ours_r = (np.exp(M['zoom']) - 1)[4:4 + 2 * K] * d          # offsets -12..+11
    ours_s = M['sharp'][4:4 + 2 * K] / max(M['sharp'][3], 1e-6)  # sharpness relative to the clean still
    ref_r = R[ci][:2 * K]                                        # offsets -12..+11
    ref_sh = S[ci][:2 * K] / max(S[ci][0], 1e-6)
    m = (off[:2 * K] != 0)
    oo = off[:2 * K]
    clean_m = ((oo <= -2) | (oo >= 3))             # frames where flow is measurable (no cut-blur)
    cut_m = (oo >= -1) & (oo <= 2)
    zr_clean = float(np.corrcoef(ours_r[clean_m], ref_r[clean_m])[0, 1])
    blur_cut = float(np.mean(np.abs(np.log(ours_s[cut_m] + 1e-3) - np.log(ref_sh[cut_m] + 1e-3))))
    lo = np.percentile(R[te][:, :2 * K], 25, 0); hi = np.percentile(R[te][:, :2 * K], 75, 0)
    inband = float(np.mean(((ours_r >= lo) & (ours_r <= hi))[m]))
    # SSIM of our frames against the real reference frames at the same offsets
    ss = [ssim(frames[i], grab(f - K + i)) for i in (0, 6, 10, 11, 12, 13, 17, 23)]
    rr = float(np.corrcoef(ours_r[m], ref_r[m])[0, 1])
    rs = float(np.corrcoef(np.log(ours_s[m] + 1e-3), np.log(ref_sh[m] + 1e-3))[0, 1])
    near = slice(K - 4, K + 4)
    blur_err = float(np.mean(np.abs(np.log(ours_s[near] + 1e-3) - np.log(ref_sh[near] + 1e-3))))
    results.append(dict(cut_t=round(f / fps, 3), direction=d, zoom_r_clean=round(zr_clean, 3), blur_logerr_cut4=round(blur_cut, 2), zoom_r=round(rr, 3), zoom_rmse=round(float(np.sqrt(np.mean((ours_r - ref_r)[m] ** 2))), 4),
                        peak_ref=round(float(ref_r[K - 1]), 4), peak_ours=round(float(ours_r[K - 1]), 4), in_iqr=round(inband, 2),
                        blur_r=round(rs, 3), blur_logerr_near_cut=round(blur_err, 2), ssim=[round(x, 3) for x in ss],
                        ours_rate=[round(float(x), 4) for x in ours_r], ref_rate=[round(float(x), 4) for x in ref_r],
                        ours_sharp=[round(float(x), 3) for x in ours_s], ref_sharp=[round(float(x), 3) for x in ref_sh]))
    print(results[-1]['cut_t'], 'dir', d, 'zoom r', results[-1]['zoom_r'], 'rmse', results[-1]['zoom_rmse'], 'in IQR', results[-1]['in_iqr'],
          'blur r', results[-1]['blur_r'], 'ssim', results[-1]['ssim'])
summ = dict(fit=dict(zip(names, [float(x) for x in p])), pulse=list(PULSE), n_train=int(tr.sum()), n_test=int(te.sum()),
            median_zoom_r=float(np.median([r['zoom_r'] for r in results])), median_in_iqr=float(np.median([r['in_iqr'] for r in results])),
            median_blur_r=float(np.median([r['blur_r'] for r in results])), results=results)
json.dump(summ, open(os.path.join(WORK, 'zoom_test_nopulse.json' if os.environ.get('NOPULSE') else 'zoom_test.json'), 'w'), indent=1)
summ['median_zoom_r_clean'] = float(np.median([r['zoom_r_clean'] for r in results])); summ['median_blur_logerr_cut4'] = float(np.median([r['blur_logerr_cut4'] for r in results]))
print('CLEAN-FRAME zoom r', summ['median_zoom_r_clean'], '| blur log-err on the 4 cut frames', summ['median_blur_logerr_cut4'])
summ['median_blur_logerr'] = float(np.median([r['blur_logerr_near_cut'] for r in results]))
print('MEDIAN zoom r', summ['median_zoom_r'], 'blur log-err near cut', summ['median_blur_logerr'], 'in-IQR', summ['median_in_iqr'], 'blur r', summ['median_blur_r'])

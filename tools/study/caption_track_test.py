"""Does r09's caption block follow the subject or the camera? Reference = OCR box centre of the opener line per frame.
Candidates computed on the clean plate: subject LK (ROI on the figure), background LK (outside the figure), none."""
import json, sys, numpy as np, cv2, subprocess
sys.path.insert(0, '/home/claude/cutkit'); from cutkit.kinetic import SubjectTracker
D = json.load(open('/home/claude/refs/out/r09/typo_full.json')); W0, H0, fps = D['W'], D['H'], D['fps']; f0 = int(round(4.6 * fps))
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', '/tmp/r09k/plate.mp4', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, 540, 960, 3)
segs = {'I NEVER': (127, 161), 'AND AS': (186, 215), 'I AM NOT': (244, 262)}
ref = {}
for r in D['rows']:
    for txt, (a, b) in segs.items():
        if r['text'].replace(' ', '') == txt.replace(' ', '') and a <= r['f'] < b:
            ref.setdefault(txt, {})[r['f']] = ((r['x0'] + r['x1']) / 2 / W0, (r['y0'] + r['y1']) / 2 / H0)
def run(tracker_roi, invert=False):
    out = {}
    for txt, (a, b) in segs.items():
        tr = SubjectTracker(roi=tracker_roi); path = {}
        for f in range(a, b):
            k = f - f0
            if not 0 <= k < len(F): continue
            fr = F[k]
            if invert:                     # background: mask out the figure (centre column)
                fr = fr.copy(); fr[:, int(0.42 * 960):int(0.82 * 960)] = 0
            off = tr.step(fr, cut=(f == a)); path[f] = (off[0] / 960, off[1] / 540)
        out[txt] = path
    return out
cands = {'subject (figure ROI)': run((0.45, 0.05, 0.8, 0.95)), 'background (sky/mountains)': run((0.0, 0.0, 1.0, 0.7), invert=True)}
res = {}
for name, C in cands.items():
    dy_r, dy_c, dx_r, dx_c, rms = [], [], [], [], []
    for txt in segs:
        fs = sorted(f for f in ref.get(txt, {}) if f in C[txt])
        if len(fs) < 5: continue
        R = np.array([ref[txt][f] for f in fs]); Q = np.array([C[txt][f] for f in fs])
        R = R - R[0]; Q = Q - Q[0]
        rms.append(np.sqrt(np.mean((R - Q) ** 2, 0)) * [1920 * 16 / 9 / 16 * 9 / 9 * 0 + W0, H0])   # px in source frame
        dy_r += list(R[:, 1]); dy_c += list(Q[:, 1]); dx_r += list(R[:, 0]); dx_c += list(Q[:, 0])
    cy = np.corrcoef(dy_r, dy_c)[0, 1]; cx = np.corrcoef(dx_r, dx_c)[0, 1]
    still = np.sqrt(np.mean(np.array(dy_r) ** 2)) * H0
    res[name] = dict(corr_y=round(cy, 3), corr_x=round(cx, 3), rms_px=[[round(v, 1) for v in r] for r in rms])
    print(f'{name:28s} corr(y) {cy:+.3f}  corr(x) {cx:+.3f}  rms px per phrase (x,y) {res[name]["rms_px"]}')
print('reference drift if captions were static: y rms', round(float(still), 1), 'px; n frames', len(dy_r))
json.dump(dict(ref={k: {str(f): v for f, v in d.items()} for k, d in ref.items()}, res=res), open('/tmp/r09k/track_test.json', 'w'))

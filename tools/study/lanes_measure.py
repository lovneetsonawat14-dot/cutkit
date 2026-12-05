"""Measure each lane from its member footage -> cutkit/lanes/<lane>.yaml 'measured' block (the 'authored' block is kept).
palette: k-means (k=7) in CIELAB over frames sampled at 1 fps, 96x54, weights = share of pixels.
text_palette: the colour of the glyphs themselves - for each OCR box (<= 40 per lane) the crop is split in 2 colours (k-means,
Lab) and the minority cluster is the ink; client title cards (prestige lane) are added the same way. Clustered k<=5.
pacing / loudness: from refs corpus.json.
usage: lanes_measure.py REFS_DIR CORPUS_JSON CLIENT_SRC_DIR"""
import sys, os, json, subprocess, numpy as np, cv2, yaml
REFS, CORPUS, CLIENT = sys.argv[1:4]
LANES = {
    'prestige_scifi': dict(refs=['r13', 'r14'], client=['crt', 'pct', 'acc', 'gp'],
                           client_text=[('crt', 134.0, (0.28, 0.48, 0.44, 0.06)), ('crt', 138.4, (0.25, 0.48, 0.5, 0.06)), ('crt', 153.5, (0.12, 0.35, 0.76, 0.35)),
                                        ('pct', 126.5, (0.15, 0.55, 0.7, 0.25)), ('pct', 130.5, (0.15, 0.2, 0.75, 0.35))]),
    'hype_music': dict(refs=['r02', 'r05', 'r09', 'r12']),
    'pop_culture_story': dict(refs=['r01', 'r03', 'r06', 'r07']),
    'motion_explainer': dict(refs=['r04', 'r08', 'r10', 'r11']),
}
C = {c['id']: c for c in json.load(open(CORPUS))}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'cutkit', 'lanes')


def frames(path, fps=1.0, maxn=120):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'fps={fps},scale=96:54', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, 54, 96, 3)
    return F[np.linspace(0, len(F) - 1, min(maxn, len(F))).astype(int)] if len(F) else F


def kmeans_lab(px_bgr, k):
    lab = cv2.cvtColor(px_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    k = min(k, len(lab))
    _, lbl, cen = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5), 4, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    rgb = cv2.cvtColor(cen.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2BGR).reshape(-1, 3)[:, ::-1]
    o = np.argsort(-w)
    return [dict(rgb=[int(v) for v in rgb[i]], share=round(float(w[i]), 3)) for i in o]


for lane, spec in LANES.items():
    px = []
    for r in spec['refs']: px.append(frames(os.path.join(REFS, 'src', f'{r}.mp4')).reshape(-1, 3))
    for c in spec.get('client', []): px.append(frames(os.path.join(CLIENT, f'{c}.mp4'), 0.5).reshape(-1, 3))
    px = np.concatenate(px); px = px[np.random.default_rng(0).choice(len(px), min(len(px), 200000), replace=False)]
    pal = kmeans_lab(px, 7)
    tx = []
    boxes = []
    for r in spec['refs']:
        p = os.path.join(REFS, 'out', r, 'text.json')
        if not os.path.exists(p): continue
        T = json.load(open(p)); rows = [x for x in (T if isinstance(T, list) else T.get('rows', [])) if float(x['conf']) >= 0.85 and x['h'] >= 0.03]
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(len(rows), 12)).astype(int)] if rows else []
        boxes += [(os.path.join(REFS, 'src', f'{r}.mp4'), x['t'] + 0.1, (x['x'], x['y'], x['w'], x['h'])) for x in rows]
    for c, t, b in spec.get('client_text', []): boxes.append((os.path.join(CLIENT, f'{c}.mp4'), t, b))
    for path, t, (x, y, w, h) in boxes:
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', path, '-frames:v', '1', '-vf', 'scale=640:-2', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
        if not raw: continue
        Hh = len(raw) // (640 * 3); im = np.frombuffer(raw[:640 * Hh * 3], np.uint8).reshape(Hh, 640, 3)
        crop = im[int(y * Hh):int((y + h) * Hh) + 1, int(x * 640):int((x + w) * 640) + 1]
        if crop.size < 60: continue
        two = kmeans_lab(crop.reshape(-1, 3), 2)
        ink = min(two, key=lambda d: d['share'])
        tx.append(ink['rgb'][::-1])
    tpal = kmeans_lab(np.array(tx, np.uint8), min(5, len(tx))) if len(tx) >= 3 else []
    cps = [C[r]['cuts_per_s'] for r in spec['refs']]; lufs = [C[r]['lufs'] for r in spec['refs']]
    measured = dict(members=spec['refs'] + [f'client:{c}' for c in spec.get('client', [])], palette=pal, text_palette=tpal,
                    cuts_per_s=dict(min=min(cps), median=float(np.median(cps)), max=max(cps)), lufs=dict(min=min(lufs), max=max(lufs)))
    path = os.path.join(OUT, f'{lane}.yaml')
    doc = yaml.safe_load(open(path)) if os.path.exists(path) else {}
    doc = dict(lane=lane, authored=doc.get('authored', {}), measured=measured)
    yaml.safe_dump(doc, open(path, 'w'), sort_keys=False, width=140, allow_unicode=True)
    print(lane, 'palette', [p['rgb'] for p in pal][:4], 'text', [p['rgb'] for p in tpal], 'cuts/s', measured['cuts_per_s'])

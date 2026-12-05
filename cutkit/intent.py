"""Intent & contrast gate - judges the RENDER (pixels), not the code that made it, against the job's declared lane.

    python -m cutkit.gate final.mp4 --manifest manifest.json      (runs the technical gate + this)

manifest.json (written by the job):
  {"lane": "prestige_scifi",
   "overrides": [{"rule": "ink", "value": [236, 84, 128], "why": "..."}],   rules: ink font contrast foreign_text technique pacing
   "captions": [{"t0": 0.1, "t1": 2.1, "text": "WHAT IF PAUL", "font": "Montserrat 800", "ink": [214, 200, 150]}],
   "source_text": [{"t0": 9.6, "t1": 10.5, "why": "the SINGLEPLAYER menu is the proof shot"}],
   "techniques": ["zoom-through", ...]}

Checks (FAIL unless an override with a why covers it; covered items are listed as OVERRIDDEN with their reason):
  bleed      on-screen ink of OUR captions vs the lane's inks (authored + measured from the lane's own footage): nearest
             delta-E > 20 -> accidental colour from another lane. Declared fonts must belong to the lane's type families.
  contrast   WCAG ratio between the measured glyph ink and the ground around the text (ring outside the box, median and
             worst decile): < 3.0 on the median -> FAIL (large text minimum), worst decile < 2.0 -> WARN.
  foreign    any text in the frame that is not one of our captions (game menus, HUD labels, review scores, watermarks)
             -> raw UI leak, FAIL unless the time range is declared in source_text with a why (seen in one sample only: WARN).
  technique  techniques the lane lists under 'avoid' -> FAIL; techniques from outside the lane -> WARN (borrow needs a why).
  pacing     cuts/s outside the lane's measured range x1.25 -> WARN.
Ink is measured: each OCR box is split into two colours (k-means, Lab); the ink is the colour that touches the box border
least (the ground surrounds the glyphs, the glyphs do not reach the border).
"""
import json, re, subprocess, difflib
import numpy as np, cv2
from . import lanes as L


def _frames(v, fps, w=540):
    pr = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', v], capture_output=True, text=True).stdout
    W0, H0 = map(int, pr.split('\n')[0].split(',')[:2]); h = int(round(H0 * w / W0 / 2) * 2)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', f'fps={fps},scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _lum(bgr): b = np.asarray(bgr, np.float32) / 255; return 0.0722 * b[..., 0] + 0.7152 * b[..., 1] + 0.2126 * b[..., 2]


def _cr(a, b): hi, lo = max(a, b), min(a, b); return (hi + 0.05) / (lo + 0.05)


def ink_and_ground(img, box, pad=0.35):
    x0, y0, x1, y1 = [int(v) for v in box]; H, W = img.shape[:2]
    crop = img[max(0, y0):y1, max(0, x0):x1]
    if crop.size < 60: return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    _, lbl, cen = cv2.kmeans(lab, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(crop.shape[:2]); border = np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]])
    ink_k = int(np.argmin([np.mean(border == k) for k in (0, 1)]))
    ink = np.median(crop[lbl == ink_k], 0)
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    X0, Y0, X1, Y1 = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
    ring = np.ones((Y1 - Y0, X1 - X0), bool); ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    gl = _lum(img[Y0:Y1, X0:X1][ring]) if ring.any() else _lum(crop[lbl != ink_k])
    li = float(_lum(ink[None])[0])
    return dict(ink=[int(v) for v in ink[::-1]], contrast=round(_cr(li, float(np.median(gl))), 2),
                worst=round(min(_cr(li, float(np.percentile(gl, 10))), _cr(li, float(np.percentile(gl, 90)))), 2))


def _norm(s): return re.sub(r'[^A-Z0-9]', '', s.upper())


def run(video, manifest, fps=3.0, cuts=None):
    M = json.load(open(manifest)) if isinstance(manifest, str) else manifest
    lane = M.get('lane'); spec = L.check(lane, M.get('overrides', [])); ov = M.get('overrides', [])
    inks = L.inks(lane); fonts = [f.split()[0].lower() for f in spec['authored']['type']['fonts']]
    caps = M.get('captions', []); allowed = M.get('source_text', [])
    from rapidocr_onnxruntime import RapidOCR
    eng = RapidOCR(); F = _frames(video, fps); res = dict(lane=lane, items=[])

    def item(kind, status, t, **kw): res['items'].append(dict(check=kind, status=status, t=round(t, 2), **kw))

    def overridden(rule, **match):
        for o in ov:
            if o['rule'] != rule: continue
            if 't0' in o and not (o['t0'] - 0.2 <= match.get('t', -1) <= o['t1'] + 0.2): continue
            if 'text' in o and _norm(o['text']) not in _norm(match.get('text', '')): continue
            return o['why']
        return None

    for k, f in enumerate(F):
        t = k / fps
        r, _ = eng(f)
        for box, txt, conf in r or []:
            if float(conf) < 0.6 or len(_norm(txt)) < 2: continue
            b = np.array(box); bb = (b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max())
            if (bb[3] - bb[1]) < 0.012 * f.shape[0]: continue
            live = [c for c in caps if c['t0'] - 0.15 <= t <= c['t1'] + 0.15]
            ours = max(live, key=lambda c: difflib.SequenceMatcher(None, _norm(c['text']), _norm(txt)).ratio(), default=None)
            sim = difflib.SequenceMatcher(None, _norm(ours['text']), _norm(txt)).ratio() if ours else 0
            if ours is not None and (sim >= 0.5 or _norm(txt) in _norm(ours['text'])):
                m = ink_and_ground(f, bb)
                if m is None: continue
                d = min(L.delta_e(tuple(m['ink']), c) for c in inks)
                if d > 20:
                    why = overridden('ink', t=t, text=txt)
                    item('bleed', 'OVERRIDDEN' if why else 'FAIL', t, text=txt, ink=m['ink'], delta_e=round(d, 1), why=why)
                if m['contrast'] < 3.0:
                    why = overridden('contrast', t=t, text=txt)
                    item('contrast', 'OVERRIDDEN' if why else 'FAIL', t, text=txt, ink=m['ink'], ratio=m['contrast'], why=why)
                elif m['worst'] < 2.0:
                    item('contrast', 'WARN', t, text=txt, ink=m['ink'], ratio=m['contrast'], worst=m['worst'])
            else:
                ok = [a for a in allowed if a['t0'] - 0.2 <= t <= a['t1'] + 0.2]
                why = ok[0]['why'] if ok else overridden('foreign_text', t=t, text=txt)
                item('foreign', 'OVERRIDDEN' if why else 'FAIL', t, text=txt, box=[int(v) for v in bb], why=why)
    for c in caps:
        fam = c.get('font', '').split()[0].lower() if c.get('font') else ''
        if fam and fam not in fonts:
            why = overridden('font', t=c['t0'], text=c['text'])
            item('bleed', 'OVERRIDDEN' if why else 'FAIL', c['t0'], text=c['text'], font=c['font'], lane_fonts=spec['authored']['type']['fonts'], why=why)
    for tech in M.get('techniques', []):
        if any(tech in a for a in spec['authored'].get('avoid', [])):
            why = overridden('technique', text=tech); item('technique', 'OVERRIDDEN' if why else 'FAIL', 0, text=tech, why=why)
        elif tech not in spec['authored'].get('techniques', []):
            why = overridden('technique', text=tech); item('technique', 'OVERRIDDEN' if why else 'WARN', 0, text=tech, why=why or 'outside lane - add an override with a why')
    if cuts is not None:
        dur = len(F) / fps; cps = len(cuts) / max(dur, 1e-3); r_ = spec['measured']['cuts_per_s']
        if not (r_['min'] / 1.25 <= cps <= r_['max'] * 1.25):
            why = overridden('pacing'); item('pacing', 'OVERRIDDEN' if why else 'WARN', 0, cuts_per_s=round(cps, 2), lane=r_, why=why)
    # collapse repeats (same check + text) into time ranges
    agg = {}
    for it in res['items']:
        key = (it['check'], it['status'], 'font' in it, _norm(str(it.get('text', ''))))
        if key in agg: agg[key]['t0'] = min(agg[key]['t0'], it['t']); agg[key]['t1'] = max(agg[key]['t1'], it['t']); agg[key]['n'] += 1
        else: agg[key] = dict(it, t0=it['t'], t1=it['t'], n=1)
    for a in agg.values():              # foreign text seen in a single sample is usually OCR noise on motion blur: look, don't block
        if a['check'] == 'foreign' and a['status'] == 'FAIL' and a['n'] < 2: a['status'] = 'WARN'
    res['items'] = sorted(agg.values(), key=lambda x: ({'FAIL': 0, 'OVERRIDDEN': 2, 'WARN': 1}.get(x['status'], 3), x['t0']))
    st = [i['status'] for i in res['items']]
    res['verdict'] = 'FAIL' if 'FAIL' in st else ('PASS_WITH_WARNINGS' if 'WARN' in st else 'PASS')
    return res

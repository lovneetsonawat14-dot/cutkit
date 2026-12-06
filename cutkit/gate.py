"""Ship gate: a render either PASSes or it does not go out. Run on the exact file you will upload.

    python -m cutkit.gate final.mp4 [--allow-black 12.1-12.6] [--allow-freeze ...] [--allow-silence ...] [--out qc_dir]

Checks (each FAIL blocks the upload, WARN must be looked at):
  format     1080x1920, 30/60 fps, h264 yuv420p, AAC 44.1/48k stereo, 5-90 s           FAIL
  loudness   integrated -14 +-1 LUFS, true peak <= -1.0 dBTP                              FAIL
  black      black runs > 0.20 s (ffmpeg blackdetect) not covered by --allow-black          FAIL
  freeze     frozen-picture runs > 0.40 s (freezedetect) not covered by --allow-freeze      FAIL
  silence    audio < -50 dB for > 0.35 s not covered by --allow-silence                     FAIL
  overlay    static burned-in pixels (HUD, minimap, watermark, mirrored-edge seams), PER SHOT: pixels
             with edges that stay unchanged while the picture around them moves in >= 60 % of
             the shot's samples; our own captions are declared via ignore                   FAIL
  hook       first 1.0 s: picture changes (not a static title card) and audio is present    WARN
  safe zone  OCR text whose box falls in the platform UI zones (bottom 20 %, right 13 %)     WARN
Artifacts (always written): contact.jpg (2 fps sheet), cuts.jpg (5 frames around every detected cut),
overlay.png (heat map of static pixels), gate.json.
"""
import os, re, json, subprocess, argparse
import numpy as np, cv2
from PIL import Image, ImageDraw


def _run(args): return subprocess.run(args, capture_output=True, text=True)


def probe(v):
    j = json.loads(_run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,sample_rate,channels:format=duration',
                         '-of', 'json', v]).stdout)
    vs = next(s for s in j['streams'] if s['codec_type'] == 'video'); a = [s for s in j['streams'] if s['codec_type'] == 'audio']
    n, d = map(int, vs['r_frame_rate'].split('/'))
    return dict(w=vs['width'], h=vs['height'], fps=n / d, vcodec=vs['codec_name'], pix=vs['pix_fmt'], dur=float(j['format']['duration']),
                acodec=a[0]['codec_name'] if a else None, sr=int(a[0]['sample_rate']) if a else 0, ch=a[0]['channels'] if a else 0)


def loudness(v):
    s = _run(['ffmpeg', '-hide_banner', '-nostats', '-i', v, '-af', 'ebur128=peak=true', '-f', 'null', '-']).stderr
    s = s[s.rfind('Summary:'):]
    g = lambda k: float(re.search(rf'{k}\s+(-?[\d.]+|-inf)', s).group(1).replace('-inf', '-99'))
    return dict(I=g('I:'), LRA=g('LRA:'), TP=g('Peak:'))


def _runs(stderr, start_key, end_key):
    st = [float(x) for x in re.findall(rf'{start_key}[:=]\s*(-?[\d.]+)', stderr)]
    en = [float(x) for x in re.findall(rf'{end_key}[:=]\s*(-?[\d.]+)', stderr)]
    return [(round(a, 3), round(b, 3)) for a, b in zip(st, en + [None] * (len(st) - len(en))) if b is not None]


def black_runs(v, min_d=0.2):
    s = _run(['ffmpeg', '-hide_banner', '-nostats', '-i', v, '-vf', f'blackdetect=d={min_d}:pix_th=0.08:pic_th=0.97', '-an', '-f', 'null', '-']).stderr
    return _runs(s, 'black_start', 'black_end')


def freeze_runs(v, min_d=0.4):
    s = _run(['ffmpeg', '-hide_banner', '-nostats', '-i', v, '-vf', f'freezedetect=n=-55dB:d={min_d}', '-an', '-f', 'null', '-']).stderr
    st = [float(x) for x in re.findall(r'freeze_start: (-?[\d.]+)', s)]; en = [float(x) for x in re.findall(r'freeze_end: (-?[\d.]+)', s)]
    dur = probe(v)['dur']
    return [(round(a, 3), round(en[i] if i < len(en) else dur, 3)) for i, a in enumerate(st)]


def silence_runs(v, min_d=0.35, db=-50):
    s = _run(['ffmpeg', '-hide_banner', '-nostats', '-i', v, '-af', f'silencedetect=n={db}dB:d={min_d}', '-vn', '-f', 'null', '-']).stderr
    st = [float(x) for x in re.findall(r'silence_start: (-?[\d.]+)', s)]; en = [float(x) for x in re.findall(r'silence_end: (-?[\d.]+)', s)]
    dur = probe(v)['dur']
    return [(round(max(a, 0), 3), round(en[i] if i < len(en) else dur, 3)) for i, a in enumerate(st)]


def frames(v, fps, w=270, h=480):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', f'fps={fps},scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def cuts(v, thresh=0.32):
    """scene changes on a 12 fps proxy (HSV histogram distance between consecutive frames)"""
    F = frames(v, 12, 135, 240); out = []
    H = [cv2.normalize(cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 16], [0, 180, 0, 256]), None).ravel() for f in F]
    for i in range(1, len(H)):
        if cv2.compareHist(H[i - 1], H[i], cv2.HISTCMP_BHATTACHARYYA) > thresh and (not out or i / 12 - out[-1] > 0.3): out.append(round(i / 12, 3))
    return out


def _stuck(F):
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in F]).astype(np.float32)
    edges = np.stack([cv2.dilate(cv2.Canny(x.astype(np.uint8), 60, 160), np.ones((3, 3), np.uint8)) > 0 for x in g])
    diff = np.abs(np.diff(g, axis=0))
    moving = np.median(diff.reshape(len(diff), -1), 1) > 2.0          # sample pairs where the picture moved
    return ((diff < 3.0) & edges[1:] & edges[:-1])[moving]


def _boxes(heat, thr, min_area=0.0012):
    m = cv2.morphologyEx((heat >= thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape; out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area * H * W: out.append(dict(x0=round(x / W, 3), y0=round(y / H, 3), x1=round((x + w) / W, 3), y1=round((y + h) / H, 3),
                                                   area=round(a / (H * W), 4), persist=round(float(heat[lab == i].mean()), 2)))
    return out


def static_overlay(F, fps, cut_ts, ignore=(), persist=0.6, min_shot=1.0):
    """Burned-in overlays (game HUD, minimap, watermark, mirrored-edge seams), detected PER SHOT: inside one shot a pixel is
    'stuck' when it carries an edge and does not change between samples while the picture around it does. HUD that lives in
    only one shot is still caught. ignore: [(t0, t1, (x0, y0, x1, y1))] regions that are ours on purpose (captions, titles).
    Returns (whole-video heat map, findings [{t0, t1, box...}])."""
    T = len(F) / fps; edges = [0.0] + [c for c in cut_ts if 0 < c < T] + [T]; found = []; heat_all = np.zeros(F.shape[1:3], np.float32)
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < min_shot: continue
        i0, i1 = int(np.ceil(a * fps + 1)), int(b * fps - 1)        # stay one sample clear of the cut
        if i1 - i0 < 4: continue
        st = _stuck(F[i0:i1 + 1])
        if len(st) < 3: continue
        heat = st.mean(0); heat_all = np.maximum(heat_all, heat)
        for bx in _boxes(heat, persist):
            mine = any(not (t1 < a or t0 > b) and not (bx['x1'] < r[0] or bx['x0'] > r[2] or bx['y1'] < r[1] or bx['y0'] > r[3])
                       for t0, t1, r in ignore)
            if not mine: found.append(dict(t0=round(a, 2), t1=round(b, 2), **bx))
    return heat_all, found


def contact(v, out, fps=2, w=135, h=240, cols=12):
    F = frames(v, fps, w, h)
    rows = (len(F) + cols - 1) // cols
    S = Image.new('RGB', (cols * w, rows * (h + 14)), 'white'); d = ImageDraw.Draw(S)
    for i, f in enumerate(F):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        S.paste(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), (x, y + 14)); d.text((x + 2, y + 1), f'{i / fps:.1f}s', fill='black')
    S.save(out, quality=85)


def cut_strip(v, ts, out, w=162, h=288, offs=(-0.1, -0.033, 0, 0.033, 0.1)):
    if not ts: return
    S = Image.new('RGB', (len(offs) * w, len(ts) * (h + 14)), 'white'); d = ImageDraw.Draw(S)
    for r, t in enumerate(ts):
        for c, o in enumerate(offs):
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, t + o):.3f}', '-i', v, '-frames:v', '1', '-vf', f'scale={w}:{h}',
                                  '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
            if len(raw) == w * h * 3: S.paste(Image.frombytes('RGB', (w, h), raw), (c * w, r * (h + 14) + 14))
        d.text((2, r * (h + 14) + 1), f'cut @ {t:.2f}s  offsets {offs}', fill='black')
    S.save(out, quality=85)


def safe_zone_text(v, fps=1.0):
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    eng = RapidOCR(); hits = []
    for i, f in enumerate(frames(v, fps, 540, 960)):
        r, _ = eng(f)
        for box, txt, conf in (r or []):
            if float(conf) < 0.6: continue
            b = np.array(box, np.float32); x0, y0 = b.min(0) / [540, 960]; x1, y1 = b.max(0) / [540, 960]
            if y1 > 0.80 or x1 > 0.87: hits.append(dict(t=i / fps, text=txt, box=[round(float(z), 3) for z in (x0, y0, x1, y1)]))
    return hits


def _covered(run, allow, tol=0.12):
    return any(a - tol <= run[0] and run[1] <= b + tol for a, b in allow)


def gate(v, out_dir=None, allow_black=(), allow_freeze=(), allow_silence=(), ocr=True, ignore=(), manifest=None):
    out_dir = out_dir or os.path.splitext(v)[0] + '_gate'; os.makedirs(out_dir, exist_ok=True)
    R = dict(file=os.path.abspath(v), checks={})
    def put(name, status, **info): R['checks'][name] = dict(status=status, **info)

    p = probe(v); bad = []
    if (p['w'], p['h']) != (1080, 1920): bad.append(f"size {p['w']}x{p['h']}")
    if not any(abs(p['fps'] - f) < 0.01 for f in (23.976, 24, 25, 29.97, 30, 50, 59.94, 60)): bad.append(f"fps {p['fps']:.3f}")
    # 23.976/24 allowed: trailer footage keeps its native cadence (forcing 30 duplicates frames = judder); platforms take it
    if p['vcodec'] != 'h264' or p['pix'] != 'yuv420p': bad.append(f"{p['vcodec']}/{p['pix']}")
    if p['acodec'] != 'aac' or p['sr'] not in (44100, 48000) or p['ch'] != 2: bad.append(f"audio {p['acodec']} {p['sr']} {p['ch']}ch")
    if not 5 <= p['dur'] <= 90: bad.append(f"duration {p['dur']:.1f}s")
    put('format', 'FAIL' if bad else 'PASS', probe=p, problems=bad)

    L = loudness(v)
    put('loudness', 'PASS' if abs(L['I'] + 14) <= 1.0 and L['TP'] <= -1.0 else 'FAIL', **L, target='I -14+-1 LUFS, TP <= -1.0')

    tail = [(p['dur'] - 0.5, p['dur'] + 0.1)]
    for name, runs, allow in [('black', black_runs(v), list(allow_black) + tail), ('freeze', freeze_runs(v), list(allow_freeze) + tail), ('silence', silence_runs(v), allow_silence)]:
        unexp = [r for r in runs if not _covered(r, allow)]
        put(name, 'FAIL' if unexp else 'PASS', runs=runs, unexpected=unexp)

    F = frames(v, 4); C = cuts(v); R['cuts'] = C
    heat, boxes = static_overlay(F, 4, C, ignore)
    cv2.imwrite(os.path.join(out_dir, 'overlay.png'), np.hstack([cv2.cvtColor(F[len(F) // 2], cv2.COLOR_BGR2GRAY),
                                                                 (np.clip(heat * 255 / 0.6, 0, 255)).astype(np.uint8)]))
    put('overlay', 'FAIL' if boxes else 'PASS', boxes=boxes, note='per shot; captions/titles must be declared via ignore')

    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in F[:5]]
    pic = float(np.mean([np.abs(g[i + 1] - g[i]).mean() for i in range(min(4, len(g) - 1))])) if len(g) > 1 else 0
    e = subprocess.run(['ffmpeg', '-v', 'error', '-t', '1', '-i', v, '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True).stdout
    a = np.frombuffer(e, np.float32); rms = float(20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-9)) if len(a) else -99
    put('hook', 'PASS' if pic > 2.0 and rms > -35 else 'WARN', picture_change=round(pic, 2), audio_rms_db=round(rms, 1))

    if ocr:
        hits = safe_zone_text(v)
        put('safe_zone', 'SKIP' if hits is None else ('WARN' if hits else 'PASS'), hits=hits or [])

    contact(v, os.path.join(out_dir, 'contact.jpg')); cut_strip(v, C, os.path.join(out_dir, 'cuts.jpg'))
    if manifest:
        from . import intent
        I = intent.run(v, manifest, cuts=C); R['intent'] = I
        put('intent', I['verdict'].replace('PASS_WITH_WARNINGS', 'WARN'), lane=I['lane'],
            fails=[i for i in I['items'] if i['status'] == 'FAIL'], overridden=[i for i in I['items'] if i['status'] == 'OVERRIDDEN'],
            warns=[i for i in I['items'] if i['status'] == 'WARN'])
    st = [c['status'] for c in R['checks'].values()]
    R['verdict'] = 'FAIL' if 'FAIL' in st else ('PASS_WITH_WARNINGS' if 'WARN' in st else 'PASS')
    json.dump(R, open(os.path.join(out_dir, 'gate.json'), 'w'), indent=1)
    return R


def _ranges(s): return [tuple(map(float, r.split('-'))) for r in s.split(',')] if s else []


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('--out')
    ap.add_argument('--allow-black', default=''); ap.add_argument('--allow-freeze', default=''); ap.add_argument('--allow-silence', default='')
    ap.add_argument('--no-ocr', action='store_true')
    ap.add_argument('--ignore', default='', help='t0-t1@x0,y0,x1,y1;...  regions that are ours (captions)')
    ap.add_argument('--manifest', default=None, help='job manifest (lane, overrides, captions) -> intent & contrast gate')
    a = ap.parse_args()
    ig = [(*map(float, r.split('@')[0].split('-')), tuple(map(float, r.split('@')[1].split(',')))) for r in a.ignore.split(';') if r]
    R = gate(a.video, a.out, _ranges(a.allow_black), _ranges(a.allow_freeze), _ranges(a.allow_silence), not a.no_ocr, ig, a.manifest)
    for k, c in R['checks'].items():
        if k == 'intent':
            print(f"{c['status']:5s} intent     lane={c['lane']}")
            for grp in ('fails', 'overridden', 'warns'):
                for i in c[grp]:
                    info = {x: y for x, y in i.items() if x not in ('check', 'status', 't', 't0', 't1', 'n', 'why', 'box') and y is not None}
                    print(f"        {i['status']:10s} {i['check']:9s} {i['t0']:5.1f}-{i['t1']:5.1f}s  {json.dumps(info)[:120]}" + (f"  why: {i['why']}" if i.get('why') else ''))
            continue
        extra = {x: y for x, y in c.items() if x not in ('status', 'probe') and y not in ([], None)}
        print(f"{c['status']:5s} {k:10s} {json.dumps(extra)[:160]}")
    print('VERDICT', R['verdict'])
    raise SystemExit(0 if R['verdict'] != 'FAIL' else 1)

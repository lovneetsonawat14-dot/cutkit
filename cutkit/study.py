"""Reference study: pull raw, frame-level data out of an MP4 so techniques can be measured, not described.

python -m cutkit.study video REF.mp4 OUT_DIR        per-frame picture features -> frames.npz + cuts.json
python -m cutkit.study audio REF.mp4 OUT_DIR        loudness / onsets / beats / drops -> audio.json (+ stems if present)
python -m cutkit.study ocr   REF.mp4 OUT_DIR [fps]  on-screen text boxes over time -> text.json
python -m cutkit.study join  OUT_DIR                cut<->onset alignment vs chance, event table, timeline plot

Picture features per frame (analysis at 256 px wide, native frame rate):
  luma, sat, warmth        mean luminance, saturation, (R-B) balance             -> flashes, dips to black/white, grade shifts
  diff, hist               mean abs diff and histogram distance to previous frame -> cuts (hard), dissolves (sustained mid diff)
  tx, ty, zoom, rot        global camera motion from DIS optical flow (similarity fit, RANSAC) -> pans, push-ins, zoom punches, shakes
  resid                    flow magnitude NOT explained by the camera fit      -> subject motion
  sharp                    variance of Laplacian                                -> motion blur / blur transitions
  blur_dir                 gradient energy ratio x/y                            -> directional (whip) blur
"""
import json, os, subprocess, sys
import numpy as np, cv2

AW = 256


def probe(path):
    r = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height,r_frame_rate:format=duration', '-of', 'json', path],
                                  capture_output=True, text=True).stdout)
    s = r['streams'][0]; n, d = s['r_frame_rate'].split('/')
    return int(s['width']), int(s['height']), float(n) / float(d), float(r['format']['duration'])


def frames_small(path, w=AW):
    W, H, fps, dur = probe(path)
    h = int(round(H * w / W / 2)) * 2
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'scale={w}:{h}:flags=area', '-f', 'rawvideo',
                          '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    sz = w * h * 3
    while True:
        b = p.stdout.read(sz)
        if len(b) < sz: break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def video(path, out):
    os.makedirs(out, exist_ok=True)
    W, H, fps, dur = probe(path)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    keys = ['luma', 'sat', 'warmth', 'diff', 'wdiff', 'hist', 'tx', 'ty', 'zoom', 'rot', 'resid', 'flowmag', 'sharp', 'blur_dir']
    F = {k: [] for k in keys}
    prev = prevh = None
    for fr in frames_small(path):
        h, w = fr.shape[:2]
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        F['luma'].append(g.mean() / 255); F['sat'].append(hsv[..., 1].mean() / 255)
        F['warmth'].append((fr[..., 2].astype(np.float32).mean() - fr[..., 0].astype(np.float32).mean()) / 255)
        hh = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]); cv2.normalize(hh, hh)
        lap = cv2.Laplacian(g, cv2.CV_32F); F['sharp'].append(float(lap.var()))
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        F['blur_dir'].append(float(np.log((np.mean(gx ** 2) + 1) / (np.mean(gy ** 2) + 1))))
        if prev is None:
            for k in ['diff', 'wdiff', 'hist', 'tx', 'ty', 'zoom', 'rot', 'resid', 'flowmag']: F[k].append(0.0)
        else:
            F['diff'].append(float(np.abs(g.astype(np.int16) - prev.astype(np.int16)).mean() / 255))
            F['hist'].append(float(cv2.compareHist(prevh, hh, cv2.HISTCMP_BHATTACHARYYA)))
            flow = dis.calc(prev, g, None)
            # motion-compensated difference: pull prev into the current frame along the flow (cur(x) ~ prev(x - f))
            back = dis.calc(g, prev, None)
            gy0, gx0 = np.mgrid[0:h, 0:w].astype(np.float32)
            warped = cv2.remap(prev, gx0 + back[..., 0], gy0 + back[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            F['wdiff'].append(float(np.abs(g.astype(np.int16) - warped.astype(np.int16)).mean() / 255))
            ys, xs = np.mgrid[4:h - 4:8, 4:w - 4:8]
            p0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
            d = flow[ys.ravel(), xs.ravel()]
            p1 = p0 + d
            M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
            sc = w / AW
            if M is None:
                F['tx'].append(0.0); F['ty'].append(0.0); F['zoom'].append(0.0); F['rot'].append(0.0)
                F['resid'].append(float(np.linalg.norm(d, axis=1).mean()));
            else:
                s = float(np.hypot(M[0, 0], M[1, 0]))
                # translation of the frame centre, in fractions of frame width per frame
                c = np.array([w / 2, h / 2]); cc = M[:, :2] @ c + M[:, 2] - c
                F['tx'].append(float(cc[0] / w)); F['ty'].append(float(cc[1] / w))
                F['zoom'].append(float(np.log(s))); F['rot'].append(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
                pred = p0 @ M[:, :2].T + M[:, 2]
                F['resid'].append(float(np.linalg.norm(p1 - pred, axis=1).mean() / w))
            F['flowmag'].append(float(np.linalg.norm(d, axis=1).mean() / w))
        prev, prevh = g, hh
    A = {k: np.array(v, np.float32) for k, v in F.items()}
    n = len(A['luma']); t = np.arange(n) / fps
    cuts = detect_cuts(A, fps)
    np.savez_compressed(os.path.join(out, 'frames.npz'), t=t, fps=fps, **A)
    shots = np.diff([0.0] + [c['t'] for c in cuts if c['kind'] == 'cut'] + [n / fps])
    summary = dict(path=os.path.basename(path), w=W, h=H, fps=fps, dur=dur, frames=n,
                   cuts=len([c for c in cuts if c['kind'] == 'cut']), flashes=len([c for c in cuts if c['kind'] == 'flash']),
                   shot_median=float(np.median(shots)) if len(shots) else None, shot_p10=float(np.percentile(shots, 10)) if len(shots) else None,
                   shot_p90=float(np.percentile(shots, 90)) if len(shots) else None)
    json.dump(dict(summary=summary, events=cuts), open(os.path.join(out, 'cuts.json'), 'w'), indent=1)
    print(json.dumps(summary))


def detect_cuts(A, fps):
    """hard cuts: frame-to-frame jump in both pixel diff and histogram distance that stands out from its neighbours.
    flashes: luma spike/dip of >0.25 lasting <= 6 frames. Each event gets frame index, time and the zoom/flow around it."""
    d, wd, hsd, L = A['diff'], A['wdiff'], A['hist'], A['luma']
    n = len(d); ev = []
    for i in range(1, n):
        nb = [wd[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 < j < n]
        ratio = wd[i] / (max(nb) + 0.004) if nb else 0
        if wd[i] > 0.05 and ratio > 2.2 and (hsd[i] > 0.18 or wd[i] > 0.12):
            ev.append(dict(kind='cut', f=i, t=round(i / fps, 4), wdiff=round(float(wd[i]), 3), ratio=round(float(ratio), 1), hist=round(float(hsd[i]), 3)))
    for i in range(1, n - 1):
        base = np.median(L[max(0, i - 12):max(1, i - 3)])
        if abs(L[i] - base) > 0.25 and (i == 0 or abs(L[i - 1] - base) <= 0.25):
            j = i
            while j < n and abs(L[j] - base) > 0.2 and j - i < 8: j += 1
            if j - i <= 6: ev.append(dict(kind='flash', f=i, t=round(i / fps, 4), frames=j - i, dir='white' if L[i] > base else 'black'))
    return sorted(ev, key=lambda e: e['f'])


def audio(path, out, stems_dir=None):
    import librosa, pyloudnorm as pyln
    os.makedirs(out, exist_ok=True)
    wav = os.path.join(out, 'audio.wav')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', path, '-vn', '-ac', '2', '-ar', '44100', wav], check=True)
    import soundfile as sf
    x, sr = sf.read(wav); mono = x.mean(1)
    meter = pyln.Meter(sr)
    I = meter.integrated_loudness(x)
    win, hop = int(0.4 * sr), int(0.1 * sr)
    mom = []
    for i in range(0, len(x) - win, hop):
        seg = x[i:i + win]
        p = np.mean(seg[:, 0] ** 2 + seg[:, 1] ** 2) / 2
        mom.append(10 * np.log10(p + 1e-12) - 0.691)
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050)
    oenv = librosa.onset.onset_strength(y=y, sr=22050)
    on = librosa.onset.onset_detect(onset_envelope=oenv, sr=22050, units='time', backtrack=False)
    tempo, bt = librosa.beat.beat_track(onset_envelope=oenv, sr=22050)
    beats = librosa.frames_to_time(bt, sr=22050)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    fr = librosa.fft_frequencies(sr=22050, n_fft=2048)
    sub = 10 * np.log10(S[fr < 120].sum(0) ** 2 + 1e-9); tot = 10 * np.log10(S.sum(0) ** 2 + 1e-9)
    ts = librosa.frames_to_time(np.arange(S.shape[1]), sr=22050, hop_length=512)
    oe_t = librosa.frames_to_time(np.arange(len(oenv)), sr=22050)
    strong = sorted(zip(oenv[librosa.time_to_frames(on, sr=22050)].tolist(), on.tolist()), reverse=True)
    # drops: momentary loudness falling >= 12 dB below the preceding 2 s median, then recovering
    mom = np.array(mom); mt = np.arange(len(mom)) * 0.1 + 0.2
    drops = []
    for i in range(20, len(mom)):
        base = np.median(mom[i - 20:i])
        if mom[i] < base - 12 and (not drops or mt[i] - drops[-1]['end'] > 0.3):
            j = i
            while j < len(mom) and mom[j] < base - 8: j += 1
            drops.append(dict(start=round(float(mt[i]), 2), end=round(float(mt[min(j, len(mt) - 1)]), 2), depth_db=round(float(base - mom[i:j + 1].min()), 1)))
    res = dict(integrated_lufs=round(float(I), 2), peak_dbfs=round(float(20 * np.log10(np.abs(x).max() + 1e-9)), 2),
               lra_proxy=round(float(np.percentile(mom[mom > -70], 95) - np.percentile(mom[mom > -70], 10)), 1) if (mom > -70).any() else None,
               tempo=float(np.atleast_1d(tempo)[0]), beats=[round(float(b), 3) for b in beats], onsets=[round(float(o), 3) for o in on],
               strong_onsets=[(round(t, 3), round(s, 2)) for s, t in strong[:40]], drops=drops,
               momentary=[round(float(m), 1) for m in mom], sub_ratio=[round(float(a - b), 1) for a, b in zip(sub[::4], tot[::4])],
               sub_t=[round(float(t), 3) for t in ts[::4]], onset_env=[round(float(v), 2) for v in oenv[::2]], onset_env_t=[round(float(v), 3) for v in oe_t[::2]])
    if stems_dir:
        for name in ['vocals', 'instrumental']:
            p = [f for f in os.listdir(stems_dir) if name.lower() in f.lower()] if os.path.isdir(stems_dir) else []
            if not p: continue
            s, ssr = sf.read(os.path.join(stems_dir, p[0])); s = s.mean(1) if s.ndim > 1 else s
            hop = int(0.1 * ssr)
            res[f'{name}_rms'] = [round(float(20 * np.log10(np.sqrt(np.mean(s[i:i + hop] ** 2)) + 1e-9)), 1) for i in range(0, len(s) - hop, hop)]
    json.dump(res, open(os.path.join(out, 'audio.json'), 'w'))
    print(json.dumps({k: res[k] for k in ['integrated_lufs', 'peak_dbfs', 'lra_proxy', 'tempo']}), len(on), 'onsets', len(drops), 'drops')


def ocr(path, out, fps_s=4.0):
    from rapidocr_onnxruntime import RapidOCR
    eng = RapidOCR()
    W, H, fps, dur = probe(path)
    w = 640; h = int(round(H * w / W / 2)) * 2
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'fps={fps_s},scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    sz = w * h * 3; k = 0; rows = []
    while True:
        b = p.stdout.read(sz)
        if len(b) < sz: break
        img = np.frombuffer(b, np.uint8).reshape(h, w, 3)
        r, _ = eng(img)
        for box, txt, conf in (r or []):
            conf = float(conf)
            if conf < 0.6: continue
            bx = np.array(box, np.float32)
            x0, y0 = bx.min(0); x1, y1 = bx.max(0)
            crop = img[int(y0):int(y1), int(x0):int(x1)]
            col = None
            if crop.size:
                px = crop.reshape(-1, 3).astype(np.float32); lum = px.mean(1)
                fg = px[lum >= np.percentile(lum, 85)] if np.median(lum) < 128 else px[lum <= np.percentile(lum, 15)]
                col = [int(c) for c in fg.mean(0)[::-1]]
            rows.append(dict(t=round(k / fps_s, 3), text=txt, conf=round(float(conf), 2), x=round(float(x0 / w), 3), y=round(float(y0 / h), 3),
                             w=round(float((x1 - x0) / w), 3), h=round(float((y1 - y0) / h), 3), rgb=col))
        k += 1
    p.wait()
    json.dump(dict(fps=fps_s, aspect=[W, H], rows=rows), open(os.path.join(out, 'text.json'), 'w'))
    print(len(rows), 'text boxes over', k, 'samples')


def join(out):
    """cut <-> onset alignment vs a shuffled null; text appearance cadence; per-event table."""
    C = json.load(open(os.path.join(out, 'cuts.json'))); A = json.load(open(os.path.join(out, 'audio.json')))
    fps = C['summary']['fps']; dur = C['summary']['dur']
    cuts = np.array([e['t'] for e in C['events'] if e['kind'] == 'cut'])
    on = np.array(A['onsets']); beats = np.array(A['beats'])
    strong = np.array(sorted(t for t, s in A['strong_onsets'][:max(8, len(cuts))]))
    def nearest(ts, ref):
        if not len(ts) or not len(ref): return np.array([])
        idx = np.clip(np.searchsorted(ref, ts), 1, len(ref) - 1)
        return np.where(np.abs(ts - ref[idx - 1]) < np.abs(ts - ref[idx]), ts - ref[idx - 1], ts - ref[idx])
    rng = np.random.default_rng(0)
    res = {}
    for name, ref in [('onset', on), ('beat', beats), ('strong_onset', strong)]:
        off = nearest(cuts, ref)
        if not len(off): continue
        tol = 1.5 / fps
        hit = float(np.mean(np.abs(off) <= tol))
        null = [float(np.mean(np.abs(nearest(np.sort(rng.uniform(0.2, dur - 0.2, len(cuts))), ref)) <= tol)) for _ in range(500)]
        res[name] = dict(n=len(off), within_1_5_frames=round(hit, 2), chance=round(float(np.mean(null)), 2),
                         p_value=round(float(np.mean(np.array(null) >= hit)), 3), median_offset_ms=round(float(np.median(off) * 1000), 1),
                         offsets_ms=[round(float(o * 1000), 1) for o in off])
    T = None
    tp = os.path.join(out, 'text.json')
    if os.path.exists(tp):
        rows = json.load(open(tp))['rows']
        ts = sorted({r['t'] for r in rows})
        words = {}
        for r in rows: words.setdefault(r['t'], []).append(r['text'])
        T = dict(samples_with_text=len(ts), first_text_t=ts[0] if ts else None,
                 mean_box_h=round(float(np.mean([r['h'] for r in rows])), 3) if rows else None,
                 y_positions=np.histogram([r['y'] for r in rows], bins=5, range=(0, 1))[0].tolist() if rows else None)
    json.dump(dict(align=res, text=T), open(os.path.join(out, 'join.json'), 'w'), indent=1)
    for k, v in res.items():
        print(f"cuts vs {k:12s}: {v['within_1_5_frames']:.0%} within 1.5 fr (chance {v['chance']:.0%}, p={v['p_value']}) median {v['median_offset_ms']} ms")
    if T: print('text', T)


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'video': video(sys.argv[2], sys.argv[3])
    elif m == 'audio': audio(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif m == 'ocr': ocr(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 4.0)
    elif m == 'join': join(sys.argv[2])

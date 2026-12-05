"""Content tagger for the cutkit asset vault - runs in Google Colab (GPU), where Drive and the model hubs are reachable.
It reads each catalogued file by Drive ID, looks at / listens to it, and writes compact results back to Drive:
  MyDrive/cutkit_vault/out/<kind>_<chunk>.jsonl.gz   one JSON per file: handle, labels [[family, phrase, score] x5], metrics
  MyDrive/cutkit_vault/out/<kind>_<chunk>.npy        int8 embeddings, unit-norm x127 (rows in the same order)
  MyDrive/cutkit_vault/out/vocab_<kind>.json/.npy    the descriptor phrases and their text embeddings
Resumable: chunks already on Drive are skipped. Models: LAION CLAP (laion/larger_clap_general) for audio,
OpenAI CLIP ViT-L/14 for video frames, images, font specimens and LUT-graded test charts.
"""
import os, io, json, gzip, time, math, subprocess, tempfile, threading, queue, traceback
import numpy as np

OUT = '/content/drive/MyDrive/cutkit_vault/out'
CHUNK = 500
MAX_MB = {'video': 400, 'music': 120, 'sfx': 60, 'image': 40, 'font': 30, 'lut': 10, 'archive': 300}


# ------------------------------------------------------------------ Drive
def drive_service():
    from google.colab import auth
    from googleapiclient.discovery import build
    auth.authenticate_user()
    return build('drive', 'v3', cache_discovery=False)


_LOCAL = threading.local()
def _session():
    """one requests.Session per thread: the googleapiclient/httplib2 client is NOT thread-safe - sharing it across the
    download threads corrupted memory and killed the kernel (malloc(): unsorted double linked list corrupted)"""
    if not hasattr(_LOCAL, 's'):
        import requests; _LOCAL.s = requests.Session()
    return _LOCAL.s


def fetch(svc, fid, dst, url=None):
    """svc kept for the call signature; downloads go through plain HTTPS with the Colab sign-in token"""
    url = url or media_url(fid)
    for attempt in range(2):
        try:
            with _session().get(url, headers={'Authorization': f'Bearer {drive_token(force=attempt > 0)}'}, stream=True, timeout=(20, 120)) as r:
                if r.status_code == 401 and attempt == 0: continue                 # token expired: refresh once
                if r.status_code != 200: raise RuntimeError(f'HTTP {r.status_code}: {r.text[:100]}')
                with open(dst, 'wb') as fh:
                    for b in r.iter_content(8 * 1024 * 1024): fh.write(b)
            return dst
        except Exception:
            if os.path.exists(dst): os.remove(dst)          # never leave half files on the Colab disk
            if attempt == 1: raise
    raise RuntimeError('unauthorised')


_TOK = dict(t=None, at=0); _TOK_LOCK = threading.Lock()
def drive_token(force=False):
    """bearer token of the Colab sign-in, refreshed every 30 min (tokens live 60)"""
    with _TOK_LOCK:
        if force or _TOK['t'] is None or time.time() - _TOK['at'] > 1800:
            import google.auth, google.auth.transport.requests
            cr, _ = google.auth.default(); cr.refresh(google.auth.transport.requests.Request())
            _TOK.update(t=cr.token, at=time.time())
        return _TOK['t']


def media_url(fid): return f'https://www.googleapis.com/drive/v3/files/{fid}?alt=media&supportsAllDrives=true'


# ------------------------------------------------------------------ models
class Models:
    def __init__(self, dev=None):
        import torch
        dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
        if dev == 'cpu': print('WARNING: no GPU - Runtime > Change runtime type > T4 GPU (CPU works but is ~20x slower)')
        from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor
        self.torch, self.dev = torch, dev
        self.clap = ClapModel.from_pretrained('laion/larger_clap_general').to(dev).eval()
        self.clap_p = ClapProcessor.from_pretrained('laion/larger_clap_general')
        self.dt = torch.float16 if dev == 'cuda' else torch.float32
        self.clip = CLIPModel.from_pretrained('openai/clip-vit-large-patch14', torch_dtype=self.dt).to(dev).eval()
        self.clip_p = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')

    def _n(self, x):
        if not hasattr(x, 'norm'):   # newer transformers return an output object instead of the projected tensor
            x = next(getattr(x, a) for a in ('text_embeds', 'image_embeds', 'audio_embeds', 'pooler_output') if getattr(x, a, None) is not None)
        x = x.float(); return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy()

    def clap_text(self, phrases):
        with self.torch.no_grad():
            t = self.clap_p(text=phrases, return_tensors='pt', padding=True).to(self.dev)
            return self._n(self.clap.get_text_features(**t))

    def clap_audio(self, waves):   # list of 48 kHz mono float arrays
        with self.torch.no_grad():
            try: a = self.clap_p(audio=waves, sampling_rate=48000, return_tensors='pt', padding=True)
            except TypeError: a = self.clap_p(audios=waves, sampling_rate=48000, return_tensors='pt', padding=True)
            a = a.to(self.dev)
            return self._n(self.clap.get_audio_features(**a))

    def clip_text(self, phrases):
        with self.torch.no_grad():
            t = self.clip_p(text=phrases, return_tensors='pt', padding=True).to(self.dev)
            return self._n(self.clip.get_text_features(**t))

    def clip_image(self, imgs):    # list of PIL images
        with self.torch.no_grad():
            p = self.clip_p(images=imgs, return_tensors='pt').to(self.dev)
            return self._n(self.clip.get_image_features(pixel_values=p['pixel_values'].to(self.dt)))


def vocab_matrix(models, kind, vocab):
    fam, phr = [], []
    for f, ps in vocab.items():
        for p in ps: fam.append(f); phr.append(p)
    E = models.clap_text(phr) if kind in ('sfx', 'music') else models.clip_text(phr)
    return fam, phr, E


def top_labels(e, fam, phr, E, k=5):
    s = E @ e; o = np.argsort(-s)[:k]
    return [[fam[i], phr[i], round(float(s[i]), 4)] for i in o]


# ------------------------------------------------------------------ per-kind measurement
def audio_metrics(path, music=False):
    import librosa, pyloudnorm as pyln
    y, sr = librosa.load(path, sr=48000, mono=True, duration=90 if music else 30)
    m = dict(dur=round(float(librosa.get_duration(path=path)), 2))
    if len(y) < 2400: return None, m
    if len(y) > sr * 0.4: m['lufs'] = round(float(pyln.Meter(sr).integrated_loudness(y)), 1)
    env = librosa.feature.rms(y=y, frame_length=2048, hop_length=480)[0]; t = np.arange(len(env)) * 0.01
    pk = int(np.argmax(env)); m['peak_t'] = round(float(t[pk]), 2)
    edb = 20 * np.log10(env + 1e-9); above = np.where(edb > edb[pk] - 40)[0]
    m['tail'] = round(float(t[above[-1]] - t[pk]), 2) if len(above) else 0.0           # how long it rings after the peak
    m['attack'] = round(float(t[pk] - t[above[0]]), 2) if len(above) else 0.0         # long attack = riser, short = hit
    c = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))); m['centroid'] = int(c)
    m['sub'] = round(float(np.mean(np.abs(librosa.stft(y, n_fft=4096))[:int(120 / sr * 4096)]) / (np.mean(np.abs(librosa.stft(y, n_fft=4096))) + 1e-9)), 2)
    if music:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr); m['bpm'] = round(float(np.atleast_1d(tempo)[0]), 1)
    seg = y[:sr * 10] if not music else y[int(len(y) * 0.3):int(len(y) * 0.3) + sr * 10]   # CLAP looks at 10 s
    return seg.astype(np.float32), m


def video_frames(path, n=3, headers=None):
    """path can be a local file or the Drive media URL (+ auth header): ffmpeg then reads only the byte ranges it needs
    (index + 3 keyframes), not the whole file"""
    from PIL import Image
    H = ['-headers', headers] if headers else []
    pr = json.loads(subprocess.run(['ffprobe', '-v', 'error'] + H + ['-show_entries', 'format=duration:stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate',
                                    '-of', 'json', path], capture_output=True, text=True, timeout=180).stdout or '{}')
    v = [s for s in pr.get('streams', []) if s.get('codec_type') == 'video']
    if not v: return [], {}
    v = v[0]; dur = float(pr.get('format', {}).get('duration') or 0); w, h = v.get('width', 0), v.get('height', 0)
    pf = v.get('pix_fmt', ''); alpha = int(('yuva' in pf) or ('rgba' in pf) or ('argb' in pf) or v.get('codec_name') in ('png', 'qtrle') and 'a' in pf)
    m = dict(dur=round(dur, 2), wh=f'{w}x{h}', fps=v.get('r_frame_rate'), codec=v.get('codec_name'), alpha=alpha)
    frames = []
    for k in range(n):
        t = dur * (k + 1) / (n + 1) if dur > 0 else 0
        raw = subprocess.run(['ffmpeg', '-v', 'error'] + H + ['-ss', f'{t:.2f}', '-i', path, '-frames:v', '1', '-vf', 'scale=320:-2', '-f', 'image2pipe', '-vcodec', 'png', '-'],
                             capture_output=True, timeout=180).stdout
        if raw: frames.append(Image.open(io.BytesIO(raw)).convert('RGB'))
    if frames:
        a = np.stack([np.asarray(f.resize((160, 90)), np.float32) for f in frames]) / 255
        lum = a.mean(-1); m['luma'] = round(float(lum.mean()), 3); m['black_bg'] = round(float((lum < 0.06).mean()), 2)   # screen-blend candidate
        g = (a[..., 1] > 0.45) & (a[..., 1] > a[..., 0] * 1.4) & (a[..., 1] > a[..., 2] * 1.4); m['green'] = round(float(g.mean()), 2)
        m['portrait'] = int(h > w)
    return frames, m


def font_specimen(path):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(path, 72); im = Image.new('RGB', (900, 300), 'white'); d = ImageDraw.Draw(im)
    d.text((20, 20), 'DUNE AWAKENING', font=f, fill='black'); d.text((20, 150), 'Hamburgefonstiv 0123', font=f, fill='black')
    b = f.getbbox('H'); cap = b[3] - b[1]
    m = dict(width_ratio=round(f.getlength('HAMBURGEFONSTIV') / max(1, cap) / 15, 3))
    ink = 1 - np.asarray(im.convert('L'), np.float32) / 255; m['ink'] = round(float(ink.mean()), 3)
    tofu = f.getmask('Ag').getbbox() is None; m['broken'] = int(tofu)
    return im, m


_CHART = None
def lut_chart():
    global _CHART
    if _CHART is None:   # hue x lightness sweep + a grey ramp + skin patches: enough to read what a grade does
        h = np.linspace(0, 1, 64, endpoint=False); l = np.linspace(0.08, 0.92, 24)
        import colorsys
        top = np.array([[colorsys.hls_to_rgb(hh, ll, 0.55) for hh in h] for ll in l], np.float32)
        ramp = np.repeat(np.linspace(0, 1, 64)[None, :, None], 8, 0).repeat(3, 2)
        skin = np.repeat(np.repeat(np.array([[[0.96, 0.80, 0.69], [0.87, 0.67, 0.53], [0.55, 0.38, 0.26], [0.36, 0.24, 0.16]]], np.float32), 16, 1), 8, 0)
        _CHART = np.concatenate([top, ramp.astype(np.float32), skin], 0)
    return _CHART


def apply_cube(path, img):
    size, rows, dmin, dmax = None, [], np.zeros(3), np.ones(3)
    for line in open(path, errors='ignore'):
        s = line.strip().split()
        if not s or s[0].startswith('#'): continue
        if s[0] == 'LUT_3D_SIZE': size = int(s[1]); continue
        if s[0] == 'DOMAIN_MIN': dmin = np.array(list(map(float, s[1:4]))); continue
        if s[0] == 'DOMAIN_MAX': dmax = np.array(list(map(float, s[1:4]))); continue
        if len(s) == 3:
            try: rows.append(list(map(float, s)))
            except ValueError: pass
    if not size or len(rows) != size ** 3: return None
    L = np.array(rows, np.float32).reshape(size, size, size, 3)        # index [b][g][r]
    x = np.clip((img - dmin) / (dmax - dmin), 0, 1) * (size - 1); i = np.round(x).astype(int)
    return np.clip(L[i[..., 2], i[..., 1], i[..., 0]], 0, 1)


def lut_metrics(path):
    from PIL import Image
    c = lut_chart(); g = apply_cube(path, c)
    if g is None: return None, dict(broken=1)
    def lab(x):
        import cv2
        return cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    A, B = lab(c), lab(g)
    m = dict(warmth=round(float((B[..., 2] - A[..., 2]).mean()), 1), tint=round(float((B[..., 1] - A[..., 1]).mean()), 1),
             sat=round(float(np.hypot(B[..., 1] - 128, B[..., 2] - 128).mean() / (np.hypot(A[..., 1] - 128, A[..., 2] - 128).mean() + 1e-6)), 2),
             contrast=round(float(B[..., 0].std() / (A[..., 0].std() + 1e-6)), 2))
    sh = B[24:32, :16].mean((0, 1)) - 128; hi = B[24:32, -16:].mean((0, 1)) - 128   # grey ramp: shadow / highlight cast
    m['shadow_cast'] = [round(float(sh[1]), 1), round(float(sh[2]), 1)]; m['highlight_cast'] = [round(float(hi[1]), 1), round(float(hi[2]), 1)]
    m['bw'] = int(m['sat'] < 0.12)
    m['teal_orange'] = int(sh[2] < -3 and hi[2] > 3)
    return Image.fromarray((g * 255).astype(np.uint8)).resize((256, 128)), m


def zip_members(path):
    import zipfile
    try: z = zipfile.ZipFile(path); names = z.namelist(); return dict(members=len(names), names=names[:400])
    except Exception as e: return dict(err=str(e)[:80])


# ------------------------------------------------------------------ runner
def q8(v):
    """unit-normalise, store as int8 (x127): 4x smaller than float32, cosine ranking unchanged to ~0.01"""
    v = np.asarray(v, np.float32); n = np.linalg.norm(v) + 1e-8
    return np.clip(np.round(v / n * 127), -127, 127).astype(np.int8)


def run(rows, kind, svc, models, vocab, limit=None, workers=None):
    workers = workers or (12 if kind == 'video' else 6)
    os.makedirs(OUT, exist_ok=True)
    from PIL import Image; Image.MAX_IMAGE_PIXELS = 120_000_000   # refuse absurd images instead of eating all RAM
    D = 512 if kind in ('sfx', 'music') else 768 if kind != 'archive' else 1
    fam, phr, E = vocab_matrix(models, kind, vocab) if vocab else (None, None, None)
    if vocab and not os.path.exists(f'{OUT}/vocab_{kind}.npy'):
        np.save(f'{OUT}/vocab_{kind}.npy', E.astype(np.float16)); json.dump(dict(family=fam, phrase=phr), open(f'{OUT}/vocab_{kind}.json', 'w'))
    rows = [r for r in rows if r['kind'] == kind and r['size'] <= MAX_MB.get(kind, 100) * 1e6]
    if limit: rows = rows[:limit]
    tmp = tempfile.mkdtemp()
    for c0 in range(0, len(rows), CHUNK):
        name = f'{OUT}/{kind}_{c0 // CHUNK:04d}'
        if os.path.exists(name + '.jsonl.gz') and not limit: continue
        chunk = rows[c0:c0 + CHUNK]; q = queue.Queue(maxsize=24); t_start = time.time()

        def producer(part):
            for r in part:
                dst = os.path.join(tmp, r['handle'] + '.' + (r['ext'] or 'bin'))
                try:
                    if kind == 'video':        # measured right here, in parallel; whole-file download only if range reads fail
                        frs, m = [], {}
                        try: frs, m = video_frames(media_url(r['id']), headers=f'Authorization: Bearer {drive_token()}\r\n')
                        except Exception: pass
                        if not frs:
                            fetch(svc, r['id'], dst)
                            try: frs, m = video_frames(dst); m['full_dl'] = 1
                            finally: os.path.exists(dst) and os.remove(dst)
                        q.put((r, ('frames', frs, m), None))
                    else: fetch(svc, r['id'], dst); q.put((r, dst, None))
                except Exception as e: q.put((r, None, (type(e).__name__ + ': ' + str(e))[:120]))
        parts = [chunk[i::workers] for i in range(workers)]
        ths = [threading.Thread(target=producer, args=(p,), daemon=True) for p in parts]; [t.start() for t in ths]
        recs, embs = [], []; batch = []

        def flush():
            if not batch: return
            if kind in ('sfx', 'music'): e = models.clap_audio([b[2] for b in batch])
            else: e = models.clip_image([b[2] for b in batch])
            for (rec, _, _), v in zip(batch, e):
                if fam is not None: rec['labels'] = top_labels(v, fam, phr, E)
                recs.append(rec); embs.append(q8(v))
            batch.clear()
        for _ in range(len(chunk)):
            r, path, err = q.get(); rec = dict(handle=r['handle'])
            if err: rec['err'] = err; recs.append(rec); embs.append(np.zeros(D, np.int8)); continue
            try:
                if kind in ('sfx', 'music'):
                    wav, m = audio_metrics(path, kind == 'music'); rec['m'] = m
                    if wav is not None: batch.append((rec, path, wav))
                    else: recs.append(rec); embs.append(np.zeros(D, np.int8))
                elif kind == 'video':
                    _, frs, m = path; path = None; rec['m'] = m
                    if frs: batch.append((rec, path, frs[len(frs) // 2]))          # middle frame for the embedding
                    else: recs.append(rec); embs.append(np.zeros(D, np.int8))
                elif kind == 'image':
                    from PIL import Image
                    im = Image.open(path); rec['m'] = dict(wh=f'{im.width}x{im.height}', alpha=int(im.mode in ('RGBA', 'LA', 'P')))
                    im.draft('RGB', (512, 512)); im = im.convert('RGB'); im.thumbnail((512, 512))   # CLIP sees 224 px anyway
                    batch.append((rec, path, im))
                elif kind == 'font':
                    im, m = font_specimen(path); rec['m'] = m; batch.append((rec, path, im))
                elif kind == 'lut':
                    im, m = lut_metrics(path); rec['m'] = m
                    if im is not None: batch.append((rec, path, im))
                    else: recs.append(rec); embs.append(np.zeros(D, np.int8))
                elif kind == 'archive':
                    rec['m'] = zip_members(path); recs.append(rec); embs.append(np.zeros(1, np.int8))
            except Exception as e:
                rec['err'] = (type(e).__name__ + ': ' + str(e))[:160]; recs.append(rec); embs.append(np.zeros(D, np.int8))
            finally:
                if path and os.path.exists(path): os.remove(path)
            if len(batch) >= 32: flush()
        flush()
        with gzip.open(name + '.jsonl.gz', 'wt') as f:
            for r in recs: f.write(json.dumps(r) + '\n')
        if kind != 'archive': np.save(name + '.npy', np.stack(embs))
        dt = time.time() - t_start; left = (len(rows) - c0 - len(chunk)) / max(1, len(chunk)) * dt
        print(f'{kind} chunk {c0 // CHUNK}: {len(recs)} files in {dt:.0f}s, errors {sum("err" in r for r in recs)}, '
              f'{kind} left ~{left / 3600:.1f} h', flush=True)
        if limit: return recs

"""QC for a built edit — what I look at before anyone else does.
  sheet(tl, video, out)        frames from every segment (start / middle / end)
  cut_strips(tl, video, out)   5 frames around every cut, larger: is the cut abrupt? does the transition read?
  loudness(video)              EBU R128 I / LRA / true peak
  energy(video)                RMS per 0.25 s: the vacuum, slow-mo and black must actually dip; hits must stand out
  dead_air(video)              stretches quieter than -45 dB (unintended dropouts)
  compare(video, ref)          PSNR/SSIM + audio correlation against a reference render
"""
import re, subprocess
import numpy as np
from PIL import Image, ImageDraw


def _frame(video, t, w, h):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(t, 0):.3f}', '-i', video, '-frames:v', '1', '-vf', f'scale={w}:{h}',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    return Image.frombytes('RGB', (w, h), raw) if len(raw) == w * h * 3 else None


def sheet(tl, video, out='qc_sheet.jpg', w=135, h=240, cols=18):
    ts = []
    for s in tl.segs:
        a, b = s['t0'], s['t1']; k = max(3, int((b - a) / 0.6))
        ts += [(s['id'], a + 0.02 + (b - a - 0.06) * j / (k - 1)) for j in range(k)]
    S = Image.new('RGB', (cols * w, ((len(ts) + cols - 1) // cols) * (h + 14)), 'white'); d = ImageDraw.Draw(S)
    for i, (sid, t) in enumerate(ts):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        im = _frame(video, t, w, h)
        if im: S.paste(im, (x, y + 14))
        d.text((x + 2, y + 1), f'{sid} {t:.2f}', fill='black')
    S.save(out, quality=85); print('wrote', out)


def cut_strips(tl, video, out='qc_cuts.jpg', w=216, h=384, offsets=(-0.2, -0.067, 0.0, 0.067, 0.2)):
    rows = tl.boundaries()
    S = Image.new('RGB', (len(offsets) * w, len(rows) * (h + 16)), 'white'); d = ImageDraw.Draw(S)
    for r, (t, o, i, a, b) in enumerate(rows):
        for c, off in enumerate(offsets):
            im = _frame(video, t + off, w, h)
            if im: S.paste(im, (c * w, r * (h + 16) + 16))
        d.text((2, r * (h + 16) + 2), f'{a} -> {b} @ {t:.2f}s  out={o} in={i}   ({", ".join(f"{x:+.2f}" for x in offsets)})', fill='black')
    S.save(out, quality=85); print('wrote', out)


def loudness(video):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', video, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    summ = r[r.rfind('Summary:'):]
    out = {}
    for k in ['I:', 'LRA:', 'Peak:']:
        m = re.search(rf'{k}\s+(-?[\d.]+)', summ); out[k[:-1]] = float(m.group(1)) if m else None
    return out


def pcm(video, sr=16000):
    return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-'],
                                        capture_output=True).stdout, np.float32)


def energy(video, hop_s=0.25):
    a = pcm(video); hop = int(16000 * hop_s)
    return [(i * hop_s, 20 * np.log10(np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2)) + 1e-9)) for i in range(len(a) // hop)]


def dead_air(video, thresh=-45, min_s=0.25):
    e = energy(video, 0.05); out = []; start = None
    for t, v in e + [(e[-1][0] + 0.05, 0)]:
        if v < thresh and start is None: start = t
        if v >= thresh and start is not None:
            if t - start >= min_s: out.append((round(start, 2), round(t, 2)))
            start = None
    return out


def compare(video, ref):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', video, '-i', ref, '-lavfi', '[0:v][1:v]psnr;[0:v][1:v]ssim', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    lines = [l.split(']')[-1].strip() for l in r.splitlines() if 'PSNR' in l or 'SSIM' in l]
    a, b = pcm(video), pcm(ref); n = min(len(a), len(b))
    return lines, round(float(np.corrcoef(a[:n], b[:n])[0, 1]), 5)


if __name__ == '__main__':
    import sys
    v = sys.argv[1]
    print('loudness', loudness(v))
    print('dead air', dead_air(v))
    print('energy', ' '.join(f'{t:.2f}:{e:.0f}' for t, e in energy(v)))

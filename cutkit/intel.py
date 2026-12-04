"""Source intel, before any concept: what's in the footage and the music.
  python -m cutkit.intel cuts   SRC.mp4 [thr]                 hard-cut list (misses dissolves/whips -> confirm with strip)
  python -m cutkit.intel sheet  SRC.mp4 CUTS.txt OUT.jpg        one frame per shot
  python -m cutkit.intel strip  SRC.mp4 A B STEP OUT.jpg        dense time strip with a 9:16 centre guide (pick in/out, crop)
  python -m cutkit.intel beats  AUDIO START DUR                 tempo, beat grid, strongest hits, RMS per 0.5 s
  python -m cutkit.intel vo     VOCAL_STEM A B                  true VO onset/offset (> -35 dB); Whisper word starts run early
  python -m cutkit.intel sfx    WAV                             length, loudest point (use as peak_at), onsets
"""
import os, re, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw


def _grab(src, t, w, h):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', src, '-frames:v', '1', '-vf', f'scale={w}:{h}',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    return Image.frombytes('RGB', (w, h), raw) if len(raw) == w * h * 3 else None


def cuts(src, thr='0.3'):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', src, '-vf', f"select='gt(scene,{thr})',showinfo", '-an', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    return [float(x) for x in re.findall(r'pts_time:([\d.]+)', r)]


def duration(src):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', src]))


def sheet(src, cut_list, out, w=240, h=135, cols=8):
    dur = duration(src); cs = [0.0] + list(cut_list); shots = []
    for i, c in enumerate(cs):
        e = cs[i + 1] if i + 1 < len(cs) else dur
        if e - c >= 0.25: shots.append((c, e, c + (e - c) * 0.4))
    S = Image.new('RGB', (cols * w, ((len(shots) + cols - 1) // cols) * (h + 14)), 'white'); d = ImageDraw.Draw(S)
    for i, (c, e, t) in enumerate(shots):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        im = _grab(src, t, w, h)
        if im: S.paste(im, (x, y + 14))
        d.text((x + 2, y + 1), f'{c:.1f}-{e:.1f}', fill='black')
    S.save(out, quality=85); print(out, len(shots), 'shots')


def strip(src, a, b, step, out, w=320, h=180, cols=6):
    ts = list(np.round(np.arange(a, b + 1e-6, step), 2))
    S = Image.new('RGB', (cols * w, ((len(ts) + cols - 1) // cols) * (h + 14)), 'white'); d = ImageDraw.Draw(S)
    for i, t in enumerate(ts):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        im = _grab(src, t, w, h)
        if im: S.paste(im, (x, y + 14))
        cw = int(h * 9 / 16); d.rectangle([x + (w - cw) // 2, y + 14, x + (w + cw) // 2, y + 14 + h], outline=(255, 0, 0))
        d.text((x + 2, y + 1), f'{t}', fill='black')
    S.save(out, quality=85); print(out)


def beats(f, a, d):
    import librosa
    y, sr = librosa.load(f, sr=22050, offset=a, duration=d)
    tempo, bt = librosa.beat.beat_track(y=y, sr=sr)
    print('tempo', tempo, 'beats', [round(a + t, 2) for t in librosa.frames_to_time(bt, sr=sr)])
    env = librosa.onset.onset_strength(y=y, sr=sr)
    pk = librosa.util.peak_pick(env, pre_max=6, post_max=6, pre_avg=10, post_avg=10, delta=1.2, wait=8)
    top = sorted(zip(env[pk], librosa.frames_to_time(pk, sr=sr)), reverse=True)[:18]
    print('strongest hits', sorted((round(a + t, 2), round(float(s), 1)) for s, t in top))
    rms = librosa.feature.rms(y=y, frame_length=11025, hop_length=11025)[0]
    print('rms/0.5s', ' '.join(f'{20 * np.log10(r + 1e-9):.0f}' for r in rms))


def vo(f, a, b):
    import soundfile as sf
    v, sr = sf.read(f); x = v[int(a * sr):int(b * sr)]; x = x.mean(1) if x.ndim > 1 else x; hop = int(0.05 * sr)
    e = [20 * np.log10(np.sqrt(np.mean(x[i:i + hop] ** 2)) + 1e-9) for i in range(0, len(x) - hop, hop)]
    on = [round(a + i * 0.05, 2) for i, d in enumerate(e) if d > -35]
    print('active from', on[0] if on else None, 'to', on[-1] if on else None)


def sfx_info(f):
    import soundfile as sf
    x, sr = sf.read(f, always_2d=True); m = np.abs(x).mean(1); hop = int(0.01 * sr)
    r = np.array([np.sqrt(np.mean(m[i:i + hop] ** 2)) for i in range(0, len(m) - hop, hop)])
    return dict(dur=round(len(x) / sr, 2), loudest=round(int(np.argmax(r)) * 0.01, 2))


if __name__ == '__main__':
    m = sys.argv[1]; a = sys.argv[2:]
    if m == 'cuts': c = cuts(a[0], a[1] if len(a) > 1 else '0.3'); print(len(c), 'cuts'); print('\n'.join(f'{t:.3f}' for t in c))
    elif m == 'sheet': sheet(a[0], [float(x) for x in open(a[1]).read().split()], a[2])
    elif m == 'strip': strip(a[0], float(a[1]), float(a[2]), float(a[3]), a[4])
    elif m == 'beats': beats(a[0], float(a[1]), float(a[2]))
    elif m == 'vo': vo(a[0], float(a[1]), float(a[2]))
    elif m == 'sfx': print(sfx_info(a[0]))

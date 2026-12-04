"""Two-stage render + mux.
Stage 1: each segment -> <work>/<id>.npy (retime, reframe, grade). Cached; re-render only what changed.
Stage 2: compose every frame in order: events -> captions -> transitions -> overlays -> grain, then encode.
Mux: picture + mix, loudnorm -14 LUFS / TP -1, AAC 320k.
"""
import os, subprocess
import numpy as np
from .picture import render_segment, Grain
from .transitions import Transitions, apply_events
from .captions import overlay_png_frames


def render_segments(tl, work, only=None):
    os.makedirs(work, exist_ok=True)
    for s in tl.segs:
        if only and s['id'] not in only: continue
        print('render', s['id'], s['n'], flush=True)
        render_segment(s, tl, os.path.join(work, f"{s['id']}.npy"))


def compose(tl, work, out, captions=None, subs=(), events=(), overlay_dir=None, grain=True, preview=False, crf=15):
    W, H, FPS = tl.W, tl.H, tl.fps
    caches = {s['id']: np.load(os.path.join(work, f"{s['id']}.npy"), mmap_mode='r') for s in tl.segs}
    order = [s['id'] for s in tl.segs]
    def next_first(seg):
        return np.array(caches[order[order.index(seg['id']) + 1]][0])
    tr = Transitions(FPS, next_first)
    gr = Grain(W, H) if grain else None
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast' if preview else 'slow', '-crf', str(crf),
                            '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    k = 0
    for s in tl.segs:
        mm = caches[s['id']]
        for i in range(s['n']):
            img = np.array(mm[i])
            if events: img = apply_events(img, k, events, FPS)
            if captions is not None: img = captions.apply(img, k / FPS, subs)
            img = tr.apply(s, i, img)
            if overlay_dir: img = overlay_png_frames(img, k, overlay_dir)
            if gr: img = gr(img, k)
            enc.stdin.write(img.tobytes()); k += 1
    enc.stdin.close(); enc.wait()
    print('frames', k, k / FPS)


def mux(picture, mix_wav, out, lufs=-14, tp=-1):
    """two-pass loudnorm (measure, then apply with the measured values): single-pass lands ~1 LU low on short, dynamic edits"""
    import json as _j
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', mix_wav, '-af', f'loudnorm=I={lufs}:TP={tp - 0.3}:LRA=11:print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    m = _j.loads(r[r.rfind('{'):r.rfind('}') + 1])
    af = (f"loudnorm=I={lufs}:TP={tp - 0.3}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', picture, '-i', mix_wav, '-af', af,
                    '-ar', '48000', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '320k', '-shortest', '-movflags', '+faststart', out],
                   check=True)
    print('built', out)


def shrink(src, out, target_mb=29.0):
    """re-encode for the 30 MiB chat upload limit (2-pass-free: crf + maxrate from duration)"""
    dur = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', src]))
    kbps = int(target_mb * 8192 / dur) - 330
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
                    '-maxrate', f'{kbps}k', '-bufsize', f'{2 * kbps}k', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k',
                    '-movflags', '+faststart', out], check=True)
    print('shrunk', out, os.path.getsize(out) / 2 ** 20, 'MiB')

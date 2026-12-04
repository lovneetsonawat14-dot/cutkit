"""r09 recreation test: reference (left) vs our kinetic captions on the inpainted clean plate (right),
vocal-stem waveform strip underneath with pro caption onsets (red) and our word/syllable times (cyan)."""
import json, subprocess, glob, numpy as np, cv2, librosa, sys
sys.path.insert(0, '/home/claude/cutkit'); from cutkit.kinetic import Kinetic
A, fps, W, H = 4.6, 25.0, 960, 540
words = [dict(w, t=w['t'] - A, end=w.get('end', w['t']) - A, syl=[(c, t - A) for c, t in w['syl']]) for w in json.load(open('/tmp/r09k/words_final.json'))]
words = [w for w in words if -0.5 < w['t'] < 5.8]
def read(path, ss=None, n=145, scale=True):
    a = ['ffmpeg', '-v', 'error'] + (['-ss', str(ss)] if ss is not None else []) + ['-i', path, '-frames:v', str(n), '-vf', f'scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    return np.frombuffer(subprocess.run(a, capture_output=True).stdout, np.uint8).reshape(-1, H, W, 3)
P = read('/tmp/r09k/plate.mp4'); R = read('/home/claude/refs/src/r09.mp4', ss=A)
N = min(len(P), len(R))
K = Kinetic(words, W, H, fps, anchor=(0.15, 0.12)); K.track(P[:N], roi=(0.45, 0.05, 0.8, 0.95))
y, sr = librosa.load(glob.glob('/home/claude/refs/stems/r09/*Vocals*')[0], sr=16000, offset=A, duration=N / fps)
SW, SH = 2 * W, 150
env = np.array([np.sqrt(np.mean(y[int(i * len(y) / SW):int((i + 1) * len(y) / SW)] ** 2)) for i in range(SW)])
env = 20 * np.log10(env + 1e-6); env = np.clip((env + 60) / 60, 0, 1)
pro = [(5.08, 'I NEVER'), (5.40, 'YIEL'), (5.72, 'YIELDED'), (7.32, 'AND'), (7.44, 'AS'), (7.60, 'YOU'), (7.84, 'CAN'), (8.16, 'SEE'), (9.48, 'I AM'), (9.76, 'NOT')]
ours = [(t + A, c) for w in words for c, t in w['syl']]
out = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SW}x{H + SH + 30}', '-r', str(fps), '-i', '-',
                        '-ss', str(A), '-t', str(N / fps), '-i', '/home/claude/refs/out/r09/audio.wav', '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-crf', '16',
                        '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', '/tmp/r09k/r09_caption_sbs.mp4'], stdin=subprocess.PIPE)
X = lambda t: int((t - A) / (N / fps) * SW)
stills = {}
for k in range(N):
    t = k / fps
    ours_f = K.draw(P[k], t)
    top = np.hstack([R[k], ours_f])
    cv2.putText(top, 'REFERENCE (r09)', (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(top, 'CUTKIT (clean plate + kinetic.py)', (W + 16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    strip = np.full((SH + 30, SW, 3), 18, np.uint8)
    for x in range(SW): cv2.line(strip, (x, SH // 2 + 10 - int(env[x] * SH / 2)), (x, SH // 2 + 10 + int(env[x] * SH / 2)), (120, 120, 120), 1)
    for tt, lab in pro:
        cv2.line(strip, (X(tt), 0), (X(tt), SH // 2 + 10), (60, 60, 235), 2); cv2.putText(strip, lab, (X(tt) + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 255), 1)
    for tt, lab in ours:
        cv2.line(strip, (X(tt), SH // 2 + 10), (X(tt), SH + 10), (235, 200, 60), 2); cv2.putText(strip, lab.upper(), (X(tt) + 3, SH + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 200, 60), 1)
    cv2.line(strip, (X(t + A), 0), (X(t + A), SH + 30), (255, 255, 255), 1)
    cv2.putText(strip, 'pro caption onsets', (SW - 210, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 255), 1)
    cv2.putText(strip, 'our syllable times', (SW - 210, SH + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 200, 60), 1)
    fr = np.vstack([top, strip]); out.stdin.write(fr.tobytes())
    if round(t + A, 2) in (5.2, 5.8, 7.72, 8.36, 9.9): stills[round(t + A, 2)] = fr
out.stdin.close(); out.wait()
S = np.vstack([cv2.resize(v, (SW // 2, (H + SH + 30) // 2)) for _, v in sorted(stills.items())])
cv2.imwrite('/tmp/r09k/r09_caption_sbs_stills.jpg', S, [cv2.IMWRITE_JPEG_QUALITY, 85]); print('ok', N, sorted(stills))

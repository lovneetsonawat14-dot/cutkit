"""frame-accurate text tracking in a window: every frame, OCR boxes -> per-word size/position/colour over time"""
import sys, json, subprocess, numpy as np
from rapidocr_onnxruntime import RapidOCR
src, a, b, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
sys.path.insert(0, 'CUTKIT'); from cutkit import study
W, H, fps, _ = study.probe(src)
eng = RapidOCR()
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{a}', '-i', src, '-t', f'{b - a}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
k = 0; rows = []
while True:
    buf = p.stdout.read(W * H * 3)
    if len(buf) < W * H * 3: break
    img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    r, _ = eng(img)
    for box, txt, conf in (r or []):
        conf = float(conf)
        if conf < 0.5: continue
        bx = np.array(box, np.float32); x0, y0 = bx.min(0); x1, y1 = bx.max(0)
        crop = img[int(y0):int(y1), int(x0):int(x1)].reshape(-1, 3).astype(np.float32)
        lum = crop.mean(1); fg = crop[lum >= np.percentile(lum, 80)]
        rows.append(dict(f=k, t=round(a + k / fps, 3), text=txt, conf=round(conf, 2), x0=int(x0), y0=int(y0), x1=int(x1), y1=int(y1), rgb=[int(c) for c in fg.mean(0)[::-1]]))
    k += 1
json.dump(dict(fps=fps, W=W, H=H, rows=rows), open(out, 'w'))
print(k, 'frames', len(rows), 'boxes')

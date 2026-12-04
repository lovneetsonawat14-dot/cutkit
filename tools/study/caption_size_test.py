"""size-hierarchy + placement check: OCR the same frames in the reference and in our render, compare box heights (as a
fraction of frame height) and the hero/line and small/line ratios. Frame times chosen where all roles are on screen."""
import subprocess, numpy as np, json
from rapidocr_onnxruntime import RapidOCR
eng = RapidOCR(); W, H = 960, 540
def frame(t):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', '/tmp/r09k/r09_caption_sbs.mp4', '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 2 * W, 3)[:H]
rows = {}
for t in (1.2, 1.6, 3.2, 3.9):
    f = frame(t)
    for side, im in (('ref', f[:, :W]), ('ours', f[:, W:])):
        r, _ = eng(np.ascontiguousarray(im))
        for box, txt, conf in r or []:
            b = np.array(box); h = (b[:, 1].max() - b[:, 1].min()) / H
            if h < 0.05 or float(conf) < 0.6: continue
            rows.setdefault(txt.replace(' ', ''), {}).setdefault(side, []).append(dict(t=t, h=round(h, 3), x0=round(b[:, 0].min() / W, 3), x1=round(b[:, 0].max() / W, 3), y0=round(b[:, 1].min() / H, 3)))
for k, v in rows.items(): print(k, {s: [(e['t'], e['h'], e['x0'], e['x1']) for e in l] for s, l in v.items()})
json.dump(rows, open('/tmp/r09k/hier.json', 'w'))

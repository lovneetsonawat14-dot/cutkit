import sys, subprocess, numpy as np
from PIL import Image, ImageDraw
src, out = sys.argv[1], sys.argv[2]; fps = float(sys.argv[3]); ts = [float(x) for x in sys.argv[4:]]
w, h = 240, 135
rows = []
S = Image.new('RGB', (3 * w, len(ts) * (h + 14)), 'white'); d = ImageDraw.Draw(S)
for r, t in enumerate(ts):
    f = int(round(t * fps))
    for c, ff in enumerate([f - 1, f, f + 1]):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-vf', f"select=eq(n\\,{ff}),scale={w}:{h}", '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
        if len(raw) == w * h * 3: S.paste(Image.frombytes('RGB', (w, h), raw), (c * w, r * (h + 14) + 14))
    d.text((2, r * (h + 14) + 1), f't={t} frames {f-1},{f},{f+1}', fill='black')
S.save(out, quality=85)

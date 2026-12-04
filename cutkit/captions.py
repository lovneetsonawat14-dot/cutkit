"""Burned-in caption presets drawn in Python (fast, no browser).

TrackedSerif: the Dune v2 look — wide-tracked serif caps that blur in, tracking slowly expands,
soft shadow, a gradient scrim only while text is up. Draw captions BEFORE transitions so white
flashes wash them out instead of leaving a grey band.

For 3D stacked kinetic captions (GSAP), use kinetic_captions/ (HTML -> transparent PNG frames)
and composite them with overlay_png_frames().

subs: list of [t0, t1, text, tone]  (tone 1 = warm white, 2 = cool white; '\n' splits lines)
"""
import os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from .picture import ease

HERE = os.path.dirname(os.path.abspath(__file__))


class TrackedSerif:
    def __init__(self, W=1080, H=1920, font=os.path.join(HERE, 'assets', 'fonts', 'Cormorant.ttf'), size=44,
                 variation='SemiBold', y=1390, box_h=300, line_h=64, track=(0.26, 0.07),
                 colors={1: (246, 236, 218, 255), 2: (232, 240, 248, 255)}, shadow=(10, 190),
                 scrim=([1150, 1450, 1720, 1920], [0, 0.42, 0.42, 0.30]), upper=True):
        self.W, self.H, self.size, self.y, self.box_h, self.line_h = W, H, size, y, box_h, line_h
        self.track, self.colors, self.shadow, self.upper = track, colors, shadow, upper
        self.fnt = ImageFont.truetype(font, size)
        try: self.fnt.set_variation_by_name(variation)
        except Exception: pass
        yy = np.arange(H, dtype=np.float32)
        self.scrim = np.interp(yy, scrim[0], scrim[1])[:, None, None].astype(np.float32)

    def layer(self, text, track, blur, tone):
        W, fnt = self.W, self.fnt
        img = Image.new('RGBA', (W, self.box_h), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
        sh = Image.new('RGBA', img.size, (0, 0, 0, 0)); ds = ImageDraw.Draw(sh)
        col = self.colors[tone]
        lines = (text.upper() if self.upper else text).split('\n'); lh = self.line_h
        ytop = (self.box_h - lh * len(lines)) // 2
        for li, ln in enumerate(lines):
            tr = self.size * track
            wd = sum(d.textlength(c, font=fnt) + tr for c in ln) - tr
            x = (W - wd) / 2; y = ytop + li * lh
            for c in ln:
                ds.text((x, y + 2), c, font=fnt, fill=(0, 0, 0, self.shadow[1]))
                d.text((x, y), c, font=fnt, fill=col)
                x += d.textlength(c, font=fnt) + tr
        sh = sh.filter(ImageFilter.GaussianBlur(self.shadow[0]))
        out = Image.alpha_composite(sh, img)
        if blur > 0.3: out = out.filter(ImageFilter.GaussianBlur(blur))
        return np.array(out).astype(np.float32) / 255.0

    def apply(self, img, t, subs):
        Y, bh = self.y, self.box_h
        for (a, b, text, tone) in subs:
            if a - 0.3 <= t < b + 0.35:
                sa = np.clip(min((t - a + 0.3) / 0.45, (b + 0.35 - t) / 0.4), 0, 1)
                img = (img.astype(np.float32) * (1 - self.scrim * ease(sa))).astype(np.uint8)
            if a <= t < b:
                u = (t - a) / (b - a)
                al = min(1, (t - a) / 0.28, (b - t) / 0.22)
                blur = float(7 * (1 - ease((t - a) / 0.35)))
                L = self.layer(text, self.track[0] + self.track[1] * u, blur, tone)
                reg = img[Y:Y + bh].astype(np.float32)
                rgb = L[..., :3][..., ::-1] * 255; aa = L[..., 3:4] * ease(al)
                img[Y:Y + bh] = np.clip(reg * (1 - aa) + rgb * aa, 0, 255).astype(np.uint8)
        return img


def overlay_png_frames(img, k, frame_dir):
    """alpha-composite <frame_dir>/<k:04d>.png (transparent PNGs from kinetic_captions) onto a BGR frame"""
    p = os.path.join(frame_dir, f'{k:04d}.png')
    if not os.path.exists(p): return img
    c = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if c is None or c.shape[2] < 4: return img
    a = c[..., 3:4].astype(np.float32) / 255.0
    if a.max() < 0.004: return img
    return np.clip(img.astype(np.float32) * (1 - a) + c[..., :3].astype(np.float32) * a, 0, 255).astype(np.uint8)

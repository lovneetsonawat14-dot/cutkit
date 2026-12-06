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


class TitleCard:
    """Client-trailer titling (Dune: Awakening CRT/PCT end cards, measured 2026-12-05): very wide-tracked geometric caps
    (tracking ~0.45 em, cap 0.034 of the short side on the 16:9 master), muted gold (190,182,139) with a warm glow;
    the payoff line in a heavy weight with tight tracking ("OUT NOW"). Lines blur in and the tracking keeps opening
    slowly - the camera-less "breathing" of the trailer cards. Use for the prestige / sci-fi lane.

    lines: [(text, weight 100-900, cap as fraction of the short side, tracking em)]"""
    def __init__(self, W=1080, H=1920, font=os.path.join(HERE, 'assets', 'fonts', 'Montserrat-VF.ttf'),
                 color=(214, 200, 150), glow=(255, 190, 110), glow_amt=0.55, y=0.42, gap=0.6, open_track=0.10, blur_in=0.45,
                 palette=((214, 200, 150), (46, 24, 12), (196, 226, 240), (16, 40, 56))):
        # palette (RGB): client gold, deep spice brown, Blood-and-Ice blue, deep night teal - the contrasting pick is per card
        self.W, self.H, self.s = W, H, min(W, H); self.font = font; self.color, self.glow, self.glow_amt = color, glow, glow_amt
        self.y, self.gap, self.open_track, self.blur_in = y, gap, open_track, blur_in; self._f = {}; self.palette = palette

    def fnt(self, weight, cap_px):
        key = (weight, int(cap_px))
        if key not in self._f:
            f = ImageFont.truetype(self.font, 100); f.set_variation_by_axes([weight]); b = f.getbbox('H')
            g = ImageFont.truetype(self.font, max(6, int(100 * cap_px / (b[3] - b[1])))); g.set_variation_by_axes([weight]); self._f[key] = g
        return self._f[key]

    def layer(self, lines, u, max_w=0.86, ss=4):
        """alpha mask of the card at progress u. Jitter-free (fix 2026-12-06): the fit-to-width scale is solved ONCE at
        the widest tracking the card will reach (u=1), so the size never changes while the tracking opens; letters are
        placed on a 4x supersampled strip, so the slow tracking drift moves them by fractions of a pixel, not 1-px snaps."""
        W, H, s = self.W, self.H, self.s
        L = np.zeros((H, W), np.float32); y = self.y * H
        for text, wt, cap, tr in lines:
            f = self.fnt(wt, cap * s); trk_max = (tr + self.open_track) * f.size
            wmax = sum(f.getlength(c) + trk_max for c in text) - trk_max
            k = min(1.0, max_w * W / wmax) if wmax > 0 else 1.0          # constant for the card's whole life
            F = self.fnt(wt, cap * s * k * ss)                             # supersampled font
            trk = (tr + self.open_track * u) * F.size
            wd = sum(F.getlength(c) + trk for c in text) - trk
            asc = F.getbbox('H')[1]; desc = F.getbbox('Hgjpq')[3]
            hs = int(desc - asc + 4 * ss) + 2; ws = W * ss
            strip = Image.new('L', (ws, hs), 0); d = ImageDraw.Draw(strip); x = (ws - wd) / 2
            for c in text: d.text((x, 2 * ss - asc), c, font=F, fill=255); x += F.getlength(c) + trk
            sm = cv2.resize(np.asarray(strip, np.float32) / 255, (W, max(1, round(hs / ss))), interpolation=cv2.INTER_AREA)
            y0 = int(round(y - 2)); y1 = min(H, y0 + sm.shape[0])
            if y1 > y0 >= 0: L[y0:y1] = np.maximum(L[y0:y1], sm[:y1 - y0])
            y += cap * s * k * (1 + self.gap)
        return L

    def place(self, img, lines, ys=None):
        """auto-placement: try heights, score = the worst-case (10th percentile) contrast of the best palette colour over
        the pixels the type would cover, minus a small pull towards the designed y. Mixed grounds (a light pillar with dark
        sides) score low, so the type moves to an even patch instead of needing a shadow."""
        lum = 0.2126 * img[..., 2] + 0.7152 * img[..., 1] + 0.0722 * img[..., 0]
        y0 = self.y; best = None
        for y in (ys if ys is not None else np.arange(0.12, 0.80, 0.04)):
            self.y = float(y); m = self.layer(lines, 0.0) > 0.5
            if not m.any(): continue
            Lb = np.percentile(lum[m], [10, 90]) / 255
            for c in self.palette:
                Lt = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255
                worst = min((max(Lt, l) + 0.05) / (min(Lt, l) + 0.05) for l in Lb)
                sc = worst - 2.0 * abs(y - y0)
                if best is None or sc > best[0]: best = (sc, float(y), c, worst)
        self.y = y0
        return best   # (score, y, colour, worst-case contrast)

    def apply(self, img, t, cards):
        """cards: [(t0, t1, lines)] or [(t0, t1, lines, y)]; img BGR uint8"""
        for card in cards:
            t0, t1, lines = card[:3]
            if not (t0 <= t < t1): continue
            y_keep = self.y
            if len(card) > 3: self.y = card[3]
            u = (t - t0) / max(1e-3, t1 - t0)
            a = self.layer(lines, u); self.y = y_keep
            al = min(1.0, (t - t0) / 0.3, (t1 - t) / 0.25)
            bl = (1 - ease(min(1.0, (t - t0) / self.blur_in))) * 0.012 * self.s
            if bl > 0.3: a = cv2.GaussianBlur(a, (0, 0), bl)
            a = a * ease(al)
            glow = cv2.GaussianBlur(a, (0, 0), 0.02 * self.s)[..., None] * np.array(self.glow[::-1], np.float32) * self.glow_amt
            # no shadow bed (Daemon: "no harsh shadows, use contrasting colours"): pick the lane colour with the best
            # WCAG contrast against what is actually behind the type; glow only for light type on dark ground
            m = a > 0.5
            lum = lambda c: 0.2126 * c[..., 2] + 0.7152 * c[..., 1] + 0.0722 * c[..., 0]
            Lb = float(np.median(lum(img.astype(np.float32))[m])) / 255 if m.any() else 0.1
            def cr(c):
                Lt = float(lum(np.array(c[::-1], np.float32)[None])[0]) / 255
                hi, lo = max(Lt, Lb), min(Lt, Lb); return (hi + 0.05) / (lo + 0.05)
            key = (t0, t1)                                   # one colour per card, chosen on its first frame (no flicker)
            if not hasattr(self, '_picks'): self._picks = {}
            if key not in self._picks: self._picks[key] = max(self.palette, key=cr) if self.palette else self.color
            pick = self._picks[key]
            col = np.array(pick[::-1], np.float32)
            light = float(lum(col[None])[0]) / 255 > Lb
            glow = glow if light else glow * 0
            out = img.astype(np.float32)
            self.last_pick = (pick, round(cr(pick), 2))
            out = out + glow
            out = out * (1 - a[..., None]) + col * a[..., None]
            img = np.clip(out, 0, 255).astype(np.uint8)
        return img

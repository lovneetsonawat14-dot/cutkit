"""Syllable-synced kinetic captions, every rule measured from r09 (refs/2026-12-05, frame OCR typo_full.json + vocal stem).

timing    words/syllables from cutkit.align.align_v2 (ASR + vocal-onset DP; 78 % of 18 pro onsets within +-60 ms).
          A lone "I" never shows alone: it joins the next word and appears on THAT word's onset (r09: I NEVER, I AM,
          I DON'T all land on the second word, 180-300 ms after the sung "I").
phrasing  break on a gap > 0.35 s, sentence punctuation, or 5 words; the block holds 0.5 s after the last word.
layout    (fractions of s = min(W, H))
          line 1  the first <= 2 units, heavy extra-condensed white (Archivo 900/64), cap 0.142 s, words pop in one by one;
          stack   any words between line 1 and the hero, small (cap 0.061 s) white, stacked, starting 0.096 s left of line 1;
          hero    the last content word, Poppins Medium in the phrase accent colour, revealed syllable by syllable
                  (YIEL -> YIELDED). With a stack it sits right of the stack spanning its height; without one it takes
                  line 2 (cap 0.153 s) starting 0.137 s left of line 1. Either way it is letter-spaced so its right edge
                  lands just past line 1's right edge - the block reads as one justified shape (r09 "S E E", "YIELDED").
motion    pop 1.05 -> 1.00 over 0.2 s (ease-out) per unit; the whole block rides the subject: Lucas-Kanade on a subject
          ROI, reset at cuts (r09: corr(y) 0.997, 2-3 px RMS vs 33 px if static; camera/background tracking 20-28 px).
"""
import os, re
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'fonts')
# r09's heavy face measures 3.9-4.1 width/cap-height on "AND AS"/"I NEVER" (Anton is 3.1, too narrow): Archivo at
# weight 900, width 64 (extra-condensed black) lands on 3.9/4.1. Hero: Poppins Medium, letter-spaced to justify.
HEAVY = (os.path.join(FONTS, 'Archivo-VF.ttf'), (900, 64))
HERO = (os.path.join(FONTS, 'Poppins-Medium.ttf'), None)
SMALL = {'a', 'an', 'the', 'and', 'as', 'you', 'can', 'of', 'to', 'in', 'on', 'at', 'is', 'it', 'i', 'am', 'be', 'so', 'but', 'or',
         'for', 'with', 'that', 'this', 'just', 'my', 'your', 'we', 'he', 'she', 'they', 'me', 'do', 'not', 'are', 'was', "it's", "i'm"}
ACCENTS = [(236, 84, 128), (96, 222, 128), (255, 200, 70), (110, 180, 255)]


def clean(w): return re.sub(r"[^A-Za-z0-9'’?!]", '', w).upper().replace('’', "'")


def units(words):
    """merge a lone I (r09) - and by the same logic a lone article A - with the next word; unit = dict(text, t, end, syl, raw)"""
    U, i = [], 0
    while i < len(words):
        w = words[i]
        if clean(w['word']).strip('?!') in ('I', 'A') and i + 1 < len(words) and words[i + 1]['t'] - w['t'] < 0.6:
            n = words[i + 1]
            L = clean(w['word']).strip('?!')
            U.append(dict(text=L + ' ' + clean(n['word']), t=n['t'], end=n.get('end', n['t'] + .3), syl=[(L + ' ' + clean(n['syl'][0][0]), n['t'])] +
                          [(clean(c), t) for c, t in n['syl'][1:]], raw=n['word'])); i += 2
        else:
            U.append(dict(text=clean(w['word']), t=w['t'], end=w.get('end', w['t'] + .3), syl=[(clean(c), t) for c, t in w.get('syl', [(w['word'], w['t'])])], raw=w['word'])); i += 1
    return U


def phrases(U, gap=0.35, max_units=5):
    out, cur = [], []
    for u in U:
        if cur and (u['t'] - cur[-1]['end'] > gap or len(cur) >= max_units): out.append(cur); cur = []
        cur.append(u)
        if re.search(r'[.!?]$', u['raw']): out.append(cur); cur = []
    if cur: out.append(cur)
    return out


class Kinetic:
    def __init__(self, words, W, H, fps, anchor=(0.13, 0.10), heavy=HEAVY, hero=HERO, accents=ACCENTS, hold=0.5, optics=True,
                 k_line=0.142, k_small=0.061, k_hero=0.153, k_stack_hero=1.08, pop=1.05, pop_s=0.2, colour=(250, 250, 250)):
        # k_* are CAP heights as a fraction of s = min(W, H) (fitted so OCR box heights of our render match r09: line .160, small .083, hero .169-.187 of H)
        self.W, self.H, self.fps, self.s = W, H, fps, min(W, H)
        self.anchor, self.heavy, self.hero, self.accents, self.hold = anchor, heavy, hero, accents, hold
        self.k_line, self.k_small, self.k_hero, self.k_stack_hero, self.pop, self.pop_s, self.colour = k_line, k_small, k_hero, k_stack_hero, pop, pop_s, colour
        self._f = {}; self.optics = optics
        P = phrases(units(words)); self.blocks = []
        for k, p in enumerate(P):
            nxt = P[k + 1][0]['t'] if k + 1 < len(P) else 1e9
            self.blocks.append(dict(units=p, t0=p[0]['t'], t1=min(p[-1]['end'] + hold, nxt), accent=accents[k % len(accents)]))
        for b in self.blocks: self._layout(b)
        self.offsets = None

    def font(self, spec, px):
        path, axes = spec; key = (path, axes, int(px))
        if key not in self._f:
            f = ImageFont.truetype(path, max(6, int(px)))
            if axes: f.set_variation_by_axes(list(axes))
            f.spec = spec; self._f[key] = f
        return self._f[key]

    def cap_font(self, spec, cap_px):
        f = self.font(spec, 100); b = f.getbbox('H'); return self.font(spec, 100 * cap_px / (b[3] - b[1]))

    def _layout(self, b, margin=0.06, right=0.83):
        """lay the block out; if it overflows the frame (vertical 9:16 has 1/3 the width r09 had), shrink every size
        uniformly until it fits inside [margin, right] of the width (right 0.83: Shorts/Reels put their buttons in the
        right ~13 % of a 9:16 frame, and pop + tracking add ~3 %; for landscape frames the right limit relaxes to 1 - margin)"""
        if self.W >= self.H: right = 1 - margin
        self.right = right
        f = 1.0
        for _ in range(12):
            items = self._layout_at(b, f)
            x0 = min(it['x'] for it in items); x1 = max(it['x'] + it['w'] for it in items)
            lo, hi = margin * self.W, right * self.W
            if x0 >= lo - 1 and x1 <= hi + 1: break
            f *= min(0.97, (hi - lo) / max(1.0, x1 - x0))
        if x0 < lo:                                                   # shift right if the hero hangs off the left edge
            for it in items: it['x'] += lo - x0
        b['items'] = items; b['scale'] = f

    def _layout_at(self, b, f):
        """static layout at size factor f: items = [dict(unit, role, x, y, font, w, track)]"""
        s = self.s * f; U = b['units']; n = len(U)
        is_hero = n >= 2 and U[-1]['text'].split()[-1].lower().strip('?!.') not in SMALL
        body = U[:-1] if is_hero else U
        line1, stack = body[:2], body[2:]
        x0, y0 = self.anchor[0] * self.W, self.anchor[1] * self.H; items = []
        f1 = self.cap_font(self.heavy, self.k_line * s); gap = 0.22 * f1.size; x = x0
        asc = f1.getbbox('H')[1]
        for u in line1:
            w = f1.getlength(u['text']); items.append(dict(u=u, role='line', x=x, y=y0 - asc, font=f1, w=w, track=0)); x += w + gap
        right = x - gap; ybot = y0 + self.k_line * s
        if stack:
            fs = self.cap_font(self.heavy, self.k_small * s); asc_s = fs.getbbox('H')[1]; caps = self.k_small * s
            sx, sy = max(x0 - 0.096 * s, 0.06 * self.W), ybot + 0.035 * s; sw = 0; stack_top = sy
            for u in stack:
                w = fs.getlength(u['text']); items.append(dict(u=u, role='small', x=sx, y=sy - asc_s, font=fs, w=w, track=0)); sw = max(sw, w); sy += caps * 1.22
            stack_bot = sy - caps * 0.22
        if is_hero:
            u = U[-1]; full = u['text']
            if stack:
                fh = self.cap_font(self.hero, self.k_stack_hero * (stack_bot - stack_top)); hx = sx + sw + 0.025 * s; top = stack_top
            else:
                fh = self.cap_font(self.hero, self.k_hero * s); hx = max(x0 - 0.137 * s, 0.06 * self.W); top = ybot + 0.03 * s
            asc_h = fh.getbbox('H')[1]; nat = fh.getlength(full)
            # justify: the hero's right edge lands 0.03 s past line 1's right edge (r09: YIELDED +0.018 s, SEE +0.07 s),
            # never wider than the frame allows
            target = min(right + 0.03 * s, getattr(self, 'right', 0.94) * self.W)
            track = max(0.0, min(0.35 * fh.size, (target - hx - nat) / max(1, len(full) - 1)))
            items.append(dict(u=u, role='hero', x=hx, y=top - asc_h, font=fh, w=nat + track * (len(full) - 1), track=track))
        return items

    # ---------- tracking ----------
    def track(self, frames, cut_frames=(), roi=(0.35, 0.05, 0.85, 0.95)):
        """frames: iterable of BGR frames at self.fps from t=0. Stores per-frame cumulative subject offset (px)."""
        tr = SubjectTracker(roi=roi); out = []
        cuts = set(cut_frames)
        for k, fr in enumerate(frames):
            out.append(tr.step(fr, cut=(k in cuts) or k == 0) * (self.W / fr.shape[1]))
        self.offsets = np.array(out)

    def _off(self, t, t0, clamp=0.035):
        """subject-follow offset since the phrase began, clamped to +-clamp*s (r09's block travels ~0.05 of its frame height
        over a phrase; on fast vertical footage an unclamped track walks the text off the frame)"""
        if self.offsets is None: return np.zeros(2)
        k = int(np.clip(round(t * self.fps), 0, len(self.offsets) - 1)); k0 = int(np.clip(round(t0 * self.fps), 0, len(self.offsets) - 1))
        lim = clamp * self.s
        return np.clip(self.offsets[k] - self.offsets[k0], -lim, lim)

    # ---------- drawing ----------
    def active(self, t): return [b for b in self.blocks if b['t0'] <= t < b['t1']]

    def draw(self, img, t, shutter=0.0, samples=5):
        """shutter > 0: AE-style layer motion blur - average `samples` sub-frame renders over shutter/fps s (0.5 = 180 deg)"""
        if shutter > 0 and self.active(t):
            H, W = img.shape[:2]; acc = np.zeros((H, W, 4), np.float32)
            # adaptive sample count (same rule as zoom_blur_frame): <= 1.5 px between sub-frames, else the copies show as steps
            ends = [self._layer(t + o * shutter / self.fps, W, H)[..., 3] for o in (-0.5, 0.5)]
            bb = [cv2.boundingRect((e > 8).astype(np.uint8)) for e in ends]
            span = max(abs(bb[0][0] - bb[1][0]), abs(bb[0][1] - bb[1][1]), abs(bb[0][0] + bb[0][2] - bb[1][0] - bb[1][2]), abs(bb[0][1] + bb[0][3] - bb[1][1] - bb[1][3]))
            samples = int(min(64, max(samples, np.ceil(span / 1.5) + 1)))
            for k in range(samples):
                acc += self._layer(t + (k / (samples - 1) - 0.5) * shutter / self.fps, W, H).astype(np.float32)
            return self._comp(img, (acc / samples).astype(np.uint8))
        A = self.active(t)
        if not A: return img
        H, W = img.shape[:2]
        return self._comp(img, self._layer(t, W, H))

    def _layer(self, t, W, H):
        A = self.active(t)
        txt = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(txt)
        for b in A:
            ox, oy = self._off(t, b['t0'])
            for it in b['items']:
                u = it['u']
                if t < u['t']: continue
                shown = u['text']
                if it['role'] == 'hero':          # syllable reveal: prefix through the latest syllable that has started
                    acc = ''
                    for c, ts in u['syl']:
                        if t >= ts - 1e-6: acc += c.replace(' ', ' ')
                    shown = acc if acc else u['syl'][0][0]
                age = (t - u['t']) / self.pop_s; e = 1 - (1 - min(1.0, age)) ** 3
                sc = self.pop - (self.pop - 1) * e
                f = it['font'] if abs(sc - 1) < 1e-3 else self.font(it['font'].spec, it['font'].size * sc)
                # scale about the item's centre
                cx = it['x'] + it['w'] / 2 + ox; cy = it['y'] + it['font'].size * 0.6 + oy
                col = b['accent'] if it['role'] == 'hero' else self.colour
                tr = it['track'] * sc
                full_w = (f.getlength(u['text']) + tr * (len(u['text']) - 1))
                x = cx - full_w / 2; y = cy - f.size * 0.6
                for ch in shown:
                    d.text((x, y), ch, font=f, fill=(*col, 255)); x += f.getlength(ch) + tr
        return np.array(txt)

    def _comp(self, img, layer):
        a = layer[..., 3]
        sh = cv2.GaussianBlur(a, (0, 0), 0.008 * self.s); dx, dy = int(0.004 * self.s), int(0.006 * self.s)
        sh = np.roll(np.roll(sh, dy, 0), dx, 1).astype(np.float32) / 255 * 0.55
        out = img.astype(np.float32) * (1 - sh[..., None])
        rgb = cv2.cvtColor(np.ascontiguousarray(layer[..., :3]), cv2.COLOR_RGB2BGR).astype(np.float32); al = a.astype(np.float32)[..., None] / 255
        if self.optics:
            # optical polish so type sits inside the film image (r07 serif title, r04 "prescription?"):
            # 1) chromatic fringe: red pushed right, blue left, ~0.12 % of the short side, on the edges only
            k = max(1, int(round(0.0012 * self.s)))
            aR = np.roll(al, k, 1); aB = np.roll(al, -k, 1)
            fr = np.zeros_like(rgb); fr[..., 2] = 255 * np.clip(aR[..., 0] - al[..., 0], 0, 1) * 0.55; fr[..., 0] = 255 * np.clip(aB[..., 0] - al[..., 0], 0, 1) * 0.55
            out = out + fr
            # 2) halation: a soft warm bloom of the type added on top
            bloom = cv2.GaussianBlur(rgb * al, (0, 0), 0.012 * self.s) * np.array([0.55, 0.75, 1.0], np.float32)
            out = out * (1 - al) + rgb * al + bloom * 0.35
            return np.clip(out, 0, 255).astype(np.uint8)
        out = out * (1 - al) + rgb * al
        return np.clip(out, 0, 255).astype(np.uint8)


class SubjectTracker:
    """median Lucas-Kanade shift of features inside roi (fractions x0,y0,x1,y1), cumulative per shot; reset at cuts"""
    def __init__(self, roi=(0.35, 0.05, 0.85, 0.95)):
        self.roi = roi; self.prev = None; self.pts = None; self.off = np.zeros(2, np.float32)

    def reset(self): self.prev = None; self.pts = None; self.off[:] = 0

    def _features(self, g):
        h, w = g.shape; m = np.zeros_like(g); x0, y0, x1, y1 = self.roi
        m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
        return cv2.goodFeaturesToTrack(g, 150, 0.01, 6, mask=m)

    def step(self, frame_bgr, cut=False):
        g = cv2.cvtColor(cv2.resize(frame_bgr, (frame_bgr.shape[1] // 2, frame_bgr.shape[0] // 2)), cv2.COLOR_BGR2GRAY)
        if cut or self.prev is None:
            self.reset(); self.prev = g; self.pts = self._features(g); return self.off.copy()
        if self.pts is None or len(self.pts) < 12: self.pts = self._features(self.prev)
        if self.pts is not None and len(self.pts):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.pts, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            if ok.sum() >= 6:
                self.off += (np.median((nxt[ok] - self.pts[ok]).reshape(-1, 2), 0) * 2).astype(np.float32)
                self.pts = nxt[ok].reshape(-1, 1, 2)
        self.prev = g
        return self.off.copy()

"""Transitions (at segment boundaries) and point effects (events at a time).

Segment boundary transitions — set seg['out'] on the outgoing and seg['in_'] on the incoming shot:
  white      dip through white with growing bloom      (out 0.22 s, in 0.30 s)   sun / bright source -> next
  whip       vertical whip: shift +-520 px + vertical box blur (0.17 s each side)  reads as a tilt up/down
  hwhip      horizontal whip (same, sideways)                                       pans, lateral motion
  punch      (in only) 8% scale-in settling over 7 frames — handled in picture.render_segment
  fadeblack  fade from / to black (in 0.35 s, out 0.8 s)                            act breaks, endings
  frost      fogged-glass dissolve (out 0.8 s) + defog on the incoming shot (in 0.4 s)  temperature / glass / mist
  whiteout   icy white with bloom (out 0.33 s, in 0.45 s)                           storms, snow, overexposure
  flash      short icy flash out (0.14 s) and long recovery in (0.55 s)              into a logo / title / reveal
Point effects (events): radial_flash, vburst (beat-drop zoom-burst blur), impact (zoom-burst + punch), glitch.
Durations live in DUR so they can be tuned per edit.
"""
import numpy as np, cv2
from .picture import ease

DUR = dict(white_out=0.22, white_in=0.30, whip=0.17, fadeblack_in=0.35, fadeblack_out=0.8, frost_out=0.80,
           frost_in=0.40, whiteout_out=0.33, whiteout_in=0.45, flash_out=0.14, flash_in=0.55)
ICY = (248, 244, 238)


def to_white(img, a, col=(250, 250, 250), bloom=True):
    x = img.astype(np.float32)
    if bloom and a > 0:
        b = cv2.GaussianBlur(img, (0, 0), 6 + 30 * a).astype(np.float32)
        x = x * (1 - a * 0.6) + b * a * 0.6 + b * a * 0.5
    x = x * (1 - a) + np.array(col, np.float32) * a
    return np.clip(x, 0, 255).astype(np.uint8)


def whip(img, amt, direction, axis='y', dist=520):
    """amt 0..1. axis 'y': direction +1 content moves down, -1 enters from top. axis 'x': sideways."""
    H, W = img.shape[:2]
    sh = int(direction * dist * amt)
    M = np.float32([[1, 0, sh], [0, 1, 0]]) if axis == 'x' else np.float32([[1, 0, 0], [0, 1, sh]])
    out = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    k = int(8 + 150 * amt) | 1
    ker = np.zeros((1, k) if axis == 'x' else (k, 1), np.float32); ker[:] = 1.0 / k
    return cv2.filter2D(out, -1, ker)


# ---- frost: fogged-glass dissolve ----
FOG_WHITE = np.array([246, 244, 240], np.float32)
def fog(img, blur, white):
    x = img.astype(np.float32)
    if blur > 0.5: x = cv2.GaussianBlur(x, (0, 0), blur)
    return x * (1 - white) + FOG_WHITE * white


def frost_matte(incoming_first, W, H):
    """soft rank-equalised noise+edge matte, and the fogged first frame of the incoming shot"""
    rng2 = np.random.default_rng(5)
    noise = sum(cv2.resize(rng2.random((H // k, W // k)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) / (j + 1)
                for j, k in enumerate([160, 80, 40]))
    noise = cv2.GaussianBlur(noise, (0, 0), 12)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    edge = np.minimum(np.minimum(xx, W - xx) / W, np.minimum(yy, H - yy) / H) * 2
    g = 0.5 * noise + 0.5 * edge
    r = np.empty(g.size, np.float32); r[np.argsort(g, axis=None)] = np.linspace(0, 1, g.size, dtype=np.float32)
    r = cv2.GaussianBlur(r.reshape(g.shape), (0, 0), 35)
    r = (r - r.min()) / (r.max() - r.min())
    return r, fog(incoming_first, 10, 0.30)


def frost_dissolve(img, p, matte):
    grow, B = matte
    A = fog(img, 14 * p, 0.35 * p)
    m = np.clip((p * 1.55 - grow) / 0.55, 0, 1)[..., None]
    return np.clip(A * (1 - m) + B * m, 0, 255).astype(np.uint8)


class Transitions:
    """apply(seg, i, img): boundary transitions for frame i of seg. next_first(seg) -> first frame of the next seg."""
    def __init__(self, fps, next_first=None, dur=None):
        self.fps, self.next_first, self.d = fps, next_first, dict(DUR, **(dur or {}))
        self._matte = {}

    def apply(self, seg, i, img):
        d, FPS = self.d, self.fps
        n = seg['n']; tin = i / FPS; tout = (n - 1 - i) / FPS
        o, ii = seg.get('out'), seg.get('in_')
        if o == 'white' and tout < d['white_out']: img = to_white(img, ease(1 - tout / d['white_out']) ** 1.5)
        if ii == 'white' and tin < d['white_in']: img = to_white(img, ease(1 - tin / d['white_in']))
        if o == 'whip' and tout < d['whip']: img = whip(img, ease(1 - tout / d['whip']), +1)
        if ii == 'whip' and tin < d['whip']: img = whip(img, ease(1 - tin / d['whip']), -1)
        if o == 'hwhip' and tout < d['whip']: img = whip(img, ease(1 - tout / d['whip']), +1, 'x')
        if ii == 'hwhip' and tin < d['whip']: img = whip(img, ease(1 - tin / d['whip']), -1, 'x')
        if ii == 'fadeblack' and tin < d['fadeblack_in']: img = (img.astype(np.float32) * ease(tin / d['fadeblack_in'])).astype(np.uint8)
        if o == 'fadeblack' and tout < d['fadeblack_out']: img = (img.astype(np.float32) * ease(tout / d['fadeblack_out'])).astype(np.uint8)
        if o == 'frost' and tout < d['frost_out']:
            if seg['id'] not in self._matte:
                H, W = img.shape[:2]
                self._matte[seg['id']] = frost_matte(self.next_first(seg), W, H)
            img = frost_dissolve(img, ease(1 - tout / d['frost_out']), self._matte[seg['id']])
        if ii == 'frost' and tin < d['frost_in']:
            q = 1 - ease(tin / d['frost_in'])
            img = np.clip(fog(img, 10 * q, 0.30 * q), 0, 255).astype(np.uint8)
        if o == 'whiteout' and tout < d['whiteout_out']: img = to_white(img, ease(1 - tout / d['whiteout_out']), ICY)
        if ii == 'whiteout' and tin < d['whiteout_in']: img = to_white(img, ease(1 - tin / d['whiteout_in']), ICY)
        if o == 'flash' and tout < d['flash_out']: img = to_white(img, ease(1 - tout / d['flash_out']), ICY)
        if ii == 'flash' and tin < d['flash_in']: img = to_white(img, ease(1 - tin / d['flash_in']) ** 1.3, ICY)
        return img


# ---------------- point effects (from the Bentley edit) ----------------
_rad = {}
def _radial(W, H):
    if (W, H) not in _rad:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        _rad[(W, H)] = np.clip(1.25 - r * 0.85, 0, 1)[..., None].astype(np.float32)
    return _rad[(W, H)]


def radial_flash(img, a):
    """white at the centre, picture still visible toward the corners. Typical alphas over 4 frames: .35, 1, .45, .12"""
    if a <= 0.01: return img
    H, W = img.shape[:2]
    m = np.clip(a * (0.22 + 0.78 * _radial(W, H)), 0, 1)
    return np.clip(img.astype(np.float32) * (1 - m) + 255 * m, 0, 255).astype(np.uint8)


def _scale(img, sx, sy, flags=cv2.INTER_LINEAR):
    H, W = img.shape[:2]
    M = np.array([[sx, 0, W / 2 * (1 - sx)], [0, sy, H / 2 * (1 - sy)]], np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def vburst(img, s):
    """vertical zoom-burst blur for a beat drop. Decay over 5 frames: 1, .7, .45, .22, .08"""
    if s <= 0.01: return img
    acc = np.zeros(img.shape, np.float32)
    for k in range(9):
        u = k / 8
        acc += _scale(img, 1 + 0.02 * s * u, 1 + 0.12 * s * u)
    out = (acc / 9).astype(np.uint8)
    L = int(9 + 36 * s) | 1
    return cv2.filter2D(out, -1, np.full((L, 1), 1.0 / L, np.float32), borderType=cv2.BORDER_REPLICATE)


def impact(img, s):
    """radial zoom-burst + small punch-in, for hits on reveals. Decay over 7 frames: 1,.85,.62,.42,.26,.13,.05"""
    if s <= 0.01: return img
    acc = np.zeros(img.shape, np.float32)
    for k in range(9):
        z = 1 + 0.035 * s * k / 8
        acc += _scale(img, z, z)
    return _scale((acc / 9).astype(np.uint8), 1 + 0.06 * s, 1 + 0.06 * s)


def glitch(img, s, k=0):
    """horizontal slice offsets + RGB split. 4 frames: 1, .7, .4, .2"""
    H, W = img.shape[:2]
    r = np.random.default_rng(500 + k); out = img.copy()
    for _ in range(int(6 + 8 * s)):
        y = int(r.integers(0, H - 60)); hh = int(r.integers(14, 70)); dx = int(r.integers(-70, 70) * s)
        out[y:y + hh] = np.roll(out[y:y + hh], dx, axis=1)
    sh = int(10 * s)
    out[..., 2] = np.roll(out[..., 2], sh, axis=1); out[..., 0] = np.roll(out[..., 0], -sh, axis=1)
    return out


def shake2d(img, amp, k):
    if amp < 0.5: return img
    H, W = img.shape[:2]
    r = np.random.default_rng(1000 + k)
    M = np.float32([[1, 0, r.uniform(-amp, amp)], [0, 1, r.uniform(-amp, amp) * 1.2]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


EVENT_ENVELOPES = {
    'radial_flash': [(-1, .35), (0, 1.0), (1, .45), (2, .12)],
    'vburst': [(0, 1.0), (1, .7), (2, .45), (3, .22), (4, .08)],
    'impact': [(d, v) for d, v in enumerate([1.0, .85, .62, .42, .26, .13, .05])],
    'glitch': [(0, 1.0), (1, .7), (2, .4), (3, .2)],
}


def apply_events(img, k, events, fps):
    """events: list of (time_s, kind, strength). Shakes: (time_s, 'shake', amp_px)."""
    for t, kind, s in events:
        k0 = int(round(t * fps)); d = k - k0
        if kind == 'shake':
            env = [1.0, 0.85, 0.65, 0.5, 0.35, 0.22, 0.12, 0.05]
            if 0 <= d < len(env): img = shake2d(img, s * env[d], k)
            continue
        for dd, a in EVENT_ENVELOPES[kind]:
            if d == dd:
                if kind == 'radial_flash': img = radial_flash(img, a * s)
                elif kind == 'vburst': img = vburst(img, a * s)
                elif kind == 'impact': img = impact(img, a * s)
                elif kind == 'glitch': img = glitch(img, a * s, k)
    return img


# ---------------- zoom-through (measured from a pro velocity edit, see refs/r03) ----------------
# Zoom speed per frame (60 fps) = drift + exponential ramp into the cut, mirrored exponential decay out of it.
# Fitted on 16 of 33 cuts in the reference, tested on the other 17 (refs/STUDY.md).
ZOOM_FIT = dict(drift=0.0065, out_peak=0.0626, out_g=0.675, in_peak=0.0536, in_d=0.749, n=12, fps=60)   # fitted 2026-12-05
ZOOM_PULSE = (3, 0.5, 0.5)   # blur pulse (gain, width, centre) fitted on the same train cuts


def zoom_schedule(n_out=12, n_in=12, drift=0.0065, out_peak=0.0626, out_g=0.675, in_peak=0.0536, in_d=0.749, fps=60, fps_ref=60):
    """per-frame scale factors. Outgoing frames -n_out..-1 end at the largest scale; incoming 0..n_in-1 end at 1.0.
    Rates are defined at 60 fps and converted for other frame rates (same curve in seconds)."""
    k = fps_ref / fps
    o = np.arange(-n_out, 0)                                    # -12 .. -1
    r_out = (1 + drift + out_peak * out_g ** (-(o + 1) * k)) ** k - 1
    j = np.arange(0, n_in)                                      # 0 .. 11 (0 = first incoming frame)
    r_in = (1 + drift + in_peak * in_d ** (np.maximum(j - 1, 0) * k)) ** k - 1   # one-frame hold at the peak
    s_out = np.cumprod(1 + r_out)
    s_in = np.cumprod(1 + r_in)              # incoming starts at 100% and keeps pushing in (as the reference does)
    return s_out, s_in, r_out, r_in


def _scale_about_center(img, s, flags=cv2.INTER_LINEAR):
    H, W = img.shape[:2]
    M = np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]])
    return cv2.warpAffine(img, M, (W, H), flags=flags, borderMode=cv2.BORDER_REFLECT)   # mirror edges = Motion Tile


def zoom_blur_frame(img, s0, s1, samples=9):
    """camera-shutter motion blur for a zoom from s0 to s1 within one frame (integrates the scale over the shutter).
    Sample count follows the blur length at the frame corner (<= 1.5 px per step) so long blurs stay smooth, not streaky."""
    if abs(np.log(s1 / s0)) < 0.004: return _scale_about_center(img, s1, cv2.INTER_LANCZOS4)
    H, W = img.shape[:2]
    span_px = abs(s1 - s0) * 0.5 * np.hypot(W, H)
    samples = int(min(96, max(samples, np.ceil(span_px / 1.5))))
    acc = np.zeros(img.shape, np.float32)
    for u in np.linspace(0, 1, samples):
        acc += _scale_about_center(img, s0 * (s1 / s0) ** u)
    return (acc / samples).astype(np.uint8)


def zoom_through(out_frames, in_frames, direction=+1, shutter=1.0, samples=11, pulse=(3, 0.5, 0.5), **kw):
    """out_frames: last n_out frames of the outgoing shot (or one still repeated); in_frames: first n_in of the incoming.
    direction +1 zooms in through the cut, -1 zooms out. Returns the transition frames (n_out + n_in).
    pulse = (gain, width_frames, centre_offset): extra radial blur concentrated on the cut (the 'CC Radial Fast Blur' look);
    the effective shutter at offset o is shutter * (1 + gain * exp(-0.5 * ((o - centre) / width) ** 2))."""
    n_out, n_in = len(out_frames), len(in_frames)
    s_out, s_in, r_out, r_in = zoom_schedule(n_out, n_in, **kw)
    if direction < 0: s_out, s_in, r_out, r_in = 1 / s_out, 1 / s_in, 1 / (1 + r_out) - 1, 1 / (1 + r_in) - 1
    # never show the frame edge: lift each side so its smallest scale (incl. the shutter span) is >= 100%
    lo_out = min(s_out.min(), (s_out / (1 + r_out) ** (shutter * (1 + pulse[0]))).min())
    lo_in = min(s_in.min(), (s_in / (1 + r_in) ** (shutter * (1 + pulse[0]))).min())
    s_out = s_out / min(lo_out, 1.0); s_in = s_in / min(lo_in, 1.0)
    G, wd, c = pulse
    sh = lambda o: shutter * (1 + G * np.exp(-0.5 * ((o - c) / wd) ** 2))
    n_samp = lambda e: int(min(41, max(samples, samples * e)))
    res = []
    for i, f in enumerate(out_frames):
        o = i - n_out; e = sh(o)
        s1 = s_out[i]; s0 = s1 / (1 + r_out[i]) ** e
        res.append(zoom_blur_frame(f, s0, s1, n_samp(e)))
    for j, f in enumerate(in_frames):
        e = sh(j)
        s1 = s_in[j]; s0 = s1 / (1 + r_in[j]) ** e
        res.append(zoom_blur_frame(f, s0, s1, n_samp(e)))
    return res

"""Picture engine stage 1: decode, retime (optical flow / shutter blur), reframe to 9:16 with push/shake/punch,
grade looks (S-curve, split tint, halation, vignette), letterbox band, film grain."""
import json, subprocess
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator

cv2.setNumThreads(2)


def ease(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)
def ease_out(u): u = np.clip(u, 0, 1); return 1 - (1 - u) ** 3


def cubic_bezier(x1, y1, x2, y2):
    """CSS / GSAP / AE-graph-editor cubic-bezier timing function: returns f(u) -> eased progress. Same maths as the browser
    (solve x(s) = u for s by Newton with bisection fallback, return y(s)), so Python and HTML/GSAP renders agree."""
    cx, bx = 3 * x1, 3 * (x2 - x1) - 3 * x1; ax = 1 - cx - bx
    cy, by = 3 * y1, 3 * (y2 - y1) - 3 * y1; ay = 1 - cy - by
    X = lambda s: ((ax * s + bx) * s + cx) * s; dX = lambda s: (3 * ax * s + 2 * bx) * s + cx; Y = lambda s: ((ay * s + by) * s + cy) * s
    def f(u):
        u = np.clip(np.asarray(u, np.float64), 0, 1); s = u.copy()
        for _ in range(8):
            d = dX(s); ok = np.abs(d) > 1e-7; s = np.where(ok, s - (X(s) - u) / np.where(ok, d, 1), s)
        lo, hi = np.zeros_like(u), np.ones_like(u); s = np.clip(s, 0, 1)
        for _ in range(30):                               # bisection polish (guarantees monotone, exact to ~1e-9)
            m = X(s) < u; lo = np.where(m, s, lo); hi = np.where(m, hi, s)
            bad = np.abs(X(s) - u) > 1e-7; s = np.where(bad, (lo + hi) / 2, s)
        return Y(s)
    return f


HEAVY_EASE = cubic_bezier(0.70, 0.18, 0.35, 0.92)   # r11 measured: 22 moves, speed peak at 0.50, median 0.64 s


# ---------------- source probing / loading ----------------
_probe = {}
def probe(path):
    """(width, height, fps) of a video file"""
    if path not in _probe:
        r = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                       'stream=width,height,r_frame_rate', '-of', 'json', path],
                                      capture_output=True, text=True).stdout)['streams'][0]
        num, den = r['r_frame_rate'].split('/')
        _probe[path] = (int(r['width']), int(r['height']), float(num) / float(den))
    return _probe[path]


def load_frames(path, a, b, fps=None):
    """decode [a-0.2, b+0.3] as BGR uint8 frames. Returns (frames, t0, fps). frame 0 sits at t0 = max(a-0.2, 0)."""
    w, h, pfps = probe(path)
    t0 = max(a - 0.2, 0)
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-i', path, '-t', f'{b - a + 0.5:.3f}',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), t0, (fps or pfps)


# ---------------- retime ----------------
_grid, _dis = {}, None
def flow_interp(f0, f1, w):
    """optical-flow in-between frame at fraction w (DIS at half resolution, both directions, warp both, blend)"""
    global _dis
    if _dis is None: _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, wd = f0.shape[:2]
    if (h, wd) not in _grid: _grid[(h, wd)] = tuple(np.mgrid[0:h, 0:wd].astype(np.float32))
    g0 = cv2.cvtColor(cv2.resize(f0, (wd // 2, h // 2)), cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cv2.resize(f1, (wd // 2, h // 2)), cv2.COLOR_BGR2GRAY)
    fw = _dis.calc(g0, g1, None); bw = _dis.calc(g1, g0, None)
    fw = cv2.resize(fw, (wd, h)) * 2; bw = cv2.resize(bw, (wd, h)) * 2
    w = np.float32(w); yy, xx = _grid[(h, wd)]
    w0 = cv2.remap(f0, xx - fw[..., 0] * w, yy - fw[..., 1] * w, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w1 = cv2.remap(f1, xx - bw[..., 0] * (1 - w), yy - bw[..., 1] * (1 - w), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(w0, 1 - w, w1, w, 0)


def sample(frames, t0, fps, ts, speed):
    """frame at source time ts. speed<0.95: optical flow; speed>1.1: shutter blur (average skipped frames)"""
    fi = (ts - t0) * fps
    i0 = int(np.floor(fi)); w = fi - i0
    i0 = min(max(i0, 0), len(frames) - 2)
    if speed > 1.1:
        k = int(round(speed))
        idx = np.clip(np.arange(i0 - k // 2, i0 + k // 2 + 1), 0, len(frames) - 1)
        return np.mean(frames[idx].astype(np.float32), 0).astype(np.uint8)
    if w < 0.06: return frames[i0]
    if w > 0.94: return frames[i0 + 1]
    if speed < 0.95: return flow_interp(frames[i0], frames[i0 + 1], w)
    return cv2.addWeighted(frames[i0], 1 - w, frames[i0 + 1], w, 0)


# ---------------- grade ----------------
# Looks are BGR tints. keep/s = S-curve mix. hal = halation tint (bloom from highlights above 0.75).
LOOKS = {
    'warm':    dict(sat_cap=None, sh=[-0.018, 0.000, 0.022], hi=[-0.02, 0.0, 0.015], hal=[0.25, 0.55, 1.0]),   # desert / golden
    'cold':    dict(sat_cap=0.86, sh=[0.035, 0.012, -0.012], hi=[0.02, 0.005, -0.01], hal=[1.0, 0.85, 0.7]),   # ice / night teal
    'neutral': dict(sat_cap=None, sh=[0.0, 0.0, 0.0],        hi=[0.0, 0.0, 0.0],       hal=[1.0, 1.0, 1.0]),
}
GRADE = dict(keep=0.72, s=0.28, hal_amt=0.16, vig=0.20)
_vig = {}


def vignette(W, H, amt=0.20):
    k = (W, H, amt)
    if k not in _vig:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = ((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2
        _vig[k] = (1 - amt * np.clip(r, 0, 1.6) ** 1.3)[..., None].astype(np.float32)
    return _vig[k]


def look_of(seg):
    if 'look' in seg: return seg['look']
    return 'warm' if seg.get('act', 1) == 1 else 'cold'


def grade(img, look='warm', sat=0.92, g=GRADE):
    H, W = img.shape[:2]
    lk = LOOKS[look] if isinstance(look, str) else look
    x = img.astype(np.float32) / 255.0
    L = (0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2])[..., None]
    x = L + (x - L) * (sat if lk['sat_cap'] is None else min(sat, lk['sat_cap']))
    s = x * x * (3 - 2 * x); x = x * g['keep'] + s * g['s']          # gentle S-curve
    sh = (1 - L) ** 2
    x += sh * np.array(lk['sh'], np.float32)                          # shadow tint
    x += L ** 3 * np.array(lk['hi'], np.float32)                      # highlight tint
    hl = np.clip((L - 0.75) / 0.25, 0, 1)                             # halation / bloom from highlights
    small = cv2.resize(hl, (W // 4, H // 4))
    small = cv2.GaussianBlur(small, (0, 0), 7)
    bloom = cv2.resize(small, (W, H))[..., None]
    x += bloom * np.array(lk['hal'], np.float32) * g['hal_amt']
    x *= vignette(W, H, g['vig'])
    return np.clip(x * 255, 0, 255).astype(np.uint8)


# ---------------- reframe ----------------
def cx_fn(seg):
    cx = seg.get('cx', 0.5)
    if isinstance(cx, (int, float)): return lambda t: cx
    p = PchipInterpolator([k[0] for k in cx], [k[1] for k in cx])
    lo, hi = cx[0][0], cx[-1][0]
    return lambda t: float(p(min(max(t, lo), hi)))


def shake_at(seg, ts_list, i, fps):
    dx = dy = dz = 0.0
    for (st, amp, tau) in seg.get('shake', []):
        t_ev = np.searchsorted(ts_list, st) / fps
        dt = i / fps - t_ev
        if 0 <= dt < tau * 4:
            env = np.exp(-dt / tau)
            dx += amp * env * np.sin(2 * np.pi * 9.5 * dt + 0.6)
            dy += amp * 0.8 * env * np.sin(2 * np.pi * 7.3 * dt + 1.9)
            dz += 0.035 * env
    return dx, dy, dz


def band_frame(fr, band, W, H):
    """letterbox: crop region -> band of given height, hard edges, centred on black"""
    x0, y0, x1, y1 = band['crop']
    reg = fr[y0:y1, x0:x1]
    TH = band.get('height', 540)
    sc = cv2.resize(reg, (W, TH), interpolation=cv2.INTER_LANCZOS4)
    out = np.zeros((H, W, 3), np.uint8)
    yy = (H - TH) // 2
    out[yy:yy + TH] = sc
    return out


def render_segment(seg, tl, path_out):
    """render one segment to a uint8 memmap (n, H, W, 3) at path_out"""
    W, H, fps_out = tl.W, tl.H, tl.fps
    n = seg['n']
    mm = np.lib.format.open_memmap(path_out, 'w+', np.uint8, (n, H, W, 3))
    if seg['src'] == 'black':
        mm[:] = 0; mm.flush(); return
    path = tl.sources[seg['src']]
    frames, t0, fps = load_frames(path, seg['a'], seg['b'], tl.src_fps.get(seg['src']))
    SH, SW = frames.shape[1:3]
    ts = seg['ts']
    sp = np.gradient(ts) * fps_out if n > 1 else np.ones(1)
    cxf = cx_fn(seg)
    z0, z1 = seg.get('push', (1.0, 1.0))
    h = seg.get('h', SH); y0 = seg.get('y0', 0)
    for i in range(n):
        fr = sample(frames, t0, fps, ts[i], sp[i])
        if 'band' in seg:
            img = band_frame(fr, seg['band'], W, H)
            z = 1.0 + seg['band'].get('settle', 0.03) * (1 - i / max(n - 1, 1))
            M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, z)
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LANCZOS4)
        else:
            u = i / max(n - 1, 1)
            dx, dy, dz = shake_at(seg, ts, i, fps_out)
            z = (z0 + (z1 - z0) * u) * (1 + dz)
            if seg.get('in_') == 'punch':
                z *= 1 + 0.08 * (1 - ease_out(i / 7))
            cx = cxf(ts[i]) * SW
            cy = y0 + h / 2
            s = H / h * z
            ww = W / s; hh = H / s
            x0 = min(max(cx - ww / 2, 0), SW - ww); yt = min(max(cy - hh / 2, 0), SH - hh)
            M = np.float32([[s, 0, -x0 * s + dx], [0, s, -yt * s + dy]])
            img = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
            bl = cv2.GaussianBlur(img, (0, 0), 1.3)
            img = cv2.addWeighted(img, 1.4, bl, -0.4, 0)
        mm[i] = grade(img, look_of(seg), seg.get('sat', 0.92))
    mm.flush()
    del frames


# ---------------- grain ----------------
class Grain:
    """24 cached frames of half-res Gaussian grain, mid-tone weighted"""
    def __init__(self, W, H, seed=3, amt=5.5, floor=1.2):
        rng = np.random.default_rng(seed)
        self.frames, self.amt, self.floor = [], amt, floor
        for _ in range(24):
            g = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
            g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 0.6), (W, H))
            self.frames.append(g[..., None])

    def __call__(self, img, k):
        x = img.astype(np.float32)
        L = x.mean(2, keepdims=True) / 255
        amt = self.amt * (0.35 + 0.65 * 4 * L * (1 - L)) + self.floor
        return np.clip(x + self.frames[k % 24] * amt, 0, 255).astype(np.uint8)

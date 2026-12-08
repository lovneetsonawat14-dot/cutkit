"""Forklift otter (Pinky) - interbehavior Short, 1080x1920 @ 30 fps, 25.733 s, VO-led (ElevenLabs 'Roger', 2026-12-08).

Story: a lost stuffed otter gets a job at Bismarck Airport. Visual anchor: Pinky's face is locked to the same screen
point (x 0.50, y 0.42) in every shot, so cuts read as match cuts.

    python jobs/forklift_otter/job.py masks  K0 K1   # rembg mattes for the isolate / text-behind frames (cached)
    python jobs/forklift_otter/job.py chunk  K0 K1   # render frames K0..K1-1 -> WORK/chunk_K0.mp4
    python jobs/forklift_otter/job.py sound          # 4-bus mix -> WORK/mix.wav (mastered -14 LUFS / -1 dBTP)
    python jobs/forklift_otter/job.py still  K       # one frame as PNG (for checks)
Sources (Drive folder from Daemon): WORK/src/{broll.mp4, vo.mp3, 07.png, 08.png}; sound: WORK/snd/*.wav
"""
import os, re, sys, json, subprocess
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..')); sys.path.insert(0, ROOT)
from cutkit import picture, transitions, matte
from cutkit.picture import HEAVY_EASE, ease_out, grade, Grain
from cutkit.kinetic import Kinetic, FONTS
from PIL import Image, ImageDraw, ImageFont

WORK = os.environ.get('WORK', '/home/user/work')
W, H, FPS = 1080, 1920, 30
DUR = 25.733; N = int(round(DUR * FPS))          # 772 frames
BROLL = os.path.join(WORK, 'src', 'broll.mp4')
SRC_H = 596                                      # usable source height (bottom 8 px = news ticker edge)
TX, TY = 0.50, 0.42                              # where Pinky's face sits on screen in every shot

LANE = 'pop_culture_story'
OVERRIDES = [('prestige restraint', 'warm, quirky human-interest story: grey-snap/halftone looks of the lane would cheapen it')]


def kf(t):  # seconds -> frame
    return int(round(t * FPS))


def eased(a, b, f=HEAVY_EASE, lead=0.0):
    """value a -> b along u in [0, 1]; lead > 0 starts partway into the curve so frame 0 is already moving"""
    def g(u):
        v = float(f(lead + (1 - lead) * np.clip(u, 0, 1))); v0 = float(f(lead))
        return a + (b - a) * (v - v0) / (1 - v0)
    return g


def path(keys):
    """keys [(t_local_s, value)], HEAVY_EASE between keys, held outside"""
    def g(t):
        if t <= keys[0][0]: return np.array(keys[0][1], float)
        for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
            if t <= t1:
                u = float(HEAVY_EASE((t - t0) / max(t1 - t0, 1e-6)))
                return np.array(v0, float) + (np.array(v1, float) - np.array(v0, float)) * u
        return np.array(keys[-1][1], float)
    return g


# ---------------- shot list ----------------
# t0/t1 edit time. src: broll in-point a, speed (or freeze frames). face: Pinky's face in source px (x, y), or a
# path of (local s, (x, y)). z: zoom over the shot (1.0 = source height fills the frame).
SHOTS = [
    dict(id='sidewalk', t0=0.00, t1=3.50, a=3.10, speed=0.672, face=(773, 280), z=eased(1.02, 1.14, lead=0.18),
         iso=True, look='neutral', why='"lost her stuffed otter at the airport" - alone on the curb, world grey, Pinky pink; boots walk in'),
    dict(id='forkclose', t0=3.50, t1=5.25, a=23.86, speed=0.62, face=(530, 300), z=eased(1.0, 1.07), look='warm',
         why='"Meanwhile..." zoom-through match cut, face to face, into Pinky on the forklift levers'),
    dict(id='forkseat', t0=5.25, t1=7.05, a=33.05, speed=1.0, freeze=8, face=(526, 352), z=eased(1.18, 1.26), punch=True,
         look='warm', title='forklift', why='"forklift certified": punch + impact into an 8-frame freeze on the whole forklift, title behind Pinky'),
    dict(id='kolton', t0=7.05, t1=11.95, a=7.08, speed=1.0, look='warm',
         face=path([(0.0, (600, 250)), (3.50, (610, 270)), (4.30, (680, 455))]),
         z=None, zkeys=[(0.0, 1.06), (3.50, 1.13), (4.30, 1.72), (4.90, 1.78)],
         why='mechanic Kolton Reis; motivated move down to Pinky on "gave her a job"'),
    dict(id='weld', t0=11.95, t1=12.95, a=20.45, speed=1.0, face=(400, 430), z=eased(1.02, 1.10), look='warm', why='repairs 1/3: welding'),
    dict(id='forklift2', t0=12.95, t1=13.95, a=22.20, speed=1.0, face=(505, 356), z=eased(1.28, 1.36), look='warm', why='repairs 2/3: on the forklift with Kolton'),
    dict(id='shopchair', t0=13.95, t1=14.95, still='07.png', face=(505, 440), z=eased(1.02, 1.22, f=ease_out), look='warm', why='repairs 3/3: shop chair (07 still), fast push'),
    dict(id='fbpost', t0=14.95, t1=17.20, card='08.png', look='warm', why='the real Bismarck Airport post, warm and slow'),
    dict(id='closeup', t0=17.20, t1=19.87, a=14.42, speed=0.30, face=(540, 380), z=eased(1.14, 1.24), look='warm', sat=0.86,
         why='"Sophie was writing letters asking for her otter back" - quiet close-up'),
    dict(id='cockpit', t0=19.87, t1=22.30, a=26.90, speed=1.0, face=(776, 290), z=eased(1.12, 1.28), look='warm',
         why='"Pinky finally clocked out" - zoom-through (out) into the cockpit window'),
    dict(id='tail', t0=22.30, t1=DUR, a=30.10, speed=0.60, face=(940, 344), ty=0.56, z=eased(1.06, 1.18), punch=True, look='warm',
         title='flyer', why='snap cut to the Air Medal tail: FREQUENT FLYER MILES behind Pinky, hard cut on "miles"'),
]
for s in SHOTS: s['k0'], s['k1'] = kf(s['t0']), kf(s['t1'])
SHOTS[-1]['k1'] = N

# boundary transitions: (frame of the cut, kind, arg)
ZOOMS = {SHOTS[1]['k0']: +1, SHOTS[9]['k0']: -1}           # zoom_through direction at those cuts
WHIPS = {SHOTS[3]['k0']: +1, SHOTS[4]['k0']: -1, SHOTS[5]['k0']: +1, SHOTS[6]['k0']: -1}
ZN = 6                                                     # zoom-through frames each side (0.2 s at 30 fps)
WN = 5                                                     # whip frames each side (0.17 s)
EVENTS = [(5.25, 'impact', 1.0), (22.30, 'impact', 0.45)]


def shot_at(k):
    for s in SHOTS:
        if s['k0'] <= k < s['k1']: return s
    return SHOTS[-1]


# ---------------- sources ----------------
_frames = {}
def src_frames(s):
    if s['id'] not in _frames:
        if 'still' in s:
            im = cv2.imread(os.path.join(WORK, 'src', s['still']))
            _frames[s['id']] = (im[None], 0.0, FPS)
        else:
            span = (s['t1'] - s['t0']) * s['speed']
            _frames[s['id']] = picture.load_frames(BROLL, s['a'], s['a'] + span + 0.1)
    return _frames[s['id']]


def src_time(s, k):
    i = k - s['k0']
    if s.get('freeze'): i = max(0, i - s['freeze'])
    return s['a'] + i / FPS * s['speed']


def z_of(s, k):
    t = (k - s['k0']) / FPS
    if s.get('zkeys'): return float(path([(a, (b,)) for a, b in s['zkeys']])(t)[0])
    return s['z']((k - s['k0']) / max(s['k1'] - s['k0'] - 1, 1))


def face_of(s, k):
    f = s['face']
    return np.array(f((k - s['k0']) / FPS), float) if callable(f) else np.array(f, float)


def frame_geom(s, k, SW):
    z = z_of(s, k)
    if s.get('punch'): z *= 1 + 0.08 * (1 - ease_out((k - s['k0']) / 7))
    sc = H / SRC_H * z
    fx, fy = face_of(s, k)
    x0 = np.clip(fx - TX * W / sc, 0, SW - W / sc); y0 = np.clip(fy - s.get('ty', TY) * H / sc, 0, SRC_H - H / sc)
    return sc, x0, y0


def card_frame(s, k):
    """08 Facebook post: full-width card over a blurred, darkened copy; slow heavy push onto the opening lines
    ("Pinky Galaxy is heading home today...") so the real post is readable at phone size"""
    im = cv2.imread(os.path.join(WORK, 'src', s['card']))
    post = im[0:600, 30:556]                                           # drop the news 'T' tag at the left edge
    lab = cv2.cvtColor(post, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (6, 6)).apply(lab[..., 0])       # lift the ghosted post text
    post = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    ph, pw = post.shape[:2]
    u = (k - s['k0']) / max(s['k1'] - s['k0'] - 1, 1)
    e = float(HEAVY_EASE(0.10 + 0.90 * u)); e0 = float(HEAVY_EASE(0.10)); e = (e - e0) / (1 - e0)
    c0 = W / pw; c = c0 * (1.0 + 0.62 * e)
    A = np.array([0.30 * pw, 0.165 * ph])                              # first text line, left third
    P0 = c0 * A + np.array([0, (H - ph * c0) / 2 - 60]); P1 = np.array([0.36 * W, 0.40 * H])
    P = P0 + (P1 - P0) * e
    x0, y0 = P - c * A
    bg = cv2.GaussianBlur(cv2.resize(post, (W, H)), (0, 0), 45).astype(np.float32) * 0.38
    M = np.float32([[c, 0, x0], [0, c, y0]])
    fg = cv2.warpAffine(post, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    a = cv2.warpAffine(np.ones((ph, pw), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    sh = cv2.GaussianBlur(np.roll(a[..., 0], 16, 0), (0, 0), 26)[..., None]
    bl = cv2.GaussianBlur(fg, (0, 0), 1.3); fg = cv2.addWeighted(fg, 1.4, bl, -0.4, 0).astype(np.float32)
    out = bg * (1 - 0.5 * sh)
    out = out * (1 - a) + fg * a
    return np.clip(out, 0, 255).astype(np.uint8)


def base(k):
    """framed + graded picture of frame k (no transitions, text or grain)"""
    s = shot_at(k)
    if 'card' in s: return grade(card_frame(s, k), 'warm', 0.95)
    frames, t0, fps = src_frames(s)
    if 'still' in s:
        fr = frames[0]; SW = fr.shape[1]
    else:
        ts = src_time(s, k); fr = picture.sample(frames, t0, fps, ts, 1.0)   # locked-off toy shots: frame blend, not optical flow (flow smeared the wing edge)
        SW = fr.shape[1]
    sc, x0, y0 = frame_geom(s, k, SW)
    M = np.float32([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
    img = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    bl = cv2.GaussianBlur(img, (0, 0), 1.6); img = cv2.addWeighted(img, 1.22, bl, -0.22, 0)   # gentle: the news source already carries edge enhancement
    img = grade(img, s.get('look', 'warm'), s.get('sat', 0.96))
    if s.get('iso'):
        m = mask(k, img)
        img = matte.isolate(img, m, keep_sat=1.18, bg_sat=0.06)
    return img


# ---------------- mattes ----------------
MDIR = os.path.join(WORK, 'masks'); os.makedirs(MDIR, exist_ok=True)
def pink(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 140) & (hsv[..., 0] <= 178) & (hsv[..., 1] > 45) & (hsv[..., 2] > 90)).astype(np.uint8)
    return cv2.dilate(m, np.ones((61, 61), np.uint8))


def mask(k, img):
    """Pinky matte (rembg isnet-general-use at half res, gated by a dilated pink-hue mask so hands/boots stay out)"""
    p = os.path.join(MDIR, f'{k:04d}.png')
    s = shot_at(k)
    if s.get('freeze') and k - s['k0'] < s['freeze']: p = os.path.join(MDIR, f'{s["k0"]:04d}.png')
    if not os.path.exists(p):
        small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        m = matte.subject_mask(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), 'isnet-general-use')
        g = pink(img).astype(np.uint8)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        g = cv2.drawContours(np.zeros_like(g), cnts, -1, 1, -1)               # fill holes (black nose, eyes)
        m = cv2.resize(m, (W, H)); b = (m > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.maximum(m, cv2.GaussianBlur(cv2.drawContours(np.zeros_like(b), cnts, -1, 1, -1).astype(np.float32), (0, 0), 2)) * g
        cv2.imwrite(p, (np.clip(m, 0, 1) * 255).astype(np.uint8))
    return cv2.imread(p, 0).astype(np.float32) / 255


# ---------------- transitions ----------------
_zcache = {}
def with_transitions(k):
    for kc, d in ZOOMS.items():
        if kc - ZN <= k < kc + ZN:
            if kc not in _zcache:
                outs = [base(j) for j in range(kc - ZN, kc)]; ins = [base(j) for j in range(kc, kc + ZN)]
                _zcache[kc] = transitions.zoom_through(outs, ins, direction=d, fps=FPS)
            return _zcache[kc][k - (kc - ZN)]
    img = base(k)
    for kc, d in WHIPS.items():
        if kc - WN <= k < kc:
            img = transitions.whip(img, picture.ease((k - (kc - WN) + 1) / WN), d, 'x')
        elif kc <= k < kc + WN:
            img = transitions.whip(img, picture.ease(1 - (k - kc) / WN), -d, 'x')
    return img


# ---------------- type ----------------
WORDS = json.load(open(os.path.join(WORK, 'words.json')))
for _w in WORDS: _w['word'] = re.sub(r'^Pinkie', 'Pinky', _w['word'])
TITLE_WORDS = {'forklift': ('forklift', 'certified.'), 'flyer': ('with', 'frequent', 'flyer', 'miles.')}
_skip = {i for i, w in enumerate(WORDS) if (w['t'] > 5.0 and w['t'] < 7.0 and w['word'].lower() in TITLE_WORDS['forklift'])
         or (w['t'] > 24.0 and w['word'].lower() in TITLE_WORDS['flyer'])}
CAP_WORDS = [w for i, w in enumerate(WORDS) if i not in _skip]
PINK = (255, 92, 170); SUN = (255, 208, 80)
import cutkit.kinetic as _kin
_kin.clean = lambda w: re.sub(r"[^A-Za-z0-9'’?!-]", '', w).upper().replace('’', "'")
CAP_Y = 0.085
KIN = Kinetic(CAP_WORDS, W, H, FPS, anchor=(0.10, CAP_Y), accents=[PINK, SUN], optics=True, k_line=0.112, k_small=0.05, k_hero=0.122)
# Pinky sits in the lower half of most source frames, so captions ride the top band; over the Kolton shot they sit on
# his chest (between his face and Pinky), then go back up once the frame has moved down to Pinky
for b in KIN.blocks:
    if 7.0 <= b['t0'] < 10.5: KIN.anchor = (0.10, 0.40); KIN._layout(b)
    if b['t0'] < 5.25: b['t1'] = min(b['t1'], 5.25)
    if 22.0 < b['t0'] < 24.0: b['t1'] = min(b['t1'], 24.08)
KIN.anchor = (0.10, CAP_Y)

HEAVYW = os.path.join(FONTS, 'Archivo-VF.ttf')
def tfont(px, wdth=112):
    f = ImageFont.truetype(HEAVYW, int(px)); f.set_variation_by_axes([900, wdth]); return f


def syl_of(word, t_lo=0):
    w = next(w for w in WORDS if w['word'].lower().strip('.,') == word and w['t'] >= t_lo)
    return [(c.upper(), t) for c, t in w['syl']]


# title lines: (syllable chunks, cap px, y centre). Chunks reveal on their onsets (type-on), each pops 1.10 -> 1.00.
TITLES = {
    'forklift': dict(t1=7.05, lines=[(syl_of('forklift', 5), 240, 640), (syl_of('certified', 5), 200, 880)]),
    'flyer': dict(t1=DUR + 1, lines=[([('WITH', syl_of('with', 24)[0][1])], 64, 200), (syl_of('frequent', 24), 190, 360),
                                    (syl_of('flyer', 24), 270, 600), (syl_of('miles', 24), 190, 830)]),
}


def title_layer(name, t):
    T = TITLES[name]; L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    for chunks, cap, yc in T['lines']:
        full = ''.join(c for c, _ in chunks)
        f = tfont(100); hb = f.getbbox('H'); px = 100 * cap / (hb[3] - hb[1])
        f = tfont(px); wfull = f.getlength(full)
        if wfull > 0.76 * W: f = tfont(px * 0.76 * W / wfull); wfull = f.getlength(full)   # clear of the Shorts/Reels button rail
        x = 0.47 * W - wfull / 2; asc = f.getbbox('H')[1]; capw = f.getbbox('H')[3] - asc
        for c, ts in chunks:
            if t < ts - 1e-6: break
            age = min(1.0, (t - ts) / 0.14); e = 1 - (1 - age) ** 3; sc = 1.10 - 0.10 * e
            fc = f if abs(sc - 1) < 1e-3 else tfont(f.size * sc)
            cw = f.getlength(c); cx = x + cw / 2
            wc = fc.getlength(c); y = yc - capw * sc / 2 - fc.getbbox('H')[1]
            d.text((cx - wc / 2, y), c, font=fc, fill=(255, 255, 255, int(255 * min(1, age * 2.5))))
            x += cw
    a = np.array(L)
    if T is TITLES['forklift'] or True:
        # ink: warm white with a pink-magenta under-glow so it belongs to Pinky
        al = a[..., 3].astype(np.float32) / 255
        glow = cv2.GaussianBlur(al, (0, 0), 18) * 0.55
        sh = np.roll(cv2.GaussianBlur(al, (0, 0), 6), 10, 0) * 0.45
        rgb = np.zeros((H, W, 3), np.float32)
        out_a = np.clip(np.maximum(al, np.maximum(glow, sh)), 0, 1)
        col = al[..., None] * np.array([236, 246, 255], np.float32) + (1 - al[..., None]) * (
            (glow[..., None] * np.array([170, 60, 255], np.float32) + sh[..., None] * np.array([20, 10, 30], np.float32)) / np.maximum(glow + sh, 1e-4)[..., None])
        rgb = col
        return np.dstack([np.clip(rgb, 0, 255), out_a * 255]).astype(np.uint8)   # BGR + A


def pull(img, alpha, amt, keep=None, target=0.24):
    """feathered local exposure pull under white type (README: scrim only while text is up). Adaptive: only as deep as
    this ground needs for white ink to hold >= 3:1 (ground luminance p80 -> target), capped at amt; dark grounds untouched"""
    core = cv2.dilate((alpha > 8).astype(np.uint8), np.ones((61, 61), np.uint8))
    if not core.any(): return img
    m = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 46); m = np.clip(m * 1.7, 0, 1)
    if keep is not None: m = m * (1 - keep)
    L = (0.0722 * img[..., 0] + 0.7152 * img[..., 1] + 0.2126 * img[..., 2])[core > 0] / 255.0
    need = float(np.clip(1 - target / max(np.percentile(L, 80), 1e-3), 0, amt))
    return (img.astype(np.float32) * (1 - need * m[..., None])).astype(np.uint8)


def compose(k):
    t = k / FPS
    img = with_transitions(k)
    s = shot_at(k)
    if s.get('title') and t < TITLES[s['title']]['t1']:
        lay = title_layer(s['title'], t)
        if lay[..., 3].max() > 0:
            sm = mask(k, base(k))
            img = pull(img, lay[..., 3], 0.80, keep=sm)                            # exposure pull behind the title, not on Pinky
            img = matte.behind(img, lay, sm, feather=1.5)
    img = transitions.apply_events(img, k, EVENTS, FPS)
    if KIN.active(t):
        img = pull(img, KIN._layer(t, W, H)[..., 3], 0.80)                         # feathered local pull only while words are up
    img = KIN.draw(img, t, shutter=0.5)
    return img


GRAIN = None
def final(k):
    global GRAIN
    if GRAIN is None: GRAIN = Grain(W, H, amt=3.8, floor=0.9)
    return GRAIN(compose(k), k)


# ---------------- sound (cutkit.sound 4-bus Mixer + pedalboard) ----------------
def sound():
    from cutkit.sound import Mixer, db
    from pedalboard import HighpassFilter, Compressor, PeakFilter, LowShelfFilter, Limiter
    import pyloudnorm as pyln, soundfile as sf
    SND = os.path.join(WORK, 'snd'); S = lambda n: os.path.join(SND, n + '.wav')
    m = Mixer(DUR, pad=0.0); SR = m.SR; rng = np.random.default_rng(4)

    # VO: dead centre, 80 Hz high-pass, gentle 3:1, never clipped
    vo = m.load(S('vo')).mean(1, keepdims=True).repeat(2, 1)
    vo = m.fx(vo, HighpassFilter(80), Compressor(threshold_db=-22, ratio=3, attack_ms=8, release_ms=140))
    vo = m.norm(vo, -17.0); m.put('vo', vo, 0.0)
    env = np.abs(m.bus['vo'][:, 0]); k = int(0.05 * SR); env = np.convolve(env, np.ones(k) / k, 'same')
    act = np.clip((20 * np.log10(env + 1e-9) + 50) / 12, 0, 1)                    # 1 while Roger speaks
    k = int(0.18 * SR); act = np.convolve(act, np.ones(k) / k, 'same').astype(np.float32)

    # amb: low-passed hangar/terminal room tone (brown noise + HVAC hum), -30 dB from 0 to the end - no digital silence
    n = m.N; br = np.cumsum(rng.normal(0, 1, (n, 2)), 0).astype(np.float32); br -= m.lp(br, 8)
    amb = m.lp(br, 520) + 0.004 * np.sin(2 * np.pi * 120 * m.tt)[:, None] * np.std(br)
    air = m.hp(m.lp(rng.normal(0, 1, (n, 2)).astype(np.float32), 2600), 700) * 0.05 * np.std(br)
    m.put('amb', m.norm(amb + air, -30.0), 0.0)

    # music: one continuous warm pizzicato bed, mids carved around Roger, ducked -7 dB under the VO
    mus = m.load(S('music'))[m.T(2.02):m.T(2.02) + m.N].copy()
    mus = m.fx(mus, PeakFilter(1800, -4.5, 0.8), PeakFilter(3200, -3.0, 1.0), LowShelfFilter(140, -2.0))
    mus = m.norm(mus, -21.0)
    mus *= (1 - (1 - db(-7)) * act)[:, None]
    m.put('music', m.fade(mus, 0.005, 0.12), 0.0)
    # emotional turn 14.95 -> 19.87: muffle to ~450 Hz and -12 dB over 0.35 s (never a hard mute), open back up into the payoff
    e = m.ramp(14.95, 15.30, 19.62, 19.90)
    m.muffle(e, 450); m.bus['music'] *= (1 - (1 - db(-12)) * e)[:, None]

    fr = 1 / FPS
    def body_air(t, lo=-16, hi=-18, verb=0.22, lead=3, semis=0.0):
        m.sfx('whoosh_low', t - lead * fr, lo, a=1.5, b=3.3, lpf=180, peak_at=2.357, fi=0.15, fo=0.4, semis=semis)
        m.sfx('whoosh_air', t - lead * fr, hi, hpf=1200, verb=verb, peak_at=0.242, fi=0.04, fo=0.12, semis=semis)
    def thump(t, g):                                                            # soft felt thump, no shake
        x = m.sine_glide(72, 42, 0.45, 0.10); m.put('sfx', m.lp(x, 160), t - 0.004, g)

    body_air(3.50, lo=-20, hi=-22, verb=0.18)                                   # zoom-through into the forklift
    body_air(5.25)                                                              # "forklift certified" punch + freeze
    thump(5.25, -15); m.sfx(S('shutter'), 5.25, -20, peak_at=0.183, fo=0.1)    # the freeze is a snapshot
    m.sfx(S('click'), 5.255, -23, peak_at=0.211); m.sfx(S('pop'), 6.11, -21, peak_at=0.047)
    body_air(7.05, lo=-20, hi=-19, verb=0.15, lead=2)                           # whip into Kolton
    for t, st in [(11.95, -2.0), (12.95, 0.0), (13.95, 2.5)]:                   # repair montage, no two cuts alike
        m.sfx('whoosh_air', t - 2 * fr, -20, semis=st, verb=0.18, fo=0.15, hpf=900, peak_at=0.242)
        m.sfx(S('shutter'), t, -20, semis=st, peak_at=0.183, fo=0.08)
    m.sfx(S('paper'), 15.05, -27, a=0.6, b=2.2, fi=0.05, fo=0.4)                # paper foley under the letters beat
    m.sfx(S('paperflip'), 17.20, -26, a=5.6, b=6.6, peak_at=6.156, fi=0.08, fo=0.3)
    m.sfx('revcym', 19.87, -22, lpf=3500, peak_at=4.757, fi=0.3, fo=0.05)       # swell into "Pinky finally clocked out"
    m.sfx('whoosh_low', 19.87, -24, a=1.5, b=3.3, lpf=200, peak_at=2.357, fi=0.1, fo=0.5)
    thump(22.30, -18); m.sfx(S('pop'), 22.30, -22, peak_at=0.047)               # snap cut to the tail
    for t in [24.385, 24.785, 25.09]: m.sfx(S('pop'), t, -23, peak_at=0.047, semis=(t - 24.4) * 3)

    mix = m.mixdown(gains=dict(music=0, vo=0, sfx=0, amb=0), comp=(-14, 1.6, 15, 160))
    meter = pyln.Meter(SR)
    pre = mix.copy(); g = 0.0
    for _ in range(6):
        out = Pedalboard_limit(pre * db(g), SR); L = meter.integrated_loudness(out)
        if abs(L + 14.0) < 0.05: break
        g += -14.0 - L
    mix = out
    L = meter.integrated_loudness(mix)
    mix[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))[:, None]
    m.write(mix, os.path.join(WORK, 'mix.wav')); print('LUFS', round(L, 2))


def Pedalboard_limit(x, sr):
    from pedalboard import Pedalboard, Limiter
    # JUCE limiter adds make-up gain (= -threshold): undo it, so the ceiling is a real -1.8 dBFS sample peak
    y = Pedalboard([Limiter(threshold_db=-4.0, release_ms=90)])(x.T.copy(), sr).T.astype(np.float32)
    return y * 10 ** (-1.8 / 20) / max(1e-6, float(np.abs(y).max()))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'still':
        k = int(sys.argv[2]); cv2.imwrite(sys.argv[3] if len(sys.argv) > 3 else os.path.join(WORK, f'still_{k}.png'), final(k))
    elif cmd == 'sound':
        sound()
    elif cmd == 'masks':
        k0, k1 = int(sys.argv[2]), int(sys.argv[3])
        for k in range(k0, k1):
            s = shot_at(k)
            if s.get('iso') or s.get('title'): mask(k, base(k))
    elif cmd == 'chunk':
        k0, k1 = int(sys.argv[2]), int(sys.argv[3])
        out = os.path.join(WORK, f'chunk_{k0:04d}.mp4')
        p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                              '-c:v', 'libx264', '-preset', 'medium', '-crf', '10', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
        for k in range(k0, k1):
            p.stdin.write(final(k).tobytes())
            if k % 25 == 0: print(k, flush=True)
        p.stdin.close(); p.wait()


def manifest():
    caps = []
    for b in KIN.blocks:
        caps.append(dict(t0=round(b['t0'], 2), t1=round(b['t1'], 2), text=' '.join(u['text'] for u in b['units']), font='Archivo 900', ink=[250, 250, 250]))
    for name, T in TITLES.items():
        t0 = min(c[0][1] for c, _, _ in T['lines']); t1 = min(T['t1'], DUR)
        for chunks, _, _ in T['lines']:
            caps.append(dict(t0=round(t0, 2), t1=round(t1, 2), text=''.join(c for c, _ in chunks), font='Archivo 900 wide', ink=[255, 246, 236]))
    src = [dict(t0=7.0, t1=12.0, why="Kolton's name embroidered on his hoodie, Bismarck Airport cap and truck logos (real footage)"),
           dict(t0=12.9, t1=15.0, why='real shop/forklift labels and the Cornwell chair in the B-roll'),
           dict(t0=14.9, t1=17.3, why="the real Bismarck Airport Facebook post is the shot"),
           dict(t0=17.2, t1=19.9, why='Bismarck Airport sign behind Pinky in the close-up'),
           dict(t0=22.2, t1=DUR, why='Bismarck Air Medal tail markings (real footage)')]
    M = dict(lane=LANE, overrides=[dict(rule='technique', why=OVERRIDES[0][1]),
                                   dict(rule='font', why='house kinetic caption faces (Archivo 900, cutkit.kinetic) carry the channel look across Shorts'),
                                   dict(rule='ink', why="hero words in Pinky pink / warm yellow: the otter's own colour is the accent"),
                                   dict(rule='pacing', why='VO-led story, cuts follow sentences')],
             captions=caps, source_text=src,
             techniques=['motion-frame-zero', 'colour-isolation', 'zoom-through', 'punch-cut', 'impact-zoomburst', 'text-behind-subject',
                         'whip-tilt', 'motivated-pan', 'heavy-ease-moves', 'word-onset-captions', 'type-on-reveal', 'type-optics',
                         'ambience-bed', 'vo-duck', 'muffle-slowmo', 'reverse-suck', 'sound-leads-picture', 'zero-dead-weight', 'film-grain'],
             shots=[dict(id=s['id'], t0=s['t0'], t1=round(s['t1'], 3), why=s['why']) for s in SHOTS])
    json.dump(M, open(os.path.join(HERE, 'manifest.json'), 'w'), indent=1)
    print('manifest', len(caps), 'captions')


if __name__ == '__main__' and sys.argv[1] == 'manifest':
    manifest()

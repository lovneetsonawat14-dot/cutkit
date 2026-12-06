"""Dunesday Clash - Cut to Suspense, 1080x1920, 27.09 s, VO-led (ElevenLabs 'Roger', 2026-12-06).
Lane: prestige_scifi (both films are cinema-first trailers). Captions = the VO words, phrase by phrase (Daemon's rule).
Full-bleed 9:16 except three horizontal 50/50 splits: $100M vs $370M, Dec 18 logos, Chani vs Doom (loops into frame 0).

python3 jobs/dunesday_clash/job.py sheet    -> contact sheet (1 still per shot, captions on) for approval
python3 jobs/dunesday_clash/job.py render   -> final MP4 (needs the music stems: STEMS dir)
"""
import os, sys, json, subprocess
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..')); sys.path.insert(0, ROOT)
from cutkit.captions import TitleCard

SRC = '/mnt/user-data/uploads/Avengers Doomsday/Source/01_Raw_Downloads'
OUT = '/home/claude/dc'
W, H = 1080, 1920
FPS = 24000 / 1001

LANE = 'prestige_scifi'
OVERRIDES = [
    ('type-is-rare', 'every VO word is on screen as a phrase card: Daemon wants captions to match the spoken VO (2026-12-06)'),
]

# active picture box per source (cropdetect, 2026-12-06)
ACTIVE = {'SRC_01': (1920, 804, 0, 138), 'SRC_02': (2560, 1072, 0, 184), 'SRC_04': (3840, 1744, 0, 208),
          'SRC_06': (3840, 1744, 0, 208), 'SRC_08': (3840, 1608, 0, 0)}


def src(tag):
    return next(os.path.join(SRC, f) for f in os.listdir(SRC) if f.startswith(tag))


# (t0, t1 on the timeline, layout, panes). pane = (source, in-point s, x-centre 0..1 of the active width, note)
# layout 'full' = one 9:16 pane; 'split' = top/bottom 1080x960 panes, each a list of (dur, pane) segments.
SHOTS = [
    (0.00, 5.28, 'full', [('SRC_08', 155.50, [(0, 0.60), (2.0, 0.57), (3.6, 0.46), (5.3, 0.44)], 'Marvel assembly: Thor catches Mjolnir, pull back to Steve front-and-centre')]),
    (5.28, 8.91, 'full', [('SRC_08', 136.77, 0.53, 'backlit Doom, arms open before the Sentinels')]),
    (8.91, 10.66, 'full', [('SRC_02', 40.10, 0.40, 'backlit Doom rising through smoke into the sun')]),
    (10.66, 13.16, 'full', [('SRC_04', 70.08, 0.50, 'sandworm mouth erupting')]),
    (13.16, 14.91, 'full', [('SRC_04', 72.58, 0.50, 'sandworm arc into the dunes')]),
    (14.91, 15.41, 'full', [('SRC_04', 105.78, 0.64, 'spice-blue Fremen eyes')]),
    (15.41, 15.95, 'full', [('SRC_04', 106.28, 0.50, 'blue Fremen eye macro')]),
    (15.95, 20.64, 'split', {'top': [(4.09, ('SRC_04', 58.02, 0.55, 'ornithopters over the ziggurat')),
                                     (0.60, ('SRC_06', 134.97, 0.50, 'lone ornithopter, white sky'))],
                             'bot': [(1.17, ('SRC_02', 67.45, 0.45, 'Cyclops turns, optic blast')),
                                     (0.52, ('SRC_02', 68.62, 0.50, 'Cyclops sky-beam')),
                                     (3.00, ('SRC_08', 140.40, 0.52, 'Cyclops touches the visor'))]}),
    (20.64, 23.76, 'full', [('SRC_04', 52.65, 0.48, 'brutalist Dune staircase (dissolving in from the battlefield)')]),
    (23.76, 25.28, 'split', {'top': [(1.52, ('SRC_06', 159.30, 0.50, 'DUNE PART THREE logo'))],
                             'bot': [(1.52, ('SRC_01', 126.00, 'fit', 'AVENGERS DOOMSDAY logo'))]}),
    (25.28, 27.09, 'split', {'top': [(1.81, ('SRC_04', 65.00, 0.60, 'Chani'))],
                             'bot': [(1.81, ('SRC_08', 84.00, 0.46, 'Doom face-on, green cathedral'))]}),
]

# phrase cards = the VO words (ASR word times on the VO). lines: (text, weight, cap, tracking); set-up thin & wide, payoff heavy & tight
SET = lambda t: (t, 600, 0.036, 0.40)
PAY = lambda t, cap=0.062: (t, 800, cap, 0.02)
CARDS = [
    (0.00, 1.30, [PAY('AVENGERS DOOMSDAY', 0.056)]),
    (1.36, 4.90, [SET("CAN'T PLAY ON A SINGLE"), PAY('IMAX SCREEN', 0.07), SET('IN AMERICA')]),
    (4.96, 8.55, [SET("IT'S TRACKING A"), PAY('$370 MILLION', 0.08), SET('OPENING')]),
    (8.64, 10.78, [SET("MARVEL'S"), PAY('BIGGEST EVER', 0.07)]),
    (10.88, 12.50, [SET('AND'), PAY('DUNE PART 3', 0.07)]),
    (12.50, 14.60, [SET('JUST LOCKED OUT'), PAY('EVERY US IMAX', 0.07)]),
    (14.60, 16.40, [SET('SCREEN FOR'), PAY('THREE WEEKS', 0.07)], (0.10, 0.26)),   # keep off the iris
    (20.64, 23.66, [SET('AND DUNE STILL TOOK'), PAY('THE BIGGEST SCREENS', 0.058), SET('IN THE COUNTRY')]),
]
# split cards live in a pane: (t0, t1, pane 'top'|'bot'|'seam', lines)
SPLIT_CARDS = [
    (16.56, 20.55, 'top', [SET('UNDER'), PAY('$100 MILLION', 0.075)]),     # payoff centred in its half (mirrored below)
    (18.08, 18.60, 'seam', [SET('VERSUS')]),
    (18.60, 20.55, 'bot', [PAY('$370 MILLION', 0.075)]),
    (23.76, 25.22, 'seam', [PAY('DECEMBER 18TH', 0.06)]),
    (25.28, 27.09, 'q', [SET('WHICH TICKET ARE YOU'), PAY('BUYING FIRST?', 0.066)]),   # the question sits between Chani and Doom
]


def vf(tag, xc, w, h, dt0=0.0):
    """crop the active box, then a (w:h) window centred at xc of the active width, scaled to w x h.
    xc: number, [(dt, x), ...] keyframes (linear, for following a pan), or 'fit' (whole frame scaled to width over a
    blurred zoom of itself - for title cards that are wider than the pane). dt0 = seek offset inside the shot (stills)."""
    aw, ah, ax, ay = ACTIVE[tag]
    base = f'crop={aw}:{ah}:{ax}:{ay}'
    if xc == 'fit':
        fh = int(round(w * ah / aw / 2) * 2)
        return (f'{base},split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma=60,eq=brightness=-0.32:saturation=0.8[bg];'
                f'[b]scale={w}:{fh}:flags=lanczos[fg];[bg][fg]overlay=0:(H-h)/2,setsar=1')
    cw = min(aw, int(round(ah * w / h / 2) * 2))
    if isinstance(xc, (list, tuple)):
        e = f'{xc[-1][1]}'
        for (t0, x0), (t1, x1) in reversed(list(zip(xc[:-1], xc[1:]))):
            e = f'if(lt(t+{dt0},{t1}),{x0}+({x1}-{x0})*(t+{dt0}-{t0})/{t1 - t0},{e})'
        xe = f'max(0,min({aw - cw},({e})*{aw}-{cw / 2}))'
        return f"{base},crop={cw}:{ah}:'{xe}':0,scale={w}:{h}:flags=lanczos,setsar=1"
    x = int(np.clip(xc * aw - cw / 2, 0, aw - cw)) // 2 * 2
    return f'{base},crop={cw}:{ah}:{x}:0,scale={w}:{h}:flags=lanczos,setsar=1'


def still(pane, dt, w, h):
    tag, t_in, xc, _ = pane
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t_in + dt:.3f}', '-i', src(tag), '-frames:v', '1', '-filter_complex', vf(tag, xc, w, h, dt0=dt),
                          '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()


def gain(img, p, graded):
    g = GAIN.get(p[:2], 1.0) if graded else 1.0
    return img if g >= 0.999 else np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


_STILL = {}
def frame_at(t, graded=True):
    """picture (no captions) at timeline time t, from stills - used for the contact sheet and placement"""
    for t0, t1, lay, panes in SHOTS:
        if not (t0 <= t < t1): continue
        if lay == 'full':
            k = (panes[0][:2], round(t - t0, 3))
            if k not in _STILL: _STILL[k] = still(panes[0], t - t0, W, H)
            return gain(_STILL[k], panes[0], graded)
        out = np.zeros((H, W, 3), np.uint8)
        for k, half in (('top', 0), ('bot', 1)):
            acc = t0
            for d, p in panes[k]:
                if t < acc + d or (d, p) == panes[k][-1]:
                    kk = (p[:2], round(t - acc, 3))
                    if kk not in _STILL: _STILL[kk] = still(p, t - acc, W, 960)
                    out[half * 960:(half + 1) * 960] = gain(_STILL[kk], p, graded); break
                acc += d
        return out
    raise ValueError(t)


class Card(TitleCard):
    """TitleCard kept inside the Shorts safe area: text never wider than 0.72 W (clear of the right action rail at x>0.87)"""
    def layer(self, lines, u, max_w=0.72):
        return super().layer(lines, u, max_w)


SAFE_BOTTOM = 0.79          # bottom 20 % is the platform caption/handle zone


def block_bottom(lines, y):
    c = Card(W, H); c.y = y; m = c.layer(lines, 0.0) > 0.5; r = np.where(m.any(1))[0]
    return r[-1] / H if len(r) else y


INK = (242, 238, 228)       # one warm white for the whole edit (Daemon 2026-12-06: no colour switching between shots)
TC = Card(W, H, palette=(INK,), glow_amt=0.22)
GAIN = {}                   # per-pane exposure pull so white type holds >= 3:1 (whole shot, no bed, no edges)
TARGET_CR, MIN_GAIN = 3.6, 1.0     # global pulls off: contrast now comes from a local, feathered exposure pull
SEAM_Y = {'top': 'mid', 'bot': 'mid', 'seam': (0.475, 0.5), 'q': 'centre'}
_PLACE = {}


def cuts():
    """every picture change on the timeline (shot cuts + pane segment cuts inside splits)"""
    c = set()
    for t0, t1, lay, panes in SHOTS:
        c.update((t0, t1))
        if lay == 'split':
            for k in ('top', 'bot'):
                acc = t0
                for d, _ in panes[k][:-1]: acc += d; c.add(round(acc, 3))
    return sorted(c)


def payoff_centred(lines, yc):
    """card top y such that the heavy (payoff) line is centred on yc - mirrors the two halves of a split exactly"""
    c = Card(W, H); c.y = 0.3; m = c.layer(lines, 0.0) > 0.5; rows = np.where(m.any(1))[0]
    pay = Card(W, H); pay.y = 0.3
    last = lines[-1]; off = sum(l[2] * min(W, H) * (1 + c.gap) for l in lines[:-1])
    return yc - (off + last[2] * min(W, H) / 2) / H


def block_centred(lines, yc=0.5):
    c = Card(W, H); c.y = 0.3; r = np.where((c.layer(lines, 0.0) > 0.5).any(1))[0]
    return 0.3 + (yc - (r[0] + r[-1]) / 2 / H)


def yset(pane, lines):
    v = SEAM_Y[pane]
    if v == 'mid': return [payoff_centred(lines, 0.25 if pane == 'top' else 0.75)]
    if v == 'centre': return [block_centred(lines, 0.5)]     # the closing question sits on the seam between Chani and Doom
    return np.linspace(*v, 5)


def lum_white():
    c = np.array(INK) / 255.0; return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def segs_of(t0, t1):
    cs = [x for x in cuts() if t0 < x < t1]; return list(zip([t0] + cs, cs + [t1]))


def pane_at(t, y):
    """the source pane under timeline time t at frame height y (split-aware) - the key exposure pulls are stored on"""
    for a, b, lay, panes in SHOTS:
        if a <= t < b:
            if lay == 'full': return panes[0][:2]
            k = 'top' if y < 0.5 else 'bot'; acc = a
            for d, p in panes[k]:
                if t < acc + d or (d, p) == panes[k][-1]: return p[:2]
                acc += d


def placement(t0, t1, lines, ys):
    """one height per card, one ink (white). Height = best worst-case contrast over 3 frames per picture segment; then any
    pane still under 3:1 gets a whole-shot exposure pull (gain) - a grade, never a bed."""
    key = (t0, t1)
    if key not in _PLACE:
        segs = segs_of(t0, t1)
        frames = [[frame_at(min(b - 0.04, max(a, x)), graded=False) for x in (a + 0.06, (a + b) / 2, b - 0.06)] for a, b in segs]
        best = None
        for y in [y for y in ys if block_bottom(lines, y) <= SAFE_BOTTOM]:
            w = min(TC.place(f, lines, ys=[y])[3] for fr in frames for f in fr)
            if best is None or w > best[0]: best = (w, float(y))
        worst, y = best; Lt = lum_white()
        m = Card(W, H); m.y = y; mask = m.layer(lines, 0.0) > 0.5
        for (a, b), fr in zip(segs, frames):
            for half, rows in (('top', slice(0, 960)), ('bot', slice(960, H))):      # a card on the seam pulls each pane separately
                hm = np.zeros_like(mask); hm[rows] = mask[rows]
                if not hm.any(): continue
                Lb = max(np.percentile((0.2126 * f[..., 2] + 0.7152 * f[..., 1] + 0.0722 * f[..., 0])[hm], 90) / 255 for f in fr)
                need = ((Lt + 0.05) / TARGET_CR - 0.05) / max(Lb, 1e-3)      # gain on the ground so white reaches 3:1
                if need < 1.0:
                    k = pane_at((a + b) / 2, 0.25 if half == 'top' else 0.75)
                    GAIN[k] = min(GAIN.get(k, 1.0), max(MIN_GAIN, need))
        _PLACE[key] = (worst, y, [(sg, INK) for sg in segs])
    return _PLACE[key]


_MATTE = {}
def local_pull(img, t, t0, t1, lines, y):
    """grader's power window: darken the ground under the type by up to 45 %, feathered over ~140 px so there is no edge
    to see (not a bed, not a shadow). Strength = what this frame needs for white to clear TARGET_CR, eased in/out with the card."""
    key = (t0, t1)
    if key not in _MATTE:
        c = Card(W, H); c.y = y; m = c.layer(lines, 0.0) > 0.5; r, q = np.where(m.any(1))[0], np.where(m.any(0))[0]
        box = np.zeros((H, W), np.float32); box[max(0, r[0] - 40):r[-1] + 40, max(0, q[0] - 50):q[-1] + 50] = 1
        _MATTE[key] = (cv2.GaussianBlur(box, (0, 0), 140), m)
    mt, m, kk = _MATTE[key] if len(_MATTE[key]) == 3 else (*_MATTE[key], None)
    if kk is None:                                       # one strength per card (no per-frame flicker): the most any sampled frame needs
        ks = []
        for a, b in segs_of(t0, t1):
            for x in (a + 0.06, (a + b) / 2, b - 0.06):
                f = frame_at(min(b - 0.04, max(a, x)))
                Lb = np.percentile((0.2126 * f[..., 2] + 0.7152 * f[..., 1] + 0.0722 * f[..., 0])[m], 90) / 255
                ks.append(1 - ((lum_white() + 0.05) / TARGET_CR - 0.05) / max(Lb, 1e-3))
        kk = float(np.clip(max(ks), 0, 0.45)); _MATTE[key] = (mt, m, kk)
    k = kk
    al = min(1.0, (t - t0) / 0.3, (t1 - t) / 0.25); k *= max(0.0, al)
    if k <= 0.01: return img
    return np.clip(img.astype(np.float32) * (1 - k * mt[..., None]), 0, 255).astype(np.uint8)


def _draw(img, t, t0, t1, lines, ys):
    worst, y, seg_inks = placement(t0, t1, lines, ys)
    img = local_pull(img, t, t0, t1, lines, y)
    col = INK; TC.y = y; TC._picks = {}
    img = TC.apply(img, t, [(t0, t1, lines)])
    return img, (t0, ' / '.join(l[0] for l in lines), round(y, 2), col, round(worst, 2))


def caption(img, t):
    """phrase card(s) live at t; splits keep their card inside its pane (or on the seam)"""
    info = []
    for card in CARDS:
        t0, t1, lines = card[:3]
        if t0 <= t < t1:
            lo, hi = card[3] if len(card) > 3 else (0.14, 0.78)
            img, i = _draw(img, t, t0, t1, lines, np.arange(lo, hi + 1e-6, 0.04)); info.append(i)
    for t0, t1, pane, lines in SPLIT_CARDS:
        if t0 <= t < t1:
            ys = yset(pane, lines)
            img, i = _draw(img, t, t0, t1, lines, ys); info.append(i)
    return img, info


def sheet():
    """one still per shot (mid-card moment), captions on, numbered, with timeline in/out and source in-point"""
    from PIL import Image, ImageDraw, ImageFont
    for c in CARDS: placement(c[0], c[1], c[2], np.arange(*(c[3] if len(c) > 3 else (0.14, 0.78)), 0.04) if len(c) <= 3 else np.arange(c[3][0], c[3][1] + 1e-6, 0.04))
    for t0, t1, pane, lines in SPLIT_CARDS:
        placement(t0, t1, lines, yset(pane, lines))
    print('exposure pulls:', {f'{k[0]}@{k[1]}': round(v, 2) for k, v in GAIN.items()})
    picks = []
    for i, (t0, t1, lay, panes) in enumerate(SHOTS):
        # show the moment a caption is fully in (or the shot middle)
        cand = [c[:2] for c in CARDS if t0 <= c[0] + 0.5 < t1] + [(c[0], c[1]) for c in SPLIT_CARDS if t0 <= c[0] < t1 and c[2] != 'seam']
        t = (max(t0, cand[-1][0]) + 0.6) if cand else (t0 + t1) / 2
        if lay == 'split' and any(c[2] == 'seam' for c in SPLIT_CARDS if t0 <= c[0] < t1) and not cand: t = t0 + 0.6
        t = min(t, t1 - 0.05)
        if i == 7: t = 19.4          # both halves' cards on ($100M top, $370M bottom); VERSUS sits on the seam 18.08-18.60
        if i == 4: t = 14.4           # worm crest, not the dust
        if i == 8: t = 22.6           # past the dissolve: the staircase itself
        img = frame_at(t); img, info = caption(img, t)
        picks.append((i + 1, t0, t1, t, lay, panes, img, info))
    tw, th = 270, 480; cols = 6; rows = -(-len(picks) // cols)
    S = Image.new('RGB', (cols * (tw + 16) + 16, rows * (th + 92) + 70), (12, 12, 14)); d = ImageDraw.Draw(S)
    F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12)
    d.text((16, 18), 'DUNESDAY CLASH - contact sheet v3 (1 still per shot, captions as rendered) - 1080x1920 - 27.09 s', fill=(235, 225, 200), font=F)
    meta = []
    for k, (n, t0, t1, t, lay, panes, img, info) in enumerate(picks):
        x = 16 + (k % cols) * (tw + 16); y = 56 + (k // cols) * (th + 92)
        S.paste(Image.fromarray(cv2.cvtColor(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)), (x, y))
        what = panes[0][3] if lay == 'full' else ' | '.join(seg[1][3] for k2 in ('top', 'bot') for seg in panes[k2][-1:] if k2 == 'bot' or True)
        srcs = f"{panes[0][0]} @{panes[0][1]:.2f}" if lay == 'full' else ' / '.join(f"{seg[1][0]}@{seg[1][1]:.2f}" for k2 in ('top', 'bot') for seg in panes[k2])
        d.text((x, y + th + 6), f'{n:02d}  {t0:05.2f}-{t1:05.2f}  ({t1 - t0:.2f}s){"  SPLIT" if lay == "split" else ""}', fill=(242, 184, 75), font=F)
        d.text((x, y + th + 28), what[:44], fill=(220, 220, 220), font=f)
        d.text((x, y + th + 46), what[44:88], fill=(220, 220, 220), font=f)
        d.text((x, y + th + 64), srcs[:46], fill=(150, 150, 150), font=f)
        meta.append(dict(shot=n, t0=t0, t1=t1, still_t=t, layout=lay, what=what, src=srcs, captions=[dict(t=c[0], text=c[1], y=c[2], ink=c[3], worst_contrast=c[4]) for c in info]))
        cv2.imwrite(f'{OUT}/sheet_shot{n:02d}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    S.save(f'{OUT}/Dunesday_Clash_contact_sheet_v3.jpg', quality=92)
    json.dump(meta, open(f'{OUT}/contact_sheet_v1.json', 'w'), indent=1, default=str)
    return meta


if __name__ == '__main__':
    if sys.argv[1] == 'sheet':
        for m in sheet(): print(m['shot'], m['what'][:40], [(c['text'][:28], c['ink'], c['worst_contrast']) for c in m['captions']])


# ------------------------------------------------------------------ render
A = '/home/claude/dc/aud'
SEG = '/home/claude/dc/seg'
from cutkit.picture import cubic_bezier
EASE = cubic_bezier(0.33, 0.0, 0.15, 1.0)            # slow-settle ease for push-ins / split entries


def segments():
    """every pane segment as (key, t0, t1, pane, h, region) on the timeline"""
    out = []
    for i, (t0, t1, lay, panes) in enumerate(SHOTS):
        if lay == 'full': out.append((f's{i:02d}', t0, t1, panes[0], H, None)); continue
        for k, y0 in (('top', 0), ('bot', 960)):
            acc = t0
            for j, (d, p) in enumerate(panes[k]):
                out.append((f's{i:02d}{k}{j}', acc, min(t1, acc + d), p, 960, y0)); acc += d
    return out


def cut_segments():
    os.makedirs(SEG, exist_ok=True)
    for key, a, b, p, h, _ in segments():
        f = f'{SEG}/{key}.mp4'
        if os.path.exists(f): continue
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{p[1]:.3f}', '-t', f'{b - a + 0.25:.3f}', '-i', src(p[0]), '-filter_complex',
                        vf(p[0], p[2], W, h) + f',fps={FPS}', '-an', '-c:v', 'libx264', '-crf', '12', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', f], check=True)


class Reader:
    def __init__(self, path): self.cap = cv2.VideoCapture(path); self.last = None
    def next(self):
        ok, f = self.cap.read()
        if ok: self.last = f
        return self.last


def zoom(img, s):
    """centre zoom with a float affine (sub-pixel): an integer crop would step 1 px at a time and shimmer"""
    if s <= 1.0005: return img
    h, w = img.shape[:2]; M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def render_picture(path):
    cut_segments()
    segs = segments(); readers = {}
    # precompute caption placement (and exposure pulls) exactly as on the approved sheet
    for c in CARDS: placement(c[0], c[1], c[2], np.arange(*(c[3] if len(c) > 3 else (0.14, 0.78)), 0.04) if len(c) <= 3 else np.arange(c[3][0], c[3][1] + 1e-6, 0.04))
    for t0, t1, pane, lines in SPLIT_CARDS: placement(t0, t1, lines, yset(pane, lines))
    n = int(round(SHOTS[-1][1] * FPS))
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', f'{FPS}', '-i', '-',
                           '-c:v', 'libx264', '-crf', '15', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    prev = None; split_in = [s[0] for s in SHOTS if s[2] == 'split']
    for k in range(n):
        t = k / FPS; out = np.zeros((H, W, 3), np.uint8)
        for key, a, b, p, h, y0 in segs:
            if not (a <= t < b): continue
            if key not in readers: readers[key] = (Reader(f'{SEG}/{key}.mp4'), a)
            rd, a0 = readers[key]; img = rd.next()
            img = gain(img, p, True)
            u = (t - a) / max(1e-3, b - a)
            if h == H and not isinstance(p[2], list): img = zoom(img, 1.0 + 0.035 * EASE(u))            # slow push-in (heavy ease)
            if h == 960:
                shot_t0 = next(s[0] for s in SHOTS if s[0] <= t < s[1])
                e = min(1.0, (t - shot_t0) / 0.45)
                img = zoom(img, 1.0 + 0.07 * (1 - EASE(e)))                                               # panes settle in
            if y0 is None: out[:] = img
            else: out[y0:y0 + 960] = img
        # soft entry into each split: 0.25 s dissolve from the outgoing frame (nothing pops)
        for s0 in split_in:
            if prev is not None and s0 <= t < s0 + 0.25 and s0 != 25.28:
                if not hasattr(render_picture, 'held') or render_picture.held[0] != s0: render_picture.held = (s0, prev.copy())
                w = EASE((t - s0) / 0.25); out = cv2.addWeighted(render_picture.held[1], 1 - w, out, w, 0)
        pic = out.copy()
        out, _ = caption(out, t)
        ff.stdin.write(out.tobytes()); prev = pic if not any(s0 <= t < s0 + 0.25 for s0 in split_in) else prev
    ff.stdin.close(); ff.wait()


def render_mix(path):
    import soundfile as sf
    from cutkit.sound import Mixer, db
    from pedalboard import HighpassFilter, Compressor, LowShelfFilter
    total = SHOTS[-1][1]; m = Mixer(total, sfx_dir=A, pad=0.0)
    L = lambda n: m.load(f'{A}/{n}.wav')
    m08, m04 = m.norm(L('m08'), -20), m.norm(L('m04'), -20)
    def seg(x, s, d): return x[m.T(s):m.T(s) + m.T(d)].copy()
    # Marvel half: Doomsday final-trailer score, src 131.0 -> its own hush at 141.3 lands on the worm handoff
    m.put('music', m.fade(seg(m08, 131.0 - 120, 10.80), 0.25, 0.55), 0.0, 0)
    # Dune half: Dune 3 final-trailer score, offset so its 142.4 re-entry hits the worm cut and its 150.77 hit lands on "370"
    off = 150.77 - 18.64 - 45.0
    m.put('music', m.fade(seg(m04, 10.0 + off, total - 10.0), 0.35, 0.30), 10.0, 0)
    # Doomsday score under the Cyclops half of the split ("versus 370 million"), low
    m.put('music', m.fade(seg(m08, 155.0 - 120, 2.75), 0.5, 0.6), 18.0, -10)
    # punctuation: hush before "December 18th" so the hit lands on clean air
    m.dropout(23.47, dur=0.27, depth_db=-22, fall=0.05, rise=0.004)
    # sound design (vault, measured): braam swells into the worm cut; whooshes carry each split in; sub hits on 370 and Dec 18
    def sfx(n, peak_at, peak_t, g, a=0.0, d=None, fi=0.003, fo=0.12, hp=None):
        x = L(n); x = x[m.T(a):m.T(a + d) if d else None]
        if hp: x = m.hp(x, hp)
        m.put('sfx', m.fade(m.norm(x, -20), fi, fo), peak_at - peak_t, g)
    sfx('braam', 10.66, 0.75, -3, hp=35)
    sfx('whoosh', 15.95, 0.57, -7); sfx('whoosh', 23.76, 0.57, -8); sfx('whoosh', 25.28, 0.57, -12)
    sfx('subboom', 18.64, 1.0, -2); sfx('subboom', 23.76, 1.0, -1)
    sfx('riser', 23.70, 3.5, -9, a=7.0, d=3.5, fi=1.2, fo=0.02)
    # VO on top: HPF + gentle comp; the music ducks under speech (envelope follower, 60 ms attack / 300 ms release)
    vo = m.fx(L('vo'), HighpassFilter(80), Compressor(threshold_db=-22, ratio=2.5, attack_ms=6, release_ms=120))
    vo = m.norm(vo, -15); m.put('vo', vo, 0.0, 0)
    env = np.abs(m.bus['vo']).mean(1); k = m.T(0.02); env = np.convolve(env, np.ones(k) / k, 'same')
    act = (env > db(-38)).astype(np.float32); g = np.zeros_like(act); a_up, a_dn = 1 - np.exp(-1 / (0.06 * m.SR)), 1 - np.exp(-1 / (0.30 * m.SR))
    for i in range(1, len(act)): g[i] = g[i - 1] + (a_up if act[i] > g[i - 1] else a_dn) * (act[i] - g[i - 1])
    m.bus['music'] *= (1 - (1 - db(-5)) * g)[:, None]
    G = dict(music=0, vo=2, sfx=-4)
    r = lambda x, sel: 20 * np.log10(np.sqrt(np.mean(x[sel] ** 2)) + 1e-9)
    sp = g > 0.9
    print('speech-time levels dB: vo', round(r(m.bus['vo'] * db(G['vo']), sp), 1), 'music', round(r(m.bus['music'] * db(G['music']), sp), 1),
          '| gaps: music', round(r(m.bus['music'] * db(G['music']), g < 0.1), 1))
    mix = m.mixdown(gains=G, comp=(-12, 2.0, 15, 200))
    from pedalboard import Limiter, Gain
    mix = m.fx(mix, Gain(-6.0), Limiter(threshold_db=-2.0, release_ms=120))     # true headroom before the 2-pass loudnorm
    m.write(mix, path)


if __name__ == '__main__' and sys.argv[1] == 'render':
    from cutkit.render import mux
    pic, wav, out = f'{OUT}/dc_picture.mp4', f'{OUT}/dc_mix.wav', f'{OUT}/Dunesday_Clash_v3.mp4'
    render_mix(wav)
    if 'audio' not in sys.argv: render_picture(pic)
    mux(pic, wav, out)

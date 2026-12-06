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
SET = lambda t: (t, 500, 0.034, 0.42)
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
    (16.56, 20.55, 'top', [SET('UNDER'), PAY('$100 MILLION', 0.075)]),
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


def frame_at(t):
    """picture (no captions) at timeline time t, from stills - used for the contact sheet"""
    for t0, t1, lay, panes in SHOTS:
        if not (t0 <= t < t1): continue
        if lay == 'full': return still(panes[0], t - t0, W, H)
        out = np.zeros((H, W, 3), np.uint8)
        for k, half in (('top', 0), ('bot', 1)):
            acc = t0
            for d, p in panes[k]:
                if t < acc + d or (d, p) == panes[k][-1]:
                    out[half * 960:(half + 1) * 960] = still(p, t - acc, W, 960); break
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


TC = Card(W, H)
SEAM_Y = {'top': (0.17, 0.33), 'bot': (0.67, 0.83), 'seam': (0.475, 0.5), 'q': (0.60, 0.72)}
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


def placement(t0, t1, lines, ys):
    """one height per card (the type never jumps); the ink may change only on a picture cut, so each shot under the card
    gets its own best-contrast colour. Choice = the height whose worst segment is best, over 3 frames per segment."""
    key = (t0, t1)
    if key not in _PLACE:
        cs = [x for x in cuts() if t0 < x < t1]; segs = list(zip([t0] + cs, cs + [t1]))
        frames = [[frame_at(min(b - 0.04, max(a, x))) for x in (a + 0.06, (a + b) / 2, b - 0.06)] for a, b in segs]
        best = None
        for y in [y for y in ys if block_bottom(lines, y) <= SAFE_BOTTOM]:
            inks, worst_all = [], 9.0
            for fr in frames:
                opts = [(min(Card(W, H, palette=(c,)).place(f, lines, ys=[y])[3] for f in fr), c) for c in TC.palette]
                w, c = max(opts); inks.append(c); worst_all = min(worst_all, w)
            if best is None or worst_all > best[0]: best = (worst_all, float(y), list(zip(segs, inks)))
        _PLACE[key] = best
    return _PLACE[key]


def _draw(img, t, t0, t1, lines, ys):
    worst, y, seg_inks = placement(t0, t1, lines, ys)
    col = next(c for (a, b), c in seg_inks if a <= t < b + 1e-6) if seg_inks else TC.palette[0]
    keep = TC.palette; TC.palette = (col,); TC.y = y; TC._picks = {}
    img = TC.apply(img, t, [(t0, t1, lines)]); TC.palette = keep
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
            lo, hi = SEAM_Y[pane]; img, i = _draw(img, t, t0, t1, lines, np.linspace(lo, hi, 5)); info.append(i)
    return img, info


def sheet():
    """one still per shot (mid-card moment), captions on, numbered, with timeline in/out and source in-point"""
    from PIL import Image, ImageDraw, ImageFont
    picks = []
    for i, (t0, t1, lay, panes) in enumerate(SHOTS):
        # show the moment a caption is fully in (or the shot middle)
        cand = [c[:2] for c in CARDS if t0 <= c[0] + 0.5 < t1] + [(c[0], c[1]) for c in SPLIT_CARDS if t0 <= c[0] < t1 and c[2] != 'seam']
        t = (max(t0, cand[-1][0]) + 0.6) if cand else (t0 + t1) / 2
        if lay == 'split' and any(c[2] == 'seam' for c in SPLIT_CARDS if t0 <= c[0] < t1) and not cand: t = t0 + 0.6
        t = min(t, t1 - 0.05)
        if i == 7: t = 18.85          # both halves' cards on ($100M top, $370M bottom); VERSUS sits on the seam 18.08-18.60
        if i == 4: t = 14.4           # worm crest, not the dust
        if i == 8: t = 22.6           # past the dissolve: the staircase itself
        img = frame_at(t); img, info = caption(img, t)
        picks.append((i + 1, t0, t1, t, lay, panes, img, info))
    tw, th = 270, 480; cols = 6; rows = -(-len(picks) // cols)
    S = Image.new('RGB', (cols * (tw + 16) + 16, rows * (th + 92) + 70), (12, 12, 14)); d = ImageDraw.Draw(S)
    F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12)
    d.text((16, 18), 'DUNESDAY CLASH - contact sheet v1 (1 still per shot, captions as rendered) - 1080x1920 - 27.09 s', fill=(235, 225, 200), font=F)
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
    S.save(f'{OUT}/Dunesday_Clash_contact_sheet_v1.jpg', quality=92)
    json.dump(meta, open(f'{OUT}/contact_sheet_v1.json', 'w'), indent=1, default=str)
    return meta


if __name__ == '__main__':
    if sys.argv[1] == 'sheet':
        for m in sheet(): print(m['shot'], m['what'][:40], [(c['text'][:28], c['ink'], c['worst_contrast']) for c in m['captions']])

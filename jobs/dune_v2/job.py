"""Dune: Awakening — "The worm owns the sand. The cold owns the rest." (v2), rebuilt on cutkit.
usage: python jobs/dune_v2/job.py SRC_DIR STEMS_DIR WORK_DIR [sound|picture|all] [--preview] [SEG ...]
SRC_DIR holds gp.mp4 (7-min console gameplay), crt.mp4 (main trailer), pct.mp4 (Blood and Ice trailer).
STEMS_DIR holds crt_ins/crt_voc/pct_ins/pct_voc .flac (music/VO separated with UVR-MDX-NET-Inst_HQ_3).
"""
import os, sys, json
import numpy as np
from pedalboard import PitchShift, LowpassFilter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from cutkit.timeline import Timeline
from cutkit.sound import Mixer, db
from cutkit.captions import TrackedSerif
from cutkit import render

SRC, STEMS, WORK = sys.argv[1], sys.argv[2], sys.argv[3]
MODE = sys.argv[4] if len(sys.argv) > 4 else 'all'
ONLY = [a for a in sys.argv[5:] if not a.startswith('-')]

# ---------------- picture: the EDL ----------------
SEGS = [
    dict(id='A1', src='crt', a=51.82, b=53.00, speed=1.35, cx=0.445, act=1, shake=[(51.84, 16, 0.28)]),
    dict(id='A2', src='crt', a=53.00, b=53.80, speed=0.55, cx=0.470, act=1, push=(1.0, 1.06), out='white'),
    dict(id='B', src='gp', a=112.60, b=118.50, act=1, in_='white',
         speed=[(112.60, .50), (113.12, .50), (113.30, 1.0), (115.30, 1.0), (115.60, .72), (116.20, .72), (116.50, 1.0), (118.50, 1.0)],
         cx=[(112.6, .80), (113.2, .80), (113.95, .42), (114.6, .45), (115.4, .55), (116.3, .58), (117.0, .40), (118.5, .36)],
         shake=[(113.36, 15, 0.40)], out='whip'),
    dict(id='D', src='gp', a=160.85, b=162.57, speed=0.85, cx=0.53, act=1, push=(1.0, 1.06), in_='whip'),
    dict(id='E', src='gp', a=162.62, b=164.27, speed=[(162.62, 1.0), (163.6, 1.0), (164.27, .8)], cx=0.47, act=1, in_='punch'),
    dict(id='F', src='gp', a=171.80, b=175.82, speed=[(171.8, 1.0), (174.25, 1.0), (174.6, .42), (175.82, .42)],
         cx=0.47, y0=92, h=988, act=1, sat=0.84, shake=[(174.95, 7, 0.5)]),
    dict(id='K', src='black', dur=0.60, act=2),
    dict(id='H', src='pct', a=30.58, b=33.10, speed=1.0, cx=0.50, act=2, push=(1.0, 1.05), in_='fadeblack', out='frost'),
    dict(id='I', src='pct', a=28.52, b=30.55, speed=0.9, cx=0.55, act=2, push=(1.0, 1.06), in_='frost', out='whiteout'),
    dict(id='J', src='pct', a=106.95, b=110.38, speed=0.85, cx=0.50, act=2, push=(1.0, 1.08), in_='whiteout'),
    dict(id='L', src='pct', a=110.40, b=111.40, speed=0.6, cx=0.62, act=2, push=(1.02, 1.08), shake=[(110.42, 8, 0.3)], out='flash'),
    dict(id='M', src='pct', a=126.95, b=129.75, speed=1.0, act=2, in_='flash', out='fadeblack',
         band=dict(crop=(180, 170, 1740, 950), height=540, settle=0.03)),
]
tl = Timeline(SEGS, fps=30, sources={k: os.path.join(SRC, f'{k}.mp4') for k in ['gp', 'crt', 'pct']},
              src_fps={'gp': 30000 / 1001, 'crt': 30.0, 'pct': 30000 / 1001})
A = tl.seg
os.makedirs(WORK, exist_ok=True)


# ---------------- sound ----------------
def build_sound():
    m = Mixer(tl.total)
    st = lambda n: os.path.join(STEMS, f'{n}.flac')
    E0 = tl.out_t('B', 113.33)          # worm breaks the sand
    V0 = E0 - 0.42                       # vacuum start
    FS = tl.out_t('F', 174.30)          # chase slow-mo begins
    SW = A['F']['t1']                   # swallowed -> black
    print('E0', E0, 'V0', V0, 'FS', FS, 'SW', SW)

    # Act 1 score: continuous bed, vacuum, resume on strongest hit, jump to next hit cluster at the chase
    m.music(st('crt_ins'), 51.80, 0.0, V0, gain=0, fo=0.06)
    m.music(st('crt_ins'), 56.57 - 0.015, E0 - 0.015, A['F']['t0'] + 0.02, gain=0, fi=0.01, fo=0.03)
    m.music(st('crt_ins'), 67.09 - 0.02, A['F']['t0'] - 0.02, SW, gain=0, fi=0.01, fo=0.025)
    # Act 2 score
    m.music(st('pct_ins'), 26.0, A['H']['t0'], A['J']['t0'] + 0.25, gain=-1, fi=0.6, fo=0.3)
    m.music(st('pct_ins'), 106.95, A['J']['t0'], A['L']['t1'] + 0.05, gain=0, fi=0.25, fo=0.05)
    m.music(st('pct_ins'), 126.95, A['M']['t0'], tl.total, gain=0, fi=0.02, fo=1.2)

    # automation: muffled kneel ('felt through the ground'), slow-mo muffle
    kneel = m.ramp(A['B']['t0'] - 0.05, A['B']['t0'] + 0.35, V0, V0 + 0.01)
    slow = m.ramp(FS - 0.1, FS + 0.5, SW, SW + 0.01)
    m.muffle(np.maximum(kneel, slow), 520)
    m.bus['music'] *= (1 - 0.65 * kneel - 0.55 * slow)[:, None]

    # VO from the isolated stems; music ducks under each line; subtitles follow placement
    m.vo(st('crt_voc'), 47.05, 48.40, 1.05, 'Stepping lightly,', 1)
    m.vo(st('crt_voc'), 48.34, 51.55, E0 + 0.62, 'to avoid what sleeps\nbeneath the sands.', 1, duck=-7)
    m.vo(st('pct_voc'), 26.95, 28.35, A['H']['t0'] + 0.55, 'Where the sand gives out,', 2)
    m.vo(st('pct_voc'), 29.15, 30.45, A['I']['t0'] + 0.40, 'the cold starts.', 2)
    m.vo(st('pct_voc'), 42.60, 43.25, A['J']['t0'] + 0.75, 'Up here,', 2, duck=-8, sub_end_pad=0.45)
    m.vo(st('pct_voc'), 44.20, 45.80, A['L']['t1'] - 0.10 - 1.60, 'the cold kills you first.', 2, duck=-9, sub_end_pad=0.05)

    S, put, fade = m.sfx, m.put, m.fade
    # ---- Act 1 ----
    put('sfx', m.sine_glide(58, 30, 1.8, 0.55), 0.0, -3)                          # breach
    S('boom', 0.0, -3, peak_at=0.42, a=0.0)
    S('bassdrum', 0.0, -7, a=0.04)
    S('roar', 0.06, -6, semis=-9, lpf=3200, verb=0.25)
    S('rocket', 0.0, -13, a=1.0, b=4.0, lpf=420, fo=0.6)
    put('sfx', fade(m.sand(3.0), 0.3, 0.6), 0.45, -21)
    S('revcym', A['A2']['t1'] - 1.6, -14, a=3.14, b=4.74, fi=0.2, fo=0.02)       # suck into the white
    S('whoosh_air', A['A2']['t1'] - 0.12, -15, lpf=6000)
    S('thunder', A['B']['t0'] - 0.1, -10, a=0.0, b=(V0 - A['B']['t0'] + 0.1), lpf=220, fi=0.15, fo=0.05)   # L-cut rumble
    S('heart', A['B']['t0'] + 0.20, -5, a=0.95, b=1.75, lpf=900, fo=0.05)
    S('heart', V0 + 0.02, -9, a=1.83, b=2.6, lpf=700, fo=0.1)                    # the vacuum: one beat
    x = m.sand(V0 - A['B']['t0']); x = x * np.linspace(0.3, 1, len(x))[:, None]; put('sfx', fade(x, 0.2, 0.02), A['B']['t0'], -20)
    S('revcym', E0 - 1.1, -19, a=3.64, b=4.74, fi=0.3, fo=0.01, hpf=400)
    put('sfx', m.sine_glide(62, 28, 2.4, 0.8), E0, -1)                            # eruption
    S('boom', E0, -2, peak_at=0.42)
    S('explo', E0, -6, lpf=4000)
    S('roar', E0 + 0.05, -4, semis=-7, lpf=3600, verb=0.3)
    S('thunder', E0 + 0.1, -12, a=0.3, b=0.3 + (A['B']['t1'] - E0), lpf=300, fi=0.2, fo=0.5)
    put('sfx', fade(m.sand(A['B']['t1'] - E0 - 0.3), 0.4, 0.5), E0 + 0.3, -21)
    S('darkswell', tl.out_t('B', 115.55), -15, fi=0.3, fo=0.8, lpf=5000)
    S('boom', tl.out_t('B', 117.05), -11, peak_at=0.42, lpf=1500)                  # ship taken
    S('whoosh_heavy', A['D']['t0'], -7, peak_at=0.56, lpf=5000)                    # whip tilt-up
    S('roar', A['D']['t0'] + 0.35, -13, semis=-12, lpf=1500, verb=0.45)
    put('sfx', fade(m.sine_glide(45, 32, A['D']['t1'] - A['D']['t0'], 3.0, att=0.4), 0.4, 0.2), A['D']['t0'], -14)
    S('timpani', A['E']['t0'], -5, a=0.04)                                         # punch into the mouth
    put('sfx', m.sine_glide(55, 30, 1.2, 0.4), A['E']['t0'], -7)
    S('whoosh_low', A['E']['t0'] + 0.2, -17, a=1.2, b=3.0, lpf=900)
    S('bassdrum', A['F']['t0'], -4, a=0.04)                                         # chase
    S('gravel', A['F']['t0'], -19, a=0.0, b=FS - A['F']['t0'] + 0.1, lpf=3500, semis=-3, fo=0.15)
    S('pant', A['F']['t0'], -20, a=1.7, b=1.7 + FS - A['F']['t0'] + 0.2, lpf=4500, fo=0.25)
    S('roar', tl.out_t('F', 173.4), -9, semis=-8, lpf=3000, verb=0.2)
    S('heart', FS + 0.15, -2, a=0.95, b=1.75, lpf=800)                             # slow-mo
    S('heart', FS + 1.35, -4, a=1.83, b=2.6, lpf=800)
    S('roar', FS + 0.4, -6, semis=-14, lpf=1800, verb=0.5)
    S('airswell', SW - 1.65, -14, a=0.0, b=1.65, lpf=3000, fo=0.02)
    put('sfx', m.sine_glide(70, 24, 2.2, 0.9), SW, 0)                              # swallowed
    S('boom', SW, -4, peak_at=0.42, lpf=900)
    put('sfx', fade(m.tone(3150, 1.0, att=0.3), 0.3, 0.4), SW + 0.08, -36)         # ring in the black
    # ---- Act 2 ----
    S('revcym', A['H']['t0'] - 0.9, -18, a=3.84, b=4.74, fi=0.2, fo=0.01, hpf=600)
    b = m.load(os.path.join(m.sfx_dir, 'buzz.wav')); loop = np.concatenate([b] * 3)[:m.T(A['H']['t1'] - A['H']['t0'] + 0.3)]
    loop = m.fx(m.norm(loop), PitchShift(semitones=-6), LowpassFilter(2600))      # ornithopter wings
    put('sfx', fade(loop, 0.5, 0.6), A['H']['t0'] + 0.15, -20)
    S('icecrack', A['H']['t1'] - 0.55, -12, semis=-2, hpf=300)
    S('icecrack', A['H']['t1'] - 0.18, -14, semis=+3, hpf=500)
    S('icecrack', A['I']['t0'] + 0.12, -17, semis=-5, hpf=300)
    S('airswell', A['H']['t1'] - 0.75, -18, a=0.6, b=1.9, lpf=7000)
    S('whoosh_low', A['J']['t0'], -10, peak_at=2.32, a=1.2, b=3.6, lpf=2500)
    S('whoosh_heavy', A['L']['t0'], -9, peak_at=0.56)
    S('boom', A['L']['t0'], -13, peak_at=0.42, lpf=700)
    put('sfx', m.braam(), A['M']['t0'] - 0.02, -1)                                 # title
    S('tamtam', A['M']['t0'], -9, a=0.1, lpf=7000)
    S('icecrack', A['M']['t0'] + 0.02, -10, semis=-4)
    put('sfx', m.sine_glide(60, 26, 2.6, 1.0), A['M']['t0'], -4)
    S('revcym', A['M']['t0'] - 0.9, -14, a=3.84, b=4.74, fi=0.2, fo=0.01)

    # ambience glue: desert wind bed (blizzard low-passed), then the cold rising into the storm
    bl = m.norm(m.load(os.path.join(m.sfx_dir, 'blizz.wav')))
    desert = m.lp(bl, 900)
    reps = int(np.ceil(m.N / len(bl))) + 1
    put('amb', fade(np.concatenate([desert] * reps)[:m.T(A['K']['t0'])], 0.4, 0.15), 0.0, -31)
    cold = fade(np.concatenate([bl] * reps)[:m.T(tl.total - A['K']['t0'])], 0.8, 1.2)
    env = np.interp(np.arange(len(cold)) / m.SR + A['K']['t0'],
                    [A['K']['t0'], A['H']['t0'], A['I']['t0'], A['J']['t0'], A['L']['t0'], A['L']['t1'], tl.total],
                    [db(-30), db(-24), db(-22), db(-16), db(-14), db(-26), db(-40)]).astype(np.float32)
    put('amb', cold * env[:, None], A['K']['t0'], 0)

    m.write(m.mixdown(), os.path.join(WORK, 'mix.wav'))
    json.dump(m.subs, open(os.path.join(WORK, 'subs.json'), 'w'))


if MODE in ('sound', 'all'):
    build_sound()
if MODE in ('picture', 'all'):
    if '--compose-only' not in sys.argv:
        render.render_segments(tl, WORK, ONLY)
    subs = json.load(open(os.path.join(WORK, 'subs.json')))
    render.compose(tl, WORK, os.path.join(WORK, 'picture.mp4'), captions=TrackedSerif(), subs=subs, preview='--preview' in sys.argv)
if MODE == 'all':
    render.mux(os.path.join(WORK, 'picture.mp4'), os.path.join(WORK, 'mix.wav'), os.path.join(WORK, 'dune_v2.mp4'))

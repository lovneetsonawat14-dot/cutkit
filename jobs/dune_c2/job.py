"""Dune: Awakening Cut #2 - "What if Paul was never born?" (Wave 1: alternate timeline + offline solo mode).
usage: python jobs/dune_c2/job.py SRC_DIR STEMS_DIR VO_STEM WORK_DIR [sound|picture|all] [--preview]
SRC_DIR: gp.mp4 (7-min console gameplay), crt.mp4 (main trailer), acc.mp4 (accolades), hook.mp4 (acc 59.0-62.0 with the
         trailer's strobe black frames replaced by optical-flow frames). STEMS_DIR: crt_ins.flac (UVR instrumental, 48 kHz).
VO_STEM: gp 385-407 s vocal stem, 48 kHz ("And the sandworm always comes.").

Craft applied (refs/2026-12-05): impact open on frame 0 with the question already on screen; cuts 2 frames before the
score's drum hits (study: pros cut 1-7 frames early); r09 kinetic captions (justified hero, syllable reveal, subject-tracked);
music dropout 0.25 s before the worm, re-entry on the hit; r03 zoom-through into and out of the worm; loop: ends on the worm's
mouth, opens on the worm.
Facts on screen (checked 2026-12-05): in Dune: Awakening's timeline Jessica obeys the Bene Gesserit and has a daughter, so Paul
is never born; Duke Leto survives; there is no Lisan al-Gaib; single-player is fully playable offline (patch 1.5.20.0).
"""
import os, sys, json, subprocess
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from cutkit.timeline import Timeline
from cutkit.sound import Mixer, db
from cutkit.picture import render_segment, Grain
from cutkit.transitions import zoom_through
from cutkit.kinetic import Kinetic, SubjectTracker
from cutkit import render, lanes

# KNOWN ISSUE (Daemon, 2026-12-05): this render used r09's hype-character type on prestige footage without a reason, and
# runs facts with no narration. The re-cut uses LANE below with captions.TitleCard and a VO. Kept for the record.
LANE = 'prestige-scifi'
BORROW = [('word-onset-captions', 'hype-character', 'only for the game VO line, where the text duplicates the voice')]
lanes.check(LANE, BORROW)

SRC, STEMS, VO, WORK = sys.argv[1:5]
MODE = sys.argv[5] if len(sys.argv) > 5 else 'all'
PREVIEW = '--preview' in sys.argv
os.makedirs(WORK, exist_ok=True)

# score: crt_ins drum slams at 0.07, 1.18, 2.28, 3.37, 4.46 s; music starts on the first one -> hits at edit 0, 1.11, 2.21, 3.30, 4.39
M0 = 0.07
SEGS = [
    dict(id='S1', src='hook', a=0.25, b=2.39, cx=0.50, look='warm', sat=0.95, shake=[(0.27, 10, 0.25)]),          # 0.00-2.14
    dict(id='S2', src='gp', a=15.00, b=16.09, cx=0.38, look='neutral', push=(1.0, 1.05)),                         # Gom Jabbar
    dict(id='S3', src='gp', a=36.20, b=37.29, cx=0.70, look='cold', push=(1.0, 1.04)),                            # Bene Gesserit
    dict(id='S4', src='gp', a=42.20, b=43.58, cx=0.36, look='neutral', push=(1.0, 1.05)),                         # Duke Leto
    dict(id='S5', src='gp', a=28.05, b=29.00, speed=0.75, cx=0.56, look='warm', push=(1.0, 1.06)),                            # Feyd-Rautha
    dict(id='S6', src='gp', a=63.75, b=65.70, cx=0.47, look='cold'),                                              # alone, corridor
    dict(id='S6b', src='gp', a=65.80, b=66.45, cx=0.50, look='cold', push=(1.0, 1.04)),                           # the light
    dict(id='S7', src='gp', a=67.55, b=68.40, cx=0.30, look='neutral', push=(1.0, 1.08), in_='punch'),           # SINGLEPLAYER
    dict(id='S8', src='acc', a=6.98, b=7.68, speed=0.6, cx=0.42, look='warm'),                                    # lone figure, worm in the storm
    dict(id='S9', src='gp', a=398.72, b=400.76, cx=0.50, look='warm', shake=[(398.75, 14, 0.35)]),                # worm wall rises
    dict(id='S10', src='gp', a=401.02, b=404.62, cx=0.47, look='warm'),                                           # the mouth
]
tl = Timeline(SEGS, fps=30, sources={k: os.path.join(SRC, f'{k}.mp4') for k in ['gp', 'crt', 'acc', 'hook']},
              src_fps={'gp': 30000 / 1001, 'crt': 30.0, 'acc': 30.0, 'hook': 30.0})
A = tl.seg
HIT = A['S9']['t0']; DROP = HIT - 0.25
ZOOMS = [('S8', 'S9', +1), ('S9', 'S10', +1)]

# VO: "And the sandworm always comes." - word times from cutkit.align on the stem (relative to the 385 s clip)
VO_A, VO_B = 14.40, 17.75            # clip window of the line
VO_AT = HIT + 0.78                   # edit time of "And"
VO_WORDS = [('And', 14.530), ('the', 14.680), ('sandworm', 14.840), ('always', 16.445), ('comes.', 17.060)]
vo_t = lambda rel: round(VO_AT + (rel - 14.530), 3)


def W(text, t, end=None):
    return dict(word=text, t=t, end=end if end is not None else t + 0.3, syl=None)


def phrase(words, anchor, roi=(0.3, 0.05, 0.7, 0.95)):
    from cutkit.align import syllables
    for w in words:
        if w['syl'] is None:
            parts = syllables(w['word'].strip('?.!,')) or [w['word']]
            dur = max(0.12, (w['end'] - w['t']) * 0.7); w['syl'] = [(p, round(w['t'] + k * dur / len(parts), 3)) for k, p in enumerate(parts)]
            w['syl'][-1] = (w['syl'][-1][0] + w['word'][len(w['word'].rstrip('?.!,')):], w['syl'][-1][1])
    return dict(words=words, anchor=anchor, roi=roi)


def b(k): return round(k * 0.5475, 3)     # half-beat grid of the score (1.095 s per hit)


PHRASES = [
    phrase([W('What', 0.03), W('if', 0.30), W('Paul', 0.62, 0.95)], (0.12, 0.10)),
    phrase([W('was', 1.11), W('never', 1.38), W('born?', 1.70, 2.10)], (0.12, 0.10)),
    phrase([W('His', 2.21), W('mother', 2.42), W('obeyed.', 2.80, 3.20)], (0.10, 0.60), roi=(0.2, 0.1, 0.8, 0.6)),
    phrase([W('She', 3.30), W('had', 3.48), W('a', 3.66), W('daughter.', 3.86, 4.30)], (0.10, 0.60), roi=(0.3, 0.05, 0.9, 0.6)),
    phrase([W('Duke', 4.39), W('Leto', 4.62), W('lives.', 5.00, 5.66)], (0.10, 0.62), roi=(0.3, 0.05, 0.8, 0.6)),
    phrase([W('No', 5.72), W('messiah.', 6.02, 6.96)], (0.10, 0.62), roi=(0.2, 0.05, 0.7, 0.7)),
    phrase([W('You', 7.05), W('survive', 7.30), W('it', 7.62), W('alone.', 8.00, 9.50)], (0.10, 0.12), roi=(0.3, 0.4, 0.7, 0.95)),
    phrase([W('Fully', 9.62), W('offline.', 9.92, 10.42)], (0.10, 0.12), roi=(0.1, 0.3, 0.6, 0.8)),
    phrase([W('And', vo_t(14.53)), W('the', vo_t(14.68)), W('sandworm', vo_t(14.84), vo_t(15.55))], (0.10, 0.12)),
    phrase([W('always', vo_t(16.445), vo_t(16.95)), W('comes.', vo_t(17.06), vo_t(17.70))], (0.10, 0.12)),
]


# ---------------- sound ----------------
def build_sound():
    m = Mixer(tl.total)
    S, put, fade = m.sfx, m.put, m.fade
    ins = os.path.join(STEMS, 'crt_ins.flac')
    m.music(ins, M0, 0.0, DROP + 0.004, gain=0, fi=0.003, fo=0.004)            # drum-slam montage up to the dropout
    m.music(ins, 152.67 - 0.01, HIT - 0.01, tl.total, gain=0, fi=0.004, fo=1.4)  # re-entry on the logo hit
    m.dropout(DROP, 0.25, depth_db=-60, fall=0.004, rise=0.003)                  # silence as punctuation (r04 shape)
    m.bus['music'] *= (1 - 0.35 * m.ramp(A['S6']['t0'] - 0.1, A['S6']['t0'] + 0.3, A['S8']['t0'] - 0.3, A['S8']['t0']))[:, None]  # breathe for "alone"
    # VO line, music ducked under it
    m.vo(VO, VO_A, VO_B, VO_AT - (14.530 - VO_A), 'And the sandworm always comes.', 1, gain=3.0, duck=-5)
    # ---- the open: worm breach on frame 0 ----
    put('sfx', m.sine_glide(58, 30, 1.6, 0.5), 0.0, -4)
    S('boom', 0.0, -4, peak_at=0.42)
    S('roar', 0.04, -8, semis=-8, lpf=3200, verb=0.2)
    put('sfx', fade(m.sand(2.0), 0.05, 0.6), 0.0, -20)
    S('whoosh_heavy', tl.out_t('S1', 1.17) - 0.05, -14, peak_at=0.56)          # cut inside the hook: bike passes camera
    S('gravel', tl.out_t('S1', 1.2), -22, a=0.0, b=0.9, lpf=3000, fo=0.2)
    # ---- the lore: one low hit per revelation (on the cuts) ----
    for sid, g in [('S2', -11), ('S3', -13), ('S4', -11), ('S5', -12)]:
        S('timpani', A[sid]['t0'], g, a=0.04, lpf=2500)
    S('heart', A['S2']['t0'] + 0.1, -12, a=0.95, b=1.75, lpf=800)
    S('darkswell', A['S5']['t0'], -16, fi=0.2, fo=0.4, lpf=4000)
    # ---- alone ----
    S('airswell', A['S6']['t0'], -17, a=0.0, b=2.6, lpf=5000, fi=0.3, fo=0.4)
    S('whoosh_low', A['S6b']['t0'] - 0.2, -15, a=1.2, b=2.6, lpf=1800)
    S('timpani', A['S7']['t0'], -9, a=0.04)
    # ---- the worm ----
    S('thunder', A['S8']['t0'], -12, a=0.0, b=DROP - A['S8']['t0'] + 0.02, lpf=260, fi=0.1, fo=0.01)
    S('roar', A['S8']['t0'] + 0.15, -16, semis=-12, lpf=1400, verb=0.4, fo=0.05)
    S('revcym', DROP - 1.45, -15, a=3.29, b=4.74, fi=0.15, fo=0.004)              # suck up into the silence
    put('sfx', m.sine_glide(62, 26, 2.6, 0.9), HIT, -1)                          # eruption on the hit
    S('boom', HIT, -2, peak_at=0.42)
    S('explo', HIT, -8, lpf=3500)
    S('roar', HIT + 0.05, -5, semis=-7, lpf=3600, verb=0.3)
    put('sfx', fade(m.sand(A['S9']['t1'] - HIT), 0.2, 0.4), HIT + 0.2, -19)
    S('whoosh_heavy', A['S10']['t0'] - 0.3, -8, peak_at=0.56, lpf=5000)          # zoom-through into the mouth
    S('roar', A['S10']['t0'] + 0.4, -9, semis=-11, lpf=2200, verb=0.45)
    S('thunder', A['S10']['t0'] + 0.2, -13, a=0.3, b=0.3 + tl.total - A['S10']['t0'], lpf=300, fi=0.3, fo=0.8)
    # ambience: desert wind bed under everything except the dropout
    bl = m.norm(m.load(os.path.join(m.sfx_dir, 'blizz.wav'))); desert = m.lp(bl, 900)
    reps = int(np.ceil(m.N / len(bl))) + 1
    put('amb', fade(np.concatenate([desert] * reps)[:m.N], 0.3, 0.6), 0.0, -32)
    m.dropout(DROP, 0.25, depth_db=-60, bus='amb')
    m.dropout(DROP, 0.25, depth_db=-60, bus='sfx')
    m.write(m.mixdown(), os.path.join(WORK, 'mix.wav'))


# ---------------- picture ----------------
def build_picture():
    for s in tl.segs:
        p = os.path.join(WORK, f"{s['id']}.npy")
        if not os.path.exists(p): print('render', s['id'], s['n'], flush=True); render_segment(s, tl, p)
    C = {s['id']: np.load(os.path.join(WORK, f"{s['id']}.npy")) for s in tl.segs}       # in memory (17 s x 6 MB/frame ~ 3 GB)
    for a, bb, d in ZOOMS:                                                              # r03 zoom-through, fitted curve
        n = 6
        fr = zoom_through([C[a][-n + i] for i in range(n)], [C[bb][i] for i in range(n)], direction=d, fps=30)
        for i in range(n): C[a][-n + i] = fr[i]; C[bb][i] = fr[n + i]
    frames = [f for s in tl.segs for f in C[s['id']]]
    N = len(frames); cuts = set(int(round(s['t0'] * 30)) for s in tl.segs)
    caps = []; cut_ts = sorted(s['t0'] for s in tl.segs) + [tl.total]
    for j, P in enumerate(PHRASES):
        K = Kinetic(P['words'], 1080, 1920, 30, anchor=P['anchor'])
        # a phrase never outlives its shot or overlaps the next phrase
        nxt = PHRASES[j + 1]['words'][0]['t'] if j + 1 < len(PHRASES) else tl.total
        shot_end = min(c for c in cut_ts if c > P['words'][-1]['t'])
        for blk in K.blocks: blk['t1'] = min(blk['t1'], nxt, shot_end if j < len(PHRASES) - 2 else tl.total)
        K.offsets = np.zeros((N, 2), np.float32)
        k0 = max(0, int(P['words'][0]['t'] * 30) - 1); k1 = min(N, int((P['words'][-1]['end'] + 0.6) * 30))
        tr = SubjectTracker(roi=P['roi'])
        for k in range(k0, k1): K.offsets[k] = tr.step(frames[k], cut=(k == k0 or k in cuts))
        caps.append(K)
    gr = Grain(1080, 1920)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1080x1920', '-r', '30', '-i', '-',
                            '-c:v', 'libx264', '-preset', 'veryfast' if PREVIEW else 'slow', '-crf', '15', '-pix_fmt', 'yuv420p',
                            os.path.join(WORK, 'picture.mp4')], stdin=subprocess.PIPE)
    for k, img in enumerate(frames):
        t = k / 30
        for K in caps:
            if K.active(t): img = K.draw(img, t, shutter=0.5)
        img = gr(img, k)
        enc.stdin.write(np.ascontiguousarray(img).tobytes())
    enc.stdin.close(); enc.wait(); print('frames', N, N / 30)


if __name__ == '__main__':
    print(tl.table() if hasattr(tl, 'table') else '', 'total', tl.total, 'HIT', HIT)
    if MODE in ('sound', 'all'): build_sound()
    if MODE in ('picture', 'all'): build_picture()
    if MODE == 'all':
        render.mux(os.path.join(WORK, 'picture.mp4'), os.path.join(WORK, 'mix.wav'), os.path.join(WORK, 'dune_c2.mp4'))

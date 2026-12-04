import json, numpy as np, os, sys, contextlib, io
sys.path.insert(0, 'CUTKIT')
from cutkit import study
B = 'REFS/out'
names = {'r01':'GTA OGs (YT)','r02':'Peter Parker (IG)','r03':'Men edit Hanzy (YT)','r04':'Lovable ad (IG)','r05':'Rocket GotG3 (IG)','r06':'Riverdale (YT)',
'r07':'IShowSpeed (YT)','r08':'Abstract experimental (IG)','r09':'Black Panther (IG)','r10':'Agent explainer (IG)','r11':'Spark product film (IG)','r12':'Avengers (IG)','r13':'framegasm Dune (IG)','r14':'Dune Pt3 countdown (IG)'}
rows = []
for n in sorted(names):
    d = f'{B}/{n}'
    C = json.load(open(f'{d}/cuts.json'))
    # union with TransNetV2
    fps = C['summary']['fps']
    mine = [e['f'] for e in C['events'] if e['kind'] == 'cut']
    s = np.array(json.load(open(f'{d}/tnet.json'))['single'])
    pk = [i + 1 for i in range(1, len(s) - 1) if s[i] > 0.5 and s[i] >= s[i - 1] and s[i] >= s[i + 1]]
    extra = [p for p in pk if not mine or min(abs(np.array(mine) - p)) > 2]
    allc = sorted(mine + extra)
    for p in extra: C['events'].append(dict(kind='cut', f=p, t=round(p / fps, 4), src='transnet'))
    C['events'] = sorted(C['events'], key=lambda e: e['f'])
    json.dump(C, open(f'{d}/cuts.json', 'w'), indent=1)
    with contextlib.redirect_stdout(io.StringIO()): study.join(d)
    J = json.load(open(f'{d}/join.json')); Au = json.load(open(f'{d}/audio.json')); A = np.load(f'{d}/frames.npz')
    dur = C['summary']['dur']
    shots = np.diff([0] + [f / fps for f in allc] + [dur])
    sh = A['sharp']; med = np.median(sh); zm = A['zoom']
    k = max(2, int(round(fps * 0.1)))
    blur = np.mean([sh[max(1, f - k):f + k].min() / med < 0.3 for f in allc]) if allc else 0
    zoomy = np.mean([abs(zm[max(1, f - 2 * k):f].sum()) + abs(zm[f + 1:f + 1 + 2 * k].sum()) > 0.05 for f in allc]) if allc else 0
    fl = len([e for e in C['events'] if e['kind'] == 'flash'])
    al = J['align'].get('onset', {}); ab = J['align'].get('beat', {})
    rows.append(dict(id=n, name=names[n], dur=round(dur, 1), fps=fps, aspect=f"{C['summary']['w']}x{C['summary']['h']}", cuts=len(allc),
        cuts_per_s=round(len(allc) / dur, 2), shot_med=round(float(np.median(shots)), 2), shot_p10=round(float(np.percentile(shots, 10)), 2),
        blur_cuts=round(float(blur), 2), zoom_cuts=round(float(zoomy), 2), flashes=fl, lufs=Au['integrated_lufs'], peak=Au['peak_dbfs'], lra=Au['lra_proxy'],
        tempo=round(Au['tempo'], 1), drops=len(Au['drops']),
        onset_hit=al.get('within_1_5_frames'), onset_chance=al.get('chance'), onset_p=al.get('p_value'),
        beat_hit=ab.get('within_1_5_frames'), beat_chance=ab.get('chance'), beat_p=ab.get('p_value'), onset_med_ms=al.get('median_offset_ms')))
json.dump(rows, open('REFS/corpus.json', 'w'), indent=1)
print('id  name                        dur  cuts c/s  shot_med p10  blur zoom flash LUFS  peak  LRA tempo drops | cut~onset (chance,p) | cut~beat (chance,p)')
for r in rows:
    print(f"{r['id']} {r['name'][:26]:26s} {r['dur']:5.1f} {r['cuts']:4d} {r['cuts_per_s']:.2f} {r['shot_med']:5.2f} {r['shot_p10']:4.2f} {r['blur_cuts']:.2f} {r['zoom_cuts']:.2f} {r['flashes']:3d} {r['lufs']:6.1f} {r['peak']:5.1f} {r['lra'] or 0:5.1f} {r['tempo']:5.1f} {r['drops']:3d} | {r['onset_hit']} ({r['onset_chance']},{r['onset_p']}) | {r['beat_hit']} ({r['beat_chance']},{r['beat_p']})")

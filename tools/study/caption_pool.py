import json, copy, glob, numpy as np, sys
sys.path.insert(0, '/home/claude/cutkit'); from cutkit import align
r09gt = [('never', 5.08, 0), ('yielded', 5.40, 0), ('yielded', 5.72, 1), ('and', 7.32, 0), ('as', 7.44, 0), ('you', 7.60, 0), ('can', 7.84, 0), ('see', 8.16, 0), ('am', 9.48, 0), ('not', 9.76, 0), ("don't", 29.76, 0)]
sets = {'r09 (sung, train)': ('/tmp/words.json', 'r09', r09gt), 'r03 (dialogue, train)': ('/tmp/ho/r03/words_asr.json', 'r03', None), 'r12 (dialogue, HELD OUT)': ('/tmp/ho/r12/words_asr.json', 'r12', None)}
allr = {}
for name, (wf, r, gt) in sets.items():
    W0 = json.load(open(wf)); [w.pop(k, None) for w in W0 for k in ('t', 'syl', 'anchored')]
    gt = gt or [(g[1], g[2], g[3]) for g in json.load(open(f'/tmp/ho/{r}/gt.json'))]
    stem = glob.glob(f'/home/claude/refs/stems/{r}/*Vocals*')[0]
    V = align.align_v2(copy.deepcopy(W0), align.syllable_onsets(stem))
    e = {'asr': [], 'v2': [], 'mean': []}
    for word, t, s in gt:
        i = min((i for i, w in enumerate(V) if w['word'].strip('.,?!').lower() == word), key=lambda i: abs(V[i]['t_asr'] - t))
        tv = V[i]['syl'][s][1] if s < len(V[i]['syl']) else V[i]['t']
        if s == 0: e['asr'].append(V[i]['t_asr'] - t); e['mean'].append((V[i]['t_asr'] + tv) / 2 - t)
        e['v2'].append(tv - t)
    for k, v in e.items():
        v = np.abs(v); allr.setdefault(k, []).extend(v)
        print(f'{name:26s} {k:5s} n={len(v):2d} within60 {np.mean(v <= .06) * 100:5.1f}%  median {np.median(v) * 1000:3.0f} ms  p90 {np.percentile(v, 90) * 1000:3.0f} ms')
for k, v in allr.items(): v = np.array(v); print(f'POOLED {k:5s} n={len(v)} within60 {np.mean(v <= .06) * 100:.1f}%  median {np.median(v) * 1000:.0f} ms  p90 {np.percentile(v, 90) * 1000:.0f} ms')

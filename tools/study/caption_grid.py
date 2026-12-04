import json, copy, itertools, glob, numpy as np, sys
sys.path.insert(0, '/home/claude/cutkit'); from cutkit import align
def load(words, stem, gt):
    W = json.load(open(words)); [w.pop(k, None) for w in W for k in ('t', 'syl', 'anchored')]
    return W, align.syllable_onsets(stem), gt
r09gt = [('never', 5.08, 0), ('yielded', 5.40, 0), ('yielded', 5.72, 1), ('and', 7.32, 0), ('as', 7.44, 0), ('you', 7.60, 0), ('can', 7.84, 0), ('see', 8.16, 0), ('am', 9.48, 0), ('not', 9.76, 0), ("don't", 29.76, 0)]
r03gt = [(g[1], g[2], g[3]) for g in json.load(open('/tmp/ho/r03/gt.json'))]
D = {'r09': load('/tmp/words.json', glob.glob('/home/claude/refs/stems/r09/*Vocals*')[0], r09gt),
     'r03': load('/tmp/ho/r03/words_asr.json', glob.glob('/home/claude/refs/stems/r03/*Vocals*')[0], r03gt)}
def errs(W0, ons, gt, **kw):
    W = align.align_v2(copy.deepcopy(W0), ons, **kw); out = []
    for word, t, s in gt:
        i = min((i for i, w in enumerate(W) if w['word'].strip('.,?!').lower() == word), key=lambda i: abs(W[i]['t_asr'] - t))
        out.append(W[i]['syl'][s][1] - t if s < len(W[i]['syl']) else W[i]['t'] - t)
    return np.array(out)
res = []
for sigma, mu, kappa, strong in itertools.product([0.06, 0.08, 0.10, 0.12, 0.16], [0.0, 0.3, 0.6, 1.0], [0.0, 0.75, 1.5, 3.0], [3.0, 6.0, 9.0]):
    e = np.concatenate([errs(*D[k], sigma=sigma, mu=mu, kappa=kappa, strong=strong) for k in D])
    res.append((np.mean(np.abs(e) <= 0.06), -np.median(np.abs(e)), sigma, mu, kappa, strong))
res.sort(reverse=True)
for r in res[:8]: print(f'within60 {r[0]*100:.1f}%  med {-r[1]*1000:.0f}ms  sigma {r[2]} mu {r[3]} kappa {r[4]} strong {r[5]}')
best = res[0]; kw = dict(sigma=best[2], mu=best[3], kappa=best[4], strong=best[5])
for k in D: e = errs(*D[k], **kw); print(k, 'within60', round(np.mean(np.abs(e) <= .06) * 100, 1), 'med', round(np.median(np.abs(e)) * 1000), [round(x * 1000) for x in e])
json.dump(kw, open('/tmp/align_params.json', 'w'))

"""Score word/syllable timing against a pro's on-screen caption onsets (frame-accurate OCR, refs/.../typo_full.json).
GT rows: (label, word_index_in_asr, syllable_index, t_pro). The pro never shows a lone "I": "I NEVER", "I AM",
"I DON'T" appear on the onset of the word after I (measured: the vocal I starts 180-300 ms earlier). Those events are
scored on that second word. Prints per-event error and % within +-60 ms for v1 (nearest-onset snap) and v2 (DP).
usage: caption_eval.py WORDS_ASR.json VOCAL_STEM [GT.json  ([[label, asr_word, t_pro, syllable_index], ...])]"""
import sys, json, copy, numpy as np
from cutkit import align
W0 = json.load(open(sys.argv[1])); stem = sys.argv[2]
idx = {}
for i, w in enumerate(W0): idx.setdefault(w['word'].strip('.,?!').lower() + f"@{round(w['t_asr'])}", i)
def wi(word, near): return min((i for i, w in enumerate(W0) if w['word'].strip('.,?!').lower() == word), key=lambda i: abs(W0[i]['t_asr'] - near))
# r09 ground truth from typo_full.json (first frame each caption text appears, 25 fps)
GT = [('NEVER (I NEVER)', 'never', 5.08, 0), ('YIEL', 'yielded', 5.40, 0), ('YIELDED (2nd syl)', 'yielded', 5.72, 1),
      ('AND', 'and', 7.32, 0), ('AS', 'as', 7.44, 0), ('YOU', 'you', 7.60, 0), ('CAN', 'can', 7.84, 0), ('SEE', 'see', 8.16, 0),
      ('AM (I AM)', 'am', 9.48, 0), ('NOT', 'not', 9.76, 0), ("DON'T (I DON'T)", "don't", 29.76, 0)]
if len(sys.argv) > 3: GT = [tuple(g) for g in json.load(open(sys.argv[3]))]
ons = align.syllable_onsets(stem)
v1 = align.snap(copy.deepcopy(W0), align.vocal_onsets(stem), lead=0.0)
v2 = align.align_v2(copy.deepcopy(W0), ons)
rows = []
for lab, word, t, s in GT:
    i = wi(word, t)
    a = W0[i]['t_asr']; b = v1[i]['t']; c = v2[i]['syl'][s][1] if s < len(v2[i]['syl']) else v2[i]['t']
    if s: a = b = float('nan')     # v1/asr have no syllable times
    rows.append((lab, t, a, b, c))
    print(f"{lab:18s} pro {t:6.2f}  asr {a - t:+.3f}  v1 {b - t:+.3f}  v2 {c - t:+.3f}")
for k, name in [(2, 'asr raw'), (3, 'v1 snap'), (4, 'v2 DP')]:
    e = np.array([r[k] - r[1] for r in rows]); e = e[~np.isnan(e)]
    print(f"{name:8s} n={len(e):2d}  within +-60ms {np.mean(np.abs(e) <= 0.06) * 100:5.1f}%  median |err| {np.median(np.abs(e)) * 1000:4.0f} ms  max {np.abs(e).max() * 1000:4.0f} ms")
json.dump(dict(onsets=ons, words=v2), open(sys.argv[1].replace('.json', '_v2eval.json'), 'w'), indent=1)

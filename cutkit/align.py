"""Word timing for syllable-synced captions.
1. ASR with token timestamps: NVIDIA Parakeet-TDT 0.6B v2 (int8) via sherpa-onnx (GitHub release asset; HF is unreachable here).
2. Snap each word start to the nearest vocal onset in the separated vocal stem (librosa, backtracked), within +-snap s.
3. Lead: show the word `lead` s before its onset (r09 measured: words land 0-60 ms early).
v2 (default): nearest-onset snapping fails on sung vocals (TDT tokens sit on an 80 ms grid and drift up to 250 ms; the
nearest onset is often the wrong syllable). align_v2 instead
  a. detects syllable onsets in the vocal stem from TWO bands: voiced energy (80-3500 Hz) and fricatives (3.5-8 kHz),
     so "see" starts at the /s/, not at the vowel 200 ms later (that is where the r09 editor puts it);
  b. splits every word into written syllables (vowel-group rule: N'JA-DA-KA, YIEL-DED, NE-VER);
  c. assigns words to onsets with a monotonic dynamic programme: cost = ASR distance^2 + mismatch between the number of
     onsets a word spans and its syllable count + a penalty for two words sharing one onset;
  d. returns per-word times AND per-syllable times, so captions can reveal YIEL -> YIELDED on the second syllable.

python -m cutkit.align AUDIO [VOCAL_STEM] [--model DIR] -> words.json [{word, t, t_asr, end}]
Model: bash cutkit/asr/get_parakeet.sh (downloads sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 into cutkit/asr/models)."""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, 'asr', 'models', 'sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8')


def pcm16k(path):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'])
    return np.frombuffer(raw, np.float32)


def asr_words(audio, model=DEFAULT_MODEL, chunk=25.0):
    """words with start/end from the transducer's token timestamps (chunked; chunks overlap 1 s, duplicates dropped)"""
    import sherpa_onnx
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(model, 'encoder.int8.onnx'), decoder=os.path.join(model, 'decoder.int8.onnx'),
        joiner=os.path.join(model, 'joiner.int8.onnx'), tokens=os.path.join(model, 'tokens.txt'),
        model_type='nemo_transducer', num_threads=2)
    x = pcm16k(audio); sr = 16000; words = []
    step = int((chunk - 1.0) * sr)
    for i0 in range(0, max(1, len(x)), step):
        seg = x[i0:i0 + int(chunk * sr)]
        if len(seg) < sr * 0.3: break
        s = rec.create_stream(); s.accept_waveform(sr, seg); rec.decode_stream(s)
        r = s.result; t0 = i0 / sr
        cur = None
        for tok, ts in zip(r.tokens, r.timestamps):
            if tok.startswith('▁') or tok.startswith(' ') or cur is None:
                if cur: words.append(cur)
                cur = dict(word=tok.lstrip('▁ '), t_asr=round(t0 + ts, 3))
            else:
                cur['word'] += tok
            cur['end'] = round(t0 + ts + 0.08, 3)
        if cur: words.append(cur)
    out = []
    for w in sorted(words, key=lambda w: w['t_asr']):
        if w['word'] and (not out or w['t_asr'] > out[-1]['t_asr'] + 0.05 or w['word'] != out[-1]['word']):
            out.append(w)
    return out


def vocal_onsets(stem):
    import librosa
    y, sr = librosa.load(stem, sr=22050)
    return librosa.onset.onset_detect(y=y, sr=sr, units='time', backtrack=True, delta=0.12)


def snap(words, onsets, snap=0.12, lead=0.02):
    on = np.asarray(onsets)
    for w in words:
        t = w['t_asr']
        if len(on):
            i = np.argmin(np.abs(on - t))
            if abs(on[i] - t) <= snap: t = float(on[i])
        w['t'] = round(max(0.0, t - lead), 3)
    return words


import re
VOW = 'aeiouy'


def syllables(word):
    """written-syllable split by vowel groups: V-CV for one consonant, VC-CV for clusters; silent final e; returns chunks"""
    w = word; lo = w.lower(); idx = [i for i, ch in enumerate(lo) if ch in VOW and not (ch == 'y' and i == 0)]
    if not idx: return [w]
    nuc = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i == nuc[-1][1] + 1: nuc[-1][1] = i
        else: nuc.append([i, i])
    if len(nuc) > 1 and nuc[-1][0] == len(lo) - 1 and lo[-1] == 'e' and lo[-2] not in VOW and not lo.endswith('le'): nuc.pop()
    if len(nuc) > 1 and lo.endswith('ed') and lo[-3:-2] not in ('t', 'd') and nuc[-1][0] == len(lo) - 2: nuc.pop()  # walked, played
    cuts = []
    for (a0, a1), (b0, b1) in zip(nuc[:-1], nuc[1:]):
        cons = [i for i in range(a1 + 1, b0) if lo[i].isalpha()]
        if len(cons) <= 1: cuts.append(a1 + 1 if not cons else cons[0])
        else: cuts.append(cons[1] if lo[cons[0]] + lo[cons[1]] not in ('ch', 'sh', 'th', 'ph', 'wh', 'ck', 'ng') else (cons[2] if len(cons) > 2 else cons[1]))
    parts, prev = [], 0
    for c in cuts: parts.append(w[prev:c]); prev = c
    parts.append(w[prev:])
    return [p for p in parts if p]


def stem_snr(stem):
    """voiced-band dynamic range of the vocal stem (p95 - p20, dB) - diagnostic only (it did NOT separate r09 22 dB from r03 40 dB)"""
    import librosa
    y, sr = librosa.load(stem, sr=16000, mono=True)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=80)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=512)
    E = 10 * np.log10(S[(f >= 80) & (f < 3500)].sum(0) + 1e-10)
    return float(np.percentile(E, 95) - np.percentile(E, 20))


def syllable_onsets(stem, hop=0.005, floor_db=None):
    """onset times + strengths from voiced band and fricative band envelopes of the vocal stem"""
    import librosa, scipy.signal as ss
    y, sr = librosa.load(stem, sr=16000, mono=True); h = int(hop * sr)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=h)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=512)
    def env(lo, hi):
        e = 10 * np.log10(S[(f >= lo) & (f < hi)].sum(0) + 1e-10)
        return ss.savgol_filter(e, 7, 2)
    Ev, Ef = env(80, 3500), env(3500, 8000)
    E = np.maximum(Ev, Ef - 6)
    floor = np.percentile(E, 20) if floor_db is None else floor_db
    d = np.maximum(np.gradient(Ev), 0) + 0.6 * np.maximum(np.gradient(Ef), 0)
    d = ss.savgol_filter(d, 5, 1)
    pk, pr = ss.find_peaks(d, distance=int(0.06 / hop), prominence=0.4)
    out = []
    for p in pk:
        k = p
        while k > 0 and d[k - 1] > 0.2 * d[p] and p - k < int(0.06 / hop): k -= 1
        after = E[k:k + int(0.08 / hop)]
        if len(after) and after.max() >= floor + 12:
            out.append((round(k * hop, 3), float(after.max() - E[max(0, k - 4)])))
    ded = []
    for t, s in out:
        if ded and t - ded[-1][0] < 0.05:
            if s > ded[-1][1]: ded[-1] = (t, s)
        else: ded.append((t, s))
    return ded


def align_v2(words, onsets, sigma=0.16, mu=0.0, share=2.5, phrase_gap=0.6, lead=0.0, kappa=0.75, strong=3.0, c_null=None):
    # defaults: grid search on r09 (sung) + r03 (dialogue over music), 18 pro caption onsets; r12 held out
    """monotonic DP over candidate start times per word: every detected onset within +-0.45 s of the ASR time, plus a
    'null' candidate = the ASR time itself (cost c_null) for words with no trustworthy onset (noisy dialogue stems,
    legato). Fills w['t'] and w['syl'] = [(chunk, t), ...]"""
    c_null = ALIGN_C_NULL if c_null is None else c_null
    C = np.array([t for t, _ in onsets]); St = np.array([s for _, s in onsets]); M = len(C); N = len(words)
    if not N: return words
    weak = kappa * np.clip((strong - St) / strong, 0, 2) if M else np.zeros(0)
    syl = [syllables(re.sub(r"[^A-Za-z']", '', w['word']) or w['word']) for w in words]
    INF = 1e18; win = 0.45
    cands = []                                   # per word: list of (time, onset index or -1, data cost)
    for w in words:
        L = [(float(C[j]), int(j), ((C[j] - w['t_asr']) / sigma) ** 2 + weak[j]) for j in np.where(np.abs(C - w['t_asr']) <= win)[0]] if M else []
        L.append((float(w['t_asr']), -1, c_null)); cands.append(L)
    cost = [[c for (_, _, c) in cands[0]]]; back = [[None] * len(cands[0])]
    for i in range(1, N):
        ci, bi = [], []
        for (t, j, dc) in cands[i]:
            best = (INF, None)
            for q, (tp, jp, _) in enumerate(cands[i - 1]):
                cp = cost[i - 1][q]
                if cp >= INF or t < tp - 1e-6: continue
                if j >= 0 and jp >= 0:
                    if j < jp: continue
                    k = j - jp
                    tr = share if k == 0 else (mu * abs(k - len(syl[i - 1])) if t - tp < phrase_gap else 0.0)
                else: tr = 0.0
                if cp + tr < best[0]: best = (cp + tr, q)
            ci.append(best[0] + dc if best[1] is not None else INF); bi.append(best[1])
        cost.append(ci); back.append(bi)
    q = int(np.argmin(cost[-1])); Q = [q]
    for i in range(N - 1, 0, -1): q = back[i][q]; Q.append(q)
    Q = Q[::-1]
    for i, (w, q) in enumerate(zip(words, Q)):
        t, j, _ = cands[i][q]
        if i > 0 and j >= 0 and cands[i - 1][Q[i - 1]][1] == j:      # shared onset: second word just after it
            t = float(min(max(w['t_asr'], C[j] + 0.08), C[j + 1] - 0.02 if j + 1 < M else w['t_asr']))
        w['t'] = round(max(0.0, t - lead), 3); w['anchored'] = j >= 0
        nxt_t = cands[i + 1][Q[i + 1]][0] if i + 1 < N else 1e9
        hi = min(nxt_t, w.get('end', 1e9) + 0.15)
        inner = [k for k in range(M) if t + 0.08 < C[k] < hi]
        pick = sorted(sorted(inner, key=lambda k: -St[k])[:len(syl[i]) - 1])
        span = [t] + [float(C[k]) for k in pick]
        if len(span) < len(syl[i]):                                   # no onset for a syllable: spread evenly to the word end
            e = min(hi, max(w.get('end', t + 0.2), span[-1] + 0.1)); n = len(syl[i]) - len(span)
            span += [span[-1] + (e - span[-1]) * (k + 1) / (n + 1) for k in range(n)]
        w['syl'] = [(ch, round(span[k] - (lead if k else 0), 3)) for k, ch in enumerate(syl[i])]
        w['syl'][0] = (w['syl'][0][0], w['t'])
    return words


ALIGN_C_NULL = 99.0    # null candidate off: on r09 (train) every finite cost lost accuracy (63-82% vs 91%)


if __name__ == '__main__':
    a = sys.argv[1]; stem = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else None
    model = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else DEFAULT_MODEL
    W = asr_words(stem or a, model)
    if stem:
        W = align_v2(W, syllable_onsets(stem))
    else:
        for w in W: w['t'] = w['t_asr']
    json.dump(W, open('words.json', 'w'), indent=1)
    for w in W: print(f"{w['t']:7.3f}  (asr {w['t_asr']:7.3f})  {w['word']}")

"""Learned audio labels for the vault: a classifier on CLAP embeddings + measured envelope, trained on curated pack FOLDERS.
Scored leave-one-folder-out (each source folder predicted by a model that never saw it); a class becomes trusted only above the
probability where that held-out precision is >= 0.90 (n >= 20). Classes that never reach it stay hints - names keep winning there.
First real run (2026-12-06, 1,933 truth files): ambience / glitch / meme / music pass (0.94-0.99); hit / whoosh / riser / ui fail (0.21-0.38),
because packs disagree on what a 'hit' vs a 'whoosh' is (transition hits, whoosh-hits)."""
import re, numpy as np

CLASSES = [('hit', r'bm productora/impacts|bm productora/4-sound design/(bombs|mammoth hits)|sfx collection/hits|impacto-[^/]*/impacto'),
           ('whoosh', r'bm productora/swishes|sfx collection/whooshes|short-swoosh-sounds|/whooshs/|easyedit_sound_fx/03_whoosh'),
           ('ambience', r'bm productora/ambience|bm productora/4-sound design/athmospheres'),
           ('riser', r'bm productora/drums \(100\)/build_ups|subida[^/]*/riser'),
           ('ui', r'notificaciones|easyedit_sound_fx/02_pop_ups'), ('glitch', r'/glitch-[^/]*/glitch|noise_\d_omega'),
           ('meme', r'meme\+pack/meme sound effects|meme sfx/meme sfx')]
GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
TARGET = 0.90


def _num(x, lo=-1e3, hi=1e6):
    try: x = float(x)
    except (TypeError, ValueError): return 0.0
    return min(max(x, lo), hi) if np.isfinite(x) else (lo if x < 0 else 0.0)   # silent files give LUFS -inf


def _feats(m):
    m = {k: _num(v) for k, v in m.items() if not isinstance(v, (list, dict, str))}
    d = max(m.get('dur', 0), 0); m['lufs'] = max(m.get('lufs', -40) or -40, -70)
    return [np.log1p(d), m.get('peak_t', 0) / (d + 1e-3), np.log1p(m.get('attack', 0)), np.log1p(m.get('tail', 0)),
            np.log1p(m.get('centroid', 0)), (m.get('lufs') or -40) / 20, np.log1p(m.get('sub', 0))]


def truth(folder, m):
    f = folder.lower()
    for c, rx in CLASSES:
        hit = re.search(rx, f)
        if hit: return c, hit.group(0)
    if (m.get('dur') or 0) > 60 and 'music library' in f and 'productora' not in f: return 'music', 'music>60s:' + f.split('/')[-1]
    return None, None


def learn(recs, E, folders):
    """recs: audio records (dict with handle, m), E: matching embeddings. Returns per-record (cls, prob, trusted) and the calibration."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    E = E.astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    F = np.array([_feats(r.get('m') or {}) for r in recs], np.float32); sc = StandardScaler().fit(F); X = np.hstack([E, sc.transform(F) * 0.3])
    T = [truth(folders.get(r['handle'], ''), r.get('m') or {}) for r in recs]
    idx = np.array([i for i, (c, _) in enumerate(T) if c]); Y = np.array([T[i][0] for i in idx]); G = np.array([T[i][1] for i in idx])
    pred, prob = np.empty(len(idx), object), np.zeros(len(idx))
    for src in sorted(set(G)):                                              # leave-one-folder-out
        te = G == src
        clf = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(X[idx][~te], Y[~te])
        p = clf.predict_proba(X[idx][te]); pred[te] = clf.classes_[p.argmax(1)]; prob[te] = p.max(1)
    cal = {}
    for c in sorted(set(Y)):
        cal[c] = dict(threshold=None, precision=None)
        for t in GRID:
            m = (pred == c) & (prob >= t)
            if m.sum() >= 20 and (pred[m] == Y[m]).mean() >= TARGET:
                cal[c] = dict(threshold=t, precision=round(float((pred[m] == Y[m]).mean()), 3), n=int(m.sum())); break
        if cal[c]['threshold'] is None:
            m = pred == c; cal[c]['precision'] = round(float((pred[m] == Y[m]).mean()), 3) if m.sum() else None
    clf = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(X[idx], Y)
    P = clf.predict_proba(X); out = []
    for i in range(len(recs)):
        c = clf.classes_[P[i].argmax()]; p = float(P[i].max()); t = cal.get(c, {}).get('threshold')
        out.append((c, round(p, 3), int(t is not None and p >= t)))
    return out, dict(method='learned on curated folders, leave-one-folder-out', n_truth=len(idx), classes=cal)

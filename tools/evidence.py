"""Join posted edits to their retention curves -> per-technique evidence.

Each post is evidence/posts/<post_id>.json:
{
  "post_id": "cts_2026-12-05_dune-v2",
  "lane": "cut_to_suspense" | "internet_behaviour",
  "platform": "youtube" | "instagram",
  "url": "...", "posted_at": "2026-12-05T19:30+05:30", "campaign": "dune-awakening",
  "edit": "jobs/dune_v2", "duration_s": 32.7,
  "techniques": [{"id": "impact-open", "t": 0.0}, {"id": "audio-vacuum", "t": 3.25}, ...],
  "metrics_48h": {"views": 0, "stayed_pct": null, "avg_pct_viewed": null, "shares": 0, "likes": 0},
  "retention": [[0, 100], [1, 81], [2, 74], ...]        # (second, % of viewers still watching), read off YouTube Studio
}

Method (why it can work despite distribution noise): raw views mostly measure distribution (clone pairs
differed 20-600x). The *shape* of one post's own retention curve is relative to its own audience, so a
technique is scored by the local slope of the curve in the 2 s after it fires, divided by that post's
typical slope. rel_slope < 1 = viewers leave more slowly than usual after this technique (good);
> 1 = it sheds viewers. Stop techniques are scored on stayed_pct instead. Bootstrap CI over posts.

usage: python tools/evidence.py      -> evidence/report.json + printed table
"""
import glob, json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
WIN = 2.0       # seconds after the technique fires
SKIP = 3.0      # the first 3 s are the hook; body slope is measured after them


def curve(post):
    r = np.array(post['retention'], float)
    t, v = r[:, 0], r[:, 1]
    return lambda x: float(np.interp(x, t, v)), t[-1]


def score(post):
    f, end = curve(post)
    body = [(f(x) - f(x + 1.0)) for x in np.arange(SKIP, end - 1.0, 0.5)]
    base = np.median(body) if body else None
    out = []
    for k in post['techniques']:
        t = k['t']
        if t < 1.2 or t + WIN > end or base is None or base <= 0: continue
        drop = (f(t) - f(t + WIN)) / WIN
        out.append((k['id'], drop / base))
    return out


def main():
    posts = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, 'evidence', 'posts', '*.json')))]
    posts = [p for p in posts if p.get('retention')]
    per = {}
    for p in posts:
        for tid, rs in score(p): per.setdefault(tid, []).append(rs)
    rng = np.random.default_rng(0); rep = {}
    for tid, xs in per.items():
        xs = np.array(xs)
        boots = [np.mean(rng.choice(xs, len(xs))) for _ in range(2000)] if len(xs) > 1 else [xs[0]]
        rep[tid] = dict(n=int(len(xs)), rel_slope=float(xs.mean()), ci=[float(np.percentile(boots, 5)), float(np.percentile(boots, 95))])
    hooks = {}  # techniques firing in the first 1.2 s are scored on stayed_pct, not curve slope
    for p in posts:
        s = p.get('metrics_48h', {}).get('stayed_pct')
        if s is None: continue
        for k in p['techniques']:
            if k['t'] <= 1.2: hooks.setdefault(k['id'], []).append(s)
    hooks = {k: dict(n=len(v), stayed_pct=float(np.mean(v))) for k, v in hooks.items()}
    os.makedirs(os.path.join(ROOT, 'evidence'), exist_ok=True)
    json.dump(dict(posts=len(posts), techniques=rep, hooks=hooks),
              open(os.path.join(ROOT, 'evidence', 'report.json'), 'w'), indent=1)
    print(f'{len(posts)} posts with retention')
    for tid, r in sorted(rep.items(), key=lambda kv: kv[1]['rel_slope']):
        print(f"{tid:22s} n={r['n']:3d}  rel_slope {r['rel_slope']:.2f}  90% CI [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
    for tid, h in hooks.items(): print(f"hook {tid:17s} n={h['n']:3d}  stayed {h['stayed_pct']:.1f}%")


if __name__ == '__main__':
    main()

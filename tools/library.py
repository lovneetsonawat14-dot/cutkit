"""Generate LIBRARY.md from techniques.yaml (and fold in evidence from evidence/report.json if present).
usage: python tools/library.py"""
import json, os, sys
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
JOBS = [('stop', 'Stop the thumb (first 1.2 s)'), ('hold', 'Hold the question'), ('payoff', 'Make the payoff land'),
        ('loop', 'Trigger a rewatch or share'), ('floor', 'Craft floor (invisible when present)')]


def main():
    tech = yaml.safe_load(open(os.path.join(ROOT, 'techniques.yaml')))
    ids = [t['id'] for t in tech]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup: sys.exit(f'duplicate ids: {dup}')
    ev = {}
    p = os.path.join(ROOT, 'evidence', 'report.json')
    if os.path.exists(p): ev = json.load(open(p)).get('techniques', {})
    out = ['# cutkit library', '', 'Generated from `techniques.yaml` by `tools/library.py`. Do not edit by hand.', '',
           'Status: SPEC (known, not coded) -> BUILT (coded, used in a delivered edit) -> TESTED (matched a pro reference) -> PROVEN (evidence from >= 5 posts).', '']
    counts = {}
    for t in tech: counts[t['status']] = counts.get(t['status'], 0) + 1
    out.append('Totals: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())) + f' (of {len(tech)})')
    for job, title in JOBS:
        rows = [t for t in tech if t['job'] == job]
        out += ['', f'## {title}', '', '| id | technique | kind | status | how | fails when | evidence |', '|---|---|---|---|---|---|---|']
        for t in rows:
            e = ev.get(t['id'])
            es = f"n={e['n']}, Δslope {e['rel_slope']:+.2f}" if e else ''
            cell = lambda s: str(s).replace('|', '/').replace('\n', ' ')
            out.append(f"| `{t['id']}` | {cell(t['name'])} | {t['kind']} | {t['status']} | {cell(t['how'])} | {cell(t.get('fails', ''))} | {es} |")
    open(os.path.join(ROOT, 'LIBRARY.md'), 'w').write('\n'.join(out) + '\n')
    print('LIBRARY.md:', len(tech), 'techniques', counts)


if __name__ == '__main__':
    main()

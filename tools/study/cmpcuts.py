import json, sys, numpy as np
d = sys.argv[1]
C = json.load(open(f'{d}/cuts.json')); fps = C['summary']['fps']
mine = np.array([e['f'] for e in C['events'] if e['kind'] == 'cut'])
s = np.array(json.load(open(f'{d}/tnet.json'))['single'])
# transnet boundary frames: local peaks above 0.5 (first frame of the new shot = peak+1)
pk = [i + 1 for i in range(1, len(s) - 1) if s[i] > 0.5 and s[i] >= s[i - 1] and s[i] >= s[i + 1]]
pk = np.array(pk)
tol = 2
tp = [m for m in mine if len(pk) and np.min(np.abs(pk - m)) <= tol]
fp = [m for m in mine if not len(pk) or np.min(np.abs(pk - m)) > tol]
fn = [p for p in pk if not len(mine) or np.min(np.abs(mine - p)) > tol]
print(f'mine {len(mine)} transnet {len(pk)} agree {len(tp)} | only-mine {[round(f/fps,2) for f in fp]} | only-transnet {[round(f/fps,2) for f in fn]}')

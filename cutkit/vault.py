"""Asset vault: the Cut2Suspense Drive bundles (video bundles + the useful slice of the graphics bundle) as one local,
searchable index, so an edit can pick and grab assets in a couple of tool calls without reading the catalogue.

    python -m cutkit.vault build CATALOGUE.xlsx        # once per new catalogue -> cutkit/vault/catalog.tsv.gz (committed)
    python -m cutkit.vault find braam --kind sfx -n 8  # one line per hit: handle, kind/sub, size, name, short folder
    python -m cutkit.vault kit prestige_scifi          # the lane's shortlist (built from tags; probed values when known)
    python -m cutkit.vault ids h1 h2 ...               # Drive IDs to fetch (Google Drive connector -> file on disk)
    Fetch routes: the Drive connector saves the file straight to disk (one call, no tokens spent on the content) but stops
    at 10 MB - 45,500 of the 49,000 rows fit. Bigger files (long overlays, 4K transitions, some music) come through the
    desktop app: download into a connected folder, stage, ingest.
    python -m cutkit.vault ingest FILE HANDLE          # move a fetched file into the cache + measure it (dur, LUFS, ...)
    python -m cutkit.vault path HANDLE                 # cached path (jobs call vault.path('h1'))
    python -m cutkit.vault stats                       # counts per kind/sub (a 30-line overview)
    python -m cutkit.vault ingest-pack DIR             # content labels from the Colab tagger (tools/vault/vault_tagger.ipynb)
    python -m cutkit.vault like HANDLE -n 8            # nearest by content (sound/look), needs the pack's embeddings
    python -m cutkit.vault validate                    # content labels vs curated folders (outside check of the labels)
Content beats names: once the pack is in, every row carries 'csub' (family from what the file sounds/looks like, e.g.
Horn 1.mp3 -> not_sfx_carhorn) plus measured metrics, and search ranks and filters on those.

Handles are the first 7 characters of the Drive ID (unique in this catalogue; the build checks).
Junk (.DS_Store, ._ files, Thumbs.db, peak files .pk/.sfk/.pek, .mctemp, swf/html/url) is dropped at build; exact
duplicates (same cleaned name + same size, e.g. "Kopia av X" copies, LUTS vs "LUTS and Tittles") collapse to one row.
The catalogue lives in git as a gzipped TSV; the SQLite FTS index is rebuilt from it on first use (seconds).
"""
import os, re, sys, gzip, csv, json, sqlite3, shutil, subprocess, collections
HERE = os.path.dirname(os.path.abspath(__file__))
VDIR = os.path.join(HERE, 'vault'); TSV = os.path.join(VDIR, 'catalog.tsv.gz'); PROBE = os.path.join(VDIR, 'probe.jsonl')
DB = os.path.join(os.path.expanduser('~'), '.cutkit', 'vault.db')
CACHE = os.environ.get('CUTKIT_CACHE', os.path.join(os.path.expanduser('~'), 'asset_cache'))
COLS = ['handle', 'id', 'name', 'ext', 'kind', 'sub', 'tags', 'lanes', 'collection', 'folder', 'size', 'dups']

AUDIO = {'mp3', 'wav', 'aif', 'aiff', 'm4a', 'ogg', 'flac'}
VIDEO = {'mp4', 'mov', 'm4v', 'wmv', 'flv', 'avi', 'webm', 'mkv', 'gif'}
IMAGE = {'png', 'jpg', 'jpeg', 'webp', 'tif', 'tiff'}
PRESET = {'mogrt': 'premiere', 'prfpset': 'premiere', 'prproj': 'premiere', 'motr': 'fcp', 'moti': 'fcp', 'motn': 'fcp', 'drfx': 'resolve',
          'drx': 'resolve', 'setting': 'resolve', 'drb': 'resolve', 'drp': 'resolve', 'ffx': 'aftereffects', 'aep': 'aftereffects',
          'aet': 'aftereffects', 'xmp': 'lightroom', 'dpx': 'resolve'}
JUNK_EXT = {'ds_store', 'db', 'sfk', 'pk', 'pek', 'mctemp', 'swf', 'html', 'htm', 'url', 'txt', 'ini', 'lnk', 'xml', 'pdf', 'wmf', 'cdr', 'dxf',
            'eps', 'ai', 'psd', 'svg', 'fon', 'exe', 'dll', 'jsx', 'rtf'}
KEEP_GRAPHICS = re.compile(r'10K_Fonts|Fog_And_Smoke|grunge|light|smoke|dust|film|brush|stencil|Text_Effects|Text_Styles|lut', re.I)

SFX_SUB = [('whoosh', r'whoosh|swoosh|swish|woosh|whoose|whoos|swipe|pass[ -]?by|flyby'), ('braam', r'braam|brahm|horn|tension hit'),
           ('riser', r'riser|rise|build[ -]?up|uplift|sweep up|tension|crescendo'), ('drop', r'sub ?drop|downlift|descend|drop|bass ?hit|boom'),
           ('impact', r'impact|hit|slam|punch|thud|stab|smash|crash|slice|metal'), ('reverse', r'revers|suction|backward|rewind'),
           ('glitch', r'glitch|digital|data|static|noise|radio|scanner|signal|digi|error|vhs|electric'), ('ui', r'click|beep|notif|pop|ui |button|typing|keyboard|mouse|ding|bell'),
           ('camera', r'camera|shutter|flash|snap'), ('ambience', r'ambien|atmos|wind|drone|pad|room tone|ghost town|rain|storm|sand'),
           ('heartbeat', r'heart ?beat'), ('cinematic', r'cinematic|trailer|epic|stinger|ending|editorial'), ('meme', r'meme|mlg|bruh|vine|funny|cartoon|comic'),
           ('action', r'gun|shot|explos|fire|sword|blade|punch|laser'), ('foley', r'foley|paper|pencil|marker|glass|water|cloth|step')]
VID_SUB = [('transition', r'transition|trans[ -]|whip|zoom (in|out)|slide|wipe'), ('lightleak', r'light ?leak|leak|flare|lens|glow|prism'),
           ('film', r'film|grain|dust|scratch|burn|super ?8|16mm|35mm|vintage|old'), ('smoke', r'smoke|fog|mist|haze|cloud'), ('fire', r'fire|flame|ember|spark'),
           ('particles', r'particle|dust|glitter|bokeh|sparkle|stars?'), ('glitch', r'glitch|vhs|static|noise|distort|rgb|datamosh|tv'), ('greenscreen', r'green ?screen|chroma|gs '),
           ('weather', r'rain|snow|lightning|thunder|storm'), ('paper', r'paper|torn|tear|cut ?out'), ('shapes', r'circle|hexagon|line|stroke|swirl|burst|shape|ring'),
           ('background', r'back ?ground|bg '), ('stock', r'pinterest|stock|lifestyle|urus|car|city|footage'), ('meme', r'meme|emoji|reaction')]
LANE_TAGS = {
    'prestige_scifi': {'sfx': {'braam', 'riser', 'drop', 'impact', 'ambience', 'whoosh', 'cinematic', 'reverse', 'heartbeat'},
                       'video': {'film', 'smoke', 'lightleak', 'particles', 'weather', 'fire'}, 'lut': {'film', 'cine', 'teal', 'orange', 'kodak', 'fuji', 'log'}},
    'hype_music': {'sfx': {'whoosh', 'impact', 'glitch', 'riser', 'drop', 'camera', 'reverse'}, 'video': {'transition', 'glitch', 'lightleak', 'shapes', 'particles'},
                   'lut': {'cyber', 'neon', 'contrast'}},
    'pop_culture_story': {'sfx': {'meme', 'ui', 'camera', 'glitch', 'foley'}, 'video': {'meme', 'greenscreen', 'glitch', 'paper', 'film'}, 'lut': {'vintage', 'bw'}},
    'motion_explainer': {'sfx': {'ui', 'whoosh', 'foley', 'glitch'}, 'video': {'shapes', 'background', 'transition', 'paper'}, 'lut': {'clean'}},
}


def _clean(name): return re.sub(r'^(kopia av |copy of )+', '', name.strip(), flags=re.I).lower()


def _first(rules, text):
    for sub, rx in rules:
        if re.search(rx, text): return sub
    return 'misc'


def classify(name, ext, kind_x, folder):
    t = (folder + '/' + name).lower(); ext = (ext or '').lower()
    if name.startswith('._') or '__macosx' in t or ext in JUNK_EXT: return None
    if ext in AUDIO:
        music = ('music library' in t and not re.search(r'bm productora/(swishes|drums|impacts|ambience|abstract|3-editorial|4-sound design)|killerhertz|killer hertz', t)) \
            or re.search(r'/music|dangerous rhythm|epic music|type beat|prod_', t)
        if music:
            g = 'epic' if re.search(r'epic|cinematic|trailer', t) else 'beat' if re.search(r'beat|trap|drill|rhythm|phonk', t) else 'synth' if re.search(r'synth|vapor|retro', t) else 'misc'
            return 'music', g
        return 'sfx', _first(SFX_SUB, t)
    if ext in VIDEO:
        if 'tutorials/video_thumbnails' in t: return 'preview', 'vfx'
        return 'video', _first(VID_SUB, t)
    if ext in ('cube', '3dl', 'look'):
        s = re.search(r'(cyber|neon|film|cine|teal|orange|kodak|fuji|log|vintage|bw|b&w|black|moody|warm|cold|pro tune|contrast)', t)
        return 'lut', (s.group(1) if s else 'misc').replace('&', '')
    if ext in ('ttf', 'otf'): return 'font', re.split(r'[-_ ]', re.sub(r'\.(ttf|otf)$', '', _clean(name), flags=re.I))[0].lower() or 'misc'
    if ext in PRESET: return 'preset', PRESET[ext]
    if ext in ('zip', 'rar', '7z'): return 'archive', _first(SFX_SUB, t) if re.search(r'sfx|sound|effect', t) else ('font' if 'font' in t else 'misc')
    if ext in IMAGE:
        s = _first([('emoji', r'emoji'), ('icon', r'icon'), ('texture', r'texture|grunge|paper|dust|scratch'), ('smoke', r'smoke|fog'),
                    ('light', r'light|flare|glow'), ('thumbnail', r'thumbnail'), ('png', r'png')], t)
        return 'image', s
    return None


def _lanes(kind, sub, tags):
    out = []
    for lane, m in LANE_TAGS.items():
        group = 'sfx' if kind == 'sfx' else 'video' if kind == 'video' else 'lut' if kind == 'lut' else None
        if group and (sub in m.get(group, ()) or any(x in tags for x in m.get(group, ()))): out.append(lane)
    return ' '.join(out)


def build(xlsx):
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, read_only=True)['Assets']
    seen = {}; rows = []
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0: continue
        name, kind_x, ext, coll, folder, size, _, fid = r[:8]
        if coll == 'Graphics Bundle' and not KEEP_GRAPHICS.search(folder + '/' + name): continue
        c = classify(name, ext, kind_x, folder)
        if c is None: continue
        if coll == 'Graphics Bundle' and c[0] not in ('font', 'image', 'lut'): continue
        key = (_clean(name), size)
        if key in seen: rows[seen[key]]['dups'] += 1; continue
        kind, sub = c
        tags = ' '.join(sorted(set(re.findall(r'[a-z]{3,}', (folder.split('/', 1)[-1] + ' ' + name).lower())) - {'kopia', 'copy', 'wav', 'mp3', 'mp4', 'mov', 'the', 'and', 'with', 'for'}))[:400]
        seen[key] = len(rows)
        rows.append(dict(id=fid, name=name, ext=(ext or '').lower(), kind=kind, sub=sub, tags=tags, lanes=_lanes(kind, sub, tags),
                         collection={'2026 Latest Video Editing Bundle': '2026', 'Video Editing Bundle': 'VEB', 'Graphics Bundle': 'GFX'}.get(coll, coll),
                         folder=folder, size=int(size or 0), dups=0))
    hs = collections.Counter(r['id'][:7] for r in rows); n = 7
    while any(v > 1 for v in hs.values()): n += 1; hs = collections.Counter(r['id'][:n] for r in rows)
    for r in rows: r['handle'] = r['id'][:n]
    os.makedirs(VDIR, exist_ok=True)
    with gzip.open(TSV, 'wt', newline='') as f:
        w = csv.DictWriter(f, COLS, delimiter='\t'); w.writeheader(); [w.writerow(r) for r in rows]
    if os.path.exists(DB): os.remove(DB)
    print('kept', len(rows), 'rows; handle length', n); _db()


def _db():
    if os.path.exists(DB) and os.path.getmtime(DB) >= os.path.getmtime(TSV): return sqlite3.connect(DB)
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    if os.path.exists(DB): os.remove(DB)
    con = sqlite3.connect(DB)
    con.execute(f"CREATE TABLE a ({', '.join(c + (' INTEGER' if c in ('size', 'dups') else ' TEXT') for c in COLS)})")
    con.execute("CREATE VIRTUAL TABLE f USING fts5(handle UNINDEXED, text, tokenize='porter unicode61')")
    con.execute("CREATE TABLE p (handle TEXT PRIMARY KEY, path TEXT, info TEXT)")
    con.execute("CREATE TABLE c (handle TEXT PRIMARY KEY, ckind TEXT, csub TEXT, conf REAL, trusted INTEGER, labels TEXT, m TEXT)")
    CT = _content()
    for d in CT.values():
        con.execute('INSERT INTO c VALUES (?,?,?,?,?,?,?)', (d['handle'], d.get('ckind'), d.get('csub'), d.get('conf', 0), int(d.get('trusted', 0)),
                                                             json.dumps(d.get('labels', [])), json.dumps(d.get('m', {}))))
    with gzip.open(TSV, 'rt', newline='') as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            con.execute(f"INSERT INTO a VALUES ({','.join('?' * len(COLS))})", [r[c] for c in COLS])
            d = CT.get(r['handle']); extra = []
            if d and d.get('trusted'): extra = ['content', d['csub'] or ''] + [p for _, p, _ in d.get('labels', [])[:3]]   # one FTS row per file
            con.execute("INSERT INTO f VALUES (?, ?)", (r['handle'], ' '.join([r['name'], r['kind'], r['sub'], r['tags'], r['lanes']] + extra)))
    if os.path.exists(PROBE):
        for line in open(PROBE):
            d = json.loads(line); con.execute("INSERT OR REPLACE INTO p VALUES (?, ?, ?)", (d['handle'], d.get('path', ''), json.dumps(d['info'])))
    con.execute("CREATE INDEX ak ON a(kind, sub)"); con.execute("CREATE INDEX ah ON a(handle)"); con.commit()
    return con


LABELS = os.path.join(VDIR, 'content_labels.jsonl.gz')     # committed: content kind/family, margin, trusted flag, top labels, metrics
CAL = os.path.join(VDIR, 'content_cal.json')                # per-group margin threshold, set by calibration against folder truth
EMB = os.path.join(VDIR, 'emb')                             # int8 embeddings live in git (~40 MB once), so nothing has to stay in Drive
TARGET_ACC = 0.90                                           # content may override a name label only where it measured >= 90% right

# Ground truth = curated pack FOLDERS (a pack author sorted them), never file names - names are what we are replacing.
TRUTH = {'audio': [(r'bm productora/impacts', {'impact', 'drop', 'braam'}), (r'bm productora/swishes', {'whoosh'}),
                   (r'bm productora/ambience|bm productora/4-sound design/athmospheres', {'ambience'}),
                   (r'bm productora/4-sound design/(bombs|mammoth hits)', {'impact', 'drop', 'braam', 'action'}),
                   (r'bm productora/drums \(100\)/build_ups', {'riser'}), (r'sfx collection/hits', {'impact', 'drop', 'braam'}),
                   (r'sfx collection/whooshes|short-swoosh-sounds|/whooshs/|easyedit_sound_fx/03_whoosh', {'whoosh'}),
                   (r'notificaciones|easyedit_sound_fx/02_pop_ups', {'ui'}), (r'subida[^/]*/riser', {'riser'}), (r'/glitch-[^/]*/glitch', {'glitch'}),
                   (r'impacto-[^/]*/impacto', {'impact', 'drop', 'braam'})],
         'video': [(r'light ?leak', {'lightleak'}), (r'smoke|fog', {'smoke'}), (r'film ?(burn|grain)|dust ?(&|and)? ?scratch', {'film'}),
                   (r'green ?screen|chroma', {'greenscreen'}), (r'glitch', {'glitch'}), (r'particle', {'particles'}), (r'paper', {'paper'})]}
GROUP = {'sfx': 'audio', 'music': 'audio', 'video': 'video'}


def _content():
    if not os.path.exists(LABELS): return {}
    with gzip.open(LABELS, 'rt') as fh: return {d['handle']: d for d in map(json.loads, fh)}


def _family(labels):
    """family = top label's family; conf = cosine margin over the best label of any OTHER family (0 = coin toss)"""
    if not labels: return None, 0.0
    f, s0 = labels[0][0], labels[0][2]
    other = [sc for g, _, sc in labels[1:] if g != f]
    return f, round(s0 - (other[0] if other else labels[-1][2]), 4)


def _truth(group, folder):
    for rx, ok in TRUTH.get(group, []):
        if re.search(rx, folder.lower()): return rx, ok
    return None, None


def _calibrate(recs, folders):
    """per group: the lowest margin at which content labels are still >= TARGET_ACC right on folder truth. None = never trusted."""
    cal = {}
    for g in TRUTH:
        pts = []
        for r in recs:
            if GROUP.get(r['kind']) != g or not r['csub']: continue
            _, ok = _truth(g, folders.get(r['handle'], ''))
            if ok: pts.append((r['conf'], r['csub'] in ok))
        pts.sort(reverse=True); best, hit, acc = None, 0, None
        for i, (c, right) in enumerate(pts, 1):
            hit += right
            if i >= 30 and hit / i >= TARGET_ACC: best, acc = c, round(hit / i, 3)   # keep lowering the bar while accuracy holds
        cal[g] = dict(margin=best, acc_above=acc, n_truth=len(pts), overall_acc=round(hit / len(pts), 3) if pts else None)
    return cal


def ingest_pack(d):
    """d: folder with labels_<kind>.jsonl.gz, emb_<kind>_NN.npy (from the Colab pack). Writes content_labels.jsonl.gz + content_cal.json
    and the int8 embeddings to cutkit/vault/emb/<kind>.npz (all git). After this the Drive pack can be deleted."""
    import glob, numpy as np
    os.makedirs(EMB, exist_ok=True); out = []; EMBS = {}
    with gzip.open(TSV, 'rt', newline='') as fh:
        folders = {r['handle']: r['folder'] for r in csv.DictReader(fh, delimiter='\t')}
    for lab in sorted(glob.glob(os.path.join(d, 'labels_*.jsonl.gz'))):
        kind = re.search(r'labels_(\w+)\.jsonl', lab).group(1)
        recs = [json.loads(l) for l in gzip.open(lab, 'rt')]
        for r in recs:
            f, conf = _family(r.get('labels')); m = r.get('m') or {}; ck = kind
            if kind in ('sfx', 'music') and f:                     # the content decides sfx vs music, not the folder name
                ck = 'music' if f.startswith('music_') else 'sfx'
                f = f[6:] if f.startswith('music_') and f != 'music_bed' else f
            if kind == 'lut' and m and not m.get('broken'):        # LUTs: measured on a chart, no model guess involved
                f = 'bw' if m.get('bw') else 'teal_orange' if m.get('teal_orange') else 'warm' if m.get('warmth', 0) > 3 else 'cool' if m.get('warmth', 0) < -3 else 'neutral'
                conf = 1.0
            out.append(dict(handle=r['handle'], kind=kind, ckind=ck, csub=f, conf=conf, labels=r.get('labels', []), m=m, err=r.get('err')))
        shards = sorted(glob.glob(os.path.join(d, f'emb_{kind}_*.npy')))
        if shards:
            E = np.concatenate([np.load(x) for x in shards])
            if len(E) == len(recs): EMBS[kind] = E; np.savez_compressed(os.path.join(EMB, f'{kind}.npz'), handles=np.array([r['handle'] for r in recs]), E=E.astype(np.int8))
            else: print('WARN', kind, 'embeddings', len(E), '!= labels', len(recs))
    cal = _calibrate(out, folders)
    for r in out:
        t = (cal.get(GROUP.get(r['kind'])) or {}).get('margin')
        r['trusted'] = int((r['kind'] == 'lut' and r['conf'] == 1.0) or (t is not None and r['conf'] >= t))
    au = [r for r in out if r['kind'] in ('sfx', 'music')]                 # zero-shot audio failed its check -> learned labels
    if au and all(k in EMBS for k in ('sfx', 'music')):
        from cutkit import vault_learn
        pos = {k: {h: i for i, h in enumerate(r['handle'] for r in out if r['kind'] == k)} for k in ('sfx', 'music')}   # align rows to embeddings
        res, cal['audio_learned'] = vault_learn.learn(au, np.stack([EMBS[r['kind']][pos[r['kind']][r['handle']]] for r in au]), folders)
        for r, (c, p, tr) in zip(au, res):
            r['zs'] = r['csub']; r['csub'], r['conf'], r['trusted'] = c, p, tr
            r['ckind'] = 'music' if c == 'music' else 'sfx' if tr else r['kind']
    json.dump(cal, open(CAL, 'w'), indent=1)
    with gzip.open(LABELS, 'wt') as fh:
        for r in out: fh.write(json.dumps(r) + '\n')
    if os.path.exists(DB): os.remove(DB)
    _db(); print('content labels for', len(out), 'files; calibration', cal)
    print('trusted:', sorted(collections.Counter((r['kind'], r['trusted']) for r in out).items()))


def like(handle, n=8):
    import numpy as np, glob
    for z in glob.glob(os.path.join(EMB, '*.npz')):
        Z = np.load(z); H = Z['handles']; i = np.where(H == handle)[0]
        if not len(i): continue
        E = Z['E'].astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8; s = E @ E[i[0]]; o = [j for j in np.argsort(-s) if H[j] != handle][:n]
        con = _db(); out = []
        for j in o:
            r = con.execute('SELECT a.handle,a.kind,a.sub,a.size,a.name,a.folder,p.info FROM a LEFT JOIN p ON p.handle=a.handle WHERE a.handle=?', (str(H[j]),)).fetchone()
            if r: out.append(f'{s[j]:.2f} ' + _fmt(r[:6], r[6]))
        return out
    return ['no embedding for this handle (pack not ingested, or kind has none)']


def validate():
    """content family vs curated-folder truth, per truth group: overall and above the calibrated margin"""
    CT = _content()
    if not CT: return ['no content labels yet']
    cal = json.load(open(CAL)) if os.path.exists(CAL) else {}
    con = _db(); fold = dict(con.execute('SELECT handle, folder FROM a').fetchall())
    out = [f"zero-shot margins: { {k: v for k, v in cal.items() if k != 'audio_learned'} }"]
    if 'audio_learned' in cal:
        out.append('learned audio classes (held-out precision; trusted only where threshold is set):')
        out += [f"  {c:9s} {v}" for c, v in cal['audio_learned']['classes'].items()]
    if 'audio_learned' in cal:                                 # audio: learned class vs folder truth (train-set fit; held-out numbers are above)
        from cutkit import vault_learn
        per = collections.defaultdict(list)
        for h, d in CT.items():
            if d['kind'] in ('sfx', 'music'):
                c, src = vault_learn.truth(fold.get(h, ''), d.get('m') or {})
                if c and not src.startswith('music>'): per[(c, src)].append(d)
        for (c, src), ds in sorted(per.items()):
            tr = [d for d in ds if d.get('trusted')]
            out.append(f"audio {src[:40]:40s} truth={c:8s} n={len(ds):4d} trusted {len(tr):3d}  top {collections.Counter(d['csub'] for d in ds).most_common(2)}")
    for g, rules in TRUTH.items():
        if g == 'audio' and 'audio_learned' in cal: continue
        for rx, ok in rules:
            hit = [d for h, d in CT.items() if GROUP.get(d['kind']) == g and re.search(rx, fold.get(h, '').lower())]
            if not hit: out.append(f'{g:5s} {rx[:44]:44s} n=   0'); continue
            tr = [d for d in hit if d.get('trusted')]
            out.append(f"{g:5s} {rx[:44]:44s} n={len(hit):4d} all {sum(d['csub'] in ok for d in hit) / len(hit) * 100:5.1f}%  "
                       f"trusted {len(tr):4d} @ {(sum(d['csub'] in ok for d in tr) / len(tr) * 100) if tr else 0:5.1f}%  "
                       f"top {collections.Counter(d['csub'] for d in hit).most_common(3)}")
    return out


def _fmt(r, info=None):
    h, kind, sub, size, name, folder = r
    cr = (_CON or _db()).execute('SELECT csub, trusted, m, ckind FROM c WHERE handle=?', (h,)).fetchone()
    if cr and cr[0]:
        if cr[1]: kind, sub = cr[3] or kind, cr[0] + ('' if cr[0] == sub else f'(name:{sub})')     # measured and trusted: content wins
        else: sub = f'{sub}(content?:{cr[0]})'                                                    # below calibrated margin: hint only
        if not info and cr[2]: info = cr[2]
    sz = f'{size / 1e6:.1f}M' if size >= 1e6 else f'{size / 1e3:.0f}K'
    extra = ''
    if info:
        i = json.loads(info); extra = ' ' + ' '.join(f'{k}={v}' for k, v in i.items() if k in ('dur', 'lufs', 'peak_t', 'attack', 'tail', 'tone', 'wh', 'alpha', 'bpm', 'width_ratio', 'warmth'))
    short = '/'.join(p[:18] for p in folder.split('/')[-2:])
    route = '' if size <= 10_000_000 else ' [PC: >10MB, fetch via the desktop app]'
    return f'{h} {kind}/{sub} {sz}{extra}{route} | {name[:60]} | {short}'


_CON = None


def find(q, kind=None, sub=None, lane=None, n=10, ext=None):
    global _CON
    con = _db(); _CON = con; args = []; where = []
    if kind: where.append("(COALESCE((SELECT ckind FROM c WHERE c.handle=a.handle AND c.trusted=1), a.kind)=?)"); args.append(kind)
    if sub: where.append("(COALESCE((SELECT csub FROM c WHERE c.handle=a.handle AND c.trusted=1), a.sub)=?)"); args.append(sub)
    if lane: where.append("a.lanes LIKE ?"); args.append(f'%{lane}%')
    if ext: where.append('a.ext=?'); args.append(ext)
    if q:
        terms = ' '.join(f'"{t}"*' for t in re.findall(r'\w+', q))
        sql = f"SELECT a.handle,a.kind,a.sub,a.size,a.name,a.folder,p.info FROM f JOIN a ON a.handle=f.handle LEFT JOIN p ON p.handle=a.handle WHERE f MATCH ? {'AND ' + ' AND '.join(where) if where else ''} ORDER BY (p.info IS NULL AND NOT EXISTS (SELECT 1 FROM c WHERE c.handle=a.handle AND c.trusted=1)), bm25(f) LIMIT ?"
        args = [terms] + args + [n]
    else:
        sql = f"SELECT a.handle,a.kind,a.sub,a.size,a.name,a.folder,p.info FROM a LEFT JOIN p ON p.handle=a.handle {'WHERE ' + ' AND '.join(where) if where else ''} ORDER BY (p.info IS NULL), a.dups DESC, a.size LIMIT ?"
        args = args + [n]
    return [_fmt(r[:6], r[6]) for r in con.execute(sql, args)]


KIT = {'prestige_scifi': [('sfx', 'braam', 'braam horn cinematic'), ('sfx', 'riser', 'riser tension cinematic'), ('sfx', 'impact', 'cinematic impact hit deep'),
                          ('sfx', 'drop', 'sub drop boom'), ('sfx', 'whoosh', 'whoosh dark cinematic'), ('sfx', 'reverse', 'reverse suction'),
                          ('sfx', 'ambience', 'wind ambience desert'), ('video', 'film', 'film grain dust'), ('video', 'smoke', 'smoke fog'),
                          ('video', 'lightleak', 'light leak flare'), ('lut', None, 'film cinematic'), ('music', 'epic', 'epic')],
       'hype_music': [('sfx', 'whoosh', 'whoosh'), ('sfx', 'impact', 'hit impact'), ('sfx', 'glitch', 'glitch'), ('sfx', 'camera', 'camera flash'),
                      ('video', 'transition', 'transition'), ('video', 'glitch', 'glitch'), ('video', 'lightleak', 'flare'), ('lut', None, 'cyber neon')],
       'pop_culture_story': [('sfx', 'meme', 'meme'), ('sfx', 'ui', 'pop click'), ('video', 'meme', 'meme'), ('video', 'greenscreen', 'green screen'),
                             ('video', 'glitch', 'vhs'), ('sfx', 'camera', 'shutter')],
       'motion_explainer': [('sfx', 'ui', 'click'), ('sfx', 'whoosh', 'swoosh'), ('video', 'shapes', 'shape line'), ('video', 'background', 'background'),
                            ('preset', 'premiere', 'title callout')]}


def kit(lane, per=4):
    out = []
    for kind, sub, q in KIT[lane]:
        hits = find(q, kind=kind, sub=sub, n=per) or find(None, kind=kind, sub=sub, n=per)
        out.append(f'# {kind}/{sub or "*"}  ({q})'); out += hits
    return out


def ids(handles):
    con = _db(); return [f"{h} {con.execute('SELECT id, name FROM a WHERE handle=?', (h,)).fetchone()}" for h in handles]


def probe(path):
    pr = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate',
                                    '-of', 'json', path], capture_output=True, text=True).stdout or '{}')
    info = {}
    if 'format' in pr and pr['format'].get('duration'): info['dur'] = round(float(pr['format']['duration']), 2)
    v = [s for s in pr.get('streams', []) if s.get('codec_type') == 'video']; a = [s for s in pr.get('streams', []) if s.get('codec_type') == 'audio']
    if v and v[0].get('width'):
        info['wh'] = f"{v[0]['width']}x{v[0]['height']}"; pf = v[0].get('pix_fmt', '')
        info['alpha'] = int('a' in pf.replace('yuva', 'a') and ('yuva' in pf or 'rgba' in pf or 'argb' in pf or v[0].get('codec_name') in ('png', 'qtrle')))
    if a and not v:
        try:
            import numpy as np, librosa, pyloudnorm as pyln
            y, sr = librosa.load(path, sr=48000, mono=True, duration=60)
            if len(y) > sr * 0.4: info['lufs'] = round(float(pyln.Meter(sr).integrated_loudness(y)), 1)
            env = np.abs(y); info['peak_t'] = round(float(np.argmax(env) / sr), 2)
            c = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))); info['tone'] = 'dark' if c < 1500 else 'mid' if c < 3500 else 'bright'
        except Exception as e: info['err'] = str(e)[:60]
    return info


def ingest(src, handle):
    con = _db(); r = con.execute('SELECT kind, sub, name FROM a WHERE handle=?', (handle,)).fetchone()
    assert r, f'unknown handle {handle}'
    d = os.path.join(CACHE, r[0], r[1]); os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, f'{handle}_{re.sub(r"[^A-Za-z0-9._-]+", "_", r[2])}'); shutil.copy(src, dst)
    if r[0] == 'archive':                         # index what is inside, so the next search sees it
        import zipfile
        try: info = dict(members=len(zipfile.ZipFile(dst).namelist()), sample=zipfile.ZipFile(dst).namelist()[:12])
        except Exception as e: info = dict(err=str(e)[:60])
    else: info = probe(dst)
    con.execute('INSERT OR REPLACE INTO p VALUES (?, ?, ?)', (handle, dst, json.dumps(info))); con.commit()
    with open(PROBE, 'a') as f: f.write(json.dumps(dict(handle=handle, path=dst, info=info)) + '\n')
    return dst, info


def path(handle):
    r = _db().execute('SELECT path FROM p WHERE handle=?', (handle,)).fetchone()
    return r[0] if r and r[0] and os.path.exists(r[0]) else None


def stats():
    con = _db(); out = []
    for k, n in con.execute('SELECT kind, COUNT(*) FROM a GROUP BY kind ORDER BY COUNT(*) DESC'):
        subs = con.execute('SELECT sub, COUNT(*) FROM a WHERE kind=? GROUP BY sub ORDER BY COUNT(*) DESC LIMIT 14', (k,)).fetchall()
        out.append(f"{n:6d} {k}: " + ', '.join(f'{s} {c}' for s, c in subs))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='*')
    ap.add_argument('--kind'); ap.add_argument('--sub'); ap.add_argument('--lane'); ap.add_argument('--ext'); ap.add_argument('-n', type=int, default=10)
    a = ap.parse_args()
    if a.cmd == 'build': build(a.args[0])
    elif a.cmd == 'find': print('\n'.join(find(' '.join(a.args), a.kind, a.sub, a.lane, a.n, a.ext)))
    elif a.cmd == 'kit': print('\n'.join(kit(a.args[0], a.n if a.n != 10 else 4)))
    elif a.cmd == 'ids': print('\n'.join(ids(a.args)))
    elif a.cmd == 'ingest': print(ingest(a.args[0], a.args[1]))
    elif a.cmd == 'path': print(path(a.args[0]))
    elif a.cmd == 'stats': print('\n'.join(stats()))
    elif a.cmd == 'ingest-pack': ingest_pack(a.args[0])
    elif a.cmd == 'like': print('\n'.join(like(a.args[0], a.n if a.n != 10 else 8)))
    elif a.cmd == 'validate': print('\n'.join(validate()))

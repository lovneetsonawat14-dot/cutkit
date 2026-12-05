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
    con.execute("CREATE TABLE c (handle TEXT PRIMARY KEY, csub TEXT, conf REAL, labels TEXT, m TEXT)")
    with gzip.open(TSV, 'rt', newline='') as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            con.execute(f"INSERT INTO a VALUES ({','.join('?' * len(COLS))})", [r[c] for c in COLS])
            con.execute("INSERT INTO f VALUES (?, ?)", (r['handle'], ' '.join([r['name'], r['kind'], r['sub'], r['tags'], r['lanes']])))
    if os.path.exists(PROBE):
        for line in open(PROBE):
            d = json.loads(line); con.execute("INSERT OR REPLACE INTO p VALUES (?, ?, ?)", (d['handle'], d.get('path', ''), json.dumps(d['info'])))
    con.execute("CREATE INDEX ak ON a(kind, sub)"); con.execute("CREATE INDEX ah ON a(handle)"); con.commit()
    if os.path.exists(LABELS): _load_labels(con)
    return con


LABELS = os.path.join(VDIR, 'content_labels.jsonl.gz')     # committed: content family + conf + top labels + metrics per handle
EMB = os.path.join(VDIR, 'emb')     # int8 embeddings live in git (~37 MB once), so nothing has to stay in Drive


def _family(labels):
    """content family = the family that wins the top-3 by summed score; conf = its share of the top-3 score"""
    if not labels: return None, 0.0
    agg = collections.Counter()
    for f, _, sc in labels[:3]: agg[f] += max(sc, 0)
    f, v = agg.most_common(1)[0]; tot = sum(agg.values()) or 1
    return f, round(v / tot, 2)


def _load_labels(con):
    with gzip.open(LABELS, 'rt') as fh:
        for line in fh:
            d = json.loads(line)
            con.execute('INSERT OR REPLACE INTO c VALUES (?,?,?,?,?)', (d['handle'], d.get('csub'), d.get('conf', 0), json.dumps(d.get('labels', [])), json.dumps(d.get('m', {}))))
            extra = ' '.join([d.get('csub') or ''] + [p for _, p, _ in d.get('labels', [])[:3]])
            con.execute("INSERT INTO f VALUES (?, ?)", (d['handle'], 'content ' + extra))
    con.commit()


def ingest_pack(d):
    """d: folder with labels_<kind>.jsonl.gz, emb_<kind>_NN.npy (from the Colab pack). Writes content_labels.jsonl.gz (git) and
    the int8 embeddings to cutkit/vault/emb/<kind>.npz (git). After this the Drive pack can be deleted."""
    import glob, numpy as np
    os.makedirs(EMB, exist_ok=True); out = []
    for lab in sorted(glob.glob(os.path.join(d, 'labels_*.jsonl.gz'))):
        kind = re.search(r'labels_(\w+)\.jsonl', lab).group(1)
        recs = [json.loads(l) for l in gzip.open(lab, 'rt')]
        for r in recs:
            f, conf = _family(r.get('labels'))
            m = r.get('m') or {}
            if kind == 'lut' and m and not m.get('broken'):
                f = 'bw' if m.get('bw') else 'teal_orange' if m.get('teal_orange') else 'warm' if m.get('warmth', 0) > 3 else 'cool' if m.get('warmth', 0) < -3 else 'neutral'
                conf = 1.0
            out.append(dict(handle=r['handle'], kind=kind, csub=f, conf=conf, labels=r.get('labels', []), m=m, err=r.get('err')))
        shards = sorted(glob.glob(os.path.join(d, f'emb_{kind}_*.npy')))
        if shards:
            E = np.concatenate([np.load(x) for x in shards])
            if len(E) == len(recs): np.savez_compressed(os.path.join(EMB, f'{kind}.npz'), handles=np.array([r['handle'] for r in recs]), E=E.astype(np.int8))
            else: print('WARN', kind, 'embeddings', len(E), '!= labels', len(recs))
    with gzip.open(LABELS, 'wt') as fh:
        for r in out: fh.write(json.dumps(r) + '\n')
    if os.path.exists(DB): os.remove(DB)
    _db(); print('content labels for', len(out), 'files')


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


TRUTH = [(r'bm productora/impacts', {'impact', 'drop', 'braam'}), (r'bm productora/swishes', {'whoosh'}), (r'bm productora/ambience', {'ambience'}),
         (r'sfx collection/hits', {'impact', 'drop', 'braam'}), (r'notificaciones', {'ui'}), (r'riser', {'riser'}), (r'whoosh', {'whoosh'}),
         (r'heartbeat', {'heartbeat'}), (r'meme', {'meme', 'voice', 'not_sfx_carhorn', 'music_bed'}), (r'glitch', {'glitch'})]


def validate():
    """curated folders / unambiguous names as ground truth -> accuracy of the content family, per truth group"""
    con = _db(); rows = con.execute("SELECT a.folder || '/' || a.name, c.csub FROM a JOIN c ON c.handle=a.handle WHERE a.kind='sfx'").fetchall()
    out = []
    for rx, ok in TRUTH:
        hit = [cs for t, cs in rows if re.search(rx, t.lower())]
        if hit: out.append(f'{rx:28s} n={len(hit):4d}  content agrees {sum(c in ok for c in hit) / len(hit) * 100:5.1f}%   top: {collections.Counter(hit).most_common(3)}')
    return out or ['no content labels yet']


def _fmt(r, info=None):
    h, kind, sub, size, name, folder = r
    cr = _CON.execute('SELECT csub, conf, m FROM c WHERE handle=?', (h,)).fetchone() if _CON else None
    if cr and cr[0]:
        sub = f'{cr[0]}' + ('' if cr[0] == sub else f'(name:{sub})')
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
    if kind: where.append('a.kind=?'); args.append(kind)
    if sub: where.append("(COALESCE((SELECT csub FROM c WHERE c.handle=a.handle), a.sub)=?)"); args.append(sub)
    if lane: where.append("a.lanes LIKE ?"); args.append(f'%{lane}%')
    if ext: where.append('a.ext=?'); args.append(ext)
    if q:
        terms = ' '.join(f'"{t}"*' for t in re.findall(r'\w+', q))
        sql = f"SELECT a.handle,a.kind,a.sub,a.size,a.name,a.folder,p.info FROM f JOIN a ON a.handle=f.handle LEFT JOIN p ON p.handle=a.handle WHERE f MATCH ? {'AND ' + ' AND '.join(where) if where else ''} ORDER BY (p.info IS NULL AND NOT EXISTS (SELECT 1 FROM c WHERE c.handle=a.handle)), bm25(f) LIMIT ?"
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

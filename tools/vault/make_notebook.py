"""Build vault_tagger.ipynb: tagger + vocab + the catalogue (gz+base64 inside the notebook, so nothing else to upload)."""
import json, base64, gzip, csv, io, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
rows = list(csv.DictReader(gzip.open(os.path.join(ROOT, 'cutkit', 'vault', 'catalog.tsv.gz'), 'rt'), delimiter='\t'))
buf = io.StringIO(); w = csv.writer(buf, delimiter='\t'); w.writerow(['handle', 'id', 'kind', 'ext', 'size'])
for r in rows:
    if r['kind'] == 'preview' or r['kind'] == 'preset': continue
    w.writerow([r['handle'], r['id'], r['kind'], r['ext'], r['size']])
cat = base64.b64encode(gzip.compress(buf.getvalue().encode())).decode()
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
cells = [
 md("# cutkit vault tagger\nLabels every catalogued asset by what it **sounds / looks like** (not its file name) and writes small result files to "
    "`MyDrive/cutkit_vault/out/`.\n\n1. Runtime → Change runtime type → **T4 GPU**.\n2. Runtime → **Run all**. Approve the two Google sign-in prompts (Drive files + Drive mount).\n"
    "3. The cell starting `# self-test` prints 8 labelled files per kind - check they look sane, then the full run continues by itself.\n"
    "4. If Colab disconnects, just **Run all** again: finished chunks are skipped.\n\nOrder: sfx → music → LUTs → fonts → images → videos (biggest, last) → archives.\n\n**Space:** nothing goes to your PC. Each asset is downloaded to Colab's temporary disk, measured, and deleted at once (≤30 on disk at a time); model weights live in Colab's cache and vanish with the session. Your Drive holds only the results: ~45 MB while tagging, briefly ~90 MB while packing, ~45 MB once packed, and **0** after Claude pulls the pack and you delete `cutkit_vault`."),
 code("!pip -q install pyloudnorm\nfrom google.colab import drive\ndrive.mount('/content/drive')"),
 code("%%writefile vocab.py\n" + open(os.path.join(HERE, 'vocab.py')).read()),
 code("%%writefile tagger.py\n" + open(os.path.join(HERE, 'colab_tagger.py')).read()),
 code("import base64, gzip, csv, io\nCAT = '" + cat + "'\nrows = list(csv.DictReader(io.StringIO(gzip.decompress(base64.b64decode(CAT)).decode()), delimiter='\\t'))\n"
      "for r in rows: r['size'] = int(r['size'])\nfrom collections import Counter; print(len(rows), Counter(r['kind'] for r in rows))"),
 code("import faulthandler; faulthandler.enable()   # if the kernel ever dies again, the log names the exact line\nimport tagger, vocab\nsvc = tagger.drive_service()\nmodels = tagger.Models()\n"
      "V = dict(sfx=vocab.AUDIO, music=vocab.AUDIO, video=vocab.VIDEO, image=vocab.IMAGE, font=vocab.FONT, lut=None, archive=None)\nprint('models ready')"),
 code("# self-test: 8 files per kind, printed, nothing written to Drive\nimport json, numpy as np\ntagger.OUT = '/content/selftest'\n"
      "assert models.clap_text(['a car horn']).shape[1] == 512 and models.clip_text(['smoke']).shape[1] == 768, 'model output shape changed - tell Claude'\n"
      "for k in ['sfx', 'music', 'lut', 'font', 'image', 'video']:\n    recs = tagger.run(rows, k, svc, models, V[k], limit=8)\n"
      "    for r in (recs or [])[:8]: print(k, r['handle'], (r.get('labels') or [[None]])[0][:2], {x: y for x, y in (r.get('m') or {}).items() if x in ('dur','lufs','attack','tail','wh','alpha','warmth','sat','width_ratio')}, r.get('err', ''))\n"
      "tagger.OUT = '/content/drive/MyDrive/cutkit_vault/out'"),
 code("# full run (resumable)\nfor k in ['sfx', 'music', 'lut', 'font', 'image', 'video', 'archive']:\n    tagger.run(rows, k, svc, models, V[k])\nprint('tagging done')"),
 code("# pack: one labels file per kind + embeddings split under 9 MB, in MyDrive/cutkit_vault/pack (what Claude downloads)\n"
      "import glob, gzip, numpy as np, os\nP = '/content/drive/MyDrive/cutkit_vault/pack'; os.makedirs(P, exist_ok=True)\n"
      "for k in ['sfx', 'music', 'lut', 'font', 'image', 'video', 'archive']:\n"
      "    J = sorted(glob.glob(f'{tagger.OUT}/{k}_*.jsonl.gz'))\n    if not J: continue\n"
      "    with gzip.open(f'{P}/labels_{k}.jsonl.gz', 'wt') as out:\n        for j in J: out.write(gzip.open(j, 'rt').read())\n"
      "    N = [np.load(j.replace('.jsonl.gz', '.npy')) for j in J if os.path.exists(j.replace('.jsonl.gz', '.npy'))]\n"
      "    if N:\n        E = np.concatenate(N); per = max(1, int(9e6 // E.shape[1]))\n"
      "        for i in range(0, len(E), per): np.save(f'{P}/emb_{k}_{i // per:02d}.npy', E[i:i + per])\n"
      "    print(k, 'packed')\nfor f in ['vocab_sfx', 'vocab_music', 'vocab_video', 'vocab_image', 'vocab_font']:\n"
      "    for ext in ('.json', '.npy'):\n        if os.path.exists(f'{tagger.OUT}/{f}{ext}'): os.system(f'cp {tagger.OUT}/{f}{ext} {P}/')\n"
      "import shutil; shutil.rmtree(tagger.OUT, ignore_errors=True)   # working chunks no longer needed: Drive keeps only the pack\n"
      "os.system(f'du -sh {P}')\n"
      "print('ALL DONE - tell Claude: vault pack is in MyDrive/cutkit_vault/pack (delete it after Claude confirms the pull)')"),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[], gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
out = os.path.join(ROOT, 'tools', 'vault', 'vault_tagger.ipynb'); json.dump(nb, open(out, 'w')); print(out, os.path.getsize(out) // 1024, 'KB')

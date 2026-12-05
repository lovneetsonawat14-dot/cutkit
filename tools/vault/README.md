# Content labels for the vault (names lie, content doesn't)

`Horn 1.mp3` can be an Inception braam or a car horn. Names can't tell them apart; listening can.

1. Open `vault_tagger.ipynb` in Colab -> Runtime -> T4 GPU -> Run all. Approve the Drive sign-in.
2. The `# self-test` cell prints 8 files per kind with their content labels: eyeball them once.
3. Full run is resumable (chunks of 500 in `MyDrive/cutkit_vault/out`). If Colab disconnects, Run all again: done chunks are skipped.
4. The last cell packs `MyDrive/cutkit_vault/pack/` (labels + embeddings, every file < 9 MB).
5. Claude pulls the pack via the Drive connector and runs:
   `python -m cutkit.vault ingest-pack <dir>` -> `validate` (accuracy vs curated folders) -> search now ranks/filters by content.

What it measures:
- sfx/music: CLAP zero-shot family (incl. `not_sfx_carhorn`), dur, LUFS, peak time, attack, tail, spectral centroid, sub energy, bpm
- video overlays: CLIP family on mid frame, alpha, black-bg (screen-blend), green-screen, luma, portrait
- fonts: CLIP on a rendered specimen + width ratio / ink weight
- LUTs: applied to a test chart -> warmth, tint, sat, contrast, shadow/highlight cast, B&W, teal-orange

## How much to trust it (read this before using a content label)
- Content labels are zero-shot model guesses. They override a name label only above a **margin calibrated on curated pack folders**
  (BM PRODUCTORA Impacts/Swishes/Ambience/Build_Ups, SFX Collection Hits/Whooshes, notificaciones, light-leak/film/glitch/greenscreen folders...),
  chosen so trusted labels are >= 90% right on those folders. Below it they show as a hint: `whoosh(content?:impact)`.
- The truth folders are the clean, well-sorted packs. Messy folders may score lower than the calibration says - `validate` reports per folder.
- Fonts have no folder truth yet, so font families stay hints; their measured width/ink numbers are exact.
- LUT families come from measurement on a test chart, not a model. `.3dl` / `.look` files (122) are not parsed yet.
- `.rar` archives (33) can't be listed in Colab without extra tools; `.zip` can.
- sfx vs music is decided by content too: the catalogue put BM PRODUCTORA's SFX under "music library".

## First real run (2026-12-06) - what the outside check said
- Ran: sfx 3,624, music 3,024, LUTs 4,853, fonts 11,766, images 8,925, videos 500 of 14,360 (stopped there by choice).
- Zero-shot audio labels (CLAP vs text phrases): **35.5 % right** on 943 curated-folder files -> trusted for nothing. Kept only as hints.
- Replaced for audio by a classifier learned from curated folders (`cutkit/vault_learn.py`), scored leave-one-folder-out:
  - trusted: ambience 94 %, glitch 92 %, meme-pack sounds 93 %, music 92 % (held-out precision above each class threshold)
  - NOT trusted, names still win: hit 37 %, whoosh 33 %, riser 6 %, ui 46 % - packs disagree on hit vs whoosh (transition hits, whoosh-hits)
- Trusted now: 1,720 sfx + 1,476 music rows (BM PRODUCTORA ambience/glitch moved from "music" to sfx), 4,728 LUTs (measured).
- Horn: car/air/party horns that the name rule called "braam" now read `meme(name:braam)`. Inception Horns sits in a meme pack, so it
  reads meme too - find braams with `like <a good braam>` (nearest by sound), which returns suspense/braam-type sounds.
- Fonts, images, the 500 videos: no curated-folder truth yet -> labels are hints; measured numbers (width/ink, wh/alpha/luma) are exact.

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

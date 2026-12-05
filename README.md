# cutkit

A short-form editing craft library. An edit is not a noun here, it is a verb:
**hijack a distracted thumb in 1.2 s, build an unresolved question, trigger a rewatch or share.**
Every technique is code, indexed by the viewer job it does, and scored against real retention curves.

- `LIBRARY.md`: every technique by job (stop / hold / payoff / loop / floor), status and evidence. Generated from `techniques.yaml`.
- `cutkit/`: the engine (picture, transitions, captions, sound, render, QC, source intel).
- `jobs/`: real edits expressed as data on the engine. `jobs/dune_v2` reproduces the delivered Dune v2 (sound bit-identical; picture: see Parity).
- `evidence/posts/`: one sidecar per posted edit: which technique fires at which second + the 48 h retention curve.
- `tools/evidence.py`: joins sidecars to curves, scores each technique. `tools/library.py`: regenerates LIBRARY.md.

## Setup (any fresh session)
```
git clone <this repo> && cd cutkit
pip install --break-system-packages -r requirements.txt
python jobs/dune_v2/job.py SRC_DIR STEMS_DIR WORK_DIR all     # SRC_DIR: gp.mp4 crt.mp4 pct.mp4 ; STEMS_DIR: *_ins/*_voc.flac
```
Speech-to-text: `bash cutkit/asr/get_asr.sh` (from inside cutkit/asr) then `python cutkit/asr/asr_segments.py VIDEO`.

## The loop (how the library grows)
1. **Intake.** A pro reference (trailer, top edit). Break it down shot by shot: timecode, what changes, why the cut lands there,
   which sound layers sit under it, which viewer job it does. New techniques enter `techniques.yaml` as SPEC.
2. **Build.** Code it in `cutkit/`, render a 3 s demo beside the reference, iterate until it matches. SPEC -> BUILT/TESTED.
3. **Use.** Edits are `jobs/<name>/job.py`: an EDL (segments), a sound cue sheet, captions. Every post ships a sidecar in `evidence/posts/`.
4. **Measure.** 48 h after posting, add the retention curve (read off YouTube Studio) + stayed-to-watch. Run `tools/evidence.py`.
   A technique becomes PROVEN with >= 5 posts of evidence. Weak ones get a `fails:` note, not deletion.

## How an edit gets made

Step 0 - pick the lane (cutkit/lanes/), write `LANE`, any `OVERRIDES` with a one-line why, and have the job write
manifest.json (captions with font + ink, source_text, techniques). Ship only when `python -m cutkit.gate final.mp4 --manifest
manifest.json` passes: technical checks + intent (bleed, contrast, foreign text).
 (no form rules, defaults you break on purpose)
- **Story first.** One line: what question opens in the first 1.2 s, what keeps it open, what resolves it.
- **Beat ledger** while planning (private): per shot, which question it opens/closes, energy 1-5, link to previous
  (because / but / therefore / parallel / callback). Check: every shot has a job; a quiet beat sits before the payoff; nothing unintended stays open.
- **Finishing floor** on every cut: every cut has a reason and audio glue (L-cut, pre-lap, whoosh peak on the cut); no frame sits frozen
  (push, pan, ramp); captions from a preset; sound in four layers (ambience bed, transition cues, layered hits, a vacuum before the payoff); grade + grain.
- **Hard lines (not creative):** the campaign brief; nothing invented about real people; no text over faces, mouths or hands unless covering them is the point;
  a technically clean export (plays, has sound, no clipping, -14 LUFS / -1 dBTP).

## Self-review before anyone sees it (built from Daemon's past notes)
Render `qc.cut_strips` and `qc.sheet`, read `qc.energy` / `qc.dead_air`, then ask:
- Abrupt? Look at every cut strip: is there motion or sound carrying across it?
- Cheap? Captions from a preset, scrim only while text is up, nothing default-looking.
- Lifeless? Any shot frozen for > 1 s without push/pan/ramp? Is the energy curve flat?
- Anticipation? Is there a dip (vacuum / slow-mo / black) right before the biggest hit?
- Blurry? Soft sources upscaled or kept small; check at phone size.
- Cold viewer: does someone who never heard of this get WHO / WHAT / WHY in 2 s?
Every new note from Daemon becomes a line here, or a `fails:` entry in `techniques.yaml`. No note is given twice.

## Parity
`jobs/dune_v2` rebuilt on the library: the mix is bit-identical to the delivered v2 (sha-matched WAV, subtitles identical).
Picture: see `evidence/PARITY.md`.

## Assets
SFX (`cutkit/assets/sfx`, 48 kHz/24-bit, generated with earshot; prompts in `make_sfx.sh`), Cormorant (OFL), Anton + Playfair (OFL), GSAP.
Large/binary assets are committed by git from a session with repo access, not through the connector.

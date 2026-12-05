# Reference study, 2026-12-05: 14 clips, measured frame by frame

Taste set (Instagram): r02 Peter Parker, r04 Lovable ad, r05 Rocket, r08 abstract experimental, r09 Black Panther, r10 agent explainer,
r11 Spark product film, r12 Avengers, r13 framegasm Dune, r14 Dune Part 3. Clipping set (YouTube): r01 GTA, r03 Men edit, r06 Riverdale, r07 IShowSpeed.
Source MP4s are not in the repo. Derived data per clip is in `clips/<id>/`.

## Instruments (all re-runnable: `cutkit/study.py`, `tools/study/`)
| Signal | Method | Library |
|---|---|---|
| Cuts | motion-compensated frame difference (warp the previous frame by DIS optical flow, measure what's left) ∪ TransNetV2 | OpenCV DIS, transnetv2-pytorch |
| Camera motion | similarity fit (RANSAC) to DIS flow per frame → pan x/y, zoom, rotation; residual = subject motion | OpenCV |
| Blur | variance of Laplacian per frame; x/y gradient ratio for directional blur | OpenCV |
| Text | OCR boxes per frame (4 fps sweep; native fps in deep dives) → size, position, colour, word timing | RapidOCR (ONNX) |
| Loudness | integrated + 400 ms momentary (BS.1770) | pyloudnorm |
| Rhythm | onsets, beat track, sub-bass (<120 Hz) share | librosa |
| Stems | vocals / instrumental separation | audio-separator, UVR-MDX-NET-Inst_HQ_3 |
| Cut↔beat | ±1.5-frame hit rate vs 500 shuffled nulls, plus Rayleigh test on beat phase (catches consistent early/late cutting) | numpy |
| Easing | per-move progress curve fitted to a cubic-bezier, compared with standard curves | scipy |

**Cut detector validation (outside check).** On r09 every disagreement between our detector and TransNetV2 was checked by eye on the frames:
ground truth 33 cuts; ours found 32 with 0 false positives, TransNetV2 24 with 0 false positives (it misses motion-blurred action cuts).
The pipeline uses the union.

## Corpus table
| id | clip | cuts/s | median shot | cuts with blur | cuts with zoom | flashes | cut↔beat phase (Rayleigh) |
|---|---|---|---|---|---|---|---|
| r01 | GTA | 0.43 | 1.96 s | 44% | 11% | 0 | half-beat locked, p=0.003, −70 ms |
| r02 | Peter | 0.85 | 0.83 | 40% | 48% | 1 | not locked |
| r03 | Men edit | 1.11 | 0.35 | 92% | 95% | 4 | **half-beat locked, p<0.0001, −119 ms** |
| r04 | Lovable | 0.83 | 1.00 | 60% | 40% | 4 | not locked |
| r05 | Rocket | 0.90 | 0.83 | 52% | 45% | 10 | half-beat locked, p=0.008, −36 ms |
| r06 | Riverdale | 0.53 | 1.33 | 42% | 26% | 0 | not locked |
| r07 | IShowSpeed | 0.72 | 1.33 | 33% | 19% | 1 | not locked |
| r08 | Abstract | 1.38 | 0.33 | 15% | 76% | 39 | not locked |
| r09 | Black Panther | 0.86 | 0.70 | 12% | 33% | 2 | not locked |
| r10 | Agent explainer | 0.01 | one take | — | — | 0 | — |
| r11 | Spark film | 0.44 | 1.28 | 50% | 46% | 4 | not locked |
| r12 | Avengers | 0.97 | 0.77 | 56% | 44% | 7 | not locked (p=0.07) |
| r13 | framegasm Dune | 0.46 | 1.55 | 0% | 0% | 0 | not locked |
| r14 | Dune Pt3 | 1.78 | 0.35 | 51% | 49% | 3 | half-beat locked, p=0.018, −19 ms |

Loudness of Instagram downloads is −14.1 to −14.8 LUFS for every clip: the platform normalises, so IG downloads say nothing about the
editor's master. The two YouTube hype edits (r03, r07) sit at −7.3 LUFS with peaks at 0 dBFS.

## Findings
1. **Beat-locked cutting is a minority style, and it cuts early.** 4 of 13 lock to the (half-)beat grid. When they do, the cut lands
   19–119 ms (1–7 frames) *before* the beat, so the incoming shot's motion or the transition's peak lands on it.
2. **r03's zoom-through, measured (60 fps, 33 cuts).** Zoom speed per frame = ~0.7% drift + an exponential ramp (×1.48/frame) peaking
   at +6–9% on the last outgoing frame; the incoming side holds the peak one frame, then decays ×0.75/frame; about 1.3× of zoom per side over 0.2 s.
   Blur: sharpness falls to ~0.04× the clip median on the cut frame and recovers by +3. 24 zoom-in, 9 zoom-out.
3. **Music dropouts set up hits.** In r03/r05/r02 a dropout is followed by a cut or strong hit within 0.25 s in 89/83/80% of cases
   (chance 37/51/36%). The Lovable ad uses 18 full stops of 15–35 dB as punctuation between lines.
4. **Bass on cuts.** Black Panther carries +7.6 dB more sub-bass on its cuts than elsewhere; r01 +3.8, r07 +3.2.
5. **Kinetic captions (r09).** Words arrive one at a time within ±60 ms of the vocal onset (7 of 9; median |offset| ≈ 1 frame),
   sometimes a frame early. Size carries emphasis: main words 16–17% of frame height, connectives 8–9%, the emphasis word ~18% in a second style.
   The emphasis word types on over 8 frames. The whole block is **motion-tracked**: its movement correlates r=0.78–0.96 with the camera and
   moves ~2× the average background shift, i.e. pinned to the foreground subject.
6. **Motion-design easing (r11).** 22 complete moves: symmetric speed peak, median 0.64 s, cubic-bezier ≈ (0.70, 0.18, 0.35, 0.92):
   a heavier ease than After Effects' default easy-ease. 32% of its moves are cut while still accelerating (momentum across cuts).

## Recreation test: zoom-through (the outside check)
Method: fit the zoom model on 12 of r03's clean cuts (no other cut inside ±14 frames); for each of the other 11, rebuild the transition
with `cutkit.transitions.zoom_through` from two stills of the reference (outgoing −13, incoming +3), then measure our render with the
same extractor and compare frame by frame. See `zoom_test/zoom_curves.png` and `zoom_test/zoom_sbs_strip.jpg` (reference row above ours).

| Check | Result |
|---|---|
| Zoom-speed curve on frames where flow is measurable (−12…−2, +3…+11) | r = 0.87 median over 11 held-out cuts (0.91 without the blur pulse) |
| Blur depth on the cut frame | median −1.1 vs −1.15 log10 sharpness: matches |
| Blur over the 4 cut frames | mean abs log error 0.96 (~2.6×): blur starts about 1 frame early |
| Visual side-by-side | same motion and blur placement; our framing ends ~1.3× tighter (open item) |

Status: `zoom-through` → TESTED for the motion curve. Not yet matched: blur onset timing, absolute framing.
What this cannot show: whether the transition helps retention. That needs posts and their curves (`evidence/`).

## Not done in this pass
- 4-stem separation (drums/bass/other/vocals, e.g. Demucs htdemucs_ft) to separate SFX from music; the 2-stem model puts most edits'
  song vocals and dialogue in the same stem.
- Native-fps typography tracking beyond r09's 5.6 s window; caption font identification.
- Recreation tests for the caption, dropout and bass-on-cut techniques (audio-waveform comparison).

## Lanes
The 14 refs are four lanes, not one bucket - see LANES.md and cutkit/lanes/. Measurements above are per clip; defaults for a job come from its lane.

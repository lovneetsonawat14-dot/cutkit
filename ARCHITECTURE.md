# Renderer architecture check (2026-12-05)

Question: can the current stack (Python/numpy/OpenCV + PIL, GSAP/Playwright for HTML text) produce the four techniques
measured in the reference study at a top-1% After Effects level, or does a heavier engine (Remotion, Blender, DaVinci
Resolve API) close a real visual gap?

**Verdict: no new engine.** Every technique below is reproduced and measured against the reference in our own stack.
The visible gaps that remain are not about the renderer. They need models (segmentation, phonetic alignment), and those
models plug into this stack.

| Technique | Where | Outside check | Result |
|---|---|---|---|
| r03 fitted zoom-through | `transitions.zoom_through` | held-out cuts in r03, per-frame scale curve | zoom r = 0.87 on 11 held-out cuts; blur onset 1 frame early, framing ~1.3x tighter (open) |
| r09 tracked syllable captions | `align.align_v2` + `kinetic.Kinetic` | frame OCR of the pro's captions (36 onsets, 3 clips), OCR box heights, caption trajectory | timing 69 % within ±60 ms pooled, 82 % on sung r09, 61 % on held-out dialogue r12; sizes within 3-6 %; tracking corr(y) 0.997, 2-3 px RMS |
| heavy cubic-bezier ease | `picture.cubic_bezier`, `HEAVY_EASE` | the same curves rendered by Chrome's Web Animations engine | max difference 5e-7 on 4 curves (identical maths in Python and GSAP/CSS) |
| 0.25 s stem dropouts | `sound.Mixer.dropout` | r04 instrumental stem: 8 dropouts measured (0.12-0.34 s, median 18 dB, hard re-entry) | 30.0 dB for exactly 250 ms; edges add < 3 dB above 10 kHz (no clicks) |

Added in this pass because AE does it by default: layer **motion blur on text** (`Kinetic.draw(shutter=0.5)`,
sub-frame accumulation with an adaptive sample count, ≤ 1.5 px between samples).

## What each heavier engine would add, and why it is not installed

- **Remotion**: React compositions rendered in headless Chrome. That is the same engine as our GSAP/Playwright path
  (Chrome 158 runs here). It adds a nicer timeline API but no new pixels.
- **Blender**: a real 3D camera, depth of field, lit 3D text and a libmv camera solve. It closes a gap only for true
  3D-tracked text that sits in perspective on a surface (`tracked-3d-text`), which none of the four techniques needs.
  We install it the day a job needs that.
- **DaVinci Resolve API**: its scripting drives a running Resolve Studio instance (GUI app, GPU, licence). It cannot run
  headless in this sandbox, so it is not an option here. Its strengths (grading nodes, Fusion) are covered by `picture.grade`
  and our compositor at the level we ship.

## Real gaps, ranked by visible impact

1. **Subject segmentation** (text behind the subject, clean HUD removal, roto). Needs a matting model (rembg/U²-Net or SAM
   ONNX from GitHub releases), not a new renderer.
2. **Phonetic forced alignment for dialogue.** Energy onsets do not separate words in speech under music, so held-out
   r12 is only at ASR level (61 %). Fix: CTC forced alignment with an ONNX CTC model (sherpa-onnx NeMo CTC from GitHub
   releases).
3. **Planar/perspective tracking.** `SubjectTracker` is translation-only. A RANSAC similarity/homography fit on the same
   LK points gives Mocha-style scale and rotation follow. This is a small change in our own code.
4. **HUD removal at ship time.** `gate.static_overlay` already produces the mask; inpaint plus temporal fill
   (`tools/study/clean_plate.py`) can remove it. Thin HUD elements near the subject still need segmentation (gap 1).

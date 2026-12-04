# Kinetic stacked caption kit (the T BIRD style)

Stacked, glowing, 3D-tilted captions. Words pop in one by one, hero words are gold, filler words are small italic.
The whole thing is HTML + CSS + GSAP, rendered to transparent PNG frames with headless Chromium, then overlaid on the video with ffmpeg.

## See it
Double-click `demo.html` (Chrome). It loops `captions.sample.json` on a dark background.

## Files
- `captions.html`: the style. Edit this to change the look.
- `captions.sample.json`: minimal example. `captions.film_example.json`: the real T BIRD cut (19 groups).
- `render_captions.py`: renders PNG frames (one per video frame, transparent).
- `track_motion.py`: optional. Measures camera motion in the video so captions ride with it.
- `fonts/`, `lib/`: Anton, Playfair Display Italic, GSAP (all local, no internet needed).

## Caption JSON
```
{"fps": 23.976, "total": 558, "groups": [
  {"id": "g1", "t0": 0.5, "t1": 2.0,        // seconds the stack is on screen
   "ax": 0.5, "ay": 0.65,                    // anchor, 0-1 of frame width/height
   "ry": -15, "rz": -2,                      // 3D tilt (degrees) and roll
   "scale": 1.0, "final": false,             // final = holds to the last frame, no fade
   "align": "center",                        // or "right"
   "lines": [
     {"role": "small", "words": [{"text": "looking for a", "t": 0.5}]},   // italic serif
     {"role": "main",  "words": [{"text": "WE", "t": 0.9}, {"text": "COULD", "t": 1.1}]},  // white Anton
     {"role": "hero",  "words": [{"text": "MANSION", "t": 1.4}]}          // gold Anton
   ]}]}
```
`t` is when each word pops in (video time, seconds). Time them to the speech: take word timestamps from the transcript, then nudge each to the real speech onset (about 0.1 s before the ASR time).
Alternate `ry` between about -12 and +12 on consecutive groups so the stacks swing left and right.

## Render
```
pip install playwright numpy opencv-python scipy && playwright install chromium

# optional camera tracking (video must be the 9:16 base cut)
python3 track_motion.py base_916.mp4 base_meta.json track.json     # base_meta.json needs {"segments":[{"out_in":frame}, ...]} for cut frames

python3 render_captions.py captions.json track.json frames_out --frames all --workers 3
#   no tracking? use:  ... captions.json none frames_out

ffmpeg -i base_916.mp4 -framerate 23.976 -i frames_out/%04d.png -i audio.wav \
  -filter_complex "[0:v][1:v]overlay=format=auto:shortest=1,format=yuv420p[v]" -map "[v]" -map 2:a \
  -c:v libx264 -crf 17 -c:a aac -b:a 192k out.mp4
```
Set `-framerate` to the video's frame rate. Frame size is 1080x1920.

## Style knobs (all in captions.html)
- Sizes: `.line.small` 88 px, `.line.main` 134 px, `.line.hero` 182 px.
- Gold: `--gold1/2/3` at the top. Glow colour: `--glowg` (R,G,B).
- Glow strength: the `drop-shadow` stacks on `.line.* .w`; pop-in flash is the `--g` value in the word timeline (2.4 for big words, 1.8 for small).
- Pop-in: the `fromTo` on each word (scale, y, z, rotationX, blur, `back.out`).
- Depth: `.persp{perspective:900px}` (smaller number = stronger 3D). The slow sweep is the `rotationY -3 to 3` tween.
- Dark halo behind each stack: `.scrim` gradient (stronger opacity = easier to read on bright shots).
- Tracking strength: `K = 0.6` in `render_captions.py` (0 = fixed on screen, 1 = full lock).

## Placement tips learned on T BIRD
- Put stacks below the chin, on the chest/neck band (about 50-65% of frame height). Keep them above y = 1560 so platform UI doesn't cover them.
- One stack on screen at a time; end the stack on the cut when the next shot has a face where the stack sits.
- Caption every spoken line. Break lines into stacks of 2-3 lines; use the gold hero line for the word that carries the line.

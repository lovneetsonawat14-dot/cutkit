# Caption techniques in the 14 references (second pass, 2026-12-05, after Daemon's note)

Every row was checked on frames (refs/2026-12-05/captions/, sheets made from the OCR events). What it does for the viewer first.

| # | Technique | Where (clip, time) | What it does | How we build it |
|---|---|---|---|---|
| 1 | Text behind the subject | r05 "JEFF" 6.7 s (Rocket stands in front of the letters); r12 BLACK WIDOW wordmark 38.6 s, "hawkeye" 35.2 s (arm crosses the word); r13 green text behind the speaker 2.0 s | puts the word *in* the shot, so it reads as part of the world | cutkit/matte.py (rembg isnet / u2net_human_seg ONNX) -> bg, text, subject. Still test on Dune frames: captions/behind_subject_test.jpg |
| 2 | A wordmark per character | r12 Black Widow, Hulk, hawkeye logos + studio badge | each hero gets "their" title card - instant identity | per-character font/colour table in the job; use the client's own logo assets where given |
| 3 | Font and colour match the speaker | r12 Loki green, Hawkeye condensed sci-fi; r05 ROCKET red grunge; r02 LOVE red textured | the type is characterisation, not subtitles | font map (fonts Daemon is identifying) + texture fills |
| 4 | Two sizes inside one line | r05 "THE NAME'S" small white stack -> "ROCKET." huge red; r03 "IT'S not POWER" (bold / thin / italic red); r06 small line over big line; r09 measured | the eye reads only the big word; the small words are rhythm | kinetic.py roles (line/stack/hero) + per-word weight/italic |
| 5 | Text placed on the body, moving with it | r03 "MEN", "IT'S NOT POWER" on her shirt; r09 tracked (corr 0.997) | the word sticks to the person speaking | kinetic SubjectTracker; next: planar (scale/rotation) |
| 6 | 3D / perspective text in the world | r13 skewed distressed text on a tilted plane; r08 "FREE" drawn in light over the field; r11 cards in 3D space | depth: text becomes an object in the scene | homography warp of the text layer onto a tracked plane (OpenCV); Blender only for lit 3D text |
| 7 | Giant type cropped by the frame edge | r07 "THE YEAR" serif bleeding off the top; r04 "uld you" | scale = importance; feels like a title, not a subtitle | layout mode 'bleed' (ignore safe margins on purpose) |
| 8 | Neon glow, colour per line | r06 gradient + glow, wide extended caps; r07 yellow/green/red glow over the speaker | readable on any background, sets mood per line | glow = blurred colour copy under the text, additive |
| 9 | Scramble / decode reveal | r03 MONEY -> POWER -> LOVE; r06 partial letters resolving | makes a word change feel like a twist | per-letter random glyphs settling left -> right |
| 10 | Syllable / letter reveal synced to voice | r05 "ROC" -> "ROCKET." on the spoken word; r09 YIEL -> YIELDED | text lands *with* the sound, not before | align.align_v2 + kinetic syllable reveal (TESTED) |
| 11 | Persistent hook header | r06 white bar "SHE WOULD SURVIVE A HORROR MOVIE" all video; r10 "STEAL MY $10,000/MONTH..." | answers "what am I watching" for every late scroller | static title bar layer, top 8-12 % |
| 12 | Action narration as text | r06 "*SHE GRABS A BOWL AND FILLS IT WITH LIQUOR*" while she does it | narrates without a voice - but it describes what you SEE, so eye and text agree | asterisk lines timed to the action |
| 13 | Pills / highlight boxes | r10 white pill, two-colour words; r11 "The [problem]" box; r07 "SPEAKING INDONESIAN" + flag | explainer clarity, UI language | rounded-rect layer behind text |
| 14 | Colour isolation behind the type | r05 10.2 s: world goes grey, red ROCKET stays | one colour = the point | matte.isolate |
| 15 | Silhouette flash | r12 37.6 s: subject turns to a white matte for a frame | punctuation between heroes | matte -> fill white for 1-2 frames |
| 16 | Typewriter watermark with cursor | r03 "HANZY|" | branding that moves | per-letter type-on + blinking bar |
| 17 | Words around an object | r04 "glasses with [glasses] the wrong", "mocha maple mint almond soy milk" on uneven baselines | the sentence and the picture are one composition | kinetic layout with an exclusion box |

Not yet found: "negative" text (colour-inverted / difference blend over the video). Ask Daemon for the clip and time.

## Why Dune Cut #2 failed where these work
The text-heavy references either duplicate the audio (r09 lyrics, r05/r03 spoken lines, r01 dialogue subtitles) or describe the
action you are watching (r06). Cut #2 put new facts on screen with no voice, ~1.1 s each, so eye and text competed.
Rule: library entry narration-led-facts.

## Outside notes (Daemon, 2026-12-05) checked against frames and data
| Claim | Verdict | Evidence |
|---|---|---|
| "negative text": r04 "prescription?" | partly | 2.3-2.9 s: defocused type with RGB fringe over the blurred glasses' glow; I see blur + chromatic aberration, not a difference blend |
| r11 "everywhere" video-inside-text | confirmed | 5.7-6.4 s: letters filled with footage, a 3D sphere of images behind |
| r08 negative/thermal flashes | confirmed | invert frames 8.3, 8.5, 9.3, 11.0, 11.4 s; false-colour heat 12.6-14.1 s; CAD schematics 6.5, 6.7, 6.9, 9.5, 9.7 s |
| r03 fake-out + VCR rewind + feed card | confirmed | other footage 9.5-11.2, play/rewind icons 11.0-13.8, shrinks into a grey phone/feed frame 18.0-18.5, reaction 18.8-19.8, real edit 20.8 s |
| r13 match-cut into Doom's eyes | consistent by eye, not measured | blue eyes 14.5 -> mask eye slits 15.0 -> eye 16.5 s; also a scramble morph DUNE..DAY 6.5-7.8 s |
| r13 "punch through a screen on the throne" | not confirmed | 8.0-9.2 s throne hall, 9.5 s ornithopter on white; no screen punch-through seen at this sampling |
| r14 red duotone silhouettes | confirmed | 0.6-0.9, 1.1, 1.5-1.6, 3.2-3.4 s between orange-graded shots |
| r06 halftone + scanlines at the climax | confirmed | scanlines 52-58 s, halftone 54.2 and 56.6 s, white subject cutout 53.4-53.8 s, white flash 54.0 s |
| r01 B&W freeze "on every bass drop" | corrected | grey holds start at 5.22, 7.83, 13.05, 18.27 s = bar lines (2.61 s bars at 92 BPM), each ~1.3 s = 2 beats; only 1 of 4 is within 60 ms of a strong low hit |
| r02 swing-direction match on cuts | not supported by camera motion | same-direction cuts 45 % vs 36 % shuffled (p=0.26); subject-motion test still to do. Only r03 is significant (71 % vs 46 %, p=0.05) |
| r12 beat-synced card splits, r07 1-top/2-bottom split | confirmed | r12 2.5-3.9 and 6.0-6.4 s (rounded cards sliding in, white blank card flash); r07 10.5, 24.5, 42.0 s |
| r04 / r08 / r11 mixed media | confirmed | r04 paper cut-outs, real hand, wireframe boxes, Win95 errors; r08 schematics |
| type with RGB fringes + halation | confirmed (r07 serif title, r04) | now built: kinetic optics=True |
| "r = 0.91 held-out zoom" | corrected | held-out r = 0.87; 0.91 was the no-pulse variant on clean cuts only |

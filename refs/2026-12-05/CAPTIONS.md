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

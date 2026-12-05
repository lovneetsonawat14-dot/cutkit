# Lane map (2026-12-05)
Daemon caught Dune Cut #2 wearing r09's Black Panther type (white Archivo + pink letter-spaced Poppins) on desert sci-fi.
Cause: the study treated all 14 refs as one bucket, so the most-measured clip (r09) became the default look.
Fix: cutkit/lanes.yaml groups the refs into four lanes with their type, colour, motion and voice; every job declares
`LANE` and a `BORROW` list (technique, from lane, why) checked by cutkit.lanes.check. Breaking a lane is fine when the
reason is written down; drifting into one is not.

## Lanes (cutkit/lanes/<lane>.yaml)
Each file has `measured` (from the member footage: 7-colour palette by k-means in Lab at 1 fps; the glyph ink colours of
the on-screen text; cuts/s and loudness from corpus.json) and `authored` (type, contrast method, grade, motion, voice,
techniques, avoid). Regenerate the measured block with tools/study/lanes_measure.py.

| Lane | Members | Measured cuts/s | Type | Voice |
|---|---|---|---|---|
| prestige_scifi | r13, r14 + client CRT/PCT/accolades/gameplay | 0.46-1.78 | client title cards: Montserrat 500 tracked / 800 payoff; gold, spice brown, ice blue, night teal | narration / game VO |
| hype_music | r02, r05, r09, r12 | 0.85-0.97 | kinetic stacks, Archivo + letter-spaced Poppins hero, character colours | the song / the line |
| pop_culture_story | r01, r03, r06, r07 | 0.43-1.11 | glow lines, header bar, pills | dialogue + action lines |
| motion_explainer | r04, r08, r10, r11 | 0.01-1.38 | geometric sans, highlight boxes, video-in-text | VO |

## Overrides
A job declares `LANE` and `OVERRIDES = [dict(rule, value/text/t0-t1, why)]` (rules: ink, font, contrast, foreign_text,
technique, pacing) and `source_text` for footage text it shows on purpose. The intent gate (cutkit/intent.py) measures the
render and reports each break as FAIL (no reason) or OVERRIDDEN (with the reason printed next to it).

## Proof on Dune Cut #2 as shipped (manifest_shipped_v1.json, gate output work/gate_intent_v1)
- bleed: hero ink measured (232,85,129) - delta-E 59 from the nearest prestige ink; Archivo/Poppins are not lane fonts.
- contrast: hook 0.0-1.7 s at 1.4-2.3 : 1 (white/pink on bright sand); the climax captions 12.3-15.7 s at 1.3-1.8 : 1 (on
  the bright worm wall) - this second one nobody had flagged.
- foreign: SINGLEPLAYER, CREDITS, PATCH NOTES, "Singleplayer characters" at 9.7-10.0 s - raw menu leak.
- With a test manifest that declares the menu (source_text + why) and one deliberate pink accent (ink/font override + why),
  those items print as OVERRIDDEN with the reason; the contrast failures still FAIL (a style choice does not excuse
  unreadable text unless contrast itself is overridden).

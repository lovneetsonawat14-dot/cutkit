# Lane map (2026-12-05)
Daemon caught Dune Cut #2 wearing r09's Black Panther type (white Archivo + pink letter-spaced Poppins) on desert sci-fi.
Cause: the study treated all 14 refs as one bucket, so the most-measured clip (r09) became the default look.
Fix: cutkit/lanes.yaml groups the refs into four lanes with their type, colour, motion and voice; every job declares
`LANE` and a `BORROW` list (technique, from lane, why) checked by cutkit.lanes.check. Breaking a lane is fine when the
reason is written down; drifting into one is not.

| Lane | Refs | Dune campaign? |
|---|---|---|
| prestige-scifi | r13, r14 + the client's own trailers | yes - brief: "show big, movie-like moments" |
| hype-character | r02, r05, r09, r12 | borrow only with a reason (e.g. text behind a character) |
| pop-culture-narrative | r01, r03, r06, r07 | no |
| motion-explainer | r04, r08, r10, r11 | no |

Dune lane type, measured from the client trailers (crt 134-138 s, pct 126-131 s): wide-tracked geometric caps
(~0.45 em), muted gold (190,182,139) on dark, cap 0.034 of the short side on the 16:9 master; payoff line heavy with tight
tracking ("OUT NOW"). Built as captions.TitleCard. Contrast comes from colour, not shadow (Daemon: "no harsh shadows, use contrasting colors"): TitleCard.place tries heights and the lane palette and keeps the best worst-case contrast - spice brown on bright sand (4.99:1), ice blue on the dark offline shot (5.15:1), ice blue on Leto (2.9:1 worst case, against his gold trim).
Comparison: captions/lane_compare.jpg (left of each pair: Cut #2 as shipped; right: lane look).

# cutkit library

Generated from `techniques.yaml` by `tools/library.py`. Do not edit by hand.

Status: SPEC (known, not coded) -> BUILT (coded, used in a delivered edit) -> TESTED (matched a pro reference) -> PROVEN (evidence from >= 5 posts).

Totals: BUILT 44, SPEC 22, TESTED 6 (of 72)

## Stop the thumb (first 1.2 s)

| id | technique | kind | status | how | fails when | evidence |
|---|---|---|---|---|---|---|
| `cold-open-stakes` | Open on the stakes, not the answer (in medias res) | editorial | BUILT | first shot = the highest-stakes *question* moment (Dune A1 worm breach); hold the resolution for the end | opening on the payoff itself (MISS_01 Thor spoiled it in a caption at 0:01 - 26K vs 1.02M) |  |
| `motion-frame-zero` | Frame 0 is already moving | editorial | BUILT | no fade-in, no static establishing frame; start mid-action (speed 1.35x on A1) | Mode 1 slow-burn scene edits, where a held still frame *is* the hook (Other Mommy) |  |
| `impact-open` | Impact on frame 0 (sub glide + boom + shake) | sound | BUILT | Mixer.sine_glide(58,30,1.8,.55) at 0 + sfx('boom', peak_at=.42) + seg shake=[(t,16,.28)] | quiet/emotional openings; repeating it more than twice per edit dulls it |  |
| `sound-leads-picture` | Sound leads picture by 2-6 frames | sound | BUILT | place the hit/whoosh with peak_at so its transient lands before the cut (Mixer.sfx peak_at) | dialogue cuts, where pre-lapped noise masks the first word |  |
| `headline-band` | Kicker + headline band naming WHO / WHAT | text | SPEC | black band, kicker line + headline auto-fit <= 1000 px (Kitsch K1 v2; code to port into captions.py) | cinematic edits where text on the first frame breaks the mood; never restate what the picture shows |  |
| `hook-variants` | 2-3 hook variants of the same edit | editorial | SPEC | same body, different first 1.2 s (shot / text / sound); post to different lanes or days; compare "viewed vs swiped" | campaigns forbidding repeated footage across posts - change the body too |  |
| `text-behind-subject` | Word behind the subject (occlusion matte) | text | BUILT | matte.subject_mask (rembg isnet-general-use / u2net_human_seg ONNX) -> matte.behind(frame, text_rgba, mask); cache masks per segment (~6 s/frame on CPU) | hair/smoke edges, fast motion blur (mask flicker - smooth over time); covering so many letters that the word stops reading |  |
| `perspective-text` | Text on a tracked plane in the scene | text | SPEC | track 4 points (LK + RANSAC homography) and warp the text layer onto them | planes that leave frame; low-texture surfaces |  |
| `duotone-silhouette` | Red duotone silhouette inserts | grade | BUILT | stylize.duotone_silhouette(frame, mask=matte.subject_mask(...)) - subject black, world red, 3-15 frames between graded shots | busy mattes |  |
| `video-in-text` | Footage inside the letters | text | SPEC | text alpha as a track matte for a second clip; heavy font, big | thin fonts (nothing to see inside) |  |

## Hold the question

| id | technique | kind | status | how | fails when | evidence |
|---|---|---|---|---|---|---|
| `speed-ramp-flow` | Speed ramp with optical-flow slow motion | picture | BUILT | seg speed=[(src_t, speed), ...] PCHIP-smoothed; <0.95x uses DIS flow interpolation (picture.sample) | flow warps on thin fast objects / large occlusions -> RIFE upgrade (rife-interp); keep ramps motivated by action |  |
| `rife-interp` | Neural frame interpolation (RIFE) for slow motion | picture | SPEC | Practical-RIFE (PyTorch, CPU OK at 1080p ~1-2 fps) replacing picture.flow_interp behind a flag | nothing structural; cost only |  |
| `motivated-pan` | Motivated pan inside the 9:16 crop | picture | BUILT | seg cx=[(src_t, frac), ...] (PCHIP); move only where the action moves | panning across static frames reads as fake camera |  |
| `push-in` | Slow push-in so no frame sits frozen | picture | BUILT | seg push=(1.0, 1.06..1.08) | shots that already have strong camera motion |  |
| `impact-shake` | Decaying impact shake + zoom bump | picture | BUILT | seg shake=[(src_t, amp_px, tau)] - 9.5/7.3 Hz, 3.5% zoom bump; or event ('shake', amp) | on every hit (Bentley lesson: 'don't overdo it'); only on physical impacts |  |
| `whip-tilt` | Whip tilt / whip pan transition | picture | BUILT | out='whip' / in_='whip' (vertical) or 'hwhip' (horizontal); 0.17 s each side; pair with whoosh peak on the cut | between shots with no shared direction of motion |  |
| `punch-cut` | Punch-in cut | picture | BUILT | in_='punch' (8% scale settling over 7 frames) + timpani/bass hit | wide-to-wide cuts (no subject to punch into) |  |
| `dip-white` | Dip through white / bloom | picture | BUILT | out='white' / in_='white'; suck in with a reverse cymbal ending on the white | dark, intimate scenes |  |
| `frost-dissolve` | Fogged-glass (noise-matte) dissolve | picture | BUILT | out='frost' (0.8 s) on outgoing, in_='frost' on incoming; matte from incoming first frame | anything not about temperature / glass / mist - it is a themed transition |  |
| `glitch-rgb` | Glitch slices + RGB split | picture | BUILT | event (t, 'glitch', 1.0) - 4 frames | prestige/cinematic tone; reads as cheap unless the content is digital |  |
| `zoom-through` | Zoom-through match transition | picture | TESTED | transitions.zoom_through(out_frames, in_frames, direction=+1/-1) - zoom speed = drift + exponential ramp (x1.48/frame) into the cut, x0.75/frame decay out, 1-frame hold at the peak, blur pulse on the cut frame; incoming starts at 100% and keeps pushing (no mirrored edges). Rates defined at 60 fps. | cuts closer than ~0.25 s apart (the ramps overlap); framing ends ~1.3x tighter than the reference (open item); blur onset ~1 frame early |  |
| `match-cut` | Shape / motion match cut | editorial | SPEC | find frames whose dominant shape/motion vector match (intel: edge-map + flow direction search), cut on the match | forced matches read as gimmick |  |
| `freeze-cutout` | Freeze-frame cutout pop | picture | SPEC | freeze 6-10 frames, SAM/MediaPipe matte the subject, scale 1.08 + white outline + drop shadow, desaturate bg | more than once per edit |  |
| `tracked-3d-text` | 3D camera-tracked captions | text | BUILT | kinetic_captions/track_motion.py (global motion) -> render_captions.py K=0.6 | measured in r09: caption motion follows the camera with r=0.78-0.96 and ~2x the average background shift (pinned to the foreground subject, not the frame) - our track_motion.py follows global motion only; add subject tracking |  |
| `object-callout` | Object-tracked callout / HUD tag | text | SPEC | track a point (CSRT/CoTracker), draw leader line + label that follows | callouts that state the obvious |  |
| `kinetic-stack` | Kinetic stacked 3D captions (gold hero word) | text | BUILT | kinetic_captions/ (HTML+GSAP -> PNG frames) + captions.overlay_png_frames | prestige/trailer tone |  |
| `beat-grid` | Lock the edit to the track's beat grid | editorial | BUILT | timeline.BeatGrid(bpm, track_drop, drop_beat); cut on bt(n); intel beats for the grid | only 4 of 13 refs lock cuts to the beat grid (Rayleigh p<0.02: r03, r05, r14, r01); the rest cut to story. When locked, cuts land EARLY: -19 to -119 ms (1-7 frames) before the beat - set a negative offset |  |
| `continuous-score` | One continuous score with automation, jump to the next hit | sound | BUILT | Mixer.music(path, src_a, t0, t1) segments that resume on the strongest hit; muffle/duck instead of new beds | when the track has no usable hits - pick another track |  |
| `reverse-suck` | Reverse-cymbal suck into a cut | sound | BUILT | sfx('revcym', t_cut - len, a=..., b=end, fo=.01) - ends exactly on the cut | more than 3 per edit |  |
| `muffle-slowmo` | Muffle the score in slow motion / underground | sound | BUILT | Mixer.muffle(env, 520) + gain env; heartbeat on top | dialogue-led moments |  |
| `narration-led-facts` | Story/fact edits ride a voiceover; on-screen text only echoes the key word | structure | SPEC | a narration track carries every fact; the screen shows the footage plus at most the one word the VO is stressing (kinetic hero), so the eye stays on the picture. Give each fact ~2.5-3.5 s (one VO sentence + one shot that proves it), not one fact per 1.1 s drum hit | text-only fact chains: the viewer has to choose between reading and watching and misses one; Dune Cut #2 at ~1.1 s per fact was too fast to register (by fact 1 the edit was on fact 3) |  |
| `hook-header` | Persistent hook header bar | text | SPEC | static title bar in the top 8-12 % stating the premise for the whole video | covering faces; headers longer than ~8 words |  |
| `character-wordmark` | Type that belongs to the character (font, colour, texture, wordmark) | text | SPEC | per-character font/colour/texture table in the job; client logo assets for title cards | too many styles in one edit without a system |  |
| `neon-glow-caption` | Neon glow captions, colour per line | text | SPEC | text + blurred colour copies underneath (additive), optional gradient fill; wide extended caps | glow over bright skies |  |
| `fake-out-meta-ui` | Fake-out with a rewind into a phone/feed frame | structure | SPEC | play a decoy edit, freeze, VCR rewind icons, shrink the frame into a feed/phone card, reaction insert, then the real edit | decoy longer than ~10 s loses people before the turn |  |
| `grey-snap-bars` | Grey holds on bar lines | grade | BUILT | stylize.grey_snap for 2 beats starting on a bar line (BeatGrid) | off-grid snaps read as mistakes |  |
| `card-split` | Beat-synced card splits | layout | SPEC | 3-4 rounded vertical cards slide in one per beat, white blank card flash, collapse to one | faces too small on 9:16 - use 2-3 cards |  |
| `mixed-media-inserts` | Analogue/digital inserts (paper cut-outs, schematics, OS popups) | structure | SPEC | short inserts of a different medium between hero shots | brands that need the footage to be the star (game campaigns) |  |
| `word-onset-captions` | Captions that land on the syllable (word-by-word, size = emphasis, rides the subject) | text | TESTED | align.align_v2 (Parakeet-TDT words + two-band vocal-stem onsets [voiced 80-3500 Hz, fricative 3.5-8 kHz] + monotonic DP) -> kinetic.Kinetic. Rules measured on r09: a lone I joins the next word and lands on THAT word; break on a 0.35 s gap / sentence end / 5 words; hold 0.5 s. Line 1 = first <=2 units, Archivo 900/64 white; words between line 1 and the hero stack small (half size) 0.096 s left of line 1; hero = last content word, Poppins Medium in an accent colour, letter-spaced so its right edge lands just past line 1 (one justified shape); pop 1.05->1.00 over 0.2 s; block tracked to the subject (Lucas-Kanade on a subject ROI, reset at cuts). | dialogue stems: timing only matches raw ASR there (held-out r12 61 % within +-60 ms); busy frames where text covers faces; >5-word lines |  |
| `type-on-reveal` | Syllable reveal for the hero word (YIEL -> YIELDED) | text | TESTED | kinetic.Kinetic draws the hero as the prefix up to the latest syllable that has started (align.syllables + the strongest onsets inside the word); a 1-syllable hero just pops | more than one per line |  |
| `cut-on-motion` | Cut while the move is still accelerating (momentum across the cut) | editorial | SPEC | end the outgoing shot inside a camera/element move at >=70% of its peak speed; start the incoming one already moving | dialogue beats; reads as nervous if every cut does it |  |
| `silence-punctuation` | Full music stops between lines (silence as punctuation) | sound | TESTED | Mixer.dropout(t, 0.25, depth_db=-30) - drop the music bus 30+ dB for 0.2-2 s between VO lines or before a reveal; the next line/hit enters on clean silence | music-led edits where the groove is the hook |  |

## Make the payoff land

| id | technique | kind | status | how | fails when | evidence |
|---|---|---|---|---|---|---|
| `whiteout` | Icy whiteout / flash into reveal | picture | BUILT | out='whiteout'/'flash', in_ same; flash recovery 0.55 s into a logo/title | overuse; one per edit |  |
| `radial-flash` | Radial flash on a beat | picture | BUILT | event (t, 'radial_flash', 1.0) - 4-frame envelope .35/1/.45/.12 | flashes on every beat (strobe fatigue, accessibility) |  |
| `vburst-drop` | Vertical zoom-burst on the beat drop | picture | BUILT | event (t, 'vburst', 1.0) on the drop frame | off-beat; non-music edits |  |
| `impact-zoomburst` | Radial zoom-burst + punch on a reveal hit | picture | BUILT | event (t, 'impact', 1.0) - 7-frame decay | more than ~2 per edit |  |
| `audio-vacuum` | Audio vacuum before the payoff | sound | BUILT | 0.3-0.5 s - music out, one small sound left (heartbeat / unsheath / breath), then the biggest hit | more than once per edit |  |
| `layered-hit` | Layered hit - sub (felt) + body (heard) + character (identity) | sound | BUILT | sine_glide + boom/bassdrum/timpani + roar/crack, each EQ'd to its band | stacking without EQ = mud; check in mono and on a phone speaker |  |
| `braam-title` | Braam on the title / logo | sound | BUILT | Mixer.braam() + tam-tam + crack + sub glide at the title frame | non-trailer genres |  |
| `ring-in-black` | Faint ring in the black after a hit | sound | BUILT | Mixer.tone(3150, 1.0) at -36 dB | when black is short (<0.4 s) |  |
| `callback` | Callback loop (early detail pays off at the end) | editorial | BUILT | plant a line/object in the first 3 s, return to it at the payoff (Bentley 'always wanted a Bentley' -> sprays his name) | plant that is not noticed - give it its own beat |  |
| `scramble-reveal` | Scramble/decode word change | text | SPEC | per-letter random glyphs settling left to right over ~0.3-0.5 s | on every word - keep for the twist word |  |
| `colour-isolation` | World goes grey, the point keeps its colour | grade | BUILT | matte.isolate(frame, mask) | subjects whose colour is the background colour |  |
| `silhouette-flash` | Subject as a white matte for 1-2 frames | transition | SPEC | matte -> fill white, 1-2 frames, on a hit | more than once per edit |  |
| `invert-flash` | Negative / thermal single-frame flashes | grade | BUILT | stylize.invert / stylize.thermal on 1-2 frames on a hit | photosensitivity - never strobe runs |  |
| `halftone-scanlines` | Halftone and scanline climax texture | grade | BUILT | stylize.halftone / stylize.scanlines over the climax 3-6 s | on the whole edit (cheap) |  |

## Trigger a rewatch or share

| id | technique | kind | status | how | fails when | evidence |
|---|---|---|---|---|---|---|
| `zero-dead-weight` | End on the payoff, nothing after the peak | editorial | BUILT | cut within ~0.5 s after the last resolution; logo only if the brief demands | brand-required end cards - make them short and loop-friendly |  |
| `seamless-loop` | Seamless loop (last frame flows into the first) | editorial | SPEC | end shot matches the opening shot's framing/motion; audio tail crossfades into the head; check with a 3x looped render | story edits with a clear ending |  |
| `cliffhanger-end` | End on an unresolved line | editorial | SPEC | last beat opens a new question ('Who's that for?' - Kitsch K2) | campaigns that need the product payoff on screen |  |

## Craft floor (invisible when present)

| id | technique | kind | status | how | fails when | evidence |
|---|---|---|---|---|---|---|
| `tracked-serif` | Wide-tracked serif captions, blur-in, tracking expansion | text | BUILT | captions.TrackedSerif (Cormorant SemiBold, warm/cool white, scrim only while up, drawn under flashes) | fast meme edits - use kinetic stacked captions |  |
| `l-cut-prelap` | L-cuts and pre-laps (sound never cuts with picture) | sound | BUILT | carry tails over cuts; start risers/reverse cymbals before the cut so they end on it | nothing; this is the main fix for 'abrupt cuts' |  |
| `grade-looks` | Grade looks - S-curve, split tint, halation, vignette | picture | BUILT | picture.grade(look='warm'/'cold'/'neutral') | brand footage with locked colour |  |
| `film-grain` | Mid-tone weighted film grain | picture | BUILT | picture.Grain (applied last) | very soft sources - grain on blur reads dirty |  |
| `ambience-bed` | Ambience bed under everything (-30 dB) | sound | BUILT | loop a low-passed bed into the amb bus; envelope it by act | nothing; silence sounds like a dropout |  |
| `vo-duck` | Isolated VO with music ducking | sound | BUILT | Mixer.vo(stem, a, b, t, text, tone, duck=-6..-9) - also writes the subtitle timing | n/a |  |
| `upscale-soft-sources` | Upscale soft sources before reframing | picture | SPEC | Real-ESRGAN x2 on 720p sources before the 9:16 crop (Bentley 'blurry shots') | faces can get waxy - check at phone size |  |
| `stems-demucs` | Cleaner stem separation (Demucs htdemucs_ft) | sound | SPEC | separate VO/music/effects from trailers before cutting; compare against UVR MDX stems | cost only |  |
| `qc-cut-strips` | Cut strips - 5 frames around every cut | qc | BUILT | qc.cut_strips(tl, video) - review every transition before delivery | n/a |  |
| `ship-gate` | Ship gate - PASS/FAIL on the exact upload file | qc | TESTED | python -m cutkit.gate final.mp4 --allow-black ... --ignore <caption regions>: format, loudness -14+-1 / TP<=-1, black >0.2 s, freeze >0.4 s, silence >0.35 s, static burned-in overlay per shot (HUD/watermark), hook, OCR in platform UI zones; writes contact.jpg, cuts.jpg, overlay.png, gate.json | intentional holds/blacks must be declared or they fail |  |
| `qc-energy` | Energy / loudness / dead-air check | qc | BUILT | qc.energy, qc.loudness, qc.dead_air - vacuum and black must dip, hits must stand out, no accidental silence | n/a |  |
| `type-optics` | Type that sits in the film (chromatic fringe + halation) | text | BUILT | kinetic.Kinetic(optics=True) - R/B edge offset 0.12 % of the short side + warm bloom of the type (0.35) | on tiny text it smears; switch off for UI pills |  |
| `heavy-ease-moves` | Designed moves with a heavy ease-in-out | picture | TESTED | picture.HEAVY_EASE = cubic_bezier(0.70, 0.18, 0.35, 0.92) (~65-70% influence both keyframes), symmetric speed peak, ~0.64 s per move - heavier than AE default easy-ease (0.33, 0, 0.67, 1) | footage camera moves (those are the camera's own motion, linear) |  |

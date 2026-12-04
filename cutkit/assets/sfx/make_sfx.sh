#!/usr/bin/env bash
# How sfx/*.wav were made: earshot (github.com/Leonxlnx/earshot) text -> SFX, then renamed.
# Sub hits, sub drops, braam, sand trickle and the ring tone are synthesized inside audio_v2.py.
set -e; mkdir -p sfx; cd sfx
mk(){ earshot make "$1" -o "$2.wav"; }
mk "lion roaring, a deep loud roar" roar            # pitched -7..-14 st in the mix = worm voice
mk "a heavy low boom" boom
mk "a huge explosion far away" explo
mk "a long low roll of distant thunder" thunder     # low-passed = ground rumble
mk "a deep low whoosh, a large heavy swell of air" whoosh_low
mk "a heavy deep whoosh of something large passing" whoosh_heavy
mk "a wide breathy whoosh of air" whoosh_air
mk "a crash cymbal played backwards, swelling up" revcym   # peak at 4.74 s
mk "a gong or cymbal scraped, a dark metallic swell" darkswell
mk "a large tam-tam struck" tamtam
mk "an orchestral bass drum struck hard" bassdrum
mk "a timpani struck once" timpani
mk "a heart beating up close" heart                # beats ~0.07/0.30, 1.00/1.25, 1.88/2.14
mk "a sharp gasp of surprise" gasp
mk "a block of ice cracking" icecrack
mk "a footstep in fresh snow" snowstep
mk "footsteps on gravel" gravel
mk "a bee buzzing close by" buzz                    # pitched -6 st = ornithopter wing buzz
mk "a bass drum roll growing from nothing to thunder" drumroll
mk "a rush of air or steam swelling and dying away" airswell
mk "a rocket launch, a long low roar of the engines" rocket
mk "heavy panting breathing while running" pant
mk "a howling winter blizzard wind" blizz

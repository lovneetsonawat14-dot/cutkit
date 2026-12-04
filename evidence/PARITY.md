# Parity: jobs/dune_v2 on cutkit vs the original Dune v2 scripts

Run 2026-12-04 in a cloud session, 2 CPU cores.

| Check | Result |
|---|---|
| Mix (mix.wav, 32.75 s, 48 kHz float) | bit-identical to the original audio_v2.py output (sha256 3d4a9a4333a5d513…) |
| Subtitle timings (subs.json) | identical |
| Original kit audio vs the delivered DuneAwakening_SandAndCold_v2.mp4 | correlation 1.0 after loudnorm |
| Picture: 12 segment caches (retime, flow, reframe, shake, punch, band, grade) | 12/12 byte-identical |
| Picture: composed frames (captions, all 8 transition types, grain) | 981/981 identical (framemd5) |

Picture parity used stand-in sources (the delivered v2 cropped and looped to 1920x1080 at the source frame rates), because the
Wave 1 source MP4s were not in this session. Same inputs through both engines -> identical frames, so the engine is a faithful
refactor. A rebuild from the real sources will match the delivered v2 once they are supplied.

What parity proves: the library reproduces v2 exactly. What it does not prove: that v2 is good. That is what evidence/ is for.

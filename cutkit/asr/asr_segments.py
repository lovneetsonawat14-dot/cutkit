#!/usr/bin/env python3
"""asr_segments.py VIDEO [MODEL_DIR] -> speech segments with timestamps and text (sherpa-onnx whisper + silero VAD)."""
import json, os, subprocess, sys
import numpy as np
import sherpa_onnx

video = sys.argv[1]
mdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "asr", "sherpa-onnx-whisper-tiny.en")
vad_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "asr", "silero_vad.onnx")
name = os.path.basename(mdir).split("whisper-")[-1]
raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
x = np.frombuffer(raw, np.float32)

rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder=os.path.join(mdir, name + "-encoder.int8.onnx"), decoder=os.path.join(mdir, name + "-decoder.int8.onnx"),
    tokens=os.path.join(mdir, name + "-tokens.txt"), language="en", task="transcribe", num_threads=4)
cfg = sherpa_onnx.VadModelConfig()
cfg.silero_vad.model = vad_path
cfg.silero_vad.threshold = 0.3
cfg.silero_vad.min_silence_duration = 0.25
cfg.silero_vad.min_speech_duration = 0.2
cfg.silero_vad.max_speech_duration = 25
cfg.sample_rate = 16000
vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)

out = []


def drain():
    while not vad.empty():
        seg = vad.front
        s = rec.create_stream()
        s.accept_waveform(16000, np.array(seg.samples, np.float32))
        rec.decode_stream(s)
        t0 = seg.start / 16000
        out.append({"start": round(t0, 2), "end": round(t0 + len(seg.samples) / 16000, 2), "text": s.result.text.strip()})
        vad.pop()


win = 512
for i in range(0, len(x) - win, win):
    vad.accept_waveform(x[i:i + win])
    drain()
vad.flush()
drain()
for o in out:
    print(f"{o['start']:7.2f} - {o['end']:7.2f}  {o['text']}")

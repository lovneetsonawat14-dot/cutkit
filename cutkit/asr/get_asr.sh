#!/usr/bin/env bash
# get_asr.sh : local speech recognition for the sandbox (sherpa-onnx whisper + silero VAD).
# Run it inside the pipeline directory (the one with asr_segments.py). It creates ./asr/ .
# huggingface.co is unreachable from the sandbox; GitHub releases and pip work.
set -e
pip install --break-system-packages sherpa-onnx
mkdir -p asr && cd asr
BASE=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
for m in tiny.en base.en small.en; do
  if [ ! -d "sherpa-onnx-whisper-$m" ]; then
    curl -L -o "w-$m.tar.bz2" "$BASE/sherpa-onnx-whisper-$m.tar.bz2"
    tar xjf "w-$m.tar.bz2" && rm "w-$m.tar.bz2"
  fi
done
[ -f silero_vad.onnx ] || curl -L -o silero_vad.onnx "$BASE/silero_vad.onnx"   # 643,854 bytes
ls -la . sherpa-onnx-whisper-small.en

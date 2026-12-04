#!/usr/bin/env bash
# NVIDIA Parakeet-TDT 0.6B v2 (int8, sherpa-onnx export) for cutkit.align - ~480 MB, from the sherpa-onnx GitHub release
set -e
cd "$(dirname "$0")" && mkdir -p models && cd models
N=sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8
[ -d "$N" ] || { curl -L -o $N.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$N.tar.bz2 && tar xjf $N.tar.bz2 && rm $N.tar.bz2; }
pip install sherpa-onnx >/dev/null 2>&1 || pip install --break-system-packages sherpa-onnx
echo "ok: $(pwd)/$N"

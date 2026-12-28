#!/bin/sh
# Downloads everything whisper_basic.py needs into the current directory (about 1.6 GB)
set -e
HF=https://huggingface.co

# Weights (float16) and the token id -> text table
curl -fL -O $HF/openai/whisper-large-v3-turbo/resolve/main/model.safetensors
curl -fL -O $HF/openai/whisper-large-v3-turbo/resolve/main/vocab.json

# A 7 second sample recording, already 16 kHz mono 16-bit wav
curl -fL -O $HF/csukuangfj/sherpa-onnx-whisper-turbo/resolve/main/test_wavs/0.wav

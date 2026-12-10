#!/usr/bin/env bash
# Downloads the model weights that are too large to keep in git.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checkpoints

get() {  # get <url> <dest>
  if [ ! -s "$2" ]; then
    echo "Downloading $(basename "$2")..."
    curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
}

# Wav2Lip-GAN lip-sync weights (~416 MB)
get https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth checkpoints/wav2lip_gan.pth
# S3FD face detector (~86 MB), used once per avatar to find the face
get https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/s3fd-619a316812.pth \
    wav2lip/face_detection/detection/sfd/s3fd.pth
# MediaPipe face landmarker (~4 MB), used to find closed-mouth frames for the listening loop
get https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    checkpoints/face_landmarker.task

# Hugging Face models (OmniVoice TTS, Qwen2.5-7B-Instruct, Whisper) download into
# ~/.cache/huggingface on first start. Pre-fetch them so the first start is quick:
python3 - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["k2-fsa/OmniVoice", "Qwen/Qwen2.5-7B-Instruct", "openai/whisper-large-v3-turbo"]:
    print("Fetching", repo)
    snapshot_download(repo)
PY
echo "All models ready."

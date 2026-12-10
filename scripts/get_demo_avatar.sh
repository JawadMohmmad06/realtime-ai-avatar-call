#!/usr/bin/env bash
# Builds the default demo avatar from freely licensed media:
#   video: Mixkit stock clip #24086 "Young scientist looking at camera" (Mixkit free license)
#   voice: CMU ARCTIC "bdl" speaker (free to use, recorded for speech synthesis research)
# Replace my_video.mp4 / ref.wav / ref.txt with your own (with consent), or use the
# Avatars button in the app to upload one.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [ ! -s my_video.mp4 ]; then
  echo "Downloading demo face video..."
  curl -fL -A "Mozilla/5.0" -o "$TMP/clip.mp4" https://assets.mixkit.co/videos/24086/24086-720.mp4
  # Head-and-shoulders crop, 854x480, 25 fps, first 9 s (the steady part)
  ffmpeg -v error -y -ss 0.5 -i "$TMP/clip.mp4" -frames:v 225 \
    -vf "crop=960:540:120:0,scale=854:480:flags=lanczos,fps=25" -an \
    -c:v libx264 -pix_fmt yuv420p -crf 16 my_video.mp4
fi

if [ ! -s ref.wav ]; then
  echo "Downloading demo voice sample (CMU ARCTIC, ~80 MB archive)..."
  curl -fL -o "$TMP/bdl.tar.bz2" http://festvox.org/cmu_arctic/packed/cmu_us_bdl_arctic.tar.bz2
  tar -xjf "$TMP/bdl.tar.bz2" -C "$TMP" \
    cmu_us_bdl_arctic/wav/arctic_a0003.wav cmu_us_bdl_arctic/wav/arctic_a0004.wav cmu_us_bdl_arctic/wav/arctic_a0006.wav
  W="$TMP/cmu_us_bdl_arctic/wav"
  ffmpeg -v error -y -i "$W/arctic_a0003.wav" -i "$W/arctic_a0004.wav" -i "$W/arctic_a0006.wav" \
    -filter_complex "[0][1][2]concat=n=3:v=0:a=1,apad=pad_dur=0.2" -ar 24000 -ac 1 ref.wav
  printf "For the twentieth time that evening the two men shook hands. Lord, but I'm glad to see you again, Phil. God bless 'em, I hope I'll go on seeing them forever." > ref.txt
fi

if [ ! -s video_cache.pkl ]; then
  echo "Detecting the face in every frame (one time)..."
  python3 -u build_cache.py
fi
echo "Demo avatar ready."

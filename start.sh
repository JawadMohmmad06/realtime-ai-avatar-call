#!/usr/bin/env bash
# One-command start: models -> demo avatar -> server on port 8000.
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/4] Checking GPU..."
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only (too slow for real time)')"

echo "[2/4] Checking model weights..."
bash scripts/download_models.sh

echo "[3/4] Checking demo avatar..."
bash scripts/get_demo_avatar.sh

echo "[4/4] Starting server on http://0.0.0.0:${PORT:-8000} ..."
# After the first run every model is cached, so stay offline (avoids Hugging Face rate limits).
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} USE_HUB_KERNELS=0
exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port "${PORT:-8000}"

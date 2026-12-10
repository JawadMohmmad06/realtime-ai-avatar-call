import sys
import time
import torch

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / 'wav2lip'))
from models.wav2lip import Wav2Lip

def benchmark():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    model = Wav2Lip()
    ckpt_path = str(BASE_DIR / 'checkpoints' / 'wav2lip_gan.pth')
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    s = checkpoint['state_dict']
    new_s = {}
    for k, v in s.items():
        new_s[k.replace('module.', '')] = v
    model.load_state_dict(new_s)
    model = model.to(device).eval()
    print("Model loaded successfully!")

    # audio shape: (B, 1, 80, 16) - 16 time frames corresponds to ~0.2s of audio context centered at the frame
    # face shape: (B, 6, 96, 96) - 3 channels reference face, 3 channels masked face (lower half masked)
    dummy_audio = torch.randn(24, 1, 80, 16).to(device)
    dummy_face = torch.randn(24, 6, 96, 96).to(device)

    # Warmup
    with torch.no_grad():
        _ = model(dummy_audio, dummy_face)

    torch.cuda.synchronize()
    t0 = time.time()
    iters = 20
    with torch.no_grad():
        for _ in range(iters):
            out = model(dummy_audio, dummy_face)
    torch.cuda.synchronize()
    t1 = time.time()

    avg_time_per_batch = (t1 - t0) / iters
    total_frames = 24 * iters
    fps = total_frames / (t1 - t0)
    print(f"Batch size 24 (1 second of video): {avg_time_per_batch*1000:.2f} ms")
    print(f"Throughput: {fps:.1f} FPS (real-time is 24 FPS -> {fps/24:.1f}x real-time speed!)")
    print(f"Latency per single frame: {avg_time_per_batch / 24 * 1000:.2f} ms")
    print(f"Output shape: {out.shape}")

if __name__ == "__main__":
    benchmark()

import time
import torch
import soundfile as sf
from omnivoice import OmniVoice

print("Testing OmniVoice loading on cuda:0...")
t0 = time.time()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="cuda:0",
    dtype=torch.float16
)
print(f"OmniVoice loaded in {time.time()-t0:.2f}s!")

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ref_audio = str(BASE_DIR / "ref.wav")
with open(str(BASE_DIR / "ref.txt"), "r") as f:
    ref_text = f.read().strip()

test_text = "Hello! This is a live demonstration of real-time voice cloning and lip synchronization."
print(f"Synthesizing speech with voice cloning for: '{test_text}'")
t_gen0 = time.time()
audio = model.generate(
    text=test_text,
    ref_audio=ref_audio,
    ref_text=ref_text,
)
t_gen = time.time() - t_gen0
out_wav = str(BASE_DIR / "media" / "test_voice_clone.wav")
sf.write(out_wav, audio[0], 24000)
dur = len(audio[0]) / 24000.0
print(f"Generated {dur:.2f}s of audio in {t_gen:.2f}s! RTF: {t_gen/dur:.3f} ({dur/t_gen:.1f}x real-time)")
print(f"Saved to {out_wav}")

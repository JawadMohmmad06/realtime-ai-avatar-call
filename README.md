# Real-Time AI Avatar Video Call

Talk to a lip-synced video avatar in your browser. You type or say a question, a local
LLM writes the answer, a cloned voice speaks it, and the avatar's lips move with the
words. The first words arrive in about 2–3 seconds.

- **Ask AI mode**: the avatar answers your question out loud (typed or spoken).
- **Say exactly mode**: the avatar repeats the text you type.
- **Avatars**: upload a face video and an optional voice sample. One click builds
  everything and switches the call to the new avatar.
- **Listening state**: when not talking, the avatar loops a calm, closed-mouth stretch of
  its own video, found automatically.

Everything runs on one GPU. No paid APIs are needed.

## Demo video

▶️ **[Watch the demo (Google Drive)](https://drive.google.com/drive/folders/1u0TKtarMu5OUafGr9Y_gcbRXur5fTh5j?usp=sharing)**

The demo uses an avatar made with the consent of the person shown.

> **Use it responsibly.** Only create avatars of yourself or of people who have given you
> permission. Don't use this to impersonate real people, public figures included, or to
> make content meant to mislead. The app asks for this confirmation on every upload.

---

## Contents
1. [How it works (short version)](#how-it-works-short-version)
2. [Requirements](#requirements)
3. [Install and run](#install-and-run)
4. [Using the app](#using-the-app)
5. [Creating your own avatar](#creating-your-own-avatar)
6. [Configuration](#configuration)
7. [API](#api)
8. [Performance](#performance)
9. [Troubleshooting](#troubleshooting)
10. [Project layout](#project-layout)
11. [Credits and licenses](#credits-and-licenses)

A detailed technical write-up is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

---

## How it works (short version)

```mermaid
flowchart LR
    Q[Question<br/>typed or spoken] -->|spoken| W[Whisper<br/>speech to text]
    Q -->|typed| L
    W --> L[Qwen2.5-7B<br/>streams the answer]
    L -->|one sentence at a time| T[OmniVoice<br/>cloned voice]
    T --> S[Wav2Lip<br/>new mouth for each frame]
    S --> E[Blend + H.264 encode]
    E -->|clip URL streamed| B[Browser<br/>plays clips back to back]
```

1. The **LLM** (Qwen2.5-7B-Instruct) streams its answer. It is cut into sentences
   (the first one may end at a comma so speech starts sooner).
2. Each sentence goes to **OmniVoice**, which speaks it in the avatar's voice using a
   5–12 s reference recording.
3. **Wav2Lip** generates a new mouth for each video frame from the audio. Only the lower
   face is blended back into the original frames, with a soft edge.
4. The frames are piped straight into **ffmpeg**, and the server streams each finished
   clip's URL to the browser.
5. The browser plays clips back to back. While sentence 1 plays, sentences 2 and 3 are
   still being rendered. Between answers, the speech layer fades out over the
   **listening loop**.

Avatar preparation runs once per avatar: face detection on every frame, closed-mouth
detection, building the voice prompt and the listening loop. Talking needs no face
detection at all.

---

## Requirements

| | Minimum | Tested |
|---|---|---|
| GPU | NVIDIA, 24 GB VRAM (with LLM), 8 GB without | A40 48 GB (uses ~18 GB) |
| OS | Linux x86_64 | Ubuntu 22.04 |
| Python | 3.10–3.12 | 3.11 |
| PyTorch | 2.6+ with CUDA | 2.8.0 + cu128 |
| Disk | ~30 GB free (models) + ~0.5 GB per avatar | |
| System packages | `ffmpeg`, `libegl1` | |

A CPU-only machine will run, but far too slowly for a conversation.

---

## Install and run

### Option A: RunPod (or any cloud GPU)

1. Create a GPU pod (A40, A6000, RTX 4090 or similar) with the template
   `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`, 40 GB container disk,
   and **HTTP port 8000** exposed.
2. Open a terminal on the pod and run:

```bash
apt-get update && apt-get install -y ffmpeg libegl1 libgles2 libgl1
git clone https://github.com/JawadMohmmad06/realtime-ai-avatar-call.git
cd realtime-ai-avatar-call
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps mediapipe
./start.sh
```

3. Open `https://<pod-id>-8000.proxy.runpod.net`.

The first start downloads about 20 GB of models and the demo avatar, which takes 5–15
minutes. Later starts take about 1 minute.

### Option B: Your own Linux GPU machine

The commands are the same as above (use `sudo apt-get` if needed). Then open
<http://localhost:8000>.

### What `start.sh` does
1. Checks the GPU.
2. Runs `scripts/download_models.sh`, which fetches Wav2Lip-GAN, S3FD, the MediaPipe face
   landmarker, OmniVoice, Qwen2.5-7B-Instruct and Whisper (skipped if already present).
3. Runs `scripts/get_demo_avatar.sh`, which builds the default avatar from a free stock
   clip and a free voice corpus (skipped if `my_video.mp4` / `ref.wav` exist).
4. Starts the FastAPI server on port 8000 in Hugging Face offline mode, so restarts never
   hit download rate limits.

To keep it running after you close the terminal:

```bash
nohup ./start.sh > server.log 2>&1 &
```

---

## Using the app

| Control | What it does |
|---|---|
| **💬 Ask AI / 🗣️ Say exactly** (bottom bar) | Ask AI: the avatar answers your question. Say exactly: it repeats your text. |
| Text box + Enter | Sends the question (or the text to say). |
| 🎤 Mic button | Click, speak, click again. In Ask AI mode your question is transcribed with Whisper and answered. In Say exactly mode the avatar lip-syncs to your own voice. |
| Voice dropdown | The avatar's cloned voice (default), or a stock Microsoft Edge voice (needs internet). |
| Upload Audio | Lip-sync any `.wav` / `.mp3` / `.m4a` file. |
| **Conversation** panel | Chat history. Follow-up questions remember the last few turns. |
| **Avatars** (header) | Create, switch or delete avatars. |
| Diagnostics / Benchmark | Latency numbers and an original-vs-lip-synced comparison. |

The browser may ask for camera and microphone access. The camera is only shown as your
own small preview; nothing is sent to the server except mic recordings when you use the
mic button.

---

## Creating your own avatar

Click **Avatars** → fill in the form → **⚡ Create & use this avatar**.

| Field | Notes |
|---|---|
| Name | The LLM introduces itself with this name. |
| Face video (required) | 8–20 s, one person facing the camera, good light, head fairly still. **Include a few seconds where they're quiet with their mouth shut.** That stretch is found automatically and used as the listening loop. Longer videos are trimmed to 20 s. |
| Voice sample (optional) | 5–12 s of clear speech by the same person, no music. If left empty, the voice is taken from the video's own audio. |
| Transcript (optional) | What's said in the voice sample. If left empty, Whisper writes it. |
| Consent checkbox | Required. |

A progress bar shows each step: upload → preparing video → extracting voice →
transcribing → detecting the face in every frame → cloning the voice → finding a
closed-mouth moment → switching the call. It takes about 45–70 s on an A40. When it
finishes, the message says how the listening loop was made:

- **closed-mouth**: real frames where the mouth is shut (best).
- **silent-render**: the person talks through the whole video, so the loop is
  re-rendered with Wav2Lip on silence. It looks less natural, so upload a clip with a
  quiet moment.

Tips for good lip-sync:
- The face should be at least ~120 px wide after the video is scaled to 960 px on its
  longest side.
- A closed or neutral mouth in the source works much better than someone already talking.
- Avoid hands in front of the face and big head turns.

Avatars are stored on the server under `avatars/<id>/`. The active avatar is remembered
across restarts.

---

## Configuration

Set these as environment variables before `./start.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | HTTP port. |
| `TTS_STEPS` | `16` | OmniVoice diffusion steps. Lower is faster, higher may sound better (model default 32). |
| `LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Any Hugging Face chat model. Smaller models (e.g. `Qwen/Qwen2.5-3B-Instruct`) are faster and use less VRAM. |
| `LLM_MAX_TOKENS` | `220` | Maximum answer length. |
| `LLM_SYSTEM_PROMPT` | friendly spoken style | Personality and instructions for the avatar. |
| `ENABLE_LLM` | `1` | `0` turns off Ask AI mode and Whisper to save ~16 GB of VRAM. |
| `HF_HUB_OFFLINE` | `1` (in `start.sh`) | Set to `0` the first time if you change `LLM_MODEL`, so it can be downloaded. |

---

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/ask` | JSON `{question, history?, voice?}` | NDJSON stream: `question`, then one `clip` per sentence (`video_url`, `text`, `metrics`), then `done` |
| POST | `/api/ask_mic` | form: `audio_blob`, `history?`, `voice?` | Same stream; the question is transcribed first |
| POST | `/api/speak_text` | JSON `{text, voice?}` | `{video_url, metrics}` |
| POST | `/api/speak_audio` | form: `audio_file` | `{video_url, metrics}` |
| POST | `/api/speak_mic` | form: `audio_blob` | `{video_url, metrics}` |
| GET | `/api/avatars` | | `{active, avatars:[...]}` |
| POST | `/api/avatars` | form: `video`, `voice?`, `ref_text?`, `name?`, `consent=true` | `{job_id}` |
| GET | `/api/avatars/jobs/{job_id}` | | `{status, step, progress, error, avatar}` |
| POST | `/api/avatars/{id}/activate` | | switches the call |
| DELETE | `/api/avatars/{id}` | | deletes it (the default avatar can't be deleted) |
| GET | `/api/avatar/current` | | active avatar and its listening-loop URL |
| GET | `/api/status` | | GPU, VRAM, frame count |

Example:

```bash
curl -N -X POST http://localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does a rainbow form?"}'
```

---

## Performance

Measured on one NVIDIA A40 with the default avatar (854×480, 25 fps):

| What | Time |
|---|---|
| Ask AI, question → first words playing | **2.1–2.5 s** typed, ~3.5 s spoken |
| Later sentences | ready before the previous one finishes, so no gaps |
| Say exactly, 4.7 s sentence, end to end | **1.2 s** |
| Voice (OmniVoice, 16 steps, cached voice prompt) | ~0.6 s per sentence |
| Lip-sync + blend + encode | ~0.5–0.7 s per 5 s of speech |
| New avatar build | 45–70 s |
| Switching avatars | ~1 s |

Where the speed comes from:
- the voice reference is encoded once per avatar, and 16 instead of 32 diffusion steps;
- the face is detected once per avatar, never while talking;
- Wav2Lip runs in FP16 at one fixed batch size (no cuDNN re-tuning);
- frames are blended and piped into ffmpeg while it encodes;
- LLM, TTS and lip-sync run as a pipeline on separate worker threads;
- clips are preloaded as blobs in the browser so they switch instantly.

Details: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Disabling PyTorch because PyTorch >= 2.6 is required` | Install torch 2.8 (see Install). |
| `apply_chat_template requires jinja2>=3.1.6` | `pip install -U "jinja2>=3.1.6"` |
| `'UnixFileLock' object has no attribute '_context'`, model downloads only a few MB | `pip install -U "filelock>=3.20"`, then download again. |
| `429 Too Many Requests` from huggingface.co on start | Models are cached: start with `HF_HUB_OFFLINE=1` (the default in `start.sh`), or set `HF_TOKEN`. |
| `IncompleteSnapshotError` for whisper in offline mode | Run once online: `python3 -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-large-v3-turbo')"` |
| `libEGL.so.1: cannot open shared object file` | `apt-get install -y libegl1 libgles2 libgl1` |
| Mic questions say "Speech recognition is not loaded" | Whisper failed to load; see the two rows above, then restart. |
| First answer after building an avatar is slow | Fixed by the fixed batch size; if you changed `batch_size`, keep it constant. |
| Avatar build: "A face was found in only N of M frames" | Use a video with one clear, front-facing face. |
| No sound in the browser | Click anywhere on the page once; browsers block audio until you interact. |

Server log: `server.log` (or the terminal running `start.sh`).

---

## Project layout

```
app/
  server.py        FastAPI app: endpoints, GPU worker pools, streaming answer pipeline, avatar jobs
  lip_engine.py    Wav2Lip engine: avatar cache, FP16 inference, blending, ffmpeg pipe, idle loop
  llm.py           Local LLM (Qwen2.5-7B) with sentence-by-sentence streaming
  avatars.py       Avatar storage, upload handling, video/voice normalisation, build jobs
  mouth.py         MediaPipe lip-gap measurement for closed-mouth detection
static/            Web app (index.html, app.js, style.css)
wav2lip/           Wav2Lip model, audio features, S3FD face detector (third-party code)
build_cache.py     Face detection + smoothing for a video → cache file
scripts/
  download_models.sh   model weights
  get_demo_avatar.sh   free demo avatar (stock video + CMU ARCTIC voice)
start.sh           one-command setup + start
docs/HOW_IT_WORKS.md   technical write-up
```

Generated at runtime and not in git: `checkpoints/*`, `video_cache.pkl`, `my_video.mp4`,
`ref.wav`, `ref.txt`, `media/*`, `avatars/`.

---

## Credits and licenses

This repository contains glue code, a web app and modifications. The models and some
code come from other projects under their own licenses. Check them before any commercial
use.

| Component | Use | License |
|---|---|---|
| [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) (code in `wav2lip/` + weights) | lip-sync | **Non-commercial / research only** |
| [S3FD face detector](https://github.com/1adrianb/face-alignment) | face boxes | BSD-3-Clause |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | voice cloning TTS | see model card |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | answers | Apache-2.0 |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | speech to text | MIT |
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe) | mouth detection | Apache-2.0 |
| Demo video: [Mixkit #24086](https://mixkit.co/free-stock-video/young-scientist-looking-at-camera-24086/) | default avatar | Mixkit Free License |
| Demo voice: [CMU ARCTIC bdl](http://festvox.org/cmu_arctic/) | default voice | free, attribution |

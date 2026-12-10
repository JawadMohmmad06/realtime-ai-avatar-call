# How it works

This document explains what happens inside the app, why it's built this way, and the
problems that were solved along the way.

## 1. The big picture

A "video call" with the avatar is really a fast pipeline that turns text into short MP4
clips and plays them back to back:

```
question ─▶ LLM (streams text) ─▶ split into sentences
                                     │
              ┌──────────────────────┘ (for each sentence, overlapping)
              ▼
        TTS (cloned voice) ─▶ Wav2Lip (new mouth per frame) ─▶ blend ─▶ ffmpeg ─▶ clip.mp4
                                                                                   │
browser ◀── NDJSON event {"type":"clip","video_url":...} ◀───────────────────────┘
```

Three GPU models share one card and each runs on its own worker thread
(`TTS_POOL`, `LIP_POOL`, plus the LLM thread). Sentence 2 is therefore being spoken by
the TTS while sentence 1 is being lip-synced, while the LLM is still writing sentence 3.

## 2. Preparing an avatar (once)

An avatar is a source video, a voice reference and some cached data. Preparation happens
when you upload one (`app/avatars.py`, `_build_avatar` in `app/server.py`):

1. **Normalise the video**: 25 fps, longest side ≤ 960 px, max 20 s, audio removed.
2. **Voice reference**: from the uploaded voice file, or from the video's own audio.
   Converted to mono 24 kHz, leading silence trimmed, loudness normalised, max 12 s.
   Rejected if it's under 2.5 s or nearly silent.
3. **Transcript**: OmniVoice needs the exact words spoken in the reference. If you don't
   type them, Whisper large-v3-turbo transcribes the clip.
4. **Face cache** (`build_cache.py`): the S3FD detector finds the face in every frame.
   Boxes are padded 10 px at the bottom (for the chin) and smoothed over 5 frames so they
   don't jitter. Each face is cut out and resized to 96×96. The frames, boxes and crops
   are saved to `cache.pkl`. The build fails clearly if a face is found in fewer than 60%
   of frames. Frames without a detection reuse the nearest box.
5. **Voice prompt**: OmniVoice encodes the reference audio and text once
   (`create_voice_clone_prompt`) and reuses it for every sentence afterwards.
6. **Listening loop** (see section 5).
7. **Switch**: the engine swaps in the new frames and face tensors (about 1 s; the
   Wav2Lip model stays loaded), runs one warm-up batch, and the browser loads the new
   listening loop.

Because the face boxes are pre-computed, talking needs **zero** face detection. In the
original Wav2Lip code, detection is the slowest step by far (about 18 s for 300 frames).

## 3. Answering a question

`POST /api/ask` (`_answer_stream` in `app/server.py`):

1. **LLM** (`app/llm.py`): Qwen2.5-7B-Instruct in FP16 with a system prompt asking for
   short spoken answers (no markdown, lists or emojis). A `TextIteratorStreamer` yields
   tokens, and the text is cut at sentence ends (`. ! ?`). Fragments under 25 characters
   are merged so clips aren't too choppy. The **first** chunk may end at a comma once it
   has 30+ characters, which gets the avatar talking about 0.5 s sooner.
2. **TTS**: `OmniVoice.generate(text, voice_clone_prompt, num_step=16)` returns 24 kHz
   audio. The default of 32 diffusion steps took ~1.1 s per sentence; 16 steps take ~0.6 s.
3. **Lip-sync** (`app/lip_engine.py`, `generate_lip_sync`):
   - The audio is resampled to 16 kHz in memory and turned into an 80-band mel
     spectrogram. One 16-step mel window is cut for each video frame.
   - Wav2Lip gets, per frame, the mel window plus a 6-channel 96×96 face: the face with
     its lower half blacked out, and the full face as a reference. It returns a new 96×96
     face with a mouth that matches the sound.
   - It runs in FP16, all frames in batches of 128, always padded to exactly 128 (see
     section 6).
   - Each predicted face is resized to the face box and blended back with a soft mask:
     nothing above the nose, a ramp across the cheeks, full strength on the mouth and
     chin, and feathered sides. This avoids the visible square that plain Wav2Lip leaves.
   - Blended frames are written straight into an ffmpeg process (`libx264 ultrafast`,
     AAC audio) that's already running, so encoding overlaps blending.
   - **Frame continuity**: the next sentence starts on the source frame where the previous
     one ended, and the source is walked forward then backward (ping-pong), so a long
     answer never jump-cuts at the end of the source video.
4. **Streaming**: each finished clip is sent as one NDJSON line. The browser downloads
   it as a blob (so switching clips is instant), queues it, and plays the clips back to
   back.

Spoken questions (`/api/ask_mic`) are transcribed with Whisper first, then follow the
same path.

## 4. The browser

`static/app.js`:

- Two stacked `<video>` elements. The bottom one loops the silent **listening loop**
  forever and never restarts. The top **speech layer** plays answer clips with sound and
  fades in (0.22 s) when a clip starts and out when the answer ends. The fade hides the
  difference in head position between the two.
- Clip queue: clips are fetched as blobs as soon as their URL arrives. When one ends,
  the next starts immediately. If the next isn't ready yet, the last frame holds and the
  status shows "THINKING…".
- The chat history (last 8 turns) is sent with each question so follow-ups work.
- The Avatars window uploads with `XMLHttpRequest` (to show upload progress), then polls
  `/api/avatars/jobs/{id}` every second.

## 5. Choosing the listening loop automatically

The idle state should look like someone calmly listening: mouth shut and only slight
movement. Looping the whole source video makes the avatar look like it's talking when
it isn't.

`app/mouth.py` runs MediaPipe Face Landmarker on every frame and measures:

```
lip gap = |upper inner lip (13) − lower inner lip (14)| / mouth width (61 ↔ 291)
```

Measured values: closed lips < 0.03, normal speech 0.15–0.4. Below 0.05 counts as
closed.

`_choose_idle_window` in `app/lip_engine.py`:
1. A frame is **quiet** if the mouth is closed for ±0.125 s around it. This ignores the
   short closures between syllables during speech.
2. Find every run of quiet frames at least 1 s long.
3. Inside each run, choose the stillest window of up to 3 s: lowest frame-to-frame pixel
   change, least head drift, and start/end frames that look alike.
4. Score = window length − 4 × average lip gap. The highest score wins (mode
   **closed-mouth**).
5. If no run qualifies because the person talks through the whole video, take the
   stillest window and re-render it with Wav2Lip on silence (mode **silent-render**).
   Wav2Lip tends to copy the open mouth from the reference frames, so this fallback
   is weaker. That's why the upload form asks for a few quiet seconds.

The loop is written forward then backward, so it has no visible jump. When the speech
layer starts, it begins on the first frame of that same window.

Results are cached next to the face cache (`cache.pkl.mouth.npy`). The listening loop is
rebuilt automatically if the selection method changes.

## 6. Problems found and fixed

| Problem | Cause | Fix |
|---|---|---|
| `transformers` silently disabled PyTorch | needs torch ≥ 2.6, image had 2.4 | install torch 2.8 + cu128 |
| Hugging Face downloads stopped at a few MB | old `filelock` incompatible with new `huggingface_hub` | `filelock>=3.20` |
| Server start failed with HTTP 429 | `transformers` "hub kernels" lookup is rate-limited without a token | run with `HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=0` once models are cached |
| Whisper wouldn't load offline | snapshot missing README/.gitattributes counted as "incomplete" | download the full snapshot once |
| MediaPipe crashed on import | missing `libEGL.so.1` on headless servers | `apt-get install libegl1 libgles2 libgl1` |
| MediaPipe install broke OpenCV | its wheel depends on `opencv-contrib-python` | `pip install --no-deps mediapipe` |
| First answer after building an avatar took 13 s | the face detector sets `cudnn.benchmark = True` globally, so cuDNN re-tuned Wav2Lip for every new batch size | always run one fixed batch shape (pad to 128) and warm it up after switching |
| Avatar looked like it was talking while idle | the idle loop was the full source video | closed-mouth window selection (section 5) |
| Visible jump when the video looped | the source restarted from frame 0 | ping-pong through frames, and crossfade between the idle and speech layers |
| `librosa` mel error | librosa ≥ 0.10 made arguments keyword-only | `wav2lip/audio.py` passes `sr=`, `n_fft=` by keyword |

## 7. Limits

- Wav2Lip works at 96×96, so the mouth is softer than the rest of a sharp HD face.
  Bigger faces look blurrier. Around 120–200 px wide is the best range.
- Head movement while talking is whatever the source video does. The avatar doesn't
  gesture in response to the words.
- One build at a time, and requests share one GPU. This is a demo server, not a
  multi-tenant service.
- Wav2Lip's license is non-commercial.

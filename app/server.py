import os
import sys
import time
import uuid
import json
import glob
import asyncio
import tempfile
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import resample_poly
import cv2
import edge_tts
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import torch

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))
sys.path.append(str(BASE_DIR / 'app'))
from app.lip_engine import RealtimeLipSyncEngine

app = FastAPI(title="Real-Time AI Video Calling Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static and media directories
MEDIA_DIR = str(BASE_DIR / "media")
STATIC_DIR = str(BASE_DIR / "static")
os.makedirs(MEDIA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")

import soundfile as sf
from omnivoice import OmniVoice

# Lazy-loaded engines
_engine = None
_omnivoice_model = None
_voice_prompt = None
_llm = None

# One worker per GPU stage: requests queue up instead of fighting over the GPU,
# and different stages (LLM / TTS / lip-sync) still overlap with each other.
TTS_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
LIP_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lip")
ASR_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
TTS_STEPS = int(os.environ.get("TTS_STEPS", "16"))  # OmniVoice default is 32; 16 is ~2x faster
ENABLE_LLM = os.environ.get("ENABLE_LLM", "1") == "1"

from app.avatars import AvatarManager, public as avatar_public, normalise_video, extract_voice, _probe_duration, MAX_VOICE_SEC
AVATARS = AvatarManager(BASE_DIR, MEDIA_DIR)
_active_avatar = AVATARS.get(AVATARS.active_id())

def get_engine():
    global _engine
    if _engine is None:
        _engine = RealtimeLipSyncEngine.get_instance(cache_path=_active_avatar["cache"])
    return _engine

def get_omnivoice():
    global _omnivoice_model
    if _omnivoice_model is None:
        print("[Server] Loading OmniVoice zero-shot voice cloning model on cuda:0...")
        _omnivoice_model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="cuda:0",
            dtype=torch.float16
        )
        print("[Server] OmniVoice model loaded successfully!")
    return _omnivoice_model

def get_voice_prompt():
    """Encode ref.wav + ref.txt once and reuse it for every request."""
    global _voice_prompt
    if _voice_prompt is None:
        _voice_prompt = _make_voice_prompt(_active_avatar)
    return _voice_prompt

def _make_voice_prompt(avatar):
    with open(avatar["ref_txt"], "r") as f:
        ref_text = f.read().strip()
    return get_omnivoice().create_voice_clone_prompt(ref_audio=avatar["ref_wav"], ref_text=ref_text)

def get_llm():
    global _llm
    if _llm is None:
        from app.llm import LocalLLM
        _llm = LocalLLM.get_instance()
    return _llm

def synth_omnivoice(text):
    """Text -> 24 kHz float32 waveform with the cloned voice."""
    return get_omnivoice().generate(
        text=text, voice_clone_prompt=get_voice_prompt(), num_step=TTS_STEPS)[0]

def render_clip(wav24k, call_id, start_frame=None):
    """Write the audio and render the lip-synced MP4. Runs on LIP_POOL."""
    audio_path = os.path.join(MEDIA_DIR, f"tts_{call_id}.wav")
    video_path = os.path.join(MEDIA_DIR, f"call_{call_id}.mp4")
    sf.write(audio_path, wav24k, 24000)
    wav16k = resample_poly(wav24k, 2, 3).astype(np.float32)
    if start_frame is None:
        start_frame = get_engine().idle_start  # begin speaking from the listening pose
    metrics = get_engine().generate_lip_sync(audio_path, video_path, wav16k=wav16k, start_frame=start_frame)
    return metrics

def cleanup_media(max_age_sec=3600):
    now = time.time()
    for pat in ("call_*.mp4", "tts_*.wav", "tts_*.mp3", "mic_*", "upload_*"):
        for f in glob.glob(os.path.join(MEDIA_DIR, pat)):
            try:
                if now - os.path.getmtime(f) > max_age_sec:
                    os.remove(f)
            except OSError:
                pass

@app.on_event("startup")
async def startup_event():
    print("[Server] Initializing Realtime Lip Sync Engine & OmniVoice on startup...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(LIP_POOL, get_engine)
    # Make sure the listening loop matches the current closed-mouth selection.
    await loop.run_in_executor(None, _ensure_idle, _active_avatar)
    await loop.run_in_executor(TTS_POOL, get_omnivoice)
    await loop.run_in_executor(TTS_POOL, get_voice_prompt)
    await loop.run_in_executor(TTS_POOL, synth_omnivoice, "Warming up the voice.")
    if ENABLE_LLM:
        await loop.run_in_executor(None, get_llm)
        try:
            await loop.run_in_executor(ASR_POOL, get_omnivoice().load_asr_model)
        except Exception as e:
            print(f"[Server] Whisper ASR unavailable, spoken questions disabled: {e}")
    print("[Server] All AI models ready to serve live video calls!")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>AI Video Calling Service Started</h1>")

@app.get("/api/status")
async def get_status():
    engine = get_engine()
    vram_alloc = torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**2) if torch.cuda.is_available() else 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    
    return {
        "status": "ready",
        "device": engine.device,
        "gpu_name": gpu_name,
        "vram_allocated_mb": round(vram_alloc, 1),
        "vram_total_mb": round(vram_total, 1),
        "cached_frames": engine.num_frames,
        "source_resolution": f"{engine.frame_w}x{engine.frame_h}",
        "video_fps": round(engine.fps, 2),
        "tts_model": "OmniVoice Zero-Shot Voice Clone (ref.wav & ref.txt)",
        "lip_model": "Wav2Lip-GAN (FP16 Tensor Cores)",
        "capabilities": ["OmniVoice Zero-Shot Cloning", "Audio-driven lip synthesis", "Microphone stream", "Zero face-detection runtime latency", "Feathered seamless blending"]
    }

@app.post("/api/speak_text")
async def speak_text(data: dict):
    """
    Synthesize speech using OmniVoice zero-shot cloning (with ref.wav & ref.txt) or Edge-TTS,
    then generate synchronized lip movements on the video.
    """
    text = data.get("text", "").strip()
    voice = data.get("voice", "omnivoice")
    if not text:
        return JSONResponse({"status": "error", "message": "Text cannot be empty"}, status_code=400)

    call_id = str(uuid.uuid4())[:8]
    video_path = os.path.join(MEDIA_DIR, f"call_{call_id}.mp4")

    t_tts_start = time.time()
    loop = asyncio.get_event_loop()

    # Use OmniVoice with ref.wav and ref.txt
    if voice in ["omnivoice", "default"] or voice.startswith("omnivoice"):
        wav = await loop.run_in_executor(TTS_POOL, synth_omnivoice, text)
        t_tts = time.time() - t_tts_start
        metrics = await loop.run_in_executor(LIP_POOL, render_clip, wav, call_id)
        metrics["t_tts_ms"] = round(t_tts * 1000.0, 2)
        metrics["t_end_to_end_ms"] = round((time.time() - t_tts_start) * 1000.0, 2)
        metrics["voice_used"] = "OmniVoice (Demo Voice Clone)"
        return {
            "status": "ok", "call_id": call_id,
            "video_url": f"/media/call_{call_id}.mp4", "audio_url": f"/media/tts_{call_id}.wav",
            "metrics": metrics, "text": text, "voice": metrics["voice_used"],
        }
    else:
        # Fallback to Edge-TTS
        audio_path = os.path.join(MEDIA_DIR, f"tts_{call_id}.mp3")
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(audio_path)
        t_tts = time.time() - t_tts_start
        voice_label = voice
        audio_url = f"/media/tts_{call_id}.mp3"

    engine = get_engine()
    metrics = await loop.run_in_executor(LIP_POOL, engine.generate_lip_sync, audio_path, video_path)
    metrics["t_tts_ms"] = round(t_tts * 1000.0, 2)
    metrics["t_end_to_end_ms"] = round((t_tts * 1000.0) + metrics["t_total_ms"], 2)
    metrics["voice_used"] = voice_label

    return {
        "status": "ok",
        "call_id": call_id,
        "video_url": f"/media/call_{call_id}.mp4",
        "audio_url": audio_url,
        "metrics": metrics,
        "text": text,
        "voice": voice_label
    }

# ---------------------------------------------------------------------------
# Ask the avatar: question -> LLM -> (per sentence) TTS -> lip-sync -> clip
# Streams NDJSON events so the browser can start playing the first sentence
# while the rest of the answer is still being written and rendered.
# ---------------------------------------------------------------------------
async def _answer_stream(question, history, voice, t_request):
    loop = asyncio.get_event_loop()
    cleanup_media()
    stop = threading.Event()
    sent_q = asyncio.Queue()
    audio_q = asyncio.Queue()
    req_id = str(uuid.uuid4())[:8]

    def _llm_thread():
        try:
            name = None if _active_avatar.get("builtin") else _active_avatar.get("name")
            for s in get_llm().stream_sentences(question, history, stop_event=stop, persona_name=name):
                if stop.is_set():
                    break
                loop.call_soon_threadsafe(sent_q.put_nowait, (s, time.time()))
        except Exception as e:  # surface LLM errors to the client
            loop.call_soon_threadsafe(sent_q.put_nowait, ("__error__", str(e)))
        finally:
            loop.call_soon_threadsafe(sent_q.put_nowait, None)

    async def _tts_stage():
        while True:
            item = await sent_q.get()
            if item is None or item[0] == "__error__":
                await audio_q.put(item)
                return
            sentence, t_llm = item
            t0 = time.time()
            if voice == "omnivoice" or voice.startswith("omnivoice"):
                wav = await loop.run_in_executor(TTS_POOL, synth_omnivoice, sentence)
            else:
                mp3 = os.path.join(MEDIA_DIR, f"tts_{req_id}_{t0:.3f}.mp3")
                await edge_tts.Communicate(sentence, voice).save(mp3)
                wav = await loop.run_in_executor(TTS_POOL, _decode_to_24k, mp3)
            await audio_q.put((sentence, wav, t_llm, time.time() - t0))

    threading.Thread(target=_llm_thread, daemon=True).start()
    tts_task = asyncio.create_task(_tts_stage())
    yield json.dumps({"type": "question", "text": question}) + "\n"

    frame_pos, idx, answer, first_ms = get_engine().idle_start, 0, [], None
    try:
        while True:
            item = await audio_q.get()
            if item is None:
                break
            if item[0] == "__error__":
                yield json.dumps({"type": "error", "message": item[1]}) + "\n"
                break
            sentence, wav, t_llm, t_tts = item
            clip_id = f"{req_id}_{idx}"
            metrics = await loop.run_in_executor(LIP_POOL, render_clip, wav, clip_id, frame_pos)
            frame_pos = metrics["end_frame"]
            metrics["t_tts_ms"] = round(t_tts * 1000.0, 2)
            metrics["t_llm_sentence_ms"] = round((t_llm - t_request) * 1000.0, 2)
            metrics["t_since_request_ms"] = round((time.time() - t_request) * 1000.0, 2)
            if first_ms is None:
                first_ms = metrics["t_since_request_ms"]
            metrics["t_first_clip_ms"] = first_ms
            answer.append(sentence)
            yield json.dumps({
                "type": "clip", "index": idx, "text": sentence,
                "video_url": f"/media/call_{clip_id}.mp4", "metrics": metrics,
            }) + "\n"
            idx += 1
        yield json.dumps({
            "type": "done", "answer": " ".join(answer), "clips": idx,
            "t_first_clip_ms": first_ms, "t_total_ms": round((time.time() - t_request) * 1000.0, 2),
        }) + "\n"
    finally:
        stop.set()
        tts_task.cancel()


def _decode_to_24k(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "24000", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


@app.post("/api/ask")
async def ask(data: dict):
    """Body: {"question": str, "history": [{"role","content"}...], "voice": "omnivoice"}"""
    t_request = time.time()
    question = (data.get("question") or "").strip()
    if not question:
        return JSONResponse({"status": "error", "message": "Question cannot be empty"}, status_code=400)
    if not ENABLE_LLM:
        return JSONResponse({"status": "error", "message": "LLM disabled (ENABLE_LLM=0)"}, status_code=503)
    return StreamingResponse(
        _answer_stream(question, data.get("history") or [], data.get("voice", "omnivoice"), t_request),
        media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/ask_mic")
async def ask_mic(audio_blob: UploadFile = File(...), history: str = Form("[]"), voice: str = Form("omnivoice")):
    """Spoken question: Whisper transcribes it, then the avatar answers like /api/ask."""
    t_request = time.time()
    raw = await audio_blob.read()
    loop = asyncio.get_event_loop()

    if getattr(get_omnivoice(), "_asr_pipe", None) is None:
        return JSONResponse({"status": "error", "message": "Speech recognition is not loaded yet. Type your question instead."}, status_code=503)

    def _transcribe():
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                             input=raw, stdout=subprocess.PIPE, check=True).stdout
        wav = np.frombuffer(out, dtype=np.float32).copy()
        return get_omnivoice().transcribe((wav, 16000)) if len(wav) > 1600 else ""

    question = (await loop.run_in_executor(ASR_POOL, _transcribe)).strip()
    if not question:
        return JSONResponse({"status": "error", "message": "Could not hear a question"}, status_code=400)
    try:
        hist = json.loads(history)
    except Exception:
        hist = []
    return StreamingResponse(_answer_stream(question, hist, voice, t_request),
                             media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# Custom avatars: upload -> one-click build -> switch the call to it
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = 300

def _activate(avatar):
    """Switch the live call to this avatar (runs the swaps on the GPU worker threads)."""
    global _active_avatar, _voice_prompt
    engine = get_engine()
    LIP_POOL.submit(engine.load_cache, avatar["cache"]).result()
    LIP_POOL.submit(engine.warmup).result()
    _ensure_idle(avatar)
    prompt = TTS_POOL.submit(_make_voice_prompt, avatar).result()
    _voice_prompt = prompt
    _active_avatar = avatar
    AVATARS.set_active(avatar["id"])


def _ensure_idle(avatar):
    """(Re)build the listening loop if it is missing or was made with a different method
    (e.g. avatars created before closed-mouth detection existed)."""
    engine = get_engine()
    if os.path.exists(avatar["idle"]) and avatar.get("idle_mode") == engine.idle_mode and not avatar.get("builtin"):
        return
    LIP_POOL.submit(engine.write_idle_video, avatar["idle"]).result()
    avatar["idle_mode"] = engine.idle_mode
    avatar["idle_seconds"] = round((engine.idle_end - engine.idle_start + 1) / engine.fps, 1)
    if not avatar.get("builtin"):
        meta = os.path.join(AVATARS.root, avatar["id"], "meta.json")
        if os.path.exists(meta):
            with open(meta, "w") as f:
                json.dump(avatar, f, indent=2)
    print(f"[Avatar {avatar['id']}] Listening loop rebuilt ({engine.idle_mode}, {avatar['idle_seconds']}s)")


def _build_avatar(job, avatar):
    def step(name, progress):
        job.update(step=name, progress=round(progress, 3))
        print(f"[Avatar {avatar['id']}] {name}")

    step("Preparing video", 0.05)
    normalise_video(avatar["raw_video"], avatar["video"])

    step("Extracting voice sample", 0.12)
    voice_src = avatar["raw_voice"] or avatar["raw_video"]
    extract_voice(voice_src, avatar["ref_wav"])

    text = avatar["ref_text_in"]
    if not text or _probe_duration(voice_src) > MAX_VOICE_SEC + 0.5:
        step("Transcribing voice sample", 0.18)
        omni = get_omnivoice()
        if getattr(omni, "_asr_pipe", None) is None:
            raise RuntimeError("Speech recognition is not loaded, so please type what is said in the voice sample.")
        text = ASR_POOL.submit(omni.transcribe, avatar["ref_wav"]).result().strip()
        if len(text) < 3:
            raise ValueError("No clear speech found in the voice sample.")
    with open(avatar["ref_txt"], "w") as f:
        f.write(text)

    step("Detecting the face in every frame", 0.22)
    import build_cache
    build_cache.build_cache(avatar["video"], avatar["cache"], force=True,
                            progress=lambda frac, msg: step(msg, 0.22 + 0.5 * frac))

    step("Cloning the voice", 0.76)
    prompt = TTS_POOL.submit(_make_voice_prompt, avatar).result()
    TTS_POOL.submit(lambda: get_omnivoice().generate(text="Hello, I am ready.", voice_clone_prompt=prompt, num_step=TTS_STEPS)).result()

    step("Finding a moment with the mouth shut for the listening loop", 0.84)
    _activate(avatar)


@app.post("/api/avatars")
async def create_avatar(video: UploadFile = File(...), voice: UploadFile = File(None),
                        ref_text: str = Form(""), name: str = Form(""), consent: str = Form("")):
    if consent.lower() not in ("true", "1", "yes", "on"):
        return JSONResponse({"status": "error", "message": "Please confirm you have the right to use this face and voice."}, status_code=400)
    tmp = os.path.join(AVATARS.root, "_uploads")  # not under /media, so never publicly served
    os.makedirs(tmp, exist_ok=True)

    async def _save(up):
        ext = os.path.splitext(up.filename or "")[1].lower()[:6] or ".bin"
        path = os.path.join(tmp, f"{uuid.uuid4().hex}{ext}")
        size = 0
        with open(path, "wb") as f:
            while chunk := await up.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB << 20:
                    f.close(); os.remove(path)
                    raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB.")
                f.write(chunk)
        return path

    try:
        vpath = await _save(video)
        apath = await _save(voice) if voice is not None and voice.filename else None
        job = AVATARS.start_job(name, vpath, apath, ref_text, _build_avatar)
    except (ValueError, RuntimeError) as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=409 if isinstance(e, RuntimeError) else 400)
    return {"status": "ok", "job_id": job["id"]}


@app.get("/api/avatars/jobs/{job_id}")
async def avatar_job(job_id: str):
    job = AVATARS.jobs.get(job_id)
    if not job:
        return JSONResponse({"status": "error", "message": "Unknown job"}, status_code=404)
    return {k: job.get(k) for k in ("id", "status", "step", "progress", "error", "avatar")}


@app.get("/api/avatars")
async def list_avatars():
    return {"active": _active_avatar["id"], "avatars": [avatar_public(a) for a in AVATARS.list()]}


@app.get("/api/avatar/current")
async def current_avatar():
    return avatar_public(_active_avatar)


@app.post("/api/avatars/{avatar_id}/activate")
async def activate_avatar(avatar_id: str):
    avatar = AVATARS.get(avatar_id)
    if not avatar or not (avatar.get("ready") or avatar.get("builtin")):
        return JSONResponse({"status": "error", "message": "Avatar not found"}, status_code=404)
    await asyncio.get_event_loop().run_in_executor(None, _activate, avatar)
    return {"status": "ok", "avatar": avatar_public(avatar)}


@app.delete("/api/avatars/{avatar_id}")
async def delete_avatar(avatar_id: str):
    try:
        was_active = _active_avatar["id"] == avatar_id
        AVATARS.delete(avatar_id)
        if was_active:
            await asyncio.get_event_loop().run_in_executor(None, _activate, AVATARS.default_avatar())
    except ValueError as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)
    return {"status": "ok", "active": avatar_public(_active_avatar)}


@app.post("/api/speak_audio")
async def speak_audio(audio_file: UploadFile = File(...)):
    """
    Generate synchronized lip movements from an uploaded audio file.
    """
    call_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(audio_file.filename)[1] or ".wav"
    audio_path = os.path.join(MEDIA_DIR, f"upload_{call_id}{ext}")
    video_path = os.path.join(MEDIA_DIR, f"call_{call_id}.mp4")

    with open(audio_path, "wb") as f:
        f.write(await audio_file.read())

    engine = get_engine()
    loop = asyncio.get_event_loop()
    metrics = await loop.run_in_executor(LIP_POOL, engine.generate_lip_sync, audio_path, video_path)
    metrics["t_end_to_end_ms"] = metrics["t_total_ms"]

    return {
        "status": "ok",
        "call_id": call_id,
        "video_url": f"/media/call_{call_id}.mp4",
        "audio_url": f"/media/upload_{call_id}{ext}",
        "metrics": metrics,
        "filename": audio_file.filename
    }

@app.post("/api/speak_mic")
async def speak_mic(audio_blob: UploadFile = File(...)):
    """
    Receive live microphone audio blob from browser and generate lip-synced video call response.
    """
    call_id = str(uuid.uuid4())[:8]
    raw_audio_path = os.path.join(MEDIA_DIR, f"mic_{call_id}.webm")
    converted_audio_path = os.path.join(MEDIA_DIR, f"mic_{call_id}.wav")
    video_path = os.path.join(MEDIA_DIR, f"call_{call_id}.mp4")

    with open(raw_audio_path, "wb") as f:
        f.write(await audio_blob.read())

    # Convert mic webm/ogg to 16kHz wav
    subprocess.run(
        ["ffmpeg", "-y", "-i", raw_audio_path, "-ar", "16000", "-ac", "1", converted_audio_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )

    engine = get_engine()
    loop = asyncio.get_event_loop()
    metrics = await loop.run_in_executor(LIP_POOL, engine.generate_lip_sync, converted_audio_path, video_path)
    metrics["t_end_to_end_ms"] = metrics["t_total_ms"]

    return {
        "status": "ok",
        "call_id": call_id,
        "video_url": f"/media/call_{call_id}.mp4",
        "metrics": metrics
    }

@app.get("/api/stream_idle")
async def stream_idle():
    """
    Continuous MJPEG live video stream of the person on call during idle state.
    Loops seamlessly at 24 FPS to maintain natural presence.
    """
    engine = get_engine()

    def frame_generator():
        frame_idx = 0
        interval = 1.0 / engine.fps
        while True:
            t0 = time.time()
            frame = engine.get_idle_frame(frame_idx)
            frame_idx = (frame_idx + 1) % engine.num_frames
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            elapsed = time.time() - t0
            sleep_time = max(0, interval - elapsed)
            time.sleep(sleep_time)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/api/benchmark")
async def run_benchmark():
    """
    Executes a formal 3-second audio lip-sync benchmark and returns latency telemetry.
    """
    sample_text = "Good morning. I am demonstrating real-time neural lip synchronization on our live video call."
    call_id = f"bench_{int(time.time())}"
    audio_path = os.path.join(MEDIA_DIR, f"{call_id}.mp3")
    video_path = os.path.join(MEDIA_DIR, f"{call_id}.mp4")

    communicate = edge_tts.Communicate(sample_text, "en-US-GuyNeural")
    t0 = time.time()
    await communicate.save(audio_path)
    t_tts = time.time() - t0

    engine = get_engine()
    loop = asyncio.get_event_loop()
    metrics = await loop.run_in_executor(LIP_POOL, engine.generate_lip_sync, audio_path, video_path)
    metrics["t_tts_ms"] = round(t_tts * 1000.0, 2)
    metrics["t_end_to_end_ms"] = round((t_tts * 1000.0) + metrics["t_total_ms"], 2)

    return {
        "status": "success",
        "benchmark_text": sample_text,
        "video_url": f"/media/{call_id}.mp4",
        "audio_url": f"/media/{call_id}.mp3",
        "telemetry": metrics
    }

@app.websocket("/ws/call")
async def websocket_call(websocket: WebSocket):
    """
    WebSocket channel for real-time telemetry, ping/pong, and interactive call status.
    """
    await websocket.accept()
    engine = get_engine()
    try:
        await websocket.send_json({
            "type": "welcome",
            "message": "Connected to Neural Video Call Server",
            "fps": engine.fps,
            "device": engine.device,
            "resolution": f"{engine.frame_w}x{engine.frame_h}"
        })
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")
            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "time": time.time()})
            elif msg_type == "status_request":
                await websocket.send_json({
                    "type": "status",
                    "timestamp": time.time(),
                    "fps": engine.fps,
                    "frames_cached": engine.num_frames
                })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS Error]: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

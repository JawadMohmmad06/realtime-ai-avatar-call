"""Custom avatars: upload a face video (+ optional voice sample) and build everything
the call needs (face cache, voice clone prompt, calm idle loop) in one background job."""
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid

import numpy as np
import soundfile as sf

MAX_VIDEO_SEC = 20       # longer uploads are trimmed; 8-20 s works well
MAX_VOICE_SEC = 12       # OmniVoice works best with a 3-15 s reference
MAX_SIDE = 960           # longest video side after normalising


class AvatarManager:
    def __init__(self, base_dir, media_dir):
        self.base_dir = str(base_dir)
        self.media_dir = media_dir
        self.root = os.path.join(self.base_dir, "avatars")
        os.makedirs(self.root, exist_ok=True)
        self.jobs = {}
        self.build_lock = threading.Lock()

    # ---------- registry ----------
    def default_avatar(self):
        return {
            "id": "default", "name": "Demo Avatar", "builtin": True,
            "cache": os.path.join(self.base_dir, "video_cache.pkl"),
            "ref_wav": os.path.join(self.base_dir, "ref.wav"),
            "ref_txt": os.path.join(self.base_dir, "ref.txt"),
            "idle": os.path.join(self.media_dir, "idle_silent.mp4"),
            "idle_url": "/media/idle_silent.mp4",
        }

    def _dir(self, avatar_id):
        return os.path.join(self.root, avatar_id)

    def get(self, avatar_id):
        if avatar_id in (None, "", "default"):
            return self.default_avatar()
        meta_path = os.path.join(self._dir(avatar_id), "meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path) as f:
            return json.load(f)

    def list(self):
        out = [self.default_avatar()]
        for d in sorted(os.listdir(self.root)):
            a = self.get(d) if os.path.isdir(self._dir(d)) and not d.startswith("_") else None
            if a and a.get("ready"):
                out.append(a)
        return out

    def active_id(self):
        p = os.path.join(self.root, "active.json")
        try:
            with open(p) as f:
                aid = json.load(f).get("id", "default")
            return aid if self.get(aid) else "default"
        except Exception:
            return "default"

    def set_active(self, avatar_id):
        with open(os.path.join(self.root, "active.json"), "w") as f:
            json.dump({"id": avatar_id}, f)

    def delete(self, avatar_id):
        if avatar_id in ("default", "") or not re.fullmatch(r"[a-z0-9]+", avatar_id or ""):
            raise ValueError("This avatar cannot be deleted.")
        shutil.rmtree(self._dir(avatar_id), ignore_errors=True)
        idle = os.path.join(self.media_dir, f"idle_{avatar_id}.mp4")
        if os.path.exists(idle):
            os.remove(idle)
        if self.active_id() == avatar_id:
            self.set_active("default")

    # ---------- build job ----------
    def start_job(self, name, video_path, voice_path, ref_text, worker):
        """worker(job, avatar) does the GPU steps; runs in its own thread."""
        if not self.build_lock.acquire(blocking=False):
            raise RuntimeError("Another avatar is being built. Please wait for it to finish.")
        avatar_id = uuid.uuid4().hex[:10]
        d = self._dir(avatar_id)
        os.makedirs(d, exist_ok=True)
        job = {"id": uuid.uuid4().hex[:10], "avatar_id": avatar_id, "status": "running",
               "step": "Uploading", "progress": 0.02, "error": None, "started": time.time()}
        self.jobs[job["id"]] = job
        avatar = {
            "id": avatar_id, "name": (name or "My Avatar").strip()[:40] or "My Avatar",
            "builtin": False, "ready": False, "created": time.time(),
            "raw_video": video_path, "raw_voice": voice_path, "ref_text_in": (ref_text or "").strip(),
            "cache": os.path.join(d, "cache.pkl"),
            "video": os.path.join(d, "source.mp4"),
            "ref_wav": os.path.join(d, "ref.wav"),
            "ref_txt": os.path.join(d, "ref.txt"),
            "idle": os.path.join(self.media_dir, f"idle_{avatar_id}.mp4"),
            "idle_url": f"/media/idle_{avatar_id}.mp4",
        }

        raw_files = [video_path, voice_path]

        def _run():
            try:
                worker(job, avatar)
                avatar["ready"] = True
                for k in ("raw_video", "raw_voice", "ref_text_in"):
                    avatar.pop(k, None)
                with open(os.path.join(d, "meta.json"), "w") as f:
                    json.dump(avatar, f, indent=2)
                job.update(status="done", step="Ready", progress=1.0, avatar=public(avatar))
            except Exception as e:
                print(f"[Avatar] Build failed: {e}")
                job.update(status="error", error=str(e))
                shutil.rmtree(d, ignore_errors=True)
            finally:
                for p in raw_files:
                    if p and os.path.exists(p):
                        os.remove(p)
                self.build_lock.release()

        threading.Thread(target=_run, daemon=True).start()
        return job


def public(avatar):
    """Fields safe to send to the browser."""
    url = avatar["idle_url"]
    try:
        url += f"?v={int(os.path.getmtime(avatar['idle']))}"
    except OSError:
        pass
    return {"id": avatar["id"], "name": avatar["name"], "builtin": avatar.get("builtin", False),
            "idle_url": url, "idle_mode": avatar.get("idle_mode"), "idle_seconds": avatar.get("idle_seconds")}


# ---------- media helpers (CPU) ----------
def _probe_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def _has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return bool(out.strip())


def normalise_video(src, dst):
    """25 fps, longest side <= MAX_SIDE, even dimensions, max MAX_VIDEO_SEC, no audio."""
    if _probe_duration(src) < 2.0:
        raise ValueError("The video is too short. Please upload at least 3 seconds (8-20 s is best).")
    vf = (f"scale='if(gt(iw,ih),min({MAX_SIDE},iw),-2)':'if(gt(iw,ih),-2,min({MAX_SIDE},ih))',"
          "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-t", str(MAX_VIDEO_SEC), "-vf", vf,
                        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                        "-pix_fmt", "yuv420p", dst], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst):
        raise ValueError("Could not read the video file. Try an MP4 or MOV.")


def extract_voice(src, dst):
    """Mono 24 kHz reference clip, leading silence trimmed, max MAX_VOICE_SEC."""
    if not _has_audio(src):
        raise ValueError("No audio found. Upload a voice sample, or a video where the person speaks.")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "24000",
                        "-af", "silenceremove=start_periods=1:start_threshold=-45dB,loudnorm=I=-20:TP=-2",
                        "-t", str(MAX_VOICE_SEC), dst], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst):
        raise ValueError("Could not read the voice sample.")
    wav, sr = sf.read(dst)
    if len(wav) < sr * 2.5:
        raise ValueError("The voice sample is too short. Please give at least 3 seconds of clear speech.")
    if float(np.sqrt(np.mean(np.square(wav)))) < 0.005:
        raise ValueError("The voice sample is almost silent.")
    return wav, sr

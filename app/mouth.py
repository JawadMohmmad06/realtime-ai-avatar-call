"""Per-frame mouth openness (inner-lip gap / mouth width) with MediaPipe Face Landmarker.
Used to find a stretch where the person's mouth stays shut, for the listening loop."""
import os

import cv2
import numpy as np

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
CLOSED_MAR = 0.05   # measured: closed lips < 0.03, normal speech ~0.15-0.4


def _ensure_model():
    if not os.path.exists(MODEL):
        import urllib.request
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)


def mouth_openness(frames, fps):
    """Returns float32 array (NaN where no face was found), or None if MediaPipe is unavailable."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        _ensure_model()
    except Exception as e:
        print(f"[Mouth] MediaPipe unavailable, falling back to motion-only idle selection: {e}")
        return None
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL),
                                        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    out = np.full(len(frames), np.nan, dtype=np.float32)
    lm = vision.FaceLandmarker.create_from_options(opts)
    try:
        step_ms = 1000.0 / max(fps, 1.0)
        for i, f in enumerate(frames):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(img, int(i * step_ms))
            if r.face_landmarks:
                p = r.face_landmarks[0]
                width = abs(p[291].x - p[61].x)
                if width > 1e-4:
                    out[i] = abs(p[14].y - p[13].y) / width
    finally:
        try:
            lm.close()
        except Exception:
            pass
    return out


def load_or_compute(cache_path, frames, fps):
    side = cache_path + ".mouth.npy"
    try:
        if os.path.exists(side) and os.path.getmtime(side) >= os.path.getmtime(cache_path):
            v = np.load(side)
            if len(v) == len(frames):
                return v
    except Exception:
        pass
    v = mouth_openness(frames, fps)
    if v is not None:
        try:
            np.save(side, v)
        except OSError:
            pass
    return v

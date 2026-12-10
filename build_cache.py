import os
import sys
import time
import pickle
import subprocess
import cv2
import numpy as np
import torch

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / 'wav2lip'))
import audio
from models.wav2lip import Wav2Lip
import face_detection

device = 'cuda' if torch.cuda.is_available() else 'cpu'
CACHE_PATH = str(BASE_DIR / 'video_cache.pkl')
VIDEO_PATH = str(BASE_DIR / 'my_video.mp4')

def build_cache(video_path=VIDEO_PATH, cache_path=CACHE_PATH, force=False, progress=None, min_face_ratio=0.6):
    """Detect + smooth face boxes once and save frames/crops to a cache file.
    progress: optional callback(fraction 0..1, message)."""
    if os.path.exists(cache_path) and not force:
        print(f"Loading existing cache from {cache_path}...")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    print(f"Extracting frames and detecting faces from {os.path.basename(video_path)}...")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    print(f"Read {len(frames)} frames at {fps} FPS.")
    if len(frames) < 10:
        raise ValueError("Could not read the video (fewer than 10 frames).")

    # Face detection with S3FD
    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=device)
    batch_size = 32
    raw_boxes = [None] * len(frames)
    found = 0
    for i in range(0, len(frames), batch_size):
        batch = np.array(frames[i:i+batch_size])
        preds = detector.get_detections_for_batch(batch)
        for j, rect in enumerate(preds):
            if rect is not None:
                raw_boxes[i + j] = rect
                found += 1
        if progress:
            progress(min(1.0, (i + batch_size) / len(frames)), "Detecting the face in every frame")
    if found < min_face_ratio * len(frames):
        raise ValueError(f"A face was found in only {found} of {len(frames)} frames. "
                         "Use a video where one face is clearly visible and facing the camera.")
    # Fill frames with no detection from the nearest frame that has one.
    last = next(r for r in raw_boxes if r is not None)
    for k in range(len(raw_boxes)):
        if raw_boxes[k] is None:
            raw_boxes[k] = last
        else:
            last = raw_boxes[k]
    del detector
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Apply padding pads: top=0, bottom=10, left=0, right=0
    pads = [0, 10, 0, 0]
    padded_boxes = []
    for rect, frame in zip(raw_boxes, frames):
        y1 = max(0, rect[1] - pads[0])
        y2 = min(frame.shape[0], rect[3] + pads[1])
        x1 = max(0, rect[0] - pads[2])
        x2 = min(frame.shape[1], rect[2] + pads[3])
        padded_boxes.append([x1, y1, x2, y2])

    padded_boxes = np.array(padded_boxes, dtype=float)
    # Temporal smoothing (window = 5)
    T = 5
    smooth_boxes = []
    for i in range(len(padded_boxes)):
        if i + T > len(padded_boxes):
            window = padded_boxes[len(padded_boxes) - T:]
        else:
            window = padded_boxes[i : i + T]
        smooth_boxes.append(np.mean(window, axis=0).astype(int))

    # Pre-extract face crops & coords
    face_crops_96 = []
    coords_list = []
    for frame, box in zip(frames, smooth_boxes):
        x1, y1, x2, y2 = box
        coords = (y1, y2, x1, x2)
        crop = frame[y1:y2, x1:x2]
        crop_96 = cv2.resize(crop, (96, 96))
        face_crops_96.append(crop_96)
        coords_list.append(coords)

    cache = {
        'fps': fps,
        'frames': frames,
        'face_crops_96': face_crops_96,
        'coords_list': coords_list,
        'frame_size': (frames[0].shape[1], frames[0].shape[0])
    }

    if progress:
        progress(1.0, "Saving the face data")
    print(f"Saving cache to {cache_path}...")
    with open(cache_path, 'wb') as f:
        pickle.dump(cache, f)
    print("Cache saved successfully!")
    return cache

if __name__ == '__main__':
    build_cache()

import os
import sys
import time
import pickle
import subprocess
import tempfile
import asyncio
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / 'wav2lip'))
import audio
from models.wav2lip import Wav2Lip
sys.path.append(str(BASE_DIR / 'app'))
import mouth as mouth_mod

class RealtimeLipSyncEngine:
    _instance = None

    @classmethod
    def get_instance(cls, **kwargs):
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    def __init__(self, cache_path=None, checkpoint_path=None, device=None):
        if cache_path is None:
            cache_path = str(BASE_DIR / 'video_cache.pkl')
        if checkpoint_path is None:
            checkpoint_path = str(BASE_DIR / 'checkpoints' / 'wav2lip_gan.pth')
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"[LipSyncEngine] Initializing on {self.device} with FP16 Tensor Cores...")
        t0 = time.time()
        
        self.load_cache(cache_path)

        # Create Feathering Alpha Mask for 96x96
        mask = np.zeros((96, 96, 1), dtype=np.float32)
        for y in range(96):
            for x in range(96):
                if y < 45:
                    w_y = 0.0
                elif y < 58:
                    w_y = (y - 45) / 13.0
                elif y > 90:
                    w_y = (95 - y) / 5.0
                else:
                    w_y = 1.0
                    
                margin_x = 10
                if x < margin_x:
                    w_x = x / margin_x
                elif x > 95 - margin_x:
                    w_x = (95 - x) / margin_x
                else:
                    w_x = 1.0
                    
                mask[y, x, 0] = w_y * w_x
                
        self.blend_mask = cv2.GaussianBlur(mask, (7, 7), 2.0)[:, :, None]
        self._mask_cache = {}
        
        # Load Model in FP16
        t_model = time.time()
        self.model = Wav2Lip().to(self.device).half()
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        s = checkpoint['state_dict']
        new_s = {}
        for k, v in s.items():
            new_s[k.replace('module.', '')] = v.half()
        self.model.load_state_dict(new_s)
        self.model.eval()
        print(f"[LipSyncEngine] Loaded Wav2Lip FP16 model in {time.time()-t_model:.2f}s")
        
        # Warmup GPU
        dummy_audio = torch.zeros(128, 1, 80, 16, device=self.device, dtype=torch.float16)
        dummy_faces = torch.zeros(128, 6, 96, 96, device=self.device, dtype=torch.float16)
        with torch.no_grad():
            for _ in range(2):
                _ = self.model(dummy_audio, dummy_faces)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print("[LipSyncEngine] Pipeline fully warmed up and ready for real-time inference!")

    def load_cache(self, cache_path):
        """Load (or hot-swap to) an avatar: frames, face boxes, GPU face tensors, idle window.
        The Wav2Lip model stays loaded, so switching avatars takes about a second."""
        t0 = time.time()
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        face_crops = np.array(cache['face_crops_96'])  # (N, 96, 96, 3)
        img_batch = face_crops.astype(np.float32) / 255.0
        img_masked = img_batch.copy()
        img_masked[:, 48:] = 0.0  # zero out lower half
        combined = np.concatenate((img_masked, img_batch), axis=3)  # (N, 96, 96, 6)
        faces = torch.from_numpy(np.transpose(combined, (0, 3, 1, 2))).to(self.device).half()

        # Swap everything at once so a render never sees a half-loaded avatar.
        self.cache_path = cache_path
        self.fps = float(cache['fps'])
        self.full_frames = cache['frames']
        self.coords_list = cache['coords_list']
        self.num_frames = len(self.full_frames)
        self.frame_w, self.frame_h = cache['frame_size']
        self.precomputed_faces = faces
        self._mask_cache = {}
        self.mouth = mouth_mod.load_or_compute(cache_path, self.full_frames, self.fps)
        self.idle_start, self.idle_end, self.idle_mode = self._choose_idle_window()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[LipSyncEngine] Loaded avatar {os.path.basename(os.path.dirname(cache_path)) or 'default'}: "
              f"{self.num_frames} frames ({self.frame_w}x{self.frame_h}) @ {self.fps:.2f} FPS, "
              f"idle loop {self.idle_start}-{self.idle_end} ({self.idle_mode}), in {time.time()-t0:.2f}s")

    def warmup(self, batch_size=128):
        """Run the fixed batch shape once so the first real clip is fast."""
        with torch.inference_mode():
            idx = torch.arange(batch_size, device=self.device) % self.num_frames
            self.model(torch.zeros(batch_size, 1, 80, 16, device=self.device, dtype=torch.float16),
                       self.precomputed_faces[idx])
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _choose_idle_window(self, max_sec=3.0, min_sec=1.0):
        """Listening loop = the calmest stretch where the mouth stays shut.
        Returns (start, end, mode); mode is 'closed-mouth' (real frames, mouth shut),
        'silent-render' (person talks throughout, so the loop is re-rendered with
        Wav2Lip on silence to close the mouth) or 'motion-only' (no landmarks)."""
        n = self.num_frames
        if self.mouth is None:
            s0, e0 = self._find_still_window()
            return s0, e0, "motion-only"
        mar = np.nan_to_num(self.mouth, nan=1.0)
        closed = mar < mouth_mod.CLOSED_MAR
        # A frame is "quiet" only if the mouth is shut for ~0.25 s around it
        # (ignores the brief closures between syllables while talking).
        k = max(1, int(round(self.fps * 0.125)))
        quiet = np.array([closed[max(0, i - k):i + k + 1].all() for i in range(n)])
        min_len = int(round(self.fps * min_sec))
        max_len = int(round(self.fps * max_sec))
        best = None
        i = 0
        while i < n:
            if not quiet[i]:
                i += 1
                continue
            j = i
            while j < n and quiet[j]:
                j += 1
            if j - i >= min_len:
                s0, e0 = self._find_still_window(start=i, end=j, max_len=max_len)
                score = (e0 - s0) / self.fps  # prefer longer closed stretches...
                score -= 4.0 * float(mar[s0:e0 + 1].mean())  # ...that are more firmly shut
                if best is None or score > best[0]:
                    best = (score, s0, e0)
            i = j
        if best:
            return best[1], best[2], "closed-mouth"
        s0, e0 = self._find_still_window()
        return s0, e0, "silent-render"

    def _find_still_window(self, seconds=2.5, start=0, end=None, max_len=None):
        """Pick the calmest stretch of the source video for the listening/idle loop:
        least frame-to-frame change, least head drift, and similar start/end frames
        so the back-and-forth loop is seamless."""
        n = self.num_frames
        end = n if end is None else end
        win = max(2, min(end - start, max_len or int(round(self.fps * seconds))))
        if win >= end - start:
            return start, end - 1
        small = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in self.full_frames]
        diff = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            diff[i] = np.abs(small[i] - small[i - 1]).mean()
        b = np.asarray(self.coords_list, dtype=np.float32)
        cx, cy = (b[:, 2] + b[:, 3]) / 2, (b[:, 0] + b[:, 1]) / 2
        best, best_s = None, 0
        for s0 in range(start, end - win + 1):
            e = s0 + win
            score = (diff[s0 + 1:e].mean()
                     + 0.05 * (np.ptp(cx[s0:e]) + np.ptp(cy[s0:e]))
                     + 0.5 * np.abs(small[s0] - small[e - 1]).mean())
            if best is None or score < best:
                best, best_s = score, s0
        return best_s, best_s + win - 1

    def idle_index(self, i):
        """Back-and-forth through the calm window (no jump at the loop point)."""
        a, z = self.idle_start, self.idle_end
        span = z - a
        if span <= 0:
            return a
        p = i % (2 * span)
        return a + (p if p <= span else 2 * span - p)

    def write_idle_video(self, path):
        """Silent listening loop, forward then back (seamless).
        closed-mouth / motion-only: the original frames (natural breathing, real closed mouth).
        silent-render: the person talks in every frame, so lip-sync the window to silence."""
        if self.idle_mode == "silent-render":
            return self._write_silent_idle(path)
        span = self.idle_end - self.idle_start
        h, w = self.frame_h, self.frame_w
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{w}x{h}', '-r', str(self.fps), '-i', '-', '-an',
               '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(2 * span):
            proc.stdin.write(self.full_frames[self.idle_index(i)].tobytes())
        proc.stdin.close()
        proc.wait()
        return path

    def _write_silent_idle(self, path):
        span = self.idle_end - self.idle_start + 1
        tmp_wav = tempfile.mktemp(suffix='.wav')
        tmp_mp4 = tempfile.mktemp(suffix='.mp4')
        try:
            # 0.04 s of extra silence so the mel windows cover every frame of the window
            n_samples = int(16000 * (span / self.fps + 0.04))
            import soundfile as sf
            sf.write(tmp_wav, np.zeros(n_samples, dtype=np.float32), 16000)
            saved = self._src_index
            self._src_index = lambda i: min(i, self.idle_end)  # walk the window forward only
            try:
                self.generate_lip_sync(tmp_wav, tmp_mp4, start_frame=self.idle_start)
            finally:
                self._src_index = saved
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp_mp4, '-filter_complex',
                            '[0:v]split[a][b];[b]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[r];[a][r]concat=n=2:v=1:a=0',
                            '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', path], check=True)
        finally:
            for f in (tmp_wav, tmp_mp4):
                if os.path.exists(f):
                    os.remove(f)
        return path

    def _src_index(self, i):
        """Ping-pong through the source frames so long speech never jump-cuts at the loop point."""
        n = self.num_frames
        if n < 2:
            return 0
        period = 2 * n - 2
        p = i % period
        return p if p < n else period - p

    def _mask_for(self, w, h):
        key = (w, h)
        m = self._mask_cache.get(key)
        if m is None:
            m = cv2.resize(self.blend_mask, (w, h))[:, :, None].astype(np.float32)
            self._mask_cache[key] = m
        return m

    def _mel_chunks(self, wav):
        mel = audio.melspectrogram(wav)
        if np.isnan(mel).any():
            mel = np.nan_to_num(mel)
        mel_step_size = 16
        mel_idx_multiplier = 80.0 / self.fps
        mel_chunks = []
        i = 0
        while True:
            start_idx = int(i * mel_idx_multiplier)
            if start_idx + mel_step_size > len(mel[0]):
                mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
                break
            mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
            i += 1
        return mel_chunks

    def process_audio_file(self, audio_path):
        """Converts any audio file to 16kHz mono PCM and extracts mel spectrogram."""
        t0 = time.time()
        temp_wav = tempfile.mktemp(suffix='.wav')
        try:
            cmd = ['ffmpeg', '-y', '-i', audio_path, '-ar', '16000', '-ac', '1', '-f', 'wav', temp_wav]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            wav = audio.load_wav(temp_wav, 16000)
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except Exception:
                    pass
        mel_chunks = self._mel_chunks(wav)
        return mel_chunks, len(wav) / 16000.0, time.time() - t0

    def generate_lip_sync(self, audio_path, output_video_path, batch_size=128, wav16k=None, start_frame=0):
        """
        Generates a lip-synchronized MP4 for the audio and returns a metrics dict.
        wav16k: optional 16 kHz mono float array (skips the ffmpeg decode step).
        start_frame: source-frame position to continue from (for back-to-back clips).
        """
        metrics = {}
        t_start = time.time()

        # 1. Audio -> mel windows
        if wav16k is not None:
            t0 = time.time()
            mel_chunks = self._mel_chunks(np.asarray(wav16k, dtype=np.float32))
            audio_duration, t_audio = len(wav16k) / 16000.0, time.time() - t0
        else:
            mel_chunks, audio_duration, t_audio = self.process_audio_file(audio_path)
        num_frames = len(mel_chunks)
        src_idx = [self._src_index(start_frame + i) for i in range(num_frames)]
        metrics['t_audio_ms'] = round(t_audio * 1000.0, 2)
        metrics['audio_duration_sec'] = round(audio_duration, 2)
        metrics['frame_count'] = num_frames
        metrics['end_frame'] = start_frame + num_frames

        # 2. Start the encoder now so encoding overlaps inference + blending
        h, w = self.frame_h, self.frame_w
        cmd = [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{w}x{h}', '-pix_fmt', 'bgr24', '-r', str(self.fps),
            '-i', '-',
            '-i', audio_path,
            '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency', '-crf', '23',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '96k',
            '-shortest', '-movflags', '+faststart',
            output_video_path
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 3. Wav2Lip FP16 inference (all frames, large batches)
        t_inf_start = time.time()
        mels = np.asarray(mel_chunks, dtype=np.float32).reshape(num_frames, 1, 80, 16)
        mel_all = torch.from_numpy(mels).to(self.device, non_blocking=True).half()
        idx_t = torch.as_tensor(src_idx, device=self.device)
        preds = []
        with torch.inference_mode():
            for b in range(0, num_frames, batch_size):
                mel_b = mel_all[b:b + batch_size]
                face_b = self.precomputed_faces[idx_t[b:b + batch_size]]
                n = mel_b.shape[0]
                if n < batch_size:
                    # Always run one fixed batch shape: with cudnn.benchmark on (the face
                    # detector enables it), every new shape would trigger seconds of re-tuning.
                    pad = batch_size - n
                    mel_b = torch.cat([mel_b, mel_b[-1:].expand(pad, -1, -1, -1)])
                    face_b = torch.cat([face_b, face_b[-1:].expand(pad, -1, -1, -1)])
                pred = self.model(mel_b, face_b)[:n]
                preds.append((pred.permute(0, 2, 3, 1) * 255.0).clamp(0, 255).to(torch.uint8))
        pred_np = torch.cat(preds).cpu().numpy()
        t_inf = time.time() - t_inf_start
        metrics['t_inference_ms'] = round(t_inf * 1000.0, 2)
        metrics['inference_fps'] = round(num_frames / max(t_inf, 0.001), 1)

        # 4. Blend each frame and stream it straight into the encoder
        t_blend_start = time.time()
        t_write = 0.0
        for i in range(num_frames):
            fi = src_idx[i]
            frame = self.full_frames[fi].copy()
            y1, y2, x1, x2 = self.coords_list[fi]
            bw, bh = (x2 - x1), (y2 - y1)
            pred_resized = cv2.resize(pred_np[i], (bw, bh)).astype(np.float32)
            m = self._mask_for(bw, bh)
            crop = frame[y1:y2, x1:x2].astype(np.float32)
            frame[y1:y2, x1:x2] = (crop + m * (pred_resized - crop)).astype(np.uint8)
            tw = time.time()
            proc.stdin.write(frame.tobytes())
            t_write += time.time() - tw
        t_blend = time.time() - t_blend_start - t_write
        metrics['t_blend_ms'] = round(t_blend * 1000.0, 2)

        t_mux_start = time.time()
        proc.stdin.close()
        proc.wait()
        metrics['t_mux_ms'] = round((time.time() - t_mux_start + t_write) * 1000.0, 2)

        t_total = time.time() - t_start
        metrics['t_total_ms'] = round(t_total * 1000.0, 2)
        metrics['t_core_generation_ms'] = round((t_audio + t_inf + t_blend) * 1000.0, 2)
        metrics['realtime_factor'] = round(t_total / max(audio_duration, 0.001), 4)
        metrics['speedup_vs_realtime'] = round(audio_duration / max(t_total, 0.001), 1)
        metrics['overall_fps'] = round(num_frames / max(t_total, 0.001), 1)
        return metrics

    def get_idle_frame(self, frame_index):
        """Returns the calm listening frame for idle looping."""
        return self.full_frames[self.idle_index(frame_index)]

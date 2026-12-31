"""Thread-safe bounded WebRTC input buffers and speech activity detection."""

from collections import deque
from threading import Lock
from time import monotonic

import av
import cv2
import numpy as np
import webrtcvad

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 4
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
VAD_FRAME_SAMPLES = SAMPLE_RATE * 30 // 1_000
MIN_SPEECH_RMS = 0.008  # About −42 dBFS. Below this, treat the input as quiet.
MIN_SPEECH_FRAMES = 12  # 360 ms in total.
MIN_SPEECH_RUN = 4
QUIET_SPEECH_RMS = 0.0015
QUIET_SPEECH_TARGET_RMS = 0.012
QUIET_SPEECH_MAX_GAIN = 8


def has_speech(waveform: np.ndarray) -> bool:
    frame_count = len(waveform) // VAD_FRAME_SAMPLES
    if frame_count < MIN_SPEECH_FRAMES:
        return False
    samples = np.clip(waveform[:frame_count * VAD_FRAME_SAMPLES], -1, 1)
    if not np.isfinite(samples).all():
        return False
    frames = samples.reshape(frame_count, VAD_FRAME_SAMPLES)
    centered = frames - frames.mean(axis=1, keepdims=True)
    levels = np.sqrt(np.mean(centered * centered, axis=1))
    if np.count_nonzero(levels >= MIN_SPEECH_RMS) < MIN_SPEECH_FRAMES:
        return False

    vad = webrtcvad.Vad(3)
    pcm = (frames * 32767).astype("<i2")
    voiced = np.array([vad.is_speech(frame.tobytes(), SAMPLE_RATE) for frame in pcm])
    background = levels[~voiced]
    floor = MIN_SPEECH_RMS
    if len(background) >= 8:
        floor = max(floor, 2 * float(np.median(background)))
    qualifying = voiced & (levels >= floor)
    if np.count_nonzero(qualifying) < MIN_SPEECH_FRAMES:
        return False
    # A few scattered clicks should not start an emotion analysis.
    return any(
        qualifying[start:start + MIN_SPEECH_RUN].all()
        for start in np.flatnonzero(qualifying) if start <= frame_count - MIN_SPEECH_RUN
    )


def prepare_speech(waveform: np.ndarray) -> np.ndarray | None:
    if has_speech(waveform):
        return waveform

    frame_count = len(waveform) // VAD_FRAME_SAMPLES
    if frame_count < MIN_SPEECH_FRAMES or not np.isfinite(waveform).all():
        return None

    frames = waveform[:frame_count * VAD_FRAME_SAMPLES].reshape(-1, VAD_FRAME_SAMPLES)
    centered = frames - frames.mean(axis=1, keepdims=True)
    levels = np.sqrt(np.mean(centered * centered, axis=1))
    background, peaks = np.percentile(levels, (20, 90))
    # Retry only when quiet audio has sustained peaks well above its background level.
    if not QUIET_SPEECH_RMS <= peaks < MIN_SPEECH_RMS or peaks < 4 * background:
        return None
    gain = min(QUIET_SPEECH_TARGET_RMS / peaks, QUIET_SPEECH_MAX_GAIN)
    boosted = np.clip((waveform - waveform.mean()) * np.float32(gain), -1, 1)
    return boosted if has_speech(boosted) else None


class MediaBuffer:
    def __init__(self):
        self.lock = Lock()
        self.resampler = self._new_resampler()
        self.audio = deque(maxlen=256)
        self.video = None
        self.video_time = float("-inf")
        self.audio_time = float("-inf")
        self.audio_format = None

    @staticmethod
    def _new_resampler():
        return av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

    def receive_video(self, frame: av.VideoFrame) -> av.VideoFrame:
        now = monotonic()
        with self.lock:
            if now - self.video_time >= 0.25:
                image = frame.to_ndarray(format="bgr24")
                if image.shape[1] > 640:
                    height = round(image.shape[0] * 640 / image.shape[1])
                    image = cv2.resize(image, (640, height), interpolation=cv2.INTER_AREA)
                self.video = image
                self.video_time = now
        return frame

    def receive_audio(self, frame: av.AudioFrame) -> av.AudioFrame:
        now = monotonic()
        with self.lock:
            frame_format = (frame.format.name, frame.layout.name, frame.sample_rate)
            if now - self.audio_time > 1.0 or frame_format != self.audio_format:
                self.audio.clear()
                self.resampler = self._new_resampler()
                self.audio_format = frame_format
            for converted in self.resampler.resample(frame):
                self.audio.append((now, converted.to_ndarray()[0]))
            self.audio_time = now
        return frame

    def snapshot(self):
        now = monotonic()
        with self.lock:
            video = self.video if now - self.video_time <= 1.25 else None
            parts = [samples for received, samples in self.audio if now - received <= WINDOW_SECONDS]
        audio = np.concatenate(parts)[-WINDOW_SAMPLES:] if parts else None
        return video, audio

    def clear(self):
        with self.lock:
            self.audio.clear()
            self.video = None
            self.video_time = float("-inf")
            self.audio_time = float("-inf")

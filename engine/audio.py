"""Frame-locked 48 kHz audio trimming, procedural SFX, and RMS speech ducking."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Iterable

import numpy as np

SAMPLE_RATE = 48000
DEFAULT_FPS = 30


def samples_per_frame(fps: int = DEFAULT_FPS, sample_rate: int = SAMPLE_RATE) -> int:
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if sample_rate % fps != 0:
        raise ValueError(f"sample_rate ({sample_rate}) must be divisible by fps ({fps})")
    return sample_rate // fps


def convert_to_wav(src: Path, dst: Path, sample_rate: int = SAMPLE_RATE, ffmpeg: str = "ffmpeg") -> Path:
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(src), "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )
    return dst


def read_wav_mono(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != sample_rate:
            raise ValueError(f"Expected {sample_rate} Hz, got {w.getframerate()} Hz")
        if w.getnchannels() != 1:
            raise ValueError(f"Expected mono WAV, got {w.getnchannels()} channels")
        if w.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {w.getsampwidth() * 8}-bit")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav_mono(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path


def write_wav_stereo(path: Path, left: np.ndarray, right: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    interleaved = np.empty(len(left) * 2, dtype=np.float32)
    interleaved[0::2] = left
    interleaved[1::2] = right
    pcm = np.clip(interleaved * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path


def detect_silences(
    samples: np.ndarray,
    thresh_db: float = -36.0,
    min_dur_sec: float = 0.30,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    """Return (start_sample, end_sample) ranges below thresh_db for at least min_dur_sec."""
    win = int(sample_rate * 0.01)
    n_win = len(samples) // win
    if n_win == 0:
        return []
    rms = np.sqrt(np.mean(samples[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
    silent = 20.0 * np.log10(rms) < thresh_db

    ranges: list[tuple[int, int]] = []
    in_sil = False
    start = 0
    for i, flag in enumerate(silent):
        if flag and not in_sil:
            in_sil = True
            start = i
        elif not flag and in_sil:
            in_sil = False
            if (i - start) * 0.01 >= min_dur_sec:
                ranges.append((start * win, i * win))
    if in_sil and (n_win - start) * 0.01 >= min_dur_sec:
        ranges.append((start * win, len(samples)))
    return ranges


def tighten_silences(
    samples: np.ndarray,
    max_silence_sec: float = 0.28,
    thresh_db: float = -36.0,
    min_detect_sec: float = 0.30,
    fade_ms: float = 8.0,
    sample_rate: int = SAMPLE_RATE,
    fps: int = DEFAULT_FPS,
) -> tuple[np.ndarray, int]:
    """Shorten long pauses with short edge fades and pad to an exact frame boundary."""
    if max_silence_sec < 0:
        raise ValueError(f"max_silence_sec must be non-negative, got {max_silence_sec}")
    silences = detect_silences(samples, thresh_db=thresh_db, min_dur_sec=min_detect_sec, sample_rate=sample_rate)
    fade_len = max(1, int(sample_rate * fade_ms / 1000.0))
    fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    chunks: list[np.ndarray] = []
    cursor = 0
    for sil_s, sil_e in silences:
        if sil_s > cursor:
            seg = samples[cursor:sil_s].copy()
            if len(seg) > 2 * fade_len:
                seg[:fade_len] *= fade_in
                seg[-fade_len:] *= fade_out
            chunks.append(seg)
        keep_sec = min((sil_e - sil_s) / sample_rate, max_silence_sec)
        chunks.append(np.zeros(int(round(keep_sec * sample_rate)), dtype=np.float32))
        cursor = sil_e

    if cursor < len(samples):
        seg = samples[cursor:].copy()
        if len(seg) > 2 * fade_len:
            seg[:fade_len] *= fade_in
            seg[-fade_len:] *= fade_out
        chunks.append(seg)

    out = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    spf = samples_per_frame(fps, sample_rate)
    rem = len(out) % spf
    if rem:
        out = np.pad(out, (0, spf - rem))
    return out, len(out) // spf


def compute_ducking_gain(
    voice_mono: np.ndarray,
    talk_db: float = -24.5,
    gap_db: float = -20.5,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Compute a smooth gain envelope that ducks music underneath active speech."""
    win = int(sample_rate * 0.05)
    n_win = max(1, len(voice_mono) // win)
    rms = np.sqrt(np.mean(voice_mono[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
    is_talking = rms > (10 ** (-34.0 / 20.0))

    g_talk = 10 ** (talk_db / 20.0)
    g_gap = 10 ** (gap_db / 20.0)
    raw = np.where(is_talking, g_talk, g_gap).astype(np.float32)

    smooth = np.empty_like(raw)
    cur = raw[0]
    for i, target in enumerate(raw):
        coef = 0.45 if target < cur else 0.12
        cur += (target - cur) * coef
        smooth[i] = cur

    xp = (np.arange(n_win) + 0.5) * win
    x = np.arange(len(voice_mono), dtype=np.float32)
    return np.interp(x, xp, smooth).astype(np.float32)


def add_sub_thump(
    buf: np.ndarray,
    t_sec: float,
    amp_db: float = -15.0,
    dur_sec: float = 0.44,
    f_hi: float = 108.0,
    f_lo: float = 36.0,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    amp = 10 ** (amp_db / 20.0)
    n = int(sample_rate * dur_sec)
    ht = np.arange(n, dtype=np.float32) / sample_rate
    phase = 2.0 * np.pi * np.cumsum(f_lo + (f_hi - f_lo) * np.exp(-ht * 9.5)) / sample_rate
    wave_arr = (np.sin(phase) * np.minimum(ht / 0.007, 1.0) * np.exp(-ht * 8.2) * amp).astype(np.float32)
    i0 = int(t_sec * sample_rate)
    end = min(len(buf), i0 + n)
    if 0 <= i0 < end:
        buf[i0:end] += wave_arr[: end - i0]


def add_riser(
    buf: np.ndarray,
    start_sec: float,
    dur_sec: float = 0.43,
    amp_db: float = -22.0,
    seed: int = 7,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    n = int(sample_rate * dur_sec)
    rt = np.arange(n, dtype=np.float32) / sample_rate
    phase = 2.0 * np.pi * np.cumsum(90.0 * (4.8 ** (rt / dur_sec))) / sample_rate
    noise = np.random.default_rng(seed).normal(0, 0.25, size=n).astype(np.float32)
    riser = (0.65 * np.sin(phase) + noise) * ((rt / dur_sec) ** 2.2) * (10 ** (amp_db / 20.0))
    i0 = int(start_sec * sample_rate)
    end = min(len(buf), i0 + n)
    if 0 <= i0 < end:
        buf[i0:end] += riser[: end - i0]


def add_gavel_bang(
    buf: np.ndarray,
    t_sec: float,
    amp_db: float = -13.5,
    seed: int = 11,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Synthesize a stylized wooden gavel strike (crack + body resonance + sub)."""
    amp = 10 ** (amp_db / 20.0)
    n = int(sample_rate * 0.36)
    gt = np.arange(n, dtype=np.float32) / sample_rate
    crack = np.random.default_rng(seed).normal(0, 1.0, size=n).astype(np.float32)
    crack *= np.minimum(gt / 0.001, 1.0) * np.exp(-gt * 95.0) * 0.42
    wood = (
        0.55 * np.sin(2.0 * np.pi * 175.0 * gt) * np.exp(-gt * 22.0)
        + 0.35 * np.sin(2.0 * np.pi * 345.0 * gt) * np.exp(-gt * 38.0)
    )
    sub = 0.60 * np.sin(2.0 * np.pi * np.cumsum(42.0 + 68.0 * np.exp(-gt * 14.0)) / sample_rate) * np.exp(-gt * 9.0)
    bang = (crack + wood + sub) * amp * 0.85
    i0 = int(t_sec * sample_rate)
    end = min(len(buf), i0 + n)
    if 0 <= i0 < end:
        buf[i0:end] += bang[: end - i0]


def build_ambient_drone(
    total_samples: int,
    rms_db: float = -29.0,
    fade_in_sec: float = 0.5,
    fade_out_sec: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / sample_rate
    mod = 0.78 + 0.22 * np.sin(2.0 * np.pi * 0.14 * t)
    drone = (
        0.55 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 82.41 * t)
        + 0.15 * np.sin(2.0 * np.pi * 110.0 * t)
    ) * mod
    fi = min(total_samples // 2, int(sample_rate * fade_in_sec))
    fo = min(total_samples // 2, int(sample_rate * fade_out_sec))
    if fi:
        drone[:fi] *= np.linspace(0.0, 1.0, fi)
    if fo:
        drone[-fo:] *= np.linspace(1.0, 0.0, fo)
    rms = np.sqrt(np.mean(drone * drone) + 1e-12)
    return (drone * ((10 ** (rms_db / 20.0)) / rms)).astype(np.float32)


def peak_limit(samples: Iterable[np.ndarray], ceiling: float = 0.96) -> list[np.ndarray]:
    arrays = list(samples)
    peak = max((float(np.max(np.abs(a))) for a in arrays), default=0.0)
    if peak > ceiling and peak > 0:
        scale = ceiling / peak
        return [a * scale for a in arrays]
    return arrays

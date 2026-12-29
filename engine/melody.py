"""Procedural royalty-free documentary background score synthesizer (stereo 48 kHz)."""
from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE

NOTE_HZ = {
    "A2": 110.00, "B2": 123.47, "C3": 130.81, "D3": 146.83, "E2": 82.41, "F2": 87.31, "G2": 98.00,
    "E3": 164.81, "F3": 174.61, "G3": 196.00, "G#3": 207.65,
    "A3": 220.00, "B3": 246.94, "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00,
    "A4": 440.00, "B4": 493.88, "C5": 523.25, "D5": 587.33, "E5": 659.25, "F5": 698.46, "G5": 783.99, "A5": 880.00,
}

CHORDS = {
    "Am": ("A2", ("A3", "C4", "E4"), ("A3", "C4", "E4", "A4")),
    "F":  ("F2", ("F3", "A3", "C4"), ("F3", "A3", "C4", "F4")),
    "C":  ("C3", ("G3", "C4", "E4"), ("C4", "E4", "G4", "C5")),
    "G":  ("G2", ("G3", "B3", "D4"), ("G3", "B3", "D4", "G4")),
}


def _low_pass(sig: np.ndarray, cutoff_hz: float, sample_rate: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sample_rate)
    spec = np.fft.rfft(sig)
    h = 1.0 / np.sqrt(1.0 + (freqs / cutoff_hz) ** 4)
    return np.fft.irfft(spec * h, n=len(sig)).astype(np.float32)


def _add_panned(left: np.ndarray, right: np.ndarray, t_sec: float, mono: np.ndarray, pan: float, sample_rate: int) -> None:
    i0 = int(round(t_sec * sample_rate))
    end = min(len(left), i0 + len(mono))
    if i0 < 0 or i0 >= end:
        return
    seg = mono[: end - i0]
    left[i0:end] += seg * np.cos((pan + 1.0) * np.pi * 0.25)
    right[i0:end] += seg * np.sin((pan + 1.0) * np.pi * 0.25)


def _synth_pad(freqs: list[float], dur_sec: float, sample_rate: int, amp: float = 0.20) -> np.ndarray:
    n = int(sample_rate * dur_sec)
    t = np.arange(n, dtype=np.float32) / sample_rate
    sig = np.zeros(n, dtype=np.float32)
    detune = 1.0028
    for f in freqs:
        sig += 0.50 * np.sin(2.0 * np.pi * f * t)
        sig += 0.25 * np.sin(2.0 * np.pi * (f * detune) * t)
        sig += 0.25 * np.sin(2.0 * np.pi * (f / detune) * t)
        sig += 0.12 * np.sin(2.0 * np.pi * (f * 2.0) * t)
    sig /= max(1.0, len(freqs))
    a, r = min(n // 3, int(sample_rate * 0.35)), min(n // 3, int(sample_rate * 0.45))
    env = np.ones(n, dtype=np.float32)
    env[:a] = np.linspace(0.0, 1.0, a) ** 1.5
    env[-r:] = np.linspace(1.0, 0.0, r) ** 1.5
    return sig * env * amp


def _synth_pluck(freq: float, sample_rate: int, dur_sec: float = 0.28, amp: float = 0.12) -> np.ndarray:
    n = int(sample_rate * dur_sec)
    t = np.arange(n, dtype=np.float32) / sample_rate
    w = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.34 * np.sin(2.0 * np.pi * freq * 2.0 * t) * np.exp(-t * 14.0)
        + 0.12 * np.sin(2.0 * np.pi * freq * 3.0 * t) * np.exp(-t * 24.0)
    )
    return (w * np.minimum(t / 0.005, 1.0) * np.exp(-t * 10.5) * amp).astype(np.float32)


def _synth_felt_piano(freq: float, sample_rate: int, dur_sec: float = 1.9, amp: float = 0.18) -> np.ndarray:
    n = int(sample_rate * dur_sec)
    t = np.arange(n, dtype=np.float32) / sample_rate
    w = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.28 * np.sin(2.0 * np.pi * freq * 2.001 * t) * np.exp(-t * 3.6)
        + 0.08 * np.sin(2.0 * np.pi * freq * 3.002 * t) * np.exp(-t * 6.5)
    )
    return (w * np.minimum(t / 0.012, 1.0) * np.exp(-t * 1.9) * amp).astype(np.float32)


def generate_documentary_bed(
    duration_sec: float,
    bpm: float = 108.0,
    progression: tuple[str, ...] = ("Am", "F", "C", "G"),
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a normalized stereo (left, right) warm pad + pluck + felt piano bed."""
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")
    n = int(round(duration_sec * sample_rate))
    beat = 60.0 / bpm
    eighth = beat / 2.0
    bar = beat * 4.0

    pad_l, pad_r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    arp_l, arp_r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    pia_l, pia_r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    motif = ((0, "E5"), (2, "C5"), (0, "A4"), (2, "C5"), (0, "E5"), (2, "G5"), (0, "D5"), (2, "B4"))
    arp_pat = (0, 1, 2, 3, 2, 1, 2, 3)

    for b in range(int(np.ceil(duration_sec / bar))):
        bar_t = b * bar
        bass_n, pad_ns, arp_ns = CHORDS[progression[b % len(progression)]]
        pad_freqs = [NOTE_HZ[bass_n] * 0.5, NOTE_HZ[bass_n]] + [NOTE_HZ[x] for x in pad_ns]
        pw = _synth_pad(pad_freqs, bar + 0.4, sample_rate)
        _add_panned(pad_l, pad_r, bar_t, pw, -0.12, sample_rate)
        _add_panned(pad_l, pad_r, bar_t, pw * 0.96, 0.12, sample_rate)

        for ei in range(8):
            nt = bar_t + ei * eighth
            if nt < duration_sec:
                gain = 0.12 if ei % 2 == 0 else 0.085
                _add_panned(arp_l, arp_r, nt, _synth_pluck(NOTE_HZ[arp_ns[arp_pat[ei]]], sample_rate, amp=gain), -0.3 if ei % 2 == 0 else 0.3, sample_rate)

        base_m = (b % 4) * 2
        for k in range(2):
            off, mn = motif[base_m + k]
            mt = bar_t + off * beat
            if mt < duration_sec:
                _add_panned(pia_l, pia_r, mt, _synth_felt_piano(NOTE_HZ[mn], sample_rate), -0.22 if k == 0 else 0.24, sample_rate)

    pad_l, pad_r = _low_pass(pad_l, 950.0, sample_rate), _low_pass(pad_r, 950.0, sample_rate)
    arp_l, arp_r = _low_pass(arp_l, 2200.0, sample_rate), _low_pass(arp_r, 2200.0, sample_rate)
    pia_l, pia_r = _low_pass(pia_l, 2600.0, sample_rate), _low_pass(pia_r, 2600.0, sample_rate)

    # Subtle stereo Haas width + ping-pong echo
    d1, d2, d3 = int(sample_rate * 0.018), int(sample_rate * 0.195), int(sample_rate * 0.292)
    wet_l = arp_l + pia_l
    wet_r = arp_r + pia_r
    out_l = pad_l + wet_l
    out_r = pad_r + wet_r
    out_l[d1:] += wet_r[:-d1] * 0.14
    out_r[d1:] += wet_l[:-d1] * 0.14
    out_l[d2:] += wet_r[:-d2] * 0.20
    out_r[d3:] += wet_l[:-d3] * 0.18

    env = np.ones(n, dtype=np.float32)
    fi, fo = min(n // 2, int(sample_rate * 0.4)), min(n // 2, int(sample_rate * 1.2))
    if fi:
        env[:fi] = np.linspace(0.0, 1.0, fi)
    if fo:
        env[-fo:] = np.linspace(1.0, 0.0, fo) ** 1.4
    out_l *= env
    out_r *= env

    rms = np.sqrt(0.5 * (np.mean(out_l * out_l) + np.mean(out_r * out_r)) + 1e-12)
    return out_l / rms, out_r / rms

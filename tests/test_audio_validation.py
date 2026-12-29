import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from engine.audio import SAMPLE_RATE, read_wav_mono, samples_per_frame, tighten_silences
from engine.melody import generate_documentary_bed


class AudioAndMelodyValidationTests(unittest.TestCase):
    def test_samples_per_frame_rejects_non_positive_fps(self) -> None:
        for bad_fps in (0, -30):
            with self.subTest(fps=bad_fps):
                with self.assertRaises(ValueError):
                    samples_per_frame(fps=bad_fps)

    def test_read_wav_mono_rejects_non_16bit_pcm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "24bit.wav"
            with wave.open(str(wav_path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(3)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(b"\x00\x00\x00" * 100)
            with self.assertRaises(ValueError):
                read_wav_mono(wav_path)

    def test_tighten_silences_rejects_negative_max_silence(self) -> None:
        samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
        with self.assertRaises(ValueError):
            tighten_silences(samples, max_silence_sec=-0.1)

    def test_generate_documentary_bed_rejects_non_positive_duration(self) -> None:
        for bad_dur in (0.0, -1.5):
            with self.subTest(duration_sec=bad_dur):
                with self.assertRaises(ValueError):
                    generate_documentary_bed(bad_dur)


if __name__ == "__main__":
    unittest.main()

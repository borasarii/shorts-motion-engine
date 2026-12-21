# shorts-motion-engine

Lightweight Python toolkit for rendering **1080×1920 (9:16), 30 fps** vertical motion-graphics videos with frame-locked **48 kHz** audio, procedural sound effects, and auto-ducked background music — using **Pillow**, **NumPy**, and **FFmpeg**.

No heavy timeline editor required. Define scenes in Python, pipe raw RGB frames straight into FFmpeg, and keep audio/video locked to exact sample boundaries (`1,600 samples/frame` at `48 kHz / 30 fps`).

---

## Modules

| Module | What it provides |
| :--- | :--- |
| `engine/audio.py` | WAV conversion, RMS silence detection & tightening with edge fades, frame-aligned padding, automatic speech ducking envelope, procedural SFX (`sub_thump`, `riser`, `gavel_bang`, ambient drone), and peak limiting. |
| `engine/visuals.py` | Shorts/Reels UI safe-area constants, easing helpers, technical grid + radial vignette background, subtle film grain, volumetric glow blobs, camera push-in + impact shake, and active-word highlighted subtitles. |
| `engine/melody.py` | Royalty-free procedural documentary background bed (warm detuned pad, muted synth arpeggio, felt piano motif, and subtle stereo ping-pong echo). |
| `examples/demo_render.py` | Zero-asset 6-second demo rendering an animated 1080×1920 MP4 with stereo audio and dynamic subtitles. |

---

## Requirements

- Python **3.10+**
- `ffmpeg` available on `PATH`
- Python packages: `numpy>=1.24`, `Pillow>=10`

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python examples/demo_render.py
```

The rendered file is written to `out/demo.mp4`.

## Roadmap

- CLI wrapper for scene configs and subtitle JSON timelines
- Optional OpenCV contact-sheet generator for QA
- Pluggable transition and typography presets

## License

[MIT](LICENSE)

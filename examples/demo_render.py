#!/usr/bin/env python3
"""Render a 6-second 1080x1920 30fps demo MP4 with zero external assets."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.audio import SAMPLE_RATE, add_sub_thump, peak_limit, write_wav_stereo
from engine.melody import generate_documentary_bed
from engine.visuals import (
    CONTENT_CX,
    CONTENT_L,
    CONTENT_R,
    H,
    W,
    apply_camera,
    build_grain_frames,
    build_grid_background,
    build_volumetric_blob,
    draw_active_word_subtitle,
    draw_glow_rect,
    ease_out_back,
    ease_out_cubic,
    impact_shake,
    lerp,
    rgba,
)

FPS = 30
DUR = 6.0
FRAMES = int(FPS * DUR)
EMERALD = (16, 185, 129)
TEXT = (244, 244, 240)
CARD = (15, 20, 27)
BORDER = (39, 51, 66)


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        p = Path(candidate)
        if p.is_file():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def main() -> None:
    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    wav_path = out_dir / "demo_audio.wav"
    mp4_path = out_dir / "demo.mp4"

    # Procedural stereo music + 2 impact thumps
    mel_l, mel_r = generate_documentary_bed(DUR)
    gain = 10 ** (-16.0 / 20.0)
    fx = np.zeros(len(mel_l), dtype=np.float32)
    add_sub_thump(fx, 1.8, amp_db=-14.0)
    add_sub_thump(fx, 3.8, amp_db=-14.0)
    left, right = peak_limit([mel_l * gain + fx, mel_r * gain + fx])
    write_wav_stereo(wav_path, left, right, SAMPLE_RATE)

    bg = build_grid_background()
    blob = build_volumetric_blob(EMERALD, strength=0.20)
    grains = build_grain_frames(4)
    f_title = load_font(74)
    f_body = load_font(36)
    f_sub = load_font(38)
    f_sub_act = load_font(40)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for idx in range(FRAMES):
        t = idx / FPS
        canvas = bg.copy()
        canvas.alpha_composite(blob)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        enter = ease_out_cubic(t / 0.45)
        y_off = int((1.0 - enter) * 28)
        x0, y0, x1, y1 = CONTENT_L, 640 + y_off, CONTENT_R, 1080 + y_off
        if 1.8 <= t <= 2.4:
            draw_glow_rect(canvas, [x0, y0, x1, y1], 28, EMERALD, 0.25 * (1.0 - (t - 1.8) / 0.6), blur=26)
        d.rounded_rectangle([x0, y0, x1, y1], radius=28, fill=rgba(CARD, 0.96 * enter), outline=rgba(EMERALD, 0.85 * enter), width=3)

        title = "SHORTS ENGINE" if t < 3.8 else "READY TO BUILD"
        p_txt = ease_out_back(((t - 3.8) if t >= 3.8 else t) / 0.30)
        bb = d.textbbox((0, 0), title, font=f_title)
        d.text((CONTENT_CX - (bb[2] - bb[0]) // 2, 760 + y_off + int((1.0 - p_txt) * 18)), title, font=f_title, fill=rgba(TEXT, enter))

        sub = "1080x1920 · 30fps · 48kHz stereo"
        sb = d.textbbox((0, 0), sub, font=f_body)
        d.text((CONTENT_CX - (sb[2] - sb[0]) // 2, 875 + y_off), sub, font=f_body, fill=rgba(EMERALD, enter))

        canvas.alpha_composite(layer)
        dx, dy = impact_shake(t, [(1.8, 5.0), (3.8, 5.0)])
        frame = apply_camera(canvas, lerp(1.00, 1.045, t / DUR), dx, dy)
        frame.alpha_composite(grains[(idx // 2) % len(grains)])
        draw_active_word_subtitle(frame, t, 0.2, 5.8, "Programmatic vertical video\nrendered directly in Python.", EMERALD, f_sub, f_sub_act)
        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFmpeg render failed")
    print(f"Demo rendered: {mp4_path}")


if __name__ == "__main__":
    main()

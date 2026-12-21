"""1080x1920 safe-area layout, easing, atmosphere, camera motion, and active-word subtitles."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
# Shorts/Reels UI safe margins (right 140px, bottom 280px, top 180px)
CONTENT_L = 68
CONTENT_R = 932
CONTENT_W = CONTENT_R - CONTENT_L
CONTENT_CX = (CONTENT_L + CONTENT_R) // 2

BG = (9, 12, 16)
GRID = (20, 28, 37)
BORDER = (39, 51, 66)
TEXT = (244, 244, 240)
SOFT = (203, 213, 225)
MUTED = (148, 163, 184)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def ease_out_cubic(x: float) -> float:
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x: float) -> float:
    x = clamp(x)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def ease_in_out(x: float) -> float:
    x = clamp(x)
    return x * x * (3.0 - 2.0 * x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(clamp(alpha) * 255)))


def build_grid_background(
    width: int = W,
    height: int = H,
    bg_rgb: tuple[int, int, int] = BG,
    grid_rgb: tuple[int, int, int] = GRID,
    cell: int = 48,
) -> Image.Image:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = (xx - width * 0.46) / (width * 0.72)
    dy = (yy - height * 0.42) / (height * 0.62)
    vig = np.clip(1.0 - 0.58 * (np.sqrt(dx * dx + dy * dy) ** 1.65), 0.30, 1.0)
    r = np.clip(bg_rgb[0] * vig, 0, 255).astype(np.uint8)
    g = np.clip(bg_rgb[1] * vig, 0, 255).astype(np.uint8)
    b = np.clip(bg_rgb[2] * vig, 0, 255).astype(np.uint8)
    base = Image.fromarray(np.dstack([r, g, b, np.full((height, width), 255, dtype=np.uint8)]), mode="RGBA")

    grid = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(grid)
    for x in range(0, width, cell):
        d.line([(x, 0), (x, height)], fill=rgba(grid_rgb, 0.52), width=1)
    for y in range(0, height, cell):
        d.line([(0, y), (width, y)], fill=rgba(grid_rgb, 0.52), width=1)
    return Image.alpha_composite(base, grid)


def build_grain_frames(count: int = 4, alpha_byte: int = 8, width: int = W, height: int = H) -> list[Image.Image]:
    rng = np.random.default_rng(42)
    frames: list[Image.Image] = []
    sw, sh = max(1, width // 2), max(1, height // 2)
    for _ in range(count):
        n = rng.integers(0, 255, size=(sh, sw), dtype=np.uint8)
        arr = np.array(Image.fromarray(n, mode="L").resize((width, height), resample=Image.BILINEAR), dtype=np.uint8)
        frames.append(Image.fromarray(np.dstack([arr, arr, arr, np.full((height, width), alpha_byte, dtype=np.uint8)]), mode="RGBA"))
    return frames


def build_volumetric_blob(
    color_rgb: tuple[int, int, int],
    cx_frac: float = 0.48,
    cy_frac: float = 0.42,
    strength: float = 0.20,
    width: int = W,
    height: int = H,
) -> Image.Image:
    sw, sh = max(1, width // 8), max(1, height // 8)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    dx = (xx - sw * cx_frac) / (sw * 0.56)
    dy = (yy - sh * cy_frac) / (sh * 0.42)
    alpha = np.clip(np.exp(-(dx * dx + dy * dy) * 2.1) * strength * 255.0, 0, 255).astype(np.uint8)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3] = color_rgb[0], color_rgb[1], color_rgb[2], alpha
    return Image.fromarray(arr, mode="RGBA").resize((width, height), resample=Image.BILINEAR)


def draw_glow_rect(
    base: Image.Image,
    box: Sequence[float],
    radius: int,
    color_rgb: tuple[int, int, int],
    alpha: float,
    blur: int = 24,
) -> None:
    if alpha <= 0.01:
        return
    pad = blur * 2
    x0, y0, x1, y1 = (int(v) for v in box)
    gx0, gy0 = max(0, x0 - pad), max(0, y0 - pad)
    gx1, gy1 = min(base.width, x1 + pad), min(base.height, y1 + pad)
    if gx1 <= gx0 or gy1 <= gy0:
        return
    tmp = Image.new("RGBA", (gx1 - gx0, gy1 - gy0), (0, 0, 0, 0))
    ImageDraw.Draw(tmp).rounded_rectangle([x0 - gx0, y0 - gy0, x1 - gx0, y1 - gy0], radius=radius, fill=rgba(color_rgb, alpha))
    base.alpha_composite(tmp.filter(ImageFilter.GaussianBlur(blur)), (gx0, gy0))


def impact_shake(t: float, impacts: Sequence[tuple[float, float]], duration: float = 0.18) -> tuple[float, float]:
    dx, dy = 0.0, 0.0
    for ts, mag in impacts:
        dt = t - ts
        if 0.0 <= dt <= duration:
            env = (1.0 - dt / duration) ** 2
            dx += math.sin(dt * 115.0) * mag * env
            dy += math.cos(dt * 145.0) * mag * 0.7 * env
    return dx, dy


def apply_camera(img: Image.Image, zoom: float, dx: float = 0.0, dy: float = 0.0) -> Image.Image:
    if abs(zoom - 1.0) < 0.0005 and abs(dx) < 0.3 and abs(dy) < 0.3:
        return img
    width, height = img.size
    cw, ch = width / zoom, height / zoom
    cx, cy = width * 0.48 - dx / zoom, height * 0.44 - dy / zoom
    x0 = max(0.0, min(width - cw, cx - cw / 2.0))
    y0 = max(0.0, min(height - ch, cy - ch / 2.0))
    return img.transform((width, height), Image.Transform.EXTENT, (x0, y0, x0 + cw, y0 + ch), resample=Image.Resampling.BILINEAR)


def draw_active_word_subtitle(
    canvas: Image.Image,
    t: float,
    start: float,
    end: float,
    text: str,
    accent_rgb: tuple[int, int, int],
    font_regular: ImageFont.ImageFont,
    font_active: ImageFont.ImageFont,
    center_y: int = 1500,
) -> None:
    if not (start <= t <= end):
        return
    fade_out = 1.0 - ease_out_cubic((t - (end - 0.09)) / 0.09) if t > end - 0.09 else 1.0
    alpha = ease_out_cubic((t - start) / 0.10) * fade_out
    if alpha <= 0.02:
        return

    lines = text.split("\n")
    flat_words = [w for ln in lines for w in ln.split()]
    weights = [max(2, len(w.strip(".,?!—:\"'$"))) for w in flat_words]
    target = clamp((t - start) / max(0.15, (end - start) * 0.90)) * float(sum(weights))
    acc, active_idx = 0.0, len(flat_words) - 1
    for i, wt in enumerate(weights):
        acc += wt
        if target <= acc:
            active_idx = i
            break

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    space_w = d.textbbox((0, 0), " ", font=font_regular)[2]
    layouts, g_idx, max_lw, line_h = [], 0, 0, 52

    for ln in lines:
        items, lw = [], 0
        words = ln.split()
        for wi, w in enumerate(words):
            is_act = g_idx == active_idx
            fnt = font_active if is_act else font_regular
            ww = d.textbbox((0, 0), w, font=fnt)[2]
            items.append((w, ww, is_act, fnt))
            lw += ww + (space_w if wi < len(words) - 1 else 0)
            g_idx += 1
        layouts.append((lw, items))
        max_lw = max(max_lw, lw)

    gap, pad_x, pad_y = 12, 28, 16
    total_h = len(lines) * line_h + gap * (len(lines) - 1)
    box_w = min(CONTENT_W, max_lw + pad_x * 2)
    x0 = CONTENT_CX - box_w // 2
    y0 = center_y - (total_h + pad_y * 2) // 2
    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + total_h + pad_y * 2], radius=18, fill=rgba(BG, 0.72 * alpha))

    curr_y = y0 + pad_y
    for lw, items in layouts:
        curr_x = CONTENT_CX - lw // 2
        for w, ww, is_act, fnt in items:
            wy = curr_y - 2 if is_act else curr_y
            d.text((curr_x + 2, wy + 3), w, font=fnt, fill=rgba((0, 0, 0), 0.90 * alpha))
            col = accent_rgb if is_act else SOFT
            d.text((curr_x, wy), w, font=fnt, fill=rgba(col, alpha))
            if is_act:
                d.rounded_rectangle([curr_x, wy + 48, curr_x + ww, wy + 52], radius=2, fill=rgba(accent_rgb, 0.85 * alpha))
            curr_x += ww + space_w
        curr_y += line_h + gap

    canvas.alpha_composite(overlay)

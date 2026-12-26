"""Romantic love effect: floating heart emojis, pink glow, bokeh and sparkles."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import EffectsConfig
from effects.base import BaseEffect, EffectContext
from effects.particle_system import (
    ParticleSystem,
    SpriteBank,
    make_glow_sprite,
    make_star_sprite,
    pil_to_bgra,
)

TAU = math.pi * 2.0

# The five requested heart variations.
HEART_EMOJIS: tuple[tuple[str, str, float], ...] = (
    ("heart_red", "\u2764\ufe0f", 0.28),      # ❤️
    ("heart_sparkle", "\U0001f496", 0.24),   # 💖
    ("heart_twins", "\U0001f495", 0.18),     # 💕
    ("heart_grow", "\U0001f497", 0.16),      # 💗
    ("heart_arrow", "\U0001f498", 0.14),     # 💘
)
HEART_VARIANTS = tuple(name for name, _char, _weight in HEART_EMOJIS)
HEART_WEIGHTS = np.array([weight for _name, _char, weight in HEART_EMOJIS], dtype=np.float64)
HEART_WEIGHTS /= HEART_WEIGHTS.sum()


def _emoji_font_candidates() -> list[str]:
    windir = os.environ.get("WINDIR", r"C:\Windows")
    return [
        os.path.join(windir, "Fonts", "seguiemj.ttf"),
        "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf",
        "/System/Library/Fonts/Apple Color Emoji.ttc",
        "/Library/Fonts/Apple Color Emoji.ttc",
    ]


def _fit_square(image: Image.Image, base: int = 128, padding: int = 6) -> Image.Image:
    """Crop to content and centre it on a transparent square canvas."""
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)
    inner = max(1, base - padding * 2)
    scale = min(inner / max(1, image.width), inner / max(1, image.height))
    new_size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (base, base), (0, 0, 0, 0))
    canvas.alpha_composite(resized, ((base - new_size[0]) // 2, (base - new_size[1]) // 2))
    return canvas


def _render_emoji_heart(char: str, base: int = 128) -> Optional[Image.Image]:
    """Render a colour emoji heart with PIL when a suitable font exists."""
    for path in _emoji_font_candidates():
        if not os.path.isfile(path):
            continue
        for font_size in (112, 109, 96):
            try:
                font = ImageFont.truetype(path, font_size)
                canvas_size = font_size * 3
                canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
                draw = ImageDraw.Draw(canvas)
                centre = (canvas_size // 2, canvas_size // 2)
                try:
                    draw.text(centre, char, font=font, embedded_color=True, anchor="mm")
                except Exception:
                    draw.text(centre, char, font=font, fill=(255, 72, 120, 255), anchor="mm")
                alpha = np.asarray(canvas.getchannel("A"))
                if alpha.max() < 20 or int(np.count_nonzero(alpha > 32)) < 200:
                    continue
                return _fit_square(canvas, base=base, padding=6)
            except Exception:
                continue
    return None


def _heart_mask(size: int = 256) -> np.ndarray:
    """Implicit heart curve sampled on a square grid."""
    axis = np.linspace(-1.35, 1.35, size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    y = -yy + 0.28
    value = (xx * xx + y * y - 1.0) ** 3 - xx * xx * (y**3)
    return value <= 0.0


def _star_polygon(cx: float, cy: float, outer: float, inner: float, points: int = 4) -> list[tuple[float, float]]:
    verts: list[tuple[float, float]] = []
    for i in range(points * 2):
        radius = outer if i % 2 == 0 else inner
        angle = -math.pi / 2 + i * math.pi / points
        verts.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
    return verts


def _vector_heart(variant: str, base: int = 128) -> Image.Image:
    """Fallback heart art for systems without a colour emoji font."""
    res = 256
    mask = _heart_mask(res)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mask = mask[y0:y1, x0:x1]
    hh, ww = mask.shape
    yy = np.linspace(0.0, 1.0, hh, dtype=np.float32)[:, None]
    # Top-to-bottom pink/red gradient with a soft specular highlight.
    top = np.array([255, 128, 176], dtype=np.float32)
    bottom = np.array([226, 24, 78], dtype=np.float32)
    rgb = top[None, None, :] * (1.0 - yy[..., None]) + bottom[None, None, :] * yy[..., None]
    rgb = np.broadcast_to(rgb, (hh, ww, 3)).copy()
    gx = np.linspace(0.0, 1.0, ww, dtype=np.float32)[None, :]
    highlight = np.exp(-(((gx - 0.30) / 0.16) ** 2 + ((yy - 0.24) / 0.15) ** 2)) * 0.55
    rgb = rgb * (1.0 - highlight[..., None]) + 255.0 * highlight[..., None]
    rgba = np.zeros((hh, ww, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    image = Image.fromarray(rgba, mode="RGBA")

    def inner_heart(scale: float, color: tuple[int, int, int, int], offset: tuple[float, float] = (0.0, 0.0)) -> Image.Image:
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        small = image.resize((max(1, int(ww * scale)), max(1, int(hh * scale))), Image.Resampling.LANCZOS)
        tint = Image.new("RGBA", small.size, color)
        tint.putalpha(small.getchannel("A").point(lambda v: int(v * color[3] / 255)))
        layer.alpha_composite(tint, (int(offset[0]), int(offset[1])))
        return layer

    if variant == "heart_sparkle":
        draw = ImageDraw.Draw(image)
        draw.polygon(_star_polygon(ww * 0.76, hh * 0.26, ww * 0.15, ww * 0.035), fill=(255, 246, 170, 255))
        draw.polygon(_star_polygon(ww * 0.22, hh * 0.60, ww * 0.09, ww * 0.022), fill=(255, 255, 255, 230))
    elif variant == "heart_twins":
        image = Image.alpha_composite(inner_heart(0.62, (255, 150, 190, 255), (ww * 0.30, -hh * 0.02)), image)
    elif variant == "heart_grow":
        image = Image.alpha_composite(image, inner_heart(0.62, (255, 170, 200, 220), (ww * 0.19, hh * 0.20)))
        image = Image.alpha_composite(image, inner_heart(0.32, (255, 225, 235, 235), (ww * 0.34, hh * 0.36)))
    elif variant == "heart_arrow":
        draw = ImageDraw.Draw(image)
        draw.line([(ww * 0.16, hh * 0.84), (ww * 0.84, hh * 0.16)], fill=(245, 245, 255, 240), width=max(3, ww // 32))
        draw.polygon(
            [(ww * 0.88, hh * 0.12), (ww * 0.70, hh * 0.17), (ww * 0.83, hh * 0.30)],
            fill=(245, 245, 255, 240),
        )
        draw.polygon(_star_polygon(ww * 0.24, hh * 0.24, ww * 0.08, ww * 0.02), fill=(255, 248, 200, 235))
    return _fit_square(image, base=base, padding=6)


def _bake_heart_glow(
    heart: np.ndarray,
    canvas_size: int = 160,
    inner_size: int = 132,
    *,
    glow_rgb: tuple[int, int, int] = (255, 78, 150),
    glow_strength: float = 0.85,
) -> np.ndarray:
    """Place a heart on a larger canvas with a soft pink halo baked behind it."""
    if heart.shape[0] != inner_size or heart.shape[1] != inner_size:
        heart = cv2.resize(heart, (inner_size, inner_size), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    off = (canvas_size - inner_size) // 2
    canvas[off : off + inner_size, off : off + inner_size] = heart

    alpha_h = canvas[..., 3].astype(np.float32) / 255.0
    glow = cv2.GaussianBlur(alpha_h, (0, 0), sigmaX=canvas_size * 0.055, sigmaY=canvas_size * 0.055)
    glow = np.clip(glow * 1.7 * glow_strength, 0.0, 0.70)

    a_h = alpha_h[..., None]
    a_g = glow[..., None]
    out_a = a_h + a_g * (1.0 - a_h)
    halo_rgb = np.array(glow_rgb[::-1], dtype=np.float32)  # BGR
    heart_rgb = canvas[..., :3].astype(np.float32)
    rgb = (heart_rgb * a_h + halo_rgb[None, None, :] * a_g * (1.0 - a_h)) / np.maximum(out_a, 1e-5)

    out = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    out[..., 3] = np.clip(out_a[..., 0] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class LoveEffect(BaseEffect):
    """Floating hearts and pink glowing particles around the user's hands."""

    def __init__(
        self,
        width: int,
        height: int,
        config: Optional[EffectsConfig] = None,
    ) -> None:
        super().__init__(width, height, seed=13)
        self.config = config or EffectsConfig()
        self._rng = np.random.default_rng(20250214)
        self._elapsed = 0.0
        self._heart_acc = 0.0
        self._glow_acc = 0.0
        self._sparkle_acc = 0.0
        self._tiny_acc = 0.0
        self._bokeh_acc = 0.0
        self._focus_pixels: list[tuple[float, float]] = []
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        w, h = self.width, self.height
        self._s = max(0.45, h / 720.0)
        s = self._s
        self._bank = SpriteBank()

        for name, char, _weight in HEART_EMOJIS:
            image = _render_emoji_heart(char, base=128)
            if image is None:
                image = _vector_heart(name, base=128)
            heart = pil_to_bgra(image)
            self._bank.add(name, _bake_heart_glow(heart, 160, 132))

        self._bank.add("glow_pink", make_glow_sprite(64, (255, 110, 185), power=2.2, core_boost=0.45))
        self._bank.add("glow_red", make_glow_sprite(64, (255, 72, 104), power=2.2, core_boost=0.35))
        self._bank.add("glow_white", make_glow_sprite(64, (255, 232, 244), power=2.4, core_boost=0.75))
        self._bank.add("bokeh_pink", make_glow_sprite(96, (255, 90, 170), power=1.45, core_boost=0.10))
        self._bank.add("bokeh_white", make_glow_sprite(96, (255, 190, 220), power=1.45, core_boost=0.18))
        self._bank.add("hand_glow", make_glow_sprite(256, (255, 88, 165), power=1.9, core_boost=0.12))
        self._bank.add(
            "sparkle_white",
            make_star_sprite(64, points=4, color_rgb=(255, 255, 255), inner_ratio=0.12, glow_strength=0.75, glow_color_rgb=(255, 140, 205)),
        )
        self._bank.add(
            "sparkle_pink",
            make_star_sprite(64, points=4, color_rgb=(255, 225, 242), inner_ratio=0.14, glow_strength=0.8, glow_color_rgb=(255, 80, 170)),
        )
        self._bank.add(
            "sparkle_gold",
            make_star_sprite(64, points=4, color_rgb=(255, 248, 214), inner_ratio=0.13, glow_strength=0.75, glow_color_rgb=(255, 176, 92)),
        )

        self._hearts = ParticleSystem(capacity=84)
        self._glows = ParticleSystem(capacity=120)
        self._sparkles = ParticleSystem(capacity=240)

        # Dreamy warm-rose colour grade.  It leans pink without lifting the
        # whole frame towards white, so the user stays clearly visible.
        v = np.arange(256, dtype=np.float32) / 255.0
        blue = np.clip((v**0.98) * 0.985 + 0.006, 0.0, 1.0)
        green = np.clip((v**1.02) * 0.925 + 0.011, 0.0, 1.0)
        red = np.clip((v**0.96) * 1.012 + 0.013, 0.0, 1.0)
        self._lut = (np.stack([blue, green, red], axis=-1).reshape(256, 1, 3) * 255.0).astype(np.uint8)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        radius = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)
        edge = _smoothstep(0.28, 1.04, radius)[..., None]
        centre_color = np.array([26.0, 10.0, 30.0], dtype=np.float32)  # BGR additive
        edge_color = np.array([150.0, 56.0, 196.0], dtype=np.float32)
        layer = centre_color * (1.0 - edge) + edge_color * edge
        self._rose_layer = np.clip(layer, 0.0, 255.0).astype(np.uint8)

        self._half_size = (max(1, w // 2), max(1, h // 2))

    # --------------------------------------------------------------- lifecycle
    def on_activate(self, context: EffectContext | None = None) -> None:
        self._elapsed = 0.0
        self._heart_acc = 0.0
        self._glow_acc = 0.0
        self._sparkle_acc = 0.0
        self._tiny_acc = 0.0
        self._bokeh_acc = 0.0
        self._hearts.clear()
        self._glows.clear()
        self._sparkles.clear()
        self._set_focus(context)
        self._prewarm(0.9)

    def on_deactivate(self) -> None:
        pass

    def clear(self) -> None:
        self._hearts.clear()
        self._glows.clear()
        self._sparkles.clear()

    def _set_focus(self, context: EffectContext | None) -> None:
        w, h = self.width, self.height
        points: list[tuple[float, float]] = []
        if context is not None:
            for cx, cy in context.hand_centers:
                if math.isfinite(cx) and math.isfinite(cy):
                    points.append((float(np.clip(cx, 0.0, 1.0)) * w, float(np.clip(cy, 0.0, 1.0)) * h))
        self._focus_pixels = points[:2]

    def _spawn_center(self) -> tuple[float, float]:
        if self._focus_pixels:
            xs = [p[0] for p in self._focus_pixels]
            ys = [p[1] for p in self._focus_pixels]
            return float(np.mean(xs)), float(np.mean(ys))
        return self.width * 0.5, self.height * 0.52

    # ------------------------------------------------------------------- spawn
    def _pick_heart(self) -> str:
        return str(self._rng.choice(np.array(HEART_VARIANTS), p=HEART_WEIGHTS))

    def _emit_heart(self) -> None:
        if len(self._hearts) >= self.config.love_max_hearts:
            return
        w, h, s, rng = self.width, self.height, self._s, self._rng
        cx, cy = self._spawn_center()
        if rng.random() < 0.76:
            angle = float(rng.uniform(0.0, TAU))
            # Keep a small clearing in the very centre so hearts orbit the
            # subject instead of piling up directly over their face.
            radius = min(1.15, 0.24 + abs(float(rng.normal(0.0, 0.34))))
            x = cx + math.cos(angle) * radius * 0.38 * w
            y = cy + math.sin(angle) * radius * 0.30 * h + 0.05 * h
        else:
            x = float(rng.uniform(0.04, 0.96)) * w
            y = float(rng.uniform(0.78, 1.04)) * h
        x = float(np.clip(x, 0.04 * w, 0.96 * w))
        y = float(np.clip(y, 0.04 * h, 1.03 * h))
        size = float(rng.uniform(56.0, 116.0)) * s
        self._hearts.emit(
            texture=self._pick_heart(),
            x=x,
            y=y,
            vx=float(rng.uniform(-24.0, 24.0)) * s,
            vy=-float(rng.uniform(52.0, 130.0)) * s,
            gravity=-12.0 * s,
            drag=0.05,
            lifetime=float(rng.uniform(2.9, 4.8)),
            size=size,
            end_size=size * float(rng.uniform(1.05, 1.12)),
            rotation=float(rng.uniform(-16.0, 16.0)),
            angular_velocity=float(rng.uniform(-22.0, 22.0)),
            alpha=0.97,
            fade_in=0.28,
            fade_out=1.05,
            additive=False,
            sway_amp=float(rng.uniform(9.0, 32.0)) * s,
            sway_freq=float(rng.uniform(0.25, 0.55)),
            phase=float(rng.uniform(0.0, TAU)),
        )

    def _emit_glow(self) -> None:
        w, h, s, rng = self.width, self.height, self._s, self._rng
        cx, cy = self._spawn_center()
        if rng.random() < 0.72:
            x = cx + float(rng.normal(0.0, 0.17)) * w
            y = cy + float(rng.normal(0.02, 0.15)) * h
        else:
            x = float(rng.uniform(0.03, 0.97)) * w
            y = float(rng.uniform(0.45, 1.03)) * h
        x = float(np.clip(x, 0.02 * w, 0.98 * w))
        y = float(np.clip(y, 0.02 * h, 1.03 * h))
        texture = str(rng.choice(np.array(["glow_pink", "glow_pink", "glow_red", "glow_white"])))
        size = float(rng.uniform(9.0, 30.0)) * s
        self._glows.emit(
            texture=texture,
            x=x,
            y=y,
            vx=float(rng.uniform(-18.0, 18.0)) * s,
            vy=-float(rng.uniform(28.0, 88.0)) * s,
            gravity=-8.0 * s,
            lifetime=float(rng.uniform(1.3, 2.7)),
            size=size,
            end_size=size * float(rng.uniform(0.75, 1.15)),
            alpha=float(rng.uniform(0.55, 0.95)),
            fade_in=0.18,
            fade_out=0.65,
            additive=True,
            sway_amp=float(rng.uniform(5.0, 18.0)) * s,
            sway_freq=float(rng.uniform(0.35, 0.8)),
            phase=float(rng.uniform(0.0, TAU)),
            twinkle=float(rng.uniform(0.2, 0.55)),
            twinkle_freq=float(rng.uniform(1.5, 3.4)),
        )

    def _emit_sparkle(self) -> None:
        w, h, s, rng = self.width, self.height, self._s, self._rng
        cx, cy = self._spawn_center()
        if rng.random() < 0.65:
            x = cx + float(rng.normal(0.0, 0.23)) * w
            y = cy + float(rng.normal(-0.02, 0.20)) * h
        else:
            x = float(rng.uniform(0.02, 0.98)) * w
            y = float(rng.uniform(0.04, 0.96)) * h
        x = float(np.clip(x, 0.015 * w, 0.985 * w))
        y = float(np.clip(y, 0.02 * h, 0.97 * h))
        texture = str(rng.choice(np.array(["sparkle_white", "sparkle_white", "sparkle_pink", "sparkle_gold"])))
        size = float(rng.uniform(10.0, 30.0)) * s
        self._sparkles.emit(
            texture=texture,
            x=x,
            y=y,
            vx=float(rng.uniform(-16.0, 16.0)) * s,
            vy=-float(rng.uniform(8.0, 46.0)) * s,
            lifetime=float(rng.uniform(0.75, 1.65)),
            size=size * 0.55,
            end_size=size,
            rotation=float(rng.uniform(0.0, 360.0)),
            angular_velocity=float(rng.uniform(-75.0, 75.0)),
            alpha=1.0,
            fade_in=0.12,
            fade_out=0.38,
            additive=True,
            sway_amp=float(rng.uniform(3.0, 11.0)) * s,
            sway_freq=float(rng.uniform(0.4, 0.9)),
            phase=float(rng.uniform(0.0, TAU)),
            twinkle=float(rng.uniform(0.45, 0.85)),
            twinkle_freq=float(rng.uniform(2.6, 5.2)),
        )

    def _emit_tiny_heart(self) -> None:
        if len(self._sparkles) >= self._sparkles.capacity - 4:
            return
        w, h, s, rng = self.width, self.height, self._s, self._rng
        cx, cy = self._spawn_center()
        x = float(np.clip(cx + float(rng.normal(0.0, 0.22)) * w, 0.03 * w, 0.97 * w))
        y = float(np.clip(cy + float(rng.normal(0.06, 0.22)) * h, 0.06 * h, 1.0 * h))
        size = float(rng.uniform(13.0, 30.0)) * s
        self._sparkles.emit(
            texture=self._pick_heart(),
            x=x,
            y=y,
            vx=float(rng.uniform(-16.0, 16.0)) * s,
            vy=-float(rng.uniform(36.0, 80.0)) * s,
            gravity=-8.0 * s,
            lifetime=float(rng.uniform(1.7, 2.8)),
            size=size,
            end_size=size * 1.08,
            rotation=float(rng.uniform(-18.0, 18.0)),
            angular_velocity=float(rng.uniform(-36.0, 36.0)),
            alpha=0.92,
            fade_in=0.22,
            fade_out=0.7,
            additive=False,
            sway_amp=float(rng.uniform(6.0, 16.0)) * s,
            sway_freq=float(rng.uniform(0.3, 0.65)),
            phase=float(rng.uniform(0.0, TAU)),
        )

    def _emit_bokeh(self) -> None:
        w, h, s, rng = self.width, self.height, self._s, self._rng
        cx, cy = self._spawn_center()
        x = float(np.clip(cx + float(rng.normal(0.0, 0.26)) * w, 0.0, w))
        y = float(np.clip(cy + float(rng.uniform(-0.15, 0.48)) * h, 0.0, h))
        texture = str(rng.choice(np.array(["bokeh_pink", "bokeh_pink", "bokeh_white"])))
        size = float(rng.uniform(46.0, 132.0)) * s
        self._glows.emit(
            texture=texture,
            x=x,
            y=y,
            vx=float(rng.uniform(-10.0, 10.0)) * s,
            vy=-float(rng.uniform(12.0, 38.0)) * s,
            lifetime=float(rng.uniform(4.0, 6.2)),
            size=size,
            end_size=size * float(rng.uniform(1.05, 1.15)),
            alpha=float(rng.uniform(0.075, 0.16)),
            fade_in=0.8,
            fade_out=1.3,
            additive=True,
            sway_amp=float(rng.uniform(10.0, 26.0)) * s,
            sway_freq=float(rng.uniform(0.12, 0.3)),
            phase=float(rng.uniform(0.0, TAU)),
            twinkle=0.18,
            twinkle_freq=float(rng.uniform(0.5, 1.1)),
        )

    def _emit_all(self, dt: float) -> None:
        self._heart_acc += dt * self.config.love_heart_rate
        while self._heart_acc >= 1.0:
            self._heart_acc -= 1.0
            self._emit_heart()
        self._glow_acc += dt * self.config.love_glow_rate
        while self._glow_acc >= 1.0:
            self._glow_acc -= 1.0
            self._emit_glow()
        self._sparkle_acc += dt * self.config.love_sparkle_rate
        while self._sparkle_acc >= 1.0:
            self._sparkle_acc -= 1.0
            self._emit_sparkle()
        self._tiny_acc += dt * 4.5
        while self._tiny_acc >= 1.0:
            self._tiny_acc -= 1.0
            self._emit_tiny_heart()
        self._bokeh_acc += dt * self.config.love_bokeh_rate
        while self._bokeh_acc >= 1.0:
            self._bokeh_acc -= 1.0
            self._emit_bokeh()

    def _update_particles(self, dt: float) -> None:
        self._hearts.update(dt)
        self._glows.update(dt)
        self._sparkles.update(dt)

    def _prewarm(self, seconds: float) -> None:
        steps = max(1, int(seconds * 30.0))
        dt = seconds / steps
        for _ in range(steps):
            self._emit_all(dt)
            self._update_particles(dt)

    # ------------------------------------------------------------------ update
    def update(self, dt: float, active: bool, context: EffectContext) -> None:
        dt = max(0.0, float(dt))
        self._elapsed += dt
        self._set_focus(context)
        if active:
            self._emit_all(dt)
        self._update_particles(dt)

    # ------------------------------------------------------------------ render
    def render(self, frame: np.ndarray) -> None:
        w, h, s = self.width, self.height, self._s

        # 1. Warm rose grade with a soft half-resolution bloom.
        graded = cv2.LUT(frame, self._lut)
        small = cv2.resize(graded, self._half_size, interpolation=cv2.INTER_AREA)
        sigma = max(1.2, 3.6 * s)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bloom = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(graded, 0.91, bloom, 0.09, 0.0, dst=graded)
        frame[:] = graded

        # 2. Pink light leak around the frame edges.
        cv2.addWeighted(frame, 1.0, self._rose_layer, 0.15, 0.0, dst=frame)

        # 3. Soft pulsing glow around the heart hands (quantised sprite cache).
        pulse = 0.5 + 0.5 * math.sin(self._elapsed * 3.0)
        glow_size = 0.64 * h * (1.0 + 0.035 * math.sin(self._elapsed * 2.3))
        glow_opacity = 0.105 + 0.035 * pulse
        glow_scale = glow_size / self._bank.base_size("hand_glow")
        centers = self._focus_pixels or [(w * 0.5, h * 0.52)]
        for cx, cy in centers:
            self._bank.blit(
                frame,
                "hand_glow",
                0.0,
                glow_scale,
                cx,
                cy,
                glow_opacity,
                additive=True,
            )

        # 4. Bokeh + glowing orbs, then hearts, then sparkles on top.
        self._glows.render(frame, self._bank)
        self._hearts.render(frame, self._bank)
        self._sparkles.render(frame, self._bank)

"""Reusable, pooled particle system and fast sprite blending utilities.

Sprites are stored as BGRA ``uint8`` arrays so they can be blended straight
into OpenCV's BGR frames.  Rotation and scaling use a small bounded cache of
pre-transformed sprites, which keeps per-frame particle rendering cheap.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

TAU = math.pi * 2.0


# ------------------------------------------------------------------ sprite tools
def pil_to_bgra(image: Image.Image) -> np.ndarray:
    """Convert a PIL RGBA image into a BGRA numpy array."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def make_glow_sprite(
    size: int,
    color_rgb: tuple[int, int, int] = (255, 255, 255),
    *,
    power: float = 2.2,
    core_boost: float = 0.0,
) -> np.ndarray:
    """Soft radial glow with a smooth alpha falloff (BGRA)."""
    size = max(2, int(size))
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    xx, yy = np.meshgrid(axis, axis)
    radius = np.sqrt(xx * xx + yy * yy)
    alpha = np.clip(1.0 - radius, 0.0, 1.0) ** power
    alpha = np.clip(alpha, 0.0, 1.0)

    color = np.array(color_rgb[::-1], dtype=np.float32)  # BGR
    rgb = np.empty((size, size, 3), dtype=np.float32)
    rgb[:] = color
    if core_boost > 0.0:
        core = (alpha**3 * core_boost)[..., None]
        rgb = rgb * (1.0 - core) + 255.0 * core

    out = np.empty((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return out


def make_star_sprite(
    size: int = 64,
    *,
    points: int = 4,
    color_rgb: tuple[int, int, int] = (255, 255, 255),
    inner_ratio: float = 0.18,
    glow_strength: float = 0.55,
    glow_color_rgb: Optional[tuple[int, int, int]] = None,
) -> np.ndarray:
    """Anti-aliased star/sparkle with a soft coloured halo (BGRA)."""
    size = max(8, int(size))
    ss = 4
    big = size * ss
    mask_img = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(mask_img)
    cx = cy = (big - 1) / 2.0
    outer = big * 0.46
    inner = outer * inner_ratio
    vertices: list[tuple[float, float]] = []
    for i in range(points * 2):
        radius = outer if i % 2 == 0 else inner
        angle = -math.pi / 2.0 + i * math.pi / points
        vertices.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
    draw.polygon(vertices, fill=255)
    star = np.asarray(mask_img.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    sigma = max(1.0, size * 0.085)
    glow = cv2.GaussianBlur(star, (0, 0), sigmaX=sigma, sigmaY=sigma)
    glow = np.clip(glow * (glow_strength / max(1e-3, float(glow.max()))), 0.0, 1.0)

    star_color = np.array(color_rgb[::-1], dtype=np.float32)
    halo_color = np.array((glow_color_rgb or color_rgb)[::-1], dtype=np.float32)

    out = np.zeros((size, size, 4), dtype=np.uint8)
    use_star = star >= glow
    rgb = np.where(use_star[..., None], star_color, halo_color)
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.maximum(star, glow) * 255.0, 0, 255).astype(np.uint8)
    return out


def _prepare_blend_arrays(
    sprite: np.ndarray, opacity: float, additive: bool
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Pre-multiply a BGRA sprite and build its inverse-alpha mask (OpenCV u8)."""
    alpha = np.ascontiguousarray(sprite[..., 3])
    alpha3 = cv2.merge((alpha, alpha, alpha))
    rgb = np.ascontiguousarray(sprite[..., :3])
    premul = cv2.multiply(rgb, alpha3, scale=float(opacity) / 255.0)
    if additive:
        return premul, None
    inv = cv2.convertScaleAbs(alpha3, alpha=-float(opacity), beta=255.0)
    return premul, inv


def _blend_arrays_into_roi(
    dst: np.ndarray,
    roi: np.ndarray,
    premul: np.ndarray,
    inv: Optional[np.ndarray],
) -> None:
    """Blend pre-multiplied BGR pixels into an ROI using OpenCV SIMD paths."""
    if inv is None:
        cv2.add(roi, premul, dst=roi)
    else:
        tmp = cv2.multiply(roi, inv, scale=1.0 / 255.0)
        cv2.add(tmp, premul, dst=roi)


def blit_sprite(
    dst: np.ndarray,
    sprite: np.ndarray,
    x: float,
    y: float,
    opacity: float = 1.0,
    *,
    additive: bool = False,
) -> None:
    """Alpha-blend or additively blend a BGRA sprite into a BGR frame.

    ``x`` and ``y`` are the top-left corner and may be fractional/negative.
    The heavy lifting is done by OpenCV uint8 operations, which are an order of
    magnitude faster than per-pixel NumPy float blending.
    """
    if opacity <= 0.002 or sprite is None or sprite.size == 0:
        return
    opacity = 1.0 if opacity > 1.0 else float(opacity)
    dh, dw = dst.shape[:2]
    sh, sw = sprite.shape[:2]
    ix = int(round(x))
    iy = int(round(y))

    x0 = max(0, ix)
    y0 = max(0, iy)
    x1 = min(dw, ix + sw)
    y1 = min(dh, iy + sh)
    if x1 <= x0 or y1 <= y0:
        return

    sx0 = x0 - ix
    sy0 = y0 - iy
    sub = sprite[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    premul, inv = _prepare_blend_arrays(sub, opacity, additive)
    roi = dst[y0:y1, x0:x1]
    _blend_arrays_into_roi(dst, roi, premul, inv)


class _BlendEntry:
    __slots__ = ("premul", "inv", "width", "height")

    def __init__(self, premul: np.ndarray, inv: Optional[np.ndarray], width: int, height: int) -> None:
        self.premul = premul
        self.inv = inv
        self.width = width
        self.height = height


# ---------------------------------------------------------------------- sprite bank
class SpriteBank:
    """Stores base sprites and caches quantised rotated/scaled versions.

    A second cache holds pre-multiplied (and inverse-alpha) copies for a small
    set of quantised opacity levels so that drawing a particle costs just one
    or two OpenCV operations on its ROI.
    """

    ANGLE_STEP = 6
    SCALE_STEP = 0.06
    OPACITY_STEPS = 32

    def __init__(self, max_cache_entries: int = 700, max_blend_entries: int = 420) -> None:
        self._textures: dict[str, np.ndarray] = {}
        self._sizes: dict[str, int] = {}
        self._cache: "OrderedDict[tuple[str, int, int], np.ndarray]" = OrderedDict()
        self._blend_cache: "OrderedDict[tuple[str, int, int, int, bool], _BlendEntry]" = OrderedDict()
        self.max_cache_entries = int(max_cache_entries)
        self.max_blend_entries = int(max_blend_entries)

    def add(self, name: str, sprite: np.ndarray) -> None:
        if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4:
            raise ValueError("Sprites must be BGRA arrays with shape (h, w, 4)")
        self._textures[name] = np.ascontiguousarray(sprite, dtype=np.uint8)
        self._sizes[name] = int(max(sprite.shape[0], sprite.shape[1]))

    def has(self, name: str) -> bool:
        return name in self._textures

    def base(self, name: str) -> np.ndarray:
        return self._textures[name]

    def base_size(self, name: str) -> int:
        return self._sizes[name]

    def clear_cache(self) -> None:
        self._cache.clear()
        self._blend_cache.clear()

    def _quantize(self, angle_deg: float, scale: float) -> tuple[int, int]:
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0.0:
            scale = 0.001
        scale = min(scale, 6.0)
        angle_bucket = int(round((float(angle_deg) % 360.0) / self.ANGLE_STEP)) * self.ANGLE_STEP % 360
        scale_bucket = int(round(scale / self.SCALE_STEP))
        if scale_bucket < 1:
            scale_bucket = 1
        return angle_bucket, scale_bucket

    def _transformed_bucket(self, name: str, angle_bucket: int, scale_bucket: int) -> np.ndarray:
        base = self._textures[name]
        if angle_bucket == 0 and scale_bucket == 100:
            return base

        key = (name, angle_bucket, scale_bucket)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        h, w = base.shape[:2]
        s = scale_bucket * self.SCALE_STEP
        theta = math.radians(angle_bucket)
        c, sn = abs(math.cos(theta)), abs(math.sin(theta))
        nw = max(1, int(round(w * c * s + h * sn * s)))
        nh = max(1, int(round(w * sn * s + h * c * s)))
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -float(angle_bucket), s)
        matrix[0, 2] += nw / 2.0 - w / 2.0
        matrix[1, 2] += nh / 2.0 - h / 2.0
        out = cv2.warpAffine(
            base,
            matrix,
            (nw, nh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        out = np.ascontiguousarray(out)
        self._cache[key] = out
        if len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)
        return out

    def transformed(self, name: str, angle_deg: float = 0.0, scale: float = 1.0) -> np.ndarray:
        """Return a cached sprite rotated (clockwise degrees) and scaled."""
        angle_bucket, scale_bucket = self._quantize(angle_deg, scale)
        return self._transformed_bucket(name, angle_bucket, scale_bucket)

    def _blend_entry(
        self, name: str, angle_bucket: int, scale_bucket: int, opacity: float, additive: bool
    ) -> _BlendEntry:
        level = int(round(opacity * self.OPACITY_STEPS))
        level = max(1, min(self.OPACITY_STEPS, level))
        key = (name, angle_bucket, scale_bucket, level, bool(additive))
        cached = self._blend_cache.get(key)
        if cached is not None:
            self._blend_cache.move_to_end(key)
            return cached

        base = self._transformed_bucket(name, angle_bucket, scale_bucket)
        premul, inv = _prepare_blend_arrays(base, level / self.OPACITY_STEPS, additive)
        entry = _BlendEntry(premul, inv, int(base.shape[1]), int(base.shape[0]))
        self._blend_cache[key] = entry
        if len(self._blend_cache) > self.max_blend_entries:
            self._blend_cache.popitem(last=False)
        return entry

    def blit(
        self,
        dst: np.ndarray,
        name: str,
        angle_deg: float,
        scale: float,
        center_x: float,
        center_y: float,
        opacity: float = 1.0,
        *,
        additive: bool = False,
    ) -> None:
        """Draw a cached, rotated/scaled sprite centred at ``(center_x, center_y)``."""
        if opacity <= 0.002 or name not in self._textures:
            return
        opacity = 1.0 if opacity > 1.0 else float(opacity)
        angle_bucket, scale_bucket = self._quantize(angle_deg, scale)
        entry = self._blend_entry(name, angle_bucket, scale_bucket, opacity, additive)

        dh, dw = dst.shape[:2]
        ix = int(round(center_x - entry.width * 0.5))
        iy = int(round(center_y - entry.height * 0.5))
        x0 = max(0, ix)
        y0 = max(0, iy)
        x1 = min(dw, ix + entry.width)
        y1 = min(dh, iy + entry.height)
        if x1 <= x0 or y1 <= y0:
            return

        sx0 = x0 - ix
        sy0 = y0 - iy
        w = x1 - x0
        h = y1 - y0
        roi = dst[y0:y1, x0:x1]
        if sx0 == 0 and sy0 == 0 and w == entry.width and h == entry.height:
            premul = entry.premul
            inv = entry.inv
        else:
            premul = np.ascontiguousarray(entry.premul[sy0 : sy0 + h, sx0 : sx0 + w])
            inv = None if entry.inv is None else np.ascontiguousarray(entry.inv[sy0 : sy0 + h, sx0 : sx0 + w])
        _blend_arrays_into_roi(dst, roi, premul, inv)


# ------------------------------------------------------------------------ particle
@dataclass(slots=True)
class Particle:
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    gravity: float = 0.0
    drag: float = 0.0
    age: float = 0.0
    lifetime: float = 1.0
    size: float = 16.0
    end_size: float = 16.0
    rotation: float = 0.0
    angular_velocity: float = 0.0
    alpha: float = 1.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    texture: str = "glow"
    additive: bool = False
    sway_amp: float = 0.0
    sway_freq: float = 0.0
    phase: float = 0.0
    twinkle: float = 0.0
    twinkle_freq: float = 3.0
    tag: int = 0


class ParticleSystem:
    """Pooled particle manager with lifetime, motion and alpha handling.

    Expired particles are returned to an internal free list and reused, so a
    long-running session does not keep allocating memory.  The number of live
    particles never exceeds ``capacity``.
    """

    def __init__(self, capacity: int = 256) -> None:
        self.capacity = max(1, int(capacity))
        self._active: list[Particle] = []
        self._pool: list[Particle] = []
        self.emitted_total = 0

    def __len__(self) -> int:
        return len(self._active)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def pool_count(self) -> int:
        return len(self._pool)

    @property
    def particles(self) -> tuple[Particle, ...]:
        return tuple(self._active)

    def clear(self) -> None:
        for particle in self._active:
            self._pool.append(particle)
        self._active.clear()

    def emit(
        self,
        *,
        texture: str,
        x: float,
        y: float,
        vx: float = 0.0,
        vy: float = 0.0,
        ax: float = 0.0,
        ay: float = 0.0,
        gravity: float = 0.0,
        drag: float = 0.0,
        lifetime: float = 1.0,
        size: float = 16.0,
        end_size: Optional[float] = None,
        rotation: float = 0.0,
        angular_velocity: float = 0.0,
        alpha: float = 1.0,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        additive: bool = False,
        sway_amp: float = 0.0,
        sway_freq: float = 0.0,
        phase: float = 0.0,
        twinkle: float = 0.0,
        twinkle_freq: float = 3.0,
        tag: int = 0,
    ) -> Optional[Particle]:
        if len(self._active) >= self.capacity:
            return None
        if self._pool:
            p = self._pool.pop()
        else:
            p = Particle()
        p.x = float(x)
        p.y = float(y)
        p.vx = float(vx)
        p.vy = float(vy)
        p.ax = float(ax)
        p.ay = float(ay)
        p.gravity = float(gravity)
        p.drag = float(drag)
        p.age = 0.0
        p.lifetime = max(0.02, float(lifetime))
        p.size = float(size)
        p.end_size = float(size if end_size is None else end_size)
        p.rotation = float(rotation)
        p.angular_velocity = float(angular_velocity)
        p.alpha = float(alpha)
        p.fade_in = max(0.0, float(fade_in))
        p.fade_out = max(0.0, float(fade_out))
        p.texture = texture
        p.additive = bool(additive)
        p.sway_amp = float(sway_amp)
        p.sway_freq = float(sway_freq)
        p.phase = float(phase)
        p.twinkle = float(twinkle)
        p.twinkle_freq = float(twinkle_freq)
        p.tag = int(tag)
        self._active.append(p)
        self.emitted_total += 1
        return p

    def update(self, dt: float) -> None:
        if dt <= 0.0:
            return
        alive: list[Particle] = []
        pool = self._pool
        for p in self._active:
            p.age += dt
            if p.age >= p.lifetime:
                pool.append(p)
                continue
            if p.drag > 0.0:
                factor = math.exp(-p.drag * dt)
                p.vx *= factor
                p.vy *= factor
            p.vx += p.ax * dt
            p.vy += (p.ay + p.gravity) * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.rotation += p.angular_velocity * dt
            alive.append(p)
        self._active = alive

    def render(self, frame: np.ndarray, bank: SpriteBank, opacity: float = 1.0) -> None:
        if opacity <= 0.002:
            return
        for p in self._active:
            t = p.age / p.lifetime
            a = p.alpha
            if p.fade_in > 0.0 and p.age < p.fade_in:
                a *= p.age / p.fade_in
            remaining = p.lifetime - p.age
            if p.fade_out > 0.0 and remaining < p.fade_out:
                a *= remaining / p.fade_out
            if p.twinkle > 0.0:
                wave = 0.5 + 0.5 * math.sin(TAU * p.twinkle_freq * p.age + p.phase)
                a *= (1.0 - p.twinkle) + p.twinkle * wave
            a *= opacity
            if a <= 0.004:
                continue

            size = p.size + (p.end_size - p.size) * t
            if size < 1.0:
                continue
            if not bank.has(p.texture):
                continue
            draw_x = p.x + p.sway_amp * math.sin(TAU * p.sway_freq * p.age + p.phase)
            draw_y = p.y
            bank.blit(
                frame,
                p.texture,
                p.rotation,
                size / bank.base_size(p.texture),
                draw_x,
                draw_y,
                a,
                additive=p.additive,
            )

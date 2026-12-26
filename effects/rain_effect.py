"""Cinematic rainstorm effect: storm grade, clouds, fog, rain, splashes, lightning."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from config import EffectsConfig
from effects.base import BaseEffect, EffectContext
from effects.particle_system import (
    ParticleSystem,
    SpriteBank,
    make_glow_sprite,
)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _cloud_tile(width: int, height: int, rng: np.random.Generator, blobs: int = 46) -> np.ndarray:
    """Tileable-in-x soft cloud noise built from wrapped gaussian blobs.

    The noise is generated at reduced resolution and upscaled, which keeps
    start-up fast while remaining perfectly smooth for atmospheric layers.
    """
    width = max(8, int(width))
    height = max(8, int(height))
    gen_w = max(64, width // 3)
    gen_h = max(32, height // 3)
    tex = np.zeros((gen_h, gen_w), dtype=np.float32)
    for _ in range(blobs):
        cx = float(rng.uniform(0.0, gen_w))
        cy = float(rng.uniform(-0.05, 0.85) * gen_h)
        rx = float(rng.uniform(0.07, 0.20) * gen_w)
        ry = float(rng.uniform(0.12, 0.34) * gen_h)
        amp = float(rng.uniform(0.35, 1.0))
        span_x = int(rx * 2.7)
        span_y = int(ry * 2.7)
        x_idx = (np.arange(int(cx) - span_x, int(cx) + span_x + 1) % gen_w)
        y0 = max(0, int(cy) - span_y)
        y1 = min(gen_h, int(cy) + span_y + 1)
        if y1 <= y0:
            continue
        yy = np.arange(y0, y1, dtype=np.float32)
        dx = (np.arange(int(cx) - span_x, int(cx) + span_x + 1, dtype=np.float32) - cx) / rx
        dy = (yy - cy) / ry
        g = amp * np.exp(-0.5 * (dy[:, None] ** 2 + dx[None, :] ** 2))
        np.add.at(tex, (np.arange(y0, y1)[:, None], x_idx[None, :]), g)
    sigma_x = max(1.0, gen_w * 0.004)
    sigma_y = max(1.0, gen_h * 0.018)
    tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    high = float(np.percentile(tex, 97)) or 1.0
    tex = np.clip(tex / high, 0.0, 1.0).astype(np.float32)
    if (gen_w, gen_h) != (width, height):
        tex = cv2.resize(tex, (width, height), interpolation=cv2.INTER_LINEAR)
    return tex


def _atmosphere_layers(
    tex: np.ndarray,
    env: np.ndarray,
    color_bgr: tuple[float, float, float],
    opacity: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute uint8 inverse-alpha and pre-multiplied-colour double tiles.

    Both arrays are twice the screen width so any horizontal scroll offset is
    a zero-copy slice.  Per-frame compositing then uses two fast OpenCV calls.
    """
    alpha = np.clip(tex * env * float(opacity), 0.0, 1.0).astype(np.float32)
    alpha_u8 = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha3 = cv2.merge((alpha_u8, alpha_u8, alpha_u8))
    inv = cv2.convertScaleAbs(alpha3, alpha=-1.0, beta=255.0)
    add = np.empty_like(alpha3)
    for c in range(3):
        add[..., c] = np.clip(alpha * float(color_bgr[c]), 0.0, 255.0).astype(np.uint8)
    inv2 = np.ascontiguousarray(np.concatenate((inv, inv), axis=1))
    add2 = np.ascontiguousarray(np.concatenate((add, add), axis=1))
    return inv2, add2


class RainEffect(BaseEffect):
    """A dramatic, full-screen rainstorm with occasional lightning."""

    def __init__(
        self,
        width: int,
        height: int,
        config: Optional[EffectsConfig] = None,
    ) -> None:
        super().__init__(width, height, seed=7)
        self.config = config or EffectsConfig()
        self._rng = np.random.default_rng(20240517)
        self._elapsed = 0.0
        self._flash = 0.0
        self._next_lightning = 1.0
        self._pending_flashes: list[tuple[float, float]] = []
        self._bolt_polylines: list[tuple[np.ndarray, int]] = []
        self._bolt_born = -10.0
        self._bolt_duration = 0.24
        self._splash_acc = 0.0

        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        w, h = self.width, self.height
        self._s = max(0.45, h / 720.0)
        s = self._s
        area_factor = max(0.38, (w * h) / float(1280 * 720))
        count = max(120, int(round(self.config.rain_drop_count * area_factor)))

        self._bank = SpriteBank()
        self._bank.add(
            "glow_rain",
            make_glow_sprite(64, (170, 214, 255), power=2.4, core_boost=0.35),
        )
        self._splashes = ParticleSystem(capacity=self.config.rain_splash_capacity)

        # ------------------------------------------------------------- raindrops
        layer_counts = [
            int(round(count * 0.46)),
            int(round(count * 0.39)),
        ]
        layer_counts.append(max(20, count - sum(layer_counts)))
        n = sum(layer_counts)

        speed = np.empty(n, dtype=np.float32)
        length = np.empty(n, dtype=np.float32)
        thickness = np.empty(n, dtype=np.int32)
        brightness = np.empty(n, dtype=np.float32)
        wind_ratio = np.empty(n, dtype=np.float32)

        idx = 0
        specs = [
            # count, speed range, length range, thickness choices, brightness range, wind ratio range
            (layer_counts[0], (640, 960), (11, 22), (1,), (90, 142), (-0.24, -0.18)),
            (layer_counts[1], (960, 1380), (22, 40), (1, 2), (150, 204), (-0.27, -0.21)),
            (layer_counts[2], (1400, 2050), (44, 80), (2, 3), (212, 255), (-0.30, -0.23)),
        ]
        for c, speed_rng, length_rng, thick_choices, bright_rng, wind_rng in specs:
            sl = slice(idx, idx + c)
            speed[sl] = self._rng.uniform(*speed_rng, c) * s
            length[sl] = self._rng.uniform(*length_rng, c) * s
            thickness[sl] = self._rng.choice(np.array(thick_choices, dtype=np.int32), c)
            brightness[sl] = self._rng.uniform(*bright_rng, c)
            wind_ratio[sl] = self._rng.uniform(*wind_rng, c)
            idx += c

        self._speed = speed
        self._length = length
        self._thickness = thickness
        self._wind_ratio = wind_ratio
        self._wind = wind_ratio * speed
        b = np.clip(brightness, 0, 255).astype(np.int32)
        # Cool blue-white streaks (BGR).
        self._colors = np.stack(
            [b, np.clip(b * 0.93, 0, 255).astype(np.int32), np.clip(b * 0.82, 0, 255).astype(np.int32)],
            axis=1,
        ).astype(np.uint8)
        self._x = self._rng.uniform(-0.12 * w, 1.12 * w, n).astype(np.float32)
        self._y = self._rng.uniform(-length, h + length * 0.2).astype(np.float32)
        self._drop_count = n

        # ---------------------------------------------------------------- grading
        # A blue-steel storm look that also neutralises warm indoor lighting.
        # Each output row is a mix of luminance and the original channel, so
        # the subject stays clearly visible while reds are pulled down and
        # blues lifted (channels are BGR).
        lb, lg, lr = 0.114, 0.587, 0.299
        self._grade_matrix = np.array(
            [
                [0.98 * lb + 0.08, 0.98 * lg, 0.98 * lr],
                [0.90 * lb, 0.90 * lg + 0.04, 0.90 * lr],
                [0.74 * lb, 0.74 * lg, 0.74 * lr + 0.05],
            ],
            dtype=np.float32,
        )

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        radius = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)
        edge = _smoothstep(0.32, 1.04, radius)
        vignette = np.clip(1.0 - 0.44 * edge, 0.0, 1.0)
        self._vignette = np.repeat((vignette * 255.0).astype(np.uint8)[..., None], 3, axis=2)

        # ----------------------------------------------------------------- clouds
        cloud_h = int(round(h * 0.52))
        self._cloud_h = cloud_h
        cloud_back = _cloud_tile(w, cloud_h, self._rng, blobs=50)
        cloud_front = _cloud_tile(w, cloud_h, self._rng, blobs=40)
        cloud_y = np.linspace(0.0, 1.0, cloud_h, dtype=np.float32)[:, None]
        cloud_env = np.clip(1.0 - cloud_y**1.7, 0.0, 1.0)
        # Double-width pre-multiplied tiles make horizontal scrolling a
        # zero-copy slice; compositing is two fast OpenCV calls per layer.
        self._cloud_back_layers = _atmosphere_layers(
            cloud_back, cloud_env, (66.0, 54.0, 46.0), 0.78
        )
        self._cloud_front_layers = _atmosphere_layers(
            cloud_front, cloud_env, (102.0, 88.0, 76.0), 0.46
        )

        # -------------------------------------------------------------------- fog
        fog_tex = _cloud_tile(w, h, self._rng, blobs=36)
        fog_y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        fog_env = _smoothstep(0.42, 0.98, fog_y)
        self._fog_layers = _atmosphere_layers(
            fog_tex, fog_env, (168.0, 158.0, 148.0), 0.17
        )

        self._rain_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        self._bolt_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        self._flash_layer = np.full((h, w, 3), (255, 238, 218), dtype=np.uint8)

    # --------------------------------------------------------------- lifecycle
    def on_activate(self, context: EffectContext | None = None) -> None:
        self._elapsed = 0.0
        self._flash = 0.0
        self._pending_flashes.clear()
        self._bolt_polylines.clear()
        self._bolt_born = -10.0
        self._next_lightning = float(self._rng.uniform(0.9, 1.9))
        self._splashes.clear()
        self._splash_acc = 0.0

    def on_deactivate(self) -> None:
        self._pending_flashes.clear()

    def clear(self) -> None:
        self._splashes.clear()

    # ------------------------------------------------------------------ update
    def _trigger_lightning(self) -> None:
        self._flash = max(self._flash, 1.0)
        self._pending_flashes = [
            (self._elapsed + float(self._rng.uniform(0.07, 0.15)), float(self._rng.uniform(0.55, 0.82)))
        ]
        if self._rng.random() < 0.45:
            self._pending_flashes.append(
                (self._elapsed + float(self._rng.uniform(0.22, 0.34)), float(self._rng.uniform(0.35, 0.55)))
            )
        self._bolt_born = self._elapsed
        self._bolt_polylines = self._make_bolt()
        self._next_lightning = self._elapsed + float(self._rng.uniform(2.7, 5.6))

    def _make_bolt(self) -> list[tuple[np.ndarray, int]]:
        w, h = self.width, self.height
        rng = self._rng
        x = float(rng.uniform(0.16 * w, 0.84 * w))
        end_x = float(np.clip(x + rng.normal(0.0, 0.09 * w), 0.08 * w, 0.92 * w))
        end_y = float(rng.uniform(0.60 * h, 0.82 * h))
        segments = 12
        pts: list[list[float]] = [[x, 0.015 * h]]
        for i in range(1, segments + 1):
            t = i / segments
            jitter = float(rng.normal(0.0, 0.030 * w))
            px = x + (end_x - x) * t + jitter
            py = 0.015 * h + (end_y - 0.015 * h) * t
            pts.append([px, py])
        polylines: list[tuple[np.ndarray, int]] = [(np.array(pts, dtype=np.float32), 0)]

        for _ in range(int(rng.integers(2, 4))):
            start_i = int(rng.integers(2, max(3, segments - 2)))
            sx, sy = pts[start_i]
            direction = 1.0 if rng.random() < 0.5 else -1.0
            branch = [[sx, sy]]
            bx, by = sx, sy
            for _step in range(int(rng.integers(4, 7))):
                bx += direction * float(rng.uniform(0.02, 0.055)) * w
                by += float(rng.uniform(0.025, 0.055)) * h
                branch.append([bx, by])
            polylines.append((np.array(branch, dtype=np.float32), 1))
        return polylines

    def _emit_splashes(self, dt: float) -> None:
        w, h = self.width, self.height
        s = self._s
        self._splash_acc += dt * 30.0
        count = int(self._splash_acc)
        if count <= 0:
            return
        self._splash_acc -= count
        rng = self._rng
        for _ in range(count):
            x = float(rng.uniform(0.02 * w, 0.98 * w))
            y = float(h - rng.uniform(0.0, 0.055 * h))
            self._splashes.emit(
                texture="glow_rain",
                x=x,
                y=y,
                vx=float(rng.uniform(-28.0, 28.0)) * s,
                vy=float(-rng.uniform(45.0, 135.0)) * s,
                gravity=310.0 * s,
                lifetime=float(rng.uniform(0.26, 0.52)),
                size=float(rng.uniform(7.0, 19.0)) * s,
                end_size=float(rng.uniform(1.5, 4.0)) * s,
                alpha=float(rng.uniform(0.42, 0.72)),
                fade_out=0.2,
                additive=True,
                tag=1,
            )

    def update(self, dt: float, active: bool, context: EffectContext) -> None:
        dt = max(0.0, float(dt))
        self._elapsed += dt
        s = self._s
        w, h = self.width, self.height

        # Lightning flashes decay quickly and may have a follow-up pulse.
        self._flash = max(0.0, self._flash * math.exp(-dt * 10.0) - dt * 0.04)
        if self._pending_flashes:
            remaining: list[tuple[float, float]] = []
            for due, strength in self._pending_flashes:
                if self._elapsed >= due:
                    self._flash = max(self._flash, strength)
                else:
                    remaining.append((due, strength))
            self._pending_flashes = remaining

        if active and self._elapsed >= self._next_lightning:
            self._trigger_lightning()

        # Raindrop motion (wrap seamlessly).
        self._y += self._speed * dt
        margin = 0.14 * w
        span = w + 2.0 * margin
        self._x = (self._x + self._wind * dt + margin) % span - margin
        reset = self._y > h + self._length * 0.4
        if np.any(reset):
            n_reset = int(np.count_nonzero(reset))
            self._y[reset] = -self._length[reset] - self._rng.uniform(0.0, 0.10 * h, n_reset)
            self._x[reset] = self._rng.uniform(-margin, w + margin, n_reset)

        if active:
            self._emit_splashes(dt)
        self._splashes.update(dt)

    # ------------------------------------------------------------------ render
    @staticmethod
    def _composite_layers(
        region: np.ndarray, layers: tuple[np.ndarray, np.ndarray], shift: int, width: int
    ) -> None:
        """region = region * inverse_alpha + pre_multiplied_colour (uint8 SIMD)."""
        inv2, add2 = layers
        inv = inv2[:, shift : shift + width]
        add = add2[:, shift : shift + width]
        cv2.multiply(region, inv, scale=1.0 / 255.0, dst=region)
        cv2.add(region, add, dst=region)

    def _render_clouds(self, frame: np.ndarray) -> None:
        w, s = self.width, self._s
        region = frame[: self._cloud_h]
        shift_back = int(self._elapsed * 9.0 * s) % w
        self._composite_layers(region, self._cloud_back_layers, shift_back, w)
        shift_front = int(-self._elapsed * 16.0 * s) % w
        self._composite_layers(region, self._cloud_front_layers, shift_front, w)

    def _render_fog(self, frame: np.ndarray) -> None:
        shift = int(self._elapsed * 18.0 * self._s) % self.width
        self._composite_layers(frame, self._fog_layers, shift, self.width)

    def _render_rain(self, frame: np.ndarray) -> None:
        overlay = self._rain_overlay
        overlay[:] = 0
        xs = self._x
        ys = self._y
        lengths = self._length
        ratios = self._wind_ratio
        colors = self._colors
        thicknesses = self._thickness
        h, w = self.height, self.width
        for i in range(self._drop_count):
            y2 = int(ys[i])
            x2 = int(xs[i])
            if y2 < -2 or y2 > h + 2:
                continue
            length = lengths[i]
            y1 = int(y2 - length)
            x1 = int(x2 - ratios[i] * length)
            if (x1 < -4 and x2 < -4) or (x1 > w + 4 and x2 > w + 4):
                continue
            cv2.line(
                overlay,
                (x1, y1),
                (x2, y2),
                (int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])),
                int(thicknesses[i]),
                cv2.LINE_AA,
            )
        cv2.addWeighted(frame, 1.0, overlay, 0.88, 0.0, dst=frame)

    def _render_lightning(self, frame: np.ndarray) -> None:
        if self._flash > 0.004:
            cv2.addWeighted(
                frame, 1.0, self._flash_layer, float(min(0.52, 0.50 * self._flash)), 0.0, dst=frame
            )
        age = self._elapsed - self._bolt_born
        if not self._bolt_polylines or age < 0.0 or age > self._bolt_duration:
            return
        overlay = self._bolt_overlay
        overlay[:] = 0
        s = self._s
        for pts, kind in self._bolt_polylines:
            arr = pts.reshape(-1, 1, 2).astype(np.int32)
            if kind == 0:
                cv2.polylines(overlay, [arr], False, (255, 186, 110), max(3, int(10 * s)), cv2.LINE_AA)
                cv2.polylines(overlay, [arr], False, (255, 236, 196), max(2, int(5 * s)), cv2.LINE_AA)
                cv2.polylines(overlay, [arr], False, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
            else:
                cv2.polylines(overlay, [arr], False, (255, 190, 120), max(2, int(5 * s)), cv2.LINE_AA)
                cv2.polylines(overlay, [arr], False, (255, 240, 210), max(1, int(2 * s)), cv2.LINE_AA)
        fade = max(0.0, 1.0 - age / self._bolt_duration) ** 0.65
        flicker = 0.72 + 0.28 * abs(math.sin(age * 95.0))
        alpha = float(np.clip(fade * flicker, 0.0, 1.0))
        cv2.addWeighted(overlay, alpha, frame, 1.0, 0.0, dst=frame)

    def render(self, frame: np.ndarray) -> None:
        # 1. Dark, cool cinematic storm grade and vignette.
        graded = cv2.transform(frame, self._grade_matrix)
        cv2.multiply(graded, self._vignette, scale=1.0 / 255.0, dst=graded)
        frame[:] = graded

        # 2. Storm atmosphere.
        self._render_clouds(frame)
        self._render_fog(frame)

        # 3. Rain streaks (hundreds of drops in three depth layers).
        self._render_rain(frame)

        # 4. Lightning, then splashes in front.
        self._render_lightning(frame)
        self._splashes.render(frame, self._bank)

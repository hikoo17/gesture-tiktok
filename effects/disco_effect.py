"""Disco party effect: RGB spotlights, lasers, neon floor, equalizer and stars."""

from __future__ import annotations

import colorsys
import math
from typing import Optional, Sequence

import cv2
import numpy as np

from config import EffectsConfig
from effects.base import BaseEffect, EffectContext
from effects.particle_system import (
    ParticleSystem,
    SpriteBank,
    make_glow_sprite,
    make_star_sprite,
)

TAU = math.pi * 2.0


def _scaled(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        int(max(0, min(255, round(color[0] * factor)))),
        int(max(0, min(255, round(color[1] * factor)))),
        int(max(0, min(255, round(color[2] * factor)))),
    )


def _lighten(color: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    """Blend a colour towards white by ``amount`` in [0, 1]."""
    return (
        int(min(255, color[0] + (255 - color[0]) * amount)),
        int(min(255, color[1] + (255 - color[1]) * amount)),
        int(min(255, color[2] + (255 - color[2]) * amount)),
    )


class DiscoEffect(BaseEffect):
    """Beat-synchronised, colourful disco lighting and particle show."""

    def __init__(
        self,
        width: int,
        height: int,
        config: Optional[EffectsConfig] = None,
    ) -> None:
        super().__init__(width, height, seed=17)
        self.config = config or EffectsConfig()
        self._rng = np.random.default_rng(20240921)
        self._elapsed = 0.0
        self._beat = 0.0
        self._beat_phase = 0.0
        self._beat_env = 1.0
        self._beat_index = 0
        self._strobe = 0.0
        self._star_acc = 0.0
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        w, h = self.width, self.height
        s = max(0.45, h / 720.0)
        self._s = s
        self._bank = SpriteBank()

        # HSV palette (BGR) for continuously cycling neon colours.
        palette = np.zeros((360, 3), dtype=np.uint8)
        for i in range(360):
            r, g, b = colorsys.hsv_to_rgb(i / 360.0, 1.0, 1.0)
            palette[i] = (int(b * 255), int(g * 255), int(r * 255))
        self._palette = palette

        self._bank.add("glow_white", make_glow_sprite(64, (255, 255, 255), power=2.3, core_boost=0.65))
        self._bank.add("glow_cyan", make_glow_sprite(64, (70, 232, 255), power=2.2, core_boost=0.45))
        self._bank.add("glow_magenta", make_glow_sprite(64, (255, 70, 225), power=2.2, core_boost=0.40))
        self._bank.add("glow_gold", make_glow_sprite(64, (255, 208, 80), power=2.2, core_boost=0.40))
        self._bank.add(
            "star4_white",
            make_star_sprite(64, points=4, color_rgb=(255, 255, 255), inner_ratio=0.11, glow_strength=0.72, glow_color_rgb=(150, 225, 255)),
        )
        self._bank.add(
            "star4_pink",
            make_star_sprite(64, points=4, color_rgb=(255, 225, 248), inner_ratio=0.13, glow_strength=0.78, glow_color_rgb=(255, 72, 210)),
        )
        self._bank.add(
            "star4_cyan",
            make_star_sprite(64, points=4, color_rgb=(225, 250, 255), inner_ratio=0.13, glow_strength=0.78, glow_color_rgb=(60, 220, 255)),
        )
        self._bank.add(
            "star4_gold",
            make_star_sprite(64, points=4, color_rgb=(255, 250, 220), inner_ratio=0.13, glow_strength=0.78, glow_color_rgb=(255, 188, 60)),
        )
        self._bank.add(
            "star5_gold",
            make_star_sprite(64, points=5, color_rgb=(255, 240, 180), inner_ratio=0.45, glow_strength=0.65, glow_color_rgb=(255, 170, 50)),
        )
        self._star_textures = np.array(
            [
                "star4_white", "star4_white", "star4_pink", "star4_pink",
                "star4_cyan", "star4_cyan", "star4_gold", "star5_gold",
                "glow_white", "glow_cyan", "glow_magenta", "glow_gold",
            ]
        )
        self._particles = ParticleSystem(capacity=self.config.disco_star_capacity)

        # ------------------------------------------------------ ambient colour wash
        gh = max(8, h // 14)
        gw = max(12, w // 14)
        self._ambient_size = (gw, gh)
        xs = (np.arange(gw, dtype=np.float32) + 0.5) / gw
        ys = (np.arange(gh, dtype=np.float32) + 0.5) / gh
        self._ambient_x, self._ambient_y = np.meshgrid(xs, ys)

        # ------------------------------------------------------------- spotlight rig
        self._beams = (
            {"sx": 0.07, "color": (46, 46, 255), "speed": 0.63, "phase": 0.2, "amp": 0.38, "spread": 0.115},
            {"sx": 0.27, "color": (48, 255, 72), "speed": -0.78, "phase": 1.7, "amp": 0.34, "spread": 0.105},
            {"sx": 0.50, "color": (255, 96, 44), "speed": 0.56, "phase": 3.1, "amp": 0.42, "spread": 0.125},
            {"sx": 0.73, "color": (255, 48, 224), "speed": -0.69, "phase": 4.4, "amp": 0.34, "spread": 0.105},
            {"sx": 0.93, "color": (48, 208, 255), "speed": 0.84, "phase": 5.3, "amp": 0.38, "spread": 0.115},
        )

        # ------------------------------------------------------------------- lasers
        self._lasers = []
        for i in range(8):
            left = i < 4
            self._lasers.append(
                {
                    "source": (0.05 * w if left else 0.95 * w, (0.21 + 0.045 * (i % 4)) * h),
                    "phase": i * 1.618 + (0.4 if left else 2.3),
                    "speed": 0.72 + 0.075 * (i % 4),
                    "hue_offset": i * 43.0,
                }
            )

        # ---------------------------------------------------------------- equalizer
        self._eq_bars = 26
        self._eq_area_w = min(0.48 * w, 680.0 * s)
        self._eq_baseline = int(h - 102.0 * s)
        self._eq_max_h = int(76.0 * s)
        self._eq_heights = np.full(self._eq_bars, 0.25, dtype=np.float32)
        self._eq_weights = np.exp(-np.arange(self._eq_bars, dtype=np.float32) / 6.5)
        self._eq_weights = 0.35 + 0.65 * self._eq_weights

        self._soft_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        self._hard_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        self._white_layer = np.full((h, w, 3), 255, dtype=np.uint8)

        # Static perspective floor lines (dynamic rows are added per frame).
        self._horizon = int(h * 0.74)
        self._floor_soft = np.zeros((h, w, 3), dtype=np.uint8)
        self._floor_hard = np.zeros((h, w, 3), dtype=np.uint8)
        self._floor_cyan = (255, 220, 60)
        self._floor_magenta = (255, 60, 210)
        self._draw_static_floor()

    def _draw_static_floor(self) -> None:
        w, h, s = self.width, self.height, self._s
        horizon = self._horizon
        vp_x = w * 0.5
        for i in range(-9, 10):
            xb = int(vp_x + i * (w / 8.5))
            color = self._floor_cyan if i % 2 == 0 else self._floor_magenta
            pts = ((xb, h), (int(vp_x), horizon))
            cv2.line(
                self._floor_soft, pts[0], pts[1],
                _scaled(color, 0.16), max(4, int(8 * s)), cv2.LINE_AA,
            )
            cv2.line(
                self._floor_hard, pts[0], pts[1],
                _scaled(color, 0.52), max(1, int(2 * s)), cv2.LINE_AA,
            )
        cv2.line(
            self._floor_hard, (0, horizon), (w, horizon),
            _scaled(self._floor_cyan, 0.36), max(1, int(2 * s)), cv2.LINE_AA,
        )

    # --------------------------------------------------------------- lifecycle
    def on_activate(self, context: EffectContext | None = None) -> None:
        self._elapsed = 0.0
        self._star_acc = 0.0
        self._particles.clear()
        self._eq_heights = (0.28 + 0.34 * self._eq_weights * self._rng.uniform(0.6, 1.0, self._eq_bars)).astype(np.float32)
        self._compute_beat()
        self._prewarm(0.9)

    def on_deactivate(self) -> None:
        pass

    def clear(self) -> None:
        self._particles.clear()

    # ------------------------------------------------------------------ helpers
    def _compute_beat(self) -> None:
        bpm = max(1.0, float(self.config.disco_bpm))
        self._beat = self._elapsed * bpm / 60.0
        self._beat_index = int(math.floor(self._beat))
        self._beat_phase = self._beat - self._beat_index
        self._beat_env = math.exp(-self._beat_phase * 4.7)
        # A subtle strobe on the fourth beat of each bar (downbeat).
        self._strobe = self._beat_env if (self._beat_index % 4 == 3) else 0.0

    def _prewarm(self, seconds: float) -> None:
        steps = max(1, int(seconds * 30.0))
        dt = seconds / steps
        for _ in range(steps):
            self._emit_all(dt)
            self._particles.update(dt)

    # ------------------------------------------------------------------- spawn
    def _emit_star(self) -> None:
        w, h, s, rng = self.width, self.height, self._s, self._rng
        x = float(rng.uniform(0.02, 0.98)) * w
        y = float(rng.uniform(0.03, 0.95)) * h
        texture = str(rng.choice(self._star_textures))
        is_glow = texture.startswith("glow")
        size = float(rng.uniform(10.0, 34.0) if is_glow else rng.uniform(8.0, 30.0)) * s
        self._particles.emit(
            texture=texture,
            x=x,
            y=y,
            vx=float(rng.uniform(-18.0, 18.0)) * s,
            vy=float(rng.uniform(-14.0, 14.0)) * s,
            lifetime=float(rng.uniform(1.0, 2.7)),
            size=size * 0.5,
            end_size=size * float(rng.uniform(1.0, 1.25)),
            rotation=float(rng.uniform(0.0, 360.0)),
            angular_velocity=float(rng.uniform(-110.0, 110.0)),
            alpha=float(rng.uniform(0.62, 1.0)),
            fade_in=0.16,
            fade_out=0.5,
            additive=True,
            sway_amp=float(rng.uniform(2.0, 8.0)) * s,
            sway_freq=float(rng.uniform(0.3, 0.7)),
            phase=float(rng.uniform(0.0, TAU)),
            twinkle=float(rng.uniform(0.5, 0.9)),
            twinkle_freq=float(rng.uniform(2.2, 4.6)),
        )

    def _emit_all(self, dt: float) -> None:
        rate = self.config.disco_star_rate * (0.85 + 0.35 * self._beat_env)
        self._star_acc += dt * rate
        while self._star_acc >= 1.0:
            self._star_acc -= 1.0
            self._emit_star()

    # ------------------------------------------------------------------ update
    def _update_equalizer(self, dt: float) -> None:
        t = self._elapsed
        idx = np.arange(self._eq_bars, dtype=np.float32)
        wave = (
            0.22 * np.abs(np.sin(t * 2.7 + idx * 0.42))
            + 0.16 * np.abs(np.sin(t * 4.3 + idx * 0.83))
            + 0.09 * np.abs(np.sin(t * 7.1 + idx * 1.37))
        )
        target = 0.16 + wave + 0.42 * self._beat_env * self._eq_weights
        target = np.clip(target, 0.0, 1.0).astype(np.float32)
        blend = 1.0 - math.exp(-dt * 17.0)
        self._eq_heights += (target - self._eq_heights) * blend

    def update(self, dt: float, active: bool, context: EffectContext) -> None:
        dt = max(0.0, float(dt))
        self._elapsed += dt
        self._compute_beat()
        self._update_equalizer(dt)
        if active:
            self._emit_all(dt)
        self._particles.update(dt)

    # ------------------------------------------------------------------ render
    def _render_ambient(self, frame: np.ndarray) -> None:
        t = self._elapsed
        w, h = self.width, self.height
        xx = self._ambient_x
        yy = self._ambient_y
        field = np.zeros((*xx.shape, 3), dtype=np.float32)

        blobs = (
            (0.5 + 0.38 * math.sin(t * 0.55), 0.42 + 0.30 * math.cos(t * 0.47 + 1.0), 0.40, 0.48, 1.00, 1.00),
            (0.5 + 0.42 * math.sin(t * 0.43 + 2.1), 0.56 + 0.27 * math.cos(t * 0.61 + 0.4), 0.38, 0.46, 0.380, 0.86),
            (0.5 + 0.34 * math.cos(t * 0.51 + 4.0), 0.48 + 0.30 * math.sin(t * 0.57 + 2.2), 0.40, 0.44, 0.720, 0.78),
        )
        amp = 0.20 * (0.78 + 0.28 * self._beat_env)
        for cx, cy, rx, ry, hue0, weight in blobs:
            color = self._palette[int(((hue0 + t * 0.055) % 1.0) * 360) % 360].astype(np.float32)
            g = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
            field += g[..., None] * (color * (weight * amp))

        base_hue = int(((0.52 + t * 0.04) % 1.0) * 360) % 360
        base_color = self._palette[base_hue].astype(np.float32)
        field += base_color * (0.045 + 0.035 * self._beat_env)

        wash = cv2.resize(np.clip(field, 0.0, 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(frame, wash, dst=frame)

    def _draw_floor_rows(self, soft: np.ndarray, hard: np.ndarray) -> None:
        w, h, s = self.width, self.height, self._s
        horizon = self._horizon
        rows = 7
        phase = (self._elapsed * 0.50) % 1.0
        for k in range(rows):
            f = ((k + phase) / rows) ** 2.0
            y = int(horizon + f * (h - horizon))
            color = self._floor_cyan if k % 2 == 0 else self._floor_magenta
            cv2.line(soft, (0, y), (w, y), _scaled(color, 0.20), max(3, int(6 * s)), cv2.LINE_AA)
            cv2.line(
                hard, (0, y), (w, y),
                _scaled(color, 0.26 + 0.58 * f), max(1, int((1.2 + 1.4 * f) * s)), cv2.LINE_AA,
            )

    def _beam_geometry(self) -> tuple[list[tuple[tuple[int, int, int], float, float, float, float, float, float, float]], float]:
        w, h = self.width, self.height
        t = self._elapsed
        pulse = 0.72 + 0.32 * self._beat_env
        geometry = []
        for beam in self._beams:
            sx = beam["sx"] * w
            sy = -0.02 * h
            tx = w * (0.5 + beam["amp"] * math.sin(t * beam["speed"] + beam["phase"]))
            ty = h * (0.715 + 0.07 * math.sin(t * 0.9 + beam["phase"] * 1.7))
            dx, dy = tx - sx, ty - sy
            length = max(1.0, math.hypot(dx, dy))
            px, py = -dy / length, dx / length
            geometry.append(
                (beam["color"], float(sx), float(sy), float(tx), float(ty), float(px), float(py), float(beam["spread"] * w))
            )
        return geometry, pulse

    def _draw_spotlights_soft(
        self,
        soft: np.ndarray,
        geometry: Sequence[tuple[tuple[int, int, int], float, float, float, float, float, float, float]],
        pulse: float,
    ) -> None:
        w, h = self.width, self.height
        for color, sx, sy, tx, ty, px, py, spread in geometry:
            def cone(half_source: float, half_target: float, factor: float) -> None:
                points = np.array(
                    [
                        [sx - px * half_source, sy - py * half_source],
                        [sx + px * half_source, sy + py * half_source],
                        [tx + px * half_target, ty + py * half_target],
                        [tx - px * half_target, ty - py * half_target],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(soft, points, _scaled(color, factor * pulse), lineType=cv2.LINE_AA)

            cone(0.009 * w, spread * 1.34, 0.50)
            cone(0.004 * w, spread * 0.58, 0.80)

            # Bright pools where the beams land, plus a soft halo at the lamp.
            cv2.ellipse(
                soft, (int(tx), int(ty)),
                (max(2, int(spread * 1.10)), max(2, int(0.045 * h))),
                0, 0, 360, _scaled(color, 0.46 * pulse), -1, cv2.LINE_AA,
            )
            cv2.ellipse(
                soft, (int(tx), int(ty)),
                (max(2, int(spread * 0.56)), max(2, int(0.024 * h))),
                0, 0, 360, _scaled(color, 0.82 * pulse), -1, cv2.LINE_AA,
            )
            cv2.circle(
                soft, (int(sx), int(0.015 * h)), max(4, int(15 * self._s)),
                _scaled(color, 0.55 * pulse), -1, cv2.LINE_AA,
            )

    def _draw_spotlights_hard(
        self,
        hard: np.ndarray,
        geometry: Sequence[tuple[tuple[int, int, int], float, float, float, float, float, float, float]],
        pulse: float,
    ) -> None:
        h, s = self.height, self._s
        for color, sx, sy, tx, ty, _px, _py, spread in geometry:
            core = _lighten(color, 0.48)
            cv2.line(
                hard, (int(sx), int(sy)), (int(tx), int(ty)),
                _scaled(core, 0.42 * pulse), max(1, int(1.6 * s)), cv2.LINE_AA,
            )
            cv2.ellipse(
                hard, (int(tx), int(ty)),
                (max(2, int(spread * 0.34)), max(2, int(0.013 * h))),
                0, 0, 360, _scaled(core, 0.56 * pulse), -1, cv2.LINE_AA,
            )
            cv2.circle(hard, (int(sx), int(0.015 * h)), max(2, int(6.5 * s)), _scaled(core, 0.92 * pulse), -1, cv2.LINE_AA)
            cv2.circle(hard, (int(sx), int(0.015 * h)), max(1, int(2.6 * s)), (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_lasers(self, hard: np.ndarray) -> None:
        w, h, s = self.width, self.height, self._s
        t = self._elapsed
        for laser in self._lasers:
            sx, sy = laser["source"]
            speed = laser["speed"]
            phase = laser["phase"]
            u = 0.5 + 0.5 * math.sin(t * speed + phase)
            v = 0.5 + 0.5 * math.sin(t * speed * 0.83 + phase * 1.9 + 0.7)
            ex = w * (0.07 + 0.86 * u)
            ey = h * (0.12 + 0.75 * v)
            hue = int(((t * 0.085 + phase * 0.11 + laser["hue_offset"] / 360.0) % 1.0) * 360) % 360
            color = tuple(int(c) for c in self._palette[hue])
            p0 = (int(sx), int(sy))
            p1 = (int(ex), int(ey))
            cv2.line(hard, p0, p1, _scaled(color, 0.32), max(3, int(6 * s)), cv2.LINE_AA)
            cv2.line(hard, p0, p1, _lighten(color, 0.30), max(2, int(3.2 * s)), cv2.LINE_AA)
            cv2.line(hard, p0, p1, _lighten(color, 0.72), max(1, int(1.3 * s)), cv2.LINE_AA)
            cv2.circle(hard, p0, max(3, int(7 * s)), _scaled(color, 0.65), -1, cv2.LINE_AA)
            cv2.circle(hard, p0, max(1, int(2.5 * s)), (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_equalizer(self, hard: np.ndarray) -> None:
        w, h, s = self.width, self.height, self._s
        t = self._elapsed
        n = self._eq_bars
        area_w = self._eq_area_w
        x_start = (w - area_w) * 0.5
        gap = area_w / n
        bar_w = max(2, int(round(gap * 0.56)))
        baseline = self._eq_baseline
        max_h = self._eq_max_h
        pulse = 0.82 + 0.28 * self._beat_env

        rail = _scaled((255, 200, 70), 0.28 + 0.16 * self._beat_env)
        cv2.line(
            hard, (int(x_start) - 6, baseline + 2), (int(x_start + area_w) + 6, baseline + 2),
            rail, max(1, int(2 * s)), cv2.LINE_AA,
        )

        for i in range(n):
            h_i = int(max(2.0, float(self._eq_heights[i]) * max_h))
            x = int(round(x_start + i * gap + (gap - bar_w) * 0.5))
            y_top = baseline - h_i
            hue = int(((t * 0.10 + i / n * 0.86) % 1.0) * 360) % 360
            color = tuple(int(c) for c in self._palette[hue])
            core = _scaled(color, min(1.0, 0.88 * pulse))
            glow = _scaled(color, 0.24 * pulse)

            # Soft glow around the bar, crisp main bar, bright cap, and reflection.
            cv2.rectangle(hard, (x - 2, y_top - 2), (x + bar_w + 2, baseline + 1), glow, -1)
            cv2.rectangle(hard, (x, y_top), (x + bar_w, baseline), core, -1)
            cv2.rectangle(
                hard, (x, y_top), (x + bar_w, min(baseline, y_top + max(2, int(3 * s)))),
                _lighten(core, 0.55), -1,
            )
            refl_h = int(h_i * 0.30)
            if refl_h >= 2:
                cv2.rectangle(
                    hard, (x, baseline + 5), (x + bar_w, baseline + 5 + refl_h),
                    _scaled(color, 0.14), -1,
                )

    def render(self, frame: np.ndarray) -> None:
        self._compute_beat()
        h, s = self.height, self._s

        # 1. Darken the camera so the lights pop while the subject stays visible.
        graded = cv2.convertScaleAbs(frame, alpha=0.64, beta=0.0)
        frame[:] = graded

        # 2. Moving colour wash.
        self._render_ambient(frame)

        # 3. Build the light layers: static floor + dynamic rows, spotlights, lasers, EQ.
        soft = self._soft_overlay
        hard = self._hard_overlay
        np.copyto(soft, self._floor_soft)
        np.copyto(hard, self._floor_hard)
        self._draw_floor_rows(soft, hard)
        geometry, pulse = self._beam_geometry()
        self._draw_spotlights_soft(soft, geometry, pulse)
        self._draw_spotlights_hard(hard, geometry, pulse)
        self._draw_lasers(hard)
        self._draw_equalizer(hard)

        # Soft beams are alpha-composited (tint), hard lights are added on top.
        soft_alpha = 0.34 + 0.10 * self._beat_env
        cv2.addWeighted(frame, 1.0 - soft_alpha, soft, soft_alpha, 0.0, dst=frame)
        cv2.addWeighted(frame, 1.0, hard, 0.78, 0.0, dst=frame)

        # 4. Bar-downbeat strobe (deliberately subtle, photosensitivity friendly).
        if self._strobe > 0.01:
            cv2.addWeighted(frame, 1.0, self._white_layer, float(0.06 * self._strobe), 0.0, dst=frame)

        # 5. Twinkling stars, sparkles and glow orbs on top.
        self._particles.render(frame, self._bank)

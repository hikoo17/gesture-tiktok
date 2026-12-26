"""Particle engine, effect manager and per-effect smoke tests."""

from __future__ import annotations

import unittest

import numpy as np

from config import EffectsConfig
from detection.gesture_recognition import GestureType
from effects.base import BaseEffect, EffectContext
from effects.effect_manager import EffectManager
from effects.particle_system import (
    ParticleSystem,
    SpriteBank,
    make_glow_sprite,
    make_star_sprite,
)


class _DummyEffect(BaseEffect):
    def __init__(self) -> None:
        super().__init__(16, 16)
        self.activations = 0
        self.deactivations = 0
        self.updates: list[bool] = []
        self.clears = 0
        self.renders = 0

    def on_activate(self, context: EffectContext | None = None) -> None:
        self.activations += 1

    def on_deactivate(self) -> None:
        self.deactivations += 1

    def update(self, dt: float, active: bool, context: EffectContext) -> None:
        self.updates.append(bool(active))

    def render(self, frame: np.ndarray) -> None:
        self.renders += 1
        frame[:] = 40

    def clear(self) -> None:
        self.clears += 1


class ParticleSystemTests(unittest.TestCase):
    def test_capacity_pooling_and_lifetime(self) -> None:
        system = ParticleSystem(capacity=3)
        emitted = []
        for i in range(3):
            p = system.emit(
                texture="glow",
                x=10.0 * i,
                y=20.0,
                vx=5.0,
                vy=-2.0,
                gravity=10.0,
                lifetime=1.0,
                size=8.0,
                end_size=16.0,
                alpha=0.8,
                fade_out=0.3,
            )
            self.assertIsNotNone(p)
            emitted.append(p)
        self.assertEqual(system.active_count, 3)
        self.assertIsNone(system.emit(texture="glow", x=0, y=0))  # capacity reached

        p = emitted[0]
        assert p is not None
        self.assertEqual((p.x, p.y, p.age), (0.0, 20.0, 0.0))
        system.update(0.25)
        self.assertEqual(system.active_count, 3)
        self.assertAlmostEqual(p.age, 0.25)
        self.assertAlmostEqual(p.vx, 5.0)  # no drag
        self.assertAlmostEqual(p.vy, -2.0 + 10.0 * 0.25)
        # Semi-implicit Euler: velocity is updated before the position step.
        self.assertAlmostEqual(p.x, 0.0 + 5.0 * 0.25)
        self.assertAlmostEqual(p.y, 20.0 + (-2.0 + 10.0 * 0.25) * 0.25)

        system.update(0.80)  # all exceed lifetime=1.0
        self.assertEqual(system.active_count, 0)
        self.assertEqual(system.pool_count, 3)
        self.assertEqual(system.emitted_total, 3)

        reused = system.emit(texture="glow", x=1.0, y=2.0, lifetime=0.5)
        assert reused is not None
        self.assertIs(reused, emitted[2])  # LIFO pool reuse
        self.assertEqual(system.pool_count, 2)
        self.assertEqual(reused.age, 0.0)
        self.assertEqual(reused.x, 1.0)

        system.clear()
        self.assertEqual(system.active_count, 0)
        self.assertEqual(system.pool_count, 3)

    def test_zero_dt_does_not_advance(self) -> None:
        system = ParticleSystem(capacity=2)
        p = system.emit(texture="glow", x=1.0, y=2.0, vx=30.0, lifetime=1.0)
        assert p is not None
        system.update(0.0)
        system.update(-1.0)
        self.assertEqual(p.age, 0.0)
        self.assertEqual(p.x, 1.0)
        self.assertEqual(system.active_count, 1)

    def test_emit_sanitises_tiny_lifetime(self) -> None:
        system = ParticleSystem(capacity=1)
        p = system.emit(texture="glow", x=0, y=0, lifetime=-5.0)
        assert p is not None
        self.assertGreaterEqual(p.lifetime, 0.02)

    def test_sprite_helpers_and_bank_blit(self) -> None:
        glow = make_glow_sprite(32, (255, 80, 40), power=2.2)
        self.assertEqual(glow.shape, (32, 32, 4))
        self.assertEqual(glow.dtype, np.uint8)
        self.assertEqual(int(glow[0, 0, 3]), 0)  # transparent corner
        self.assertGreater(int(glow[16, 16, 3]), 200)  # bright core

        star = make_star_sprite(40, points=4)
        self.assertEqual(star.shape, (40, 40, 4))
        self.assertEqual(star.dtype, np.uint8)
        self.assertGreater(int(star[..., 3].max()), 180)

        bank = SpriteBank()
        bank.add("glow", glow)
        bank.add("star", star)
        self.assertTrue(bank.has("glow"))
        self.assertFalse(bank.has("missing"))
        with self.assertRaises(ValueError):
            bank.add("bad", np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual(bank.base_size("glow"), 32)

        dst = np.zeros((96, 96, 3), dtype=np.uint8)
        bank.blit(dst, "glow", angle_deg=30.0, scale=1.6, center_x=48.0, center_y=48.0, opacity=1.0, additive=True)
        self.assertGreater(int(dst.sum()), 0)
        self.assertGreater(int(dst[48, 48, 2]), int(dst[48, 48, 0]))  # sprite colour dominates

        # Alpha-blended sprite over an existing background.
        dst2 = np.full((96, 96, 3), 100, dtype=np.uint8)
        bank.blit(dst2, "star", angle_deg=15.0, scale=0.8, center_x=48.0, center_y=48.0, opacity=0.75, additive=False)
        self.assertFalse(np.array_equal(dst2, np.full((96, 96, 3), 100, dtype=np.uint8)))

        # Completely off-screen / over-edge blits must be safe no-ops/clips.
        before = dst.copy()
        bank.blit(dst, "glow", angle_deg=0.0, scale=1.0, center_x=-500.0, center_y=-500.0)
        np.testing.assert_array_equal(dst, before)
        bank.blit(dst, "glow", angle_deg=0.0, scale=1.0, center_x=2.0, center_y=2.0)
        bank.blit(dst, "glow", angle_deg=0.0, scale=0.01, center_x=48.0, center_y=48.0)

        # Particle renderer draws known textures and ignores unknown ones.
        frame = np.zeros((96, 96, 3), dtype=np.uint8)
        system = ParticleSystem(capacity=4)
        system.emit(
            texture="glow",
            x=48.0,
            y=48.0,
            lifetime=2.0,
            size=24.0,
            additive=True,
            fade_in=0.2,
            twinkle=0.3,
        )
        system.emit(texture="missing", x=20.0, y=20.0, lifetime=2.0, size=24.0)
        system.update(0.3)
        system.render(frame, bank, opacity=1.0)
        self.assertGreater(int(frame.sum()), 0)
        system.render(frame, bank, opacity=0.0)
        self.assertEqual(len(system), 2)


class EffectManagerTests(unittest.TestCase):
    def _manager(self) -> tuple[EffectManager, dict[GestureType, _DummyEffect]]:
        cfg = EffectsConfig(fade_in_seconds=0.1, fade_out_seconds=0.1)
        manager = EffectManager(64, 64, cfg)
        dummies = {
            gesture: _DummyEffect() for gesture in (GestureType.RAIN, GestureType.LOVE, GestureType.DISCO)
        }
        manager._effects = dict(dummies)  # type: ignore[assignment]
        manager._intensity = {gesture: 0.0 for gesture in dummies}
        return manager, dummies

    def test_fade_in_and_out_clears_exactly_once(self) -> None:
        manager, effects = self._manager()
        ctx = EffectContext()
        rain, love = effects[GestureType.RAIN], effects[GestureType.LOVE]

        manager.update(0.05, ctx)  # idle: nothing runs
        self.assertEqual(rain.updates, [])
        self.assertEqual(rain.clears, 0)

        manager.set_gesture(GestureType.RAIN)
        self.assertEqual(rain.activations, 1)
        manager.update(0.05, ctx)
        self.assertAlmostEqual(manager.intensity(GestureType.RAIN), 0.5)
        self.assertEqual(rain.updates, [True])
        manager.update(0.05, ctx)
        self.assertAlmostEqual(manager.intensity(GestureType.RAIN), 1.0)

        # Switch RAIN -> LOVE: both cross-fade.
        manager.set_gesture(GestureType.LOVE)
        self.assertEqual(rain.deactivations, 1)
        self.assertEqual(love.activations, 1)
        manager.update(0.05, ctx)
        self.assertAlmostEqual(manager.intensity(GestureType.RAIN), 0.5)
        self.assertAlmostEqual(manager.intensity(GestureType.LOVE), 0.5)
        self.assertEqual(rain.clears, 0)
        manager.update(0.05, ctx)
        self.assertEqual(manager.intensity(GestureType.RAIN), 0.0)
        self.assertEqual(manager.intensity(GestureType.LOVE), 1.0)
        self.assertEqual(rain.clears, 1)
        self.assertEqual(rain.updates[-1], False)

        # Further idle updates must not call clear() again.
        for _ in range(5):
            manager.update(0.05, ctx)
        self.assertEqual(rain.clears, 1)
        self.assertEqual(love.clears, 0)

        # Fade out the last active effect.
        manager.set_gesture(GestureType.NONE)
        self.assertEqual(love.deactivations, 1)
        manager.update(0.05, ctx)
        self.assertGreater(manager.intensity(GestureType.LOVE), 0.0)
        self.assertEqual(love.clears, 0)
        manager.update(0.05, ctx)
        self.assertEqual(manager.intensity(GestureType.LOVE), 0.0)
        self.assertEqual(love.clears, 1)
        manager.update(0.05, ctx)
        self.assertEqual(love.clears, 1)

    def test_clear_resets_manager(self) -> None:
        manager, effects = self._manager()
        ctx = EffectContext()
        manager.set_gesture(GestureType.DISCO)
        manager.update(0.1, ctx)
        self.assertEqual(manager.intensity(GestureType.DISCO), 1.0)
        manager.clear()
        self.assertEqual(manager.target, GestureType.NONE)
        self.assertEqual(manager.intensities, {g: 0.0 for g in effects})
        self.assertEqual(effects[GestureType.DISCO].clears, 1)

    def test_setting_same_gesture_is_idempotent(self) -> None:
        manager, effects = self._manager()
        manager.set_gesture(GestureType.RAIN)
        manager.set_gesture(GestureType.RAIN)
        self.assertEqual(effects[GestureType.RAIN].activations, 1)
        self.assertEqual(effects[GestureType.RAIN].deactivations, 0)

    def test_render_fades_and_resizes(self) -> None:
        manager, effects = self._manager()
        ctx = EffectContext()
        manager.set_gesture(GestureType.RAIN)
        manager.update(0.1, ctx)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        manager.render(frame)
        self.assertEqual(effects[GestureType.RAIN].renders, 1)
        self.assertTrue(np.all(frame == 40))

        # A new frame shape recreates real effects at that size and keeps target.
        small = np.zeros((48, 80, 3), dtype=np.uint8)
        manager.render(small)  # resizes to 80x48 and calls on_activate
        self.assertEqual((manager.width, manager.height), (80, 48))
        self.assertEqual(manager.target, GestureType.RAIN)

    def test_dt_is_clamped_and_invalid_values_ignored(self) -> None:
        manager, effects = self._manager()
        ctx = EffectContext()
        manager.set_gesture(GestureType.RAIN)
        manager.update(10.0, ctx)  # clamped to 0.1 == fade_in, so fully on
        self.assertAlmostEqual(manager.intensity(GestureType.RAIN), 1.0)
        old = manager.intensity(GestureType.RAIN)
        manager.update(float("nan"), ctx)
        manager.update(-5.0, ctx)
        self.assertAlmostEqual(manager.intensity(GestureType.RAIN), old)
        self.assertGreaterEqual(len(effects[GestureType.RAIN].updates), 1)


class RealEffectsSmokeTests(unittest.TestCase):
    """Every effect renders on a real frame and releases particles after fade-out."""

    def test_all_effects_render_and_clear(self) -> None:
        width, height = 320, 180
        cfg = EffectsConfig(fade_in_seconds=0.1, fade_out_seconds=0.1)
        manager = EffectManager(width, height, cfg)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        base = np.empty((height, width, 3), dtype=np.float32)
        base[..., 0] = 70 + 40 * yy / height
        base[..., 1] = 85 + 25 * xx / width
        base[..., 2] = 105 + 15 * yy / height
        base = np.clip(base, 0, 255).astype(np.uint8)
        ctx = EffectContext(hand_centers=((0.42, 0.5), (0.58, 0.5)), hand_count=2)

        for gesture in (GestureType.RAIN, GestureType.LOVE, GestureType.DISCO):
            manager.set_gesture(gesture)
            for _ in range(8):
                manager.update(0.02, ctx)
            self.assertAlmostEqual(manager.intensity(gesture), 1.0, places=2)
            frame = base.copy()
            manager.render(frame)
            self.assertEqual(frame.shape, base.shape)
            self.assertEqual(frame.dtype, np.uint8)
            self.assertFalse(np.array_equal(frame, base), msg=f"{gesture} did not change the frame")

        # Away from every gesture: cross-fade completes and particles are freed.
        manager.set_gesture(GestureType.NONE)
        frame = base.copy()
        for _ in range(12):
            manager.update(0.03, ctx)
            manager.render(frame)
        self.assertEqual(manager.intensities, {g: 0.0 for g in manager.intensities})
        effects = manager.effects
        self.assertEqual(effects[GestureType.RAIN]._splashes.active_count, 0)
        self.assertEqual(effects[GestureType.LOVE]._hearts.active_count, 0)
        self.assertEqual(effects[GestureType.LOVE]._glows.active_count, 0)
        self.assertEqual(effects[GestureType.LOVE]._sparkles.active_count, 0)
        self.assertEqual(effects[GestureType.DISCO]._particles.active_count, 0)


if __name__ == "__main__":
    unittest.main()

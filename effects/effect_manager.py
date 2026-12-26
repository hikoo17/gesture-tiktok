"""Smooth cross-fading manager for the three visual effects."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from config import EffectsConfig
from detection.gesture_recognition import GestureType
from effects.base import BaseEffect, EffectContext
from effects.disco_effect import DiscoEffect
from effects.love_effect import LoveEffect
from effects.rain_effect import RainEffect


class EffectManager:
    """Activates effects for a gesture and cross-fades between them."""

    def __init__(
        self,
        width: int,
        height: int,
        config: Optional[EffectsConfig] = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.config = config or EffectsConfig()
        self.target: GestureType = GestureType.NONE
        self._context = EffectContext()
        self._effects: dict[GestureType, BaseEffect] = {}
        self._intensity: dict[GestureType, float] = {}
        self._build_effects()

    # ------------------------------------------------------------------ setup
    def _build_effects(self) -> None:
        self._effects = {
            GestureType.RAIN: RainEffect(self.width, self.height, self.config),
            GestureType.LOVE: LoveEffect(self.width, self.height, self.config),
            GestureType.DISCO: DiscoEffect(self.width, self.height, self.config),
        }
        self._intensity = {gesture: 0.0 for gesture in self._effects}

    def resize(self, width: int, height: int) -> None:
        width, height = int(width), int(height)
        if width == self.width and height == self.height:
            return
        self.width, self.height = width, height
        self._build_effects()
        if self.target != GestureType.NONE:
            self._effects[self.target].on_activate(self._context)

    @property
    def effects(self) -> dict[GestureType, BaseEffect]:
        return self._effects

    @property
    def intensities(self) -> dict[GestureType, float]:
        return dict(self._intensity)

    def intensity(self, gesture: GestureType) -> float:
        return float(self._intensity.get(gesture, 0.0))

    def effect(self, gesture: GestureType) -> Optional[BaseEffect]:
        return self._effects.get(gesture)

    # --------------------------------------------------------------- transitions
    def set_gesture(self, gesture: GestureType) -> None:
        if gesture == self.target:
            return
        previous = self.target
        self.target = gesture
        if gesture != GestureType.NONE:
            self._effects[gesture].on_activate(self._context)
        if previous != GestureType.NONE and previous != gesture:
            self._effects[previous].on_deactivate()

    def update(self, dt: float, context: Optional[EffectContext] = None) -> None:
        if context is not None:
            self._context = context
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0.0:
            dt = 0.0
        dt = min(dt, 0.1)

        fade_in = max(1e-3, self.config.fade_in_seconds)
        fade_out = max(1e-3, self.config.fade_out_seconds)

        for gesture, effect in self._effects.items():
            previous = self._intensity[gesture]
            current = previous
            target = 1.0 if gesture == self.target else 0.0
            if target > current:
                current = min(1.0, current + dt / fade_in)
            elif target < current:
                current = max(0.0, current - dt / fade_out)
            self._intensity[gesture] = current

            if current > 0.0 or target > 0.0:
                effect.update(dt, active=(gesture == self.target), context=self._context)
            elif previous > 0.0:
                # The fade-out finished on this frame: release pooled particles once.
                effect.clear()

    def render(self, frame: np.ndarray) -> None:
        if frame is None or frame.size == 0:
            return
        height, width = frame.shape[:2]
        if width != self.width or height != self.height:
            self.resize(width, height)

        visible = [
            (gesture, effect)
            for gesture, effect in self._effects.items()
            if self._intensity[gesture] > 0.002
        ]
        # Fading-out effects are drawn first, then the incoming target on top.
        visible.sort(key=lambda item: (item[0] == self.target, self._intensity[item[0]]))

        for gesture, effect in visible:
            intensity = self._intensity[gesture]
            if intensity >= 0.998:
                effect.render(frame)
            else:
                layer = frame.copy()
                effect.render(layer)
                cv2.addWeighted(
                    frame, 1.0 - intensity, layer, intensity, 0.0, dst=frame
                )

    def clear(self) -> None:
        for effect in self._effects.values():
            effect.clear()
        for gesture in self._intensity:
            self._intensity[gesture] = 0.0
        self.target = GestureType.NONE

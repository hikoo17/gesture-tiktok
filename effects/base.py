"""Shared interfaces for visual effects."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class EffectContext:
    """Per-frame information from the gesture pipeline available to effects."""

    hand_centers: tuple[tuple[float, float], ...] = ()
    hand_count: int = 0


class BaseEffect(ABC):
    """A full-frame visual effect rendered over the live camera image."""

    def __init__(self, width: int, height: int, seed: int = 0) -> None:
        self.width = int(width)
        self.height = int(height)
        self._seed = int(seed)

    @abstractmethod
    def on_activate(self, context: EffectContext | None = None) -> None:
        """Reset/animate state when the effect becomes the target gesture."""

    def on_deactivate(self) -> None:
        """Stop emitting new particles; existing ones may finish naturally."""

    @abstractmethod
    def update(self, dt: float, active: bool, context: EffectContext) -> None:
        """Advance animation state. ``active`` is False while fading out."""

    @abstractmethod
    def render(self, frame: np.ndarray) -> None:
        """Draw the full-strength effect onto ``frame`` (BGR, in place)."""

    def clear(self) -> None:
        """Release particles when the effect has completely faded out."""

    def resize(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)

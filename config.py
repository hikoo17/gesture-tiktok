"""Central configuration for Gesture FX.

Every tunable value lives here so that behaviour can be adjusted without
touching the rendering or detection code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = ASSETS_DIR / "models"
SOUNDS_DIR = ASSETS_DIR / "sounds"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

HAND_LANDMARKER_MODEL = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DISCO_LOOP_PATH = SOUNDS_DIR / "disco_loop.wav"


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    mirror: bool = True
    buffer_size: int = 1
    fourcc: str = "MJPG"
    reconnect_delay: float = 1.5


@dataclass(frozen=True)
class TrackerConfig:
    max_hands: int = 2
    min_detection_confidence: float = 0.55
    min_presence_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    landmark_smoothing: float = 0.62
    smoothing_max_jump: float = 0.22
    # Detection runs on a downscaled copy to keep latency low on CPU.
    max_input_width: int = 640


@dataclass(frozen=True)
class GestureConfig:
    # A gesture must be seen for this many consecutive frames *and* this long.
    confirm_frames: int = 6
    confirm_seconds: float = 0.11
    # Switching from one active gesture to another is intentionally stricter.
    switch_frames: int = 8
    switch_seconds: float = 0.16
    # A gesture is released after this many consecutive frames without it.
    release_frames: int = 4
    release_seconds: float = 0.11
    # Minimum time a gesture stays active and the debounce after any change.
    min_hold_seconds: float = 0.25
    cooldown_seconds: float = 0.35

    rain_threshold: float = 0.42
    love_threshold: float = 0.55
    disco_threshold: float = 0.45

    # Heart-shape geometry (all distances are in "palm units").
    heart_index_gap: float = 0.72
    heart_thumb_gap: float = 0.90
    heart_min_height: float = 0.30
    heart_max_height: float = 2.90
    heart_min_wrist_sep: float = 0.85


@dataclass(frozen=True)
class EffectsConfig:
    fade_in_seconds: float = 0.38
    fade_out_seconds: float = 0.50
    disco_bpm: float = 124.0
    rain_drop_count: int = 470
    rain_splash_capacity: int = 140
    love_heart_rate: float = 11.0
    love_glow_rate: float = 24.0
    love_sparkle_rate: float = 26.0
    love_bokeh_rate: float = 4.5
    love_max_hearts: int = 44
    disco_star_rate: float = 38.0
    disco_star_capacity: int = 160


@dataclass(frozen=True)
class UIConfig:
    window_name: str = "Gesture FX"
    target_fps: int = 60
    # The default view is a clean camera feed: no top status/badges or dock.
    show_hud: bool = False
    status_height: int = 60
    status_top: int = 22
    dock_height: int = 62
    dock_bottom: int = 22
    toast_seconds: float = 2.2


@dataclass(frozen=True)
class AudioConfig:
    enabled: bool = False
    volume: float = 0.55
    bpm: float = 124.0
    sample_rate: int = 44100
    bars: int = 4


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    effects: EffectsConfig = field(default_factory=EffectsConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    demo: bool = False
    show_skeleton: bool = True
    fullscreen: bool = False
    audio_enabled: bool = False


def ensure_directories() -> None:
    """Create runtime directories that are safe to recreate."""
    for directory in (ASSETS_DIR, MODELS_DIR, SOUNDS_DIR, SCREENSHOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# Palette used by both effects and the HUD (RGB).
PALETTE = {
    "none": (168, 186, 214),
    "rain": (96, 170, 255),
    "love": (255, 92, 160),
    "disco": (196, 108, 255),
    "accent": (110, 231, 255),
    "success": (82, 230, 160),
    "danger": (255, 96, 110),
    "text": (245, 247, 255),
    "muted": (166, 174, 196),
}

WINDOW_BACKENDS = {
    "win32": ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"],
    "darwin": ["CAP_AVFOUNDATION", "CAP_ANY"],
    "linux": ["CAP_V4L2", "CAP_ANY"],
}

SCREENSHOT_PREFIX = os.environ.get("GESTURE_FX_SCREENSHOT_PREFIX", "gesturefx")

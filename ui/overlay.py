"""Modern, minimal OpenCV HUD for Gesture FX.

Everything is drawn directly on the resized display frame.  Fonts, glass
panels, icons and button states are rasterised once with Pillow and cached as
BGRA sprites, so the per-frame HUD cost stays small even at 1080p.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import PALETTE, UIConfig
from detection.gesture_recognition import GestureType
from effects.particle_system import blit_sprite

# --------------------------------------------------------------------------- data
_MODE_META: dict[GestureType, dict[str, Any]] = {
    GestureType.NONE: {
        "title": "WAITING FOR GESTURE",
        "icon": "wave",
        "accent": PALETTE["none"],
    },
    GestureType.RAIN: {
        "title": "RAIN MODE",
        "icon": "rain",
        "accent": PALETTE["rain"],
    },
    GestureType.LOVE: {
        "title": "LOVE MODE",
        "icon": "heart",
        "accent": PALETTE["love"],
    },
    GestureType.DISCO: {
        "title": "DISCO MODE",
        "icon": "disco",
        "accent": PALETTE["disco"],
    },
}

_DOCK_ITEMS: tuple[tuple[str, int], ...] = (
    ("camera", 118),
    ("skeleton", 112),
    ("sound", 112),
    ("screenshot", 118),
    ("fullscreen", 128),
    ("exit", 88),
)

_WHITE = (255, 255, 255)
_TEXT = PALETTE["text"]
_MUTED = PALETTE["muted"]
_ACCENT = PALETTE["accent"]
_DANGER = PALETTE["danger"]
_WARNING = (255, 196, 84)
_SUCCESS = PALETTE["success"]


@dataclass
class UIState:
    """Everything the HUD needs to render one display frame."""

    gesture: GestureType = GestureType.NONE
    confidence: float = 0.0
    candidate: GestureType = GestureType.NONE
    progress: float = 0.0
    fps: float = 0.0
    hand_count: int = 0
    paused: bool = False
    camera_error: Optional[str] = None
    tracker_error: Optional[str] = None
    loading_text: Optional[str] = None
    toast: Optional[str] = None
    toast_alpha: float = 0.0
    flash: float = 0.0
    skeleton: bool = False
    fullscreen: bool = False
    fullscreen_supported: bool = True
    sound_label: str = "Sound On"
    audio_usable: bool = True


# --------------------------------------------------------------------------- helpers
def _mix(
    color_a: tuple[int, int, int], color_b: tuple[int, int, int], amount: float
) -> tuple[int, int, int]:
    amount = float(max(0.0, min(1.0, amount)))
    return tuple(int(round(a * (1.0 - amount) + b * amount)) for a, b in zip(color_a, color_b))  # type: ignore[return-value]


def _rgba_to_bgra(image: Image.Image) -> np.ndarray:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))


def _rgba_image(bgra: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA), mode="RGBA")


def _font_file(candidates: Sequence[str]) -> Optional[str]:
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _discover_fonts() -> tuple[Optional[str], Optional[str]]:
    windir = os.environ.get("WINDIR", r"C:\Windows")
    win_fonts = os.path.join(windir, "Fonts")
    regular = _font_file(
        [
            os.path.join(win_fonts, "segoeui.ttf"),
            os.path.join(win_fonts, "segoeuisl.ttf"),
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
    )
    bold = _font_file(
        [
            os.path.join(win_fonts, "segoeuib.ttf"),
            os.path.join(win_fonts, "seguisb.ttf"),
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        ]
    )
    return regular or bold, bold or regular


# --------------------------------------------------------------------------- icons
def _make_icon(name: str, size: int, color: tuple[int, int, int], alpha: int = 255) -> Image.Image:
    """Draw a crisp vector-style icon on a transparent RGBA canvas."""
    size = max(8, int(size))
    ss = 3
    U = float(size * ss)
    W = int(round(U))
    image = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    ink = (int(color[0]), int(color[1]), int(color[2]), int(alpha))

    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * U, y * U)

    def box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
        return [x0 * U, y0 * U, x1 * U, y1 * U]

    def line(x1: float, y1: float, x2: float, y2: float, width: float = 0.075, fill: Any = None) -> None:
        w = max(1, int(round(width * U)))
        c = ink if fill is None else fill
        d.line([pt(x1, y1), pt(x2, y2)], fill=c, width=w)
        r = w * 0.5
        for x, y in ((x1, y1), (x2, y2)):
            d.ellipse([x * U - r, y * U - r, x * U + r, y * U + r], fill=c)

    def dot(x: float, y: float, radius: float, fill: Any = None) -> None:
        c = ink if fill is None else fill
        d.ellipse(box(x - radius, y - radius, x + radius, y + radius), fill=c)

    def poly(points: Sequence[tuple[float, float]], fill: Any = None, width: float = 0.07) -> None:
        c = ink if fill is None else fill
        coords = [pt(x, y) for x, y in points]
        if fill is not None:
            d.polygon(coords, fill=c)
        else:
            d.line(coords + [coords[0]], fill=c, width=max(1, int(round(width * U))), joint="curve")

    if name == "play":
        poly([(0.34, 0.20), (0.34, 0.80), (0.80, 0.50)], fill=ink)
    elif name == "pause":
        d.rounded_rectangle(box(0.27, 0.20, 0.43, 0.80), radius=0.04 * U, fill=ink)
        d.rounded_rectangle(box(0.57, 0.20, 0.73, 0.80), radius=0.04 * U, fill=ink)
    elif name == "exit":
        line(0.26, 0.26, 0.74, 0.74, 0.11)
        line(0.74, 0.26, 0.26, 0.74, 0.11)
    elif name == "skeleton":
        nodes = [(0.20, 0.68), (0.43, 0.38), (0.68, 0.31), (0.80, 0.64), (0.52, 0.74)]
        line(0.20, 0.68, 0.43, 0.38, 0.065)
        line(0.43, 0.38, 0.68, 0.31, 0.065)
        line(0.68, 0.31, 0.80, 0.64, 0.065)
        line(0.80, 0.64, 0.52, 0.74, 0.065)
        line(0.52, 0.74, 0.20, 0.68, 0.065)
        line(0.43, 0.38, 0.52, 0.74, 0.065)
        for i, (x, y) in enumerate(nodes):
            dot(x, y, 0.105 if i in (1, 3) else 0.085)
    elif name in ("sound", "muted"):
        poly([(0.11, 0.41), (0.27, 0.41), (0.47, 0.24), (0.47, 0.76), (0.27, 0.59), (0.11, 0.59)], fill=ink)
        w = max(1, int(round(0.075 * U)))
        if name == "sound":
            d.arc(box(0.42, 0.32, 0.76, 0.68), start=-52, end=52, fill=ink, width=w)
            d.arc(box(0.42, 0.18, 0.94, 0.82), start=-50, end=50, fill=ink, width=w)
        else:
            line(0.64, 0.38, 0.86, 0.62, 0.085)
            line(0.86, 0.38, 0.64, 0.62, 0.085)
    elif name == "snapshot":
        d.rounded_rectangle(box(0.10, 0.28, 0.90, 0.82), radius=0.10 * U, outline=ink, width=max(1, int(round(0.075 * U))))
        poly([(0.31, 0.29), (0.38, 0.17), (0.60, 0.17), (0.67, 0.29)], fill=ink)
        d.ellipse(box(0.34, 0.39, 0.66, 0.71), outline=ink, width=max(1, int(round(0.075 * U))))
        dot(0.76, 0.40, 0.035)
    elif name == "fullscreen":
        line(0.14, 0.38, 0.14, 0.14, 0.085)
        line(0.14, 0.14, 0.38, 0.14, 0.085)
        line(0.86, 0.38, 0.86, 0.14, 0.085)
        line(0.86, 0.14, 0.62, 0.14, 0.085)
        line(0.14, 0.62, 0.14, 0.86, 0.085)
        line(0.14, 0.86, 0.38, 0.86, 0.085)
        line(0.86, 0.62, 0.86, 0.86, 0.085)
        line(0.86, 0.86, 0.62, 0.86, 0.085)
    elif name == "windowed":
        stroke = max(1, int(round(0.07 * U)))
        d.rounded_rectangle(box(0.15, 0.22, 0.85, 0.80), radius=0.08 * U, outline=ink, width=stroke)
        d.line([pt(0.15, 0.39), pt(0.85, 0.39)], fill=ink, width=stroke)
        for x in (0.25, 0.35, 0.45):
            dot(x, 0.305, 0.035)
    elif name == "warning":
        line(0.50, 0.14, 0.91, 0.82, 0.075)
        line(0.91, 0.82, 0.09, 0.82, 0.075)
        line(0.09, 0.82, 0.50, 0.14, 0.075)
        line(0.50, 0.36, 0.50, 0.58, 0.095)
        dot(0.50, 0.71, 0.055)
    elif name == "wave":
        # Waving hand with two motion arcs.
        skin = (255, 205, 108, 255)
        skin_dark = (228, 164, 72, 255)
        motion = (110, 231, 255, 235)
        d.arc(box(0.02, 0.26, 0.40, 0.64), start=135, end=225, fill=motion, width=max(1, int(round(0.065 * U))))
        d.arc(box(-0.06, 0.20, 0.36, 0.70), start=138, end=222, fill=motion, width=max(1, int(round(0.055 * U))))
        w = max(1, int(round(0.145 * U)))
        # Thumb + four fingers behind the palm.
        for x1, y1, x2, y2 in (
            (0.40, 0.62, 0.25, 0.45),
            (0.43, 0.43, 0.43, 0.19),
            (0.55, 0.41, 0.56, 0.13),
            (0.67, 0.42, 0.69, 0.17),
            (0.78, 0.46, 0.81, 0.27),
        ):
            d.line([pt(x1, y1), pt(x2, y2)], fill=skin, width=w)
            for x, y in ((x1, y1), (x2, y2)):
                d.ellipse([x * U - w / 2, y * U - w / 2, x * U + w / 2, y * U + w / 2], fill=skin)
        d.rounded_rectangle(box(0.37, 0.40, 0.84, 0.83), radius=0.15 * U, fill=skin)
        d.rounded_rectangle(box(0.43, 0.52, 0.78, 0.79), radius=0.12 * U, fill=skin_dark)
        d.rounded_rectangle(box(0.45, 0.43, 0.82, 0.79), radius=0.15 * U, fill=skin)
    elif name == "rain":
        cloud = (228, 240, 255, 255)
        d.ellipse(box(0.20, 0.25, 0.58, 0.62), fill=cloud)
        d.ellipse(box(0.38, 0.14, 0.78, 0.56), fill=cloud)
        d.ellipse(box(0.56, 0.27, 0.88, 0.62), fill=cloud)
        d.rounded_rectangle(box(0.18, 0.42, 0.86, 0.64), radius=0.10 * U, fill=cloud)
        drop = (96, 178, 255, 255)
        for x, y, length in ((0.31, 0.72, 0.15), (0.51, 0.75, 0.17), (0.71, 0.71, 0.15)):
            d.line([pt(x, y), pt(x - 0.08, y + length)], fill=drop, width=max(1, int(round(0.075 * U))))
            for px, py in ((x, y), (x - 0.08, y + length)):
                r = 0.038 * U
                d.ellipse([px * U - r, py * U - r, px * U + r, py * U + r], fill=drop)
    elif name == "heart":
        pts: list[tuple[float, float]] = []
        for i in range(72):
            t = 2.0 * math.pi * i / 72.0
            hx = 16.0 * math.sin(t) ** 3
            hy = 13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t)
            pts.append((0.5 + hx / 38.0, 0.49 - hy / 38.0))
        d.polygon([pt(x, y) for x, y in pts], fill=(255, 92, 150, 255))
        d.ellipse(box(0.28, 0.25, 0.43, 0.38), fill=(255, 190, 214, 235))
    elif name == "disco":
        # Mirror-ball with a grid and little sparkles.
        ball = (226, 232, 255, 255)
        grid = (100, 84, 186, 255)
        line_w = max(1, int(round(0.05 * U)))
        d.ellipse(box(0.20, 0.24, 0.80, 0.84), fill=ball, outline=grid, width=line_w)
        d.rounded_rectangle(box(0.42, 0.10, 0.58, 0.21), radius=0.035 * U, fill=grid)
        d.line([pt(0.50, 0.13), pt(0.50, 0.24)], fill=grid, width=line_w)
        for x in (0.35, 0.50, 0.65):
            d.arc(box(x - 0.22, 0.24, x + 0.22, 0.84), start=-80, end=80, fill=grid, width=line_w)
        for y in (0.40, 0.54, 0.68):
            d.line([pt(0.21 + (0.54 - abs(y - 0.54)) * 0.10, y), pt(0.79 - (0.54 - abs(y - 0.54)) * 0.10, y)], fill=grid, width=line_w)
        for sx, sy, sr in ((0.84, 0.24, 0.075), (0.14, 0.62, 0.055), (0.78, 0.90, 0.045)):
            star = []
            for i in range(8):
                rr = sr if i % 2 == 0 else sr * 0.32
                ang = -math.pi / 2 + i * math.pi / 4
                star.append((sx + math.cos(ang) * rr, sy + math.sin(ang) * rr))
            d.polygon([pt(x, y) for x, y in star], fill=(255, 238, 150, 255))
    else:  # unknown icon -> simple dot
        dot(0.5, 0.5, 0.25)
    return image.resize((size, size), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- overlay
class OverlayUI:
    """Renders the status pill, counters, dock and modal cards."""

    def __init__(self, config: Optional[UIConfig] = None) -> None:
        self.config = config or UIConfig()
        self._regular_file, self._bold_file = _discover_fonts()
        self._fonts: OrderedDict[tuple[int, bool], Any] = OrderedDict()
        self._text_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._sprite_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._icon_cache: OrderedDict[tuple[Any, ...], Image.Image] = OrderedDict()
        self._button_rects: dict[str, tuple[int, int, int, int]] = {}
        self._last_size: tuple[int, int] = (0, 0)
        self._white: dict[tuple[int, int], np.ndarray] = {}

    # ------------------------------------------------------------------ cache
    @staticmethod
    def _lru_get(cache: OrderedDict, key: Any, factory: Callable[[], Any], limit: int) -> Any:
        value = cache.get(key)
        if value is not None:
            cache.move_to_end(key)
            return value
        value = factory()
        cache[key] = value
        if len(cache) > limit:
            while len(cache) > limit:
                cache.popitem(last=False)
        return value

    def _font(self, size: int, bold: bool) -> Any:
        size = max(6, int(round(size)))
        key = (size, bool(bold))
        font = self._fonts.get(key)
        if font is not None:
            self._fonts.move_to_end(key)
            return font
        path = self._bold_file if bold else self._regular_file
        try:
            font = ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
        except Exception:
            try:
                font = ImageFont.load_default(size=size)
            except Exception:
                font = ImageFont.load_default()
        self._fonts[key] = font
        if len(self._fonts) > 64:
            self._fonts.popitem(last=False)
        return font

    def _icon(self, name: str, size: int, color: tuple[int, int, int], alpha: int = 255) -> Image.Image:
        key = (name, int(size), tuple(color), int(alpha))
        return self._lru_get(
            self._icon_cache,
            key,
            lambda: _make_icon(name, size, color, alpha),
            96,
        )

    def _text_sprite(
        self,
        text: str,
        size: float,
        *,
        bold: bool = False,
        color: tuple[int, int, int] = _TEXT,
        shadow: bool = False,
    ) -> np.ndarray:
        key = ("text", text, round(float(size), 2), bool(bold), tuple(color), bool(shadow))
        return self._lru_get(
            self._text_cache,
            key,
            lambda: self._make_text_sprite(text, size, bold, color, shadow),
            360,
        )

    def _make_text_sprite(
        self, text: str, size: float, bold: bool, color: tuple[int, int, int], shadow: bool
    ) -> np.ndarray:
        font = self._font(max(8, int(round(size))), bold)
        bbox = font.getbbox(text, anchor="la")
        pad = 2
        extra = 2 if shadow else 0
        width = max(1, int(math.ceil(bbox[2] - bbox[0])) + pad * 2 + extra)
        height = max(1, int(math.ceil(bbox[3] - bbox[1])) + pad * 2 + extra)
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        ox = pad - bbox[0]
        oy = pad - bbox[1]
        if shadow:
            draw.text((ox + 1.5, oy + 2.0), text, font=font, fill=(0, 0, 0, 150), anchor="la")
        draw.text((ox, oy), text, font=font, fill=(int(color[0]), int(color[1]), int(color[2]), 255), anchor="la")
        return _rgba_to_bgra(image)

    # ----------------------------------------------------------- sprite builders
    def _glass(self, width: int, height: int, radius: float, fill: tuple[int, int, int, int], outline: tuple[int, int, int, int], outline_width: float = 1.0) -> np.ndarray:
        width, height = max(2, int(width)), max(2, int(height))
        key = ("glass", width, height, round(radius, 2), fill, outline, round(outline_width, 2))
        return self._lru_get(
            self._sprite_cache,
            key,
            lambda: self._make_glass(width, height, radius, fill, outline, outline_width),
            64,
        )

    @staticmethod
    def _make_glass(width: int, height: int, radius: float, fill: tuple[int, int, int, int], outline: tuple[int, int, int, int], outline_width: float) -> np.ndarray:
        ss = 2
        image = Image.new("RGBA", (width * ss, height * ss), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        r = max(0, int(round(radius * ss)))
        draw.rounded_rectangle(
            [0, 0, width * ss - 1, height * ss - 1],
            radius=r,
            fill=fill,
            outline=outline if outline[3] > 0 else None,
            width=max(1, int(round(outline_width * ss))) if outline[3] > 0 else 0,
        )
        return _rgba_to_bgra(image.resize((width, height), Image.Resampling.LANCZOS))

    def _status_tile(self, icon_name: str, accent: tuple[int, int, int], size: int) -> np.ndarray:
        key = ("tile", icon_name, tuple(accent), int(size))
        return self._lru_get(
            self._sprite_cache,
            key,
            lambda: self._make_status_tile(icon_name, accent, size),
            24,
        )

    def _make_status_tile(self, icon_name: str, accent: tuple[int, int, int], size: int) -> np.ndarray:
        ss = 2
        W = size * ss
        image = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        radius = int(round(size * 0.30 * ss))
        draw.rounded_rectangle(
            [0, 0, W - 1, W - 1],
            radius=radius,
            fill=(accent[0], accent[1], accent[2], 46),
            outline=(accent[0], accent[1], accent[2], 190),
            width=max(2, int(round(1.4 * ss))),
        )
        icon_px = max(8, int(round(size * 0.66)))
        icon = self._icon(icon_name, icon_px * ss, (255, 255, 255), 255)
        image.alpha_composite(icon, ((W - icon.width) // 2, (W - icon.height) // 2))
        return _rgba_to_bgra(image.resize((size, size), Image.Resampling.LANCZOS))

    def _badge(self, text: str, dot_rgb: tuple[int, int, int], s: float) -> np.ndarray:
        key = ("badge", text, tuple(dot_rgb), round(float(s), 3))
        return self._lru_get(self._sprite_cache, key, lambda: self._make_badge(text, dot_rgb, s), 48)

    def _make_badge(self, text: str, dot_rgb: tuple[int, int, int], s: float) -> np.ndarray:
        ss = 2
        font_px = max(9, int(round(13.0 * s)))
        font = self._font(font_px * ss, True)
        tb = font.getbbox(text, anchor="la")
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        height = max(26, int(round(34 * s)))
        pad_left = int(round(13 * s))
        dot_r = max(3.0, 3.6 * s)
        gap = int(round(7 * s))
        pad_right = int(round(11 * s))
        width = int(math.ceil(pad_left + dot_r * 2 + gap / ss + tw / ss + pad_right)) + 2
        W, H = width * ss, height * ss
        image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            [0, 0, W - 1, H - 1],
            radius=int(H / 2),
            fill=(8, 11, 20, 180),
            outline=(255, 255, 255, 34),
            width=max(1, ss),
        )
        cx = pad_left * ss + dot_r * ss
        cy = H / 2.0
        # Soft halo + solid status dot.
        hr = dot_r * ss * 1.9
        draw.ellipse([cx - hr, cy - hr, cx + hr, cy + hr], fill=(dot_rgb[0], dot_rgb[1], dot_rgb[2], 48))
        rr = dot_r * ss
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(dot_rgb[0], dot_rgb[1], dot_rgb[2], 255))
        tx = pad_left * ss + dot_r * ss * 2 + gap
        ty = (H - th) / 2.0 - tb[1]
        draw.text((tx - tb[0], ty), text, font=font, fill=(240, 243, 252, 255), anchor="la")
        return _rgba_to_bgra(image.resize((width, height), Image.Resampling.LANCZOS))

    def _button(
        self,
        button_id: str,
        label: str,
        width: int,
        height: int,
        s: float,
        *,
        hovered: bool,
        active: bool,
        disabled: bool,
        icon_name: str,
        accent: tuple[int, int, int],
    ) -> np.ndarray:
        key = ("button", button_id, label, width, height, round(s, 3), hovered, active, disabled, icon_name, tuple(accent))
        return self._lru_get(self._sprite_cache, key, lambda: self._make_button(button_id, label, width, height, s, hovered, active, disabled, icon_name, accent), 56)

    def _make_button(
        self,
        button_id: str,
        label: str,
        width: int,
        height: int,
        s: float,
        hovered: bool,
        active: bool,
        disabled: bool,
        icon_name: str,
        accent: tuple[int, int, int],
    ) -> np.ndarray:
        ss = 2
        W, H = width * ss, height * ss
        image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        radius = int(round(13 * s * ss))
        if disabled:
            fill = (255, 255, 255, 10)
            outline = (255, 255, 255, 24)
            icon_color = (150, 156, 172)
            text_color = (150, 156, 172, 220)
        elif button_id == "exit" and hovered:
            fill = (188, 46, 64, 235)
            outline = (255, 168, 178, 170)
            icon_color = (255, 255, 255)
            text_color = (255, 255, 255, 255)
        elif active:
            fill = (accent[0], accent[1], accent[2], 62)
            outline = (accent[0], accent[1], accent[2], 215)
            icon_color = _mix(accent, _WHITE, 0.55)
            text_color = (250, 251, 255, 255)
        elif hovered:
            fill = (255, 255, 255, 42)
            outline = (255, 255, 255, 76)
            icon_color = (255, 255, 255)
            text_color = (255, 255, 255, 255)
        else:
            fill = (255, 255, 255, 17)
            outline = (255, 255, 255, 30)
            icon_color = (236, 240, 250)
            text_color = (236, 240, 250, 255)

        draw.rounded_rectangle(
            [0, 0, W - 1, H - 1],
            radius=radius,
            fill=fill,
            outline=outline,
            width=max(1, ss),
        )

        icon_name = icon_name
        icon_px = int(round(18 * s))
        icon = self._icon(icon_name, icon_px * ss, icon_color, 245 if not disabled else 190)
        font_px = max(9, int(round(13.5 * s)))
        font = self._font(font_px * ss, True)
        tb = font.getbbox(label, anchor="la")
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        gap = int(round(6 * s * ss))
        total = icon.width + gap + tw
        start_x = (W - total) / 2.0
        icon_y = (H - icon.height) / 2.0
        image.alpha_composite(icon, (int(round(start_x)), int(round(icon_y))))
        tx = start_x + icon.width + gap - tb[0]
        ty = (H - th) / 2.0 - tb[1]
        draw.text((tx, ty), label, font=font, fill=text_color, anchor="la")
        return _rgba_to_bgra(image.resize((width, height), Image.Resampling.LANCZOS))

    # ------------------------------------------------------------------- modal
    def _modal(self, state: UIState, w: int, h: int, s: float) -> Optional[tuple[np.ndarray, int, int]]:
        if state.paused:
            kind, title, message, footer, icon, accent = (
                "pause",
                "CAMERA PAUSED",
                "Your camera is off. The feed and effects are frozen.",
                "Click Resume Cam or press C to continue.",
                "pause",
                _WARNING,
            )
        elif state.camera_error:
            kind, title, message, footer, icon, accent = (
                "cam_error",
                "CAMERA UNAVAILABLE",
                state.camera_error,
                "Retrying automatically  |  R retry now  |  Esc exit",
                "warning",
                _DANGER,
            )
        elif state.tracker_error:
            kind, title, message, footer, icon, accent = (
                "tracker_error",
                "HAND TRACKING UNAVAILABLE",
                state.tracker_error,
                "Close other camera apps, then press R to retry  |  Esc exit",
                "warning",
                _DANGER,
            )
        elif state.loading_text:
            kind, title, message, footer, icon, accent = (
                "loading",
                "STARTING GESTURE FX",
                state.loading_text,
                "The first MediaPipe launch can take a few seconds.",
                "wave",
                _ACCENT,
            )
        else:
            return None
        key = ("modal", kind, title, message, footer, icon, tuple(accent), w, h, round(s, 3))
        sprite = self._lru_get(
            self._sprite_cache,
            key,
            lambda: self._make_modal(kind, title, message, footer, icon, accent, w, h, s),
            16,
        )
        x = (w - sprite.shape[1]) // 2
        y = (h - sprite.shape[0]) // 2
        return sprite, x, y

    def _wrap_text(self, text: str, font: Any, max_width: int) -> list[str]:
        lines: list[str] = []
        for paragraph in str(text).replace("\r", "").split("\n"):
            words = paragraph.split(" ")
            current = ""
            for word in words:
                candidate = word if not current else f"{current} {word}"
                try:
                    width = float(font.getlength(candidate))
                except Exception:
                    width = len(candidate) * 8.0
                if width <= max_width or not current:
                    current = candidate
                else:
                    lines.append(current)
                    current = word
            lines.append(current)
        # Guard against an absurdly long message taking over the screen.
        if len(lines) > 8:
            lines = lines[:8]
            lines[-1] = lines[-1].rstrip(".") + "..."
        return lines

    def _make_modal(
        self,
        kind: str,
        title: str,
        message: str,
        footer: str,
        icon_name: str,
        accent: tuple[int, int, int],
        screen_w: int,
        screen_h: int,
        s: float,
    ) -> np.ndarray:
        ss = 2
        card_w = int(round(min(max(300.0, screen_w - 70.0 * s), 690.0 * s)))
        pad = int(round(30 * s))
        icon_px = int(round(54 * s))
        title_px = max(12, int(round(23 * s)))
        msg_px = max(10, int(round(14.5 * s)))
        foot_px = max(9, int(round(11.5 * s)))
        title_font = self._font(title_px * ss, True)
        msg_font = self._font(msg_px * ss, False)
        foot_font = self._font(foot_px * ss, True)

        inner_w = card_w * ss - pad * ss * 2
        lines = self._wrap_text(message, msg_font, inner_w)
        line_h = int(round(msg_px * 1.48 * ss))
        tb_title = title_font.getbbox(title, anchor="la")
        title_h = tb_title[3] - tb_title[1]
        tb_foot = foot_font.getbbox(footer, anchor="la") if footer else (0, 0, 0, 0)
        foot_h = tb_foot[3] - tb_foot[1] if footer else 0
        icon_h = icon_px * ss
        gap_icon = int(round(12 * s * ss))
        gap_title = int(round(9 * s * ss))
        gap_foot = int(round(16 * s * ss))
        content_h = icon_h + gap_icon + title_h + gap_title + line_h * len(lines) + (gap_foot + foot_h if footer else 0)
        card_h = int(math.ceil((content_h + pad * ss * 2) / ss)) + 2
        W, H = card_w * ss, card_h * ss
        image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        radius = int(round(24 * s * ss))
        draw.rounded_rectangle(
            [0, 0, W - 1, H - 1],
            radius=radius,
            fill=(9, 12, 21, 232),
            outline=(accent[0], accent[1], accent[2], 165),
            width=max(2, int(round(1.5 * ss))),
        )
        # A thin accent glow strip near the top.
        strip_w = int(round(54 * s * ss))
        draw.rounded_rectangle(
            [(W - strip_w) // 2, 0, (W + strip_w) // 2, max(2, int(round(3 * ss)))],
            radius=max(1, int(round(2 * ss))),
            fill=(accent[0], accent[1], accent[2], 235),
        )

        y_cursor = pad * ss
        icon_size = icon_px * ss
        icon_color = accent if kind == "loading" else accent
        icon = self._icon(icon_name, icon_size, icon_color, 255)
        image.alpha_composite(icon, ((W - icon.width) // 2, int(y_cursor)))
        y_cursor += icon_h + gap_icon

        title_color = _mix(accent, _WHITE, 0.72)
        tx = (W - (tb_title[2] - tb_title[0])) / 2.0 - tb_title[0]
        draw.text((tx, y_cursor - tb_title[1]), title, font=title_font, fill=(*title_color, 255), anchor="la")
        y_cursor += title_h + gap_title

        for line in lines:
            lb = msg_font.getbbox(line, anchor="la")
            lx = (W - (lb[2] - lb[0])) / 2.0 - lb[0]
            draw.text((lx, y_cursor - lb[1]), line, font=msg_font, fill=(236, 240, 250, 255), anchor="la")
            y_cursor += line_h
        if footer:
            y_cursor += gap_foot
            fb = tb_foot
            fx = (W - (fb[2] - fb[0])) / 2.0 - fb[0]
            draw.text((fx, y_cursor - fb[1]), footer, font=foot_font, fill=(accent[0], accent[1], accent[2], 230), anchor="la")
        return _rgba_to_bgra(image.resize((card_w, card_h), Image.Resampling.LANCZOS))

    # ------------------------------------------------------------------ content
    def _scale(self, w: int, h: int) -> float:
        return max(0.5, min(h / 720.0, w / 1000.0, 2.4))

    @staticmethod
    def _subtitle(state: UIState) -> tuple[str, Optional[tuple[int, int, int]]]:
        if state.paused:
            return "Camera is paused.", None
        active = state.gesture
        if active == GestureType.RAIN:
            return "Storm active - keep holding to keep it pouring.", None
        if active == GestureType.LOVE:
            return "Love is in the air - hold the heart to keep it glowing.", None
        if active == GestureType.DISCO:
            return "The floor is yours - rock on to keep the party going.", None
        if state.candidate != GestureType.NONE and state.progress > 0.01:
            title = _MODE_META[state.candidate]["title"].title().replace("Mode", "mode")
            accent = _MODE_META[state.candidate]["accent"]
            percent = int(round(max(0.0, min(1.0, state.progress)) * 100.0))
            return f"Hold steady - {title} {percent}%", _mix(accent, _WHITE, 0.25)
        if state.hand_count <= 0:
            return "Show both thumbs down, a heart, or the rock sign.", None
        if state.hand_count == 1:
            return "One hand in view - bring in your other hand for two-hand gestures.", None
        return "Hands in view - make a gesture and hold it for a moment.", None

    # ------------------------------------------------------------------- render
    def render(self, frame: np.ndarray, state: UIState, hover: Optional[tuple[int, int]] = None) -> None:
        """Draw the HUD over ``frame`` (BGR, modified in place)."""
        if frame is None or frame.size == 0:
            return
        h, w = frame.shape[:2]
        if h < 8 or w < 8:
            return
        self._last_size = (w, h)
        s = self._scale(w, h)
        modal_active = bool(state.paused or state.camera_error or state.tracker_error or state.loading_text)

        # Dim the footage behind modal cards so messages stay readable.
        if modal_active:
            frame[:] = cv2.convertScaleAbs(frame, alpha=0.42, beta=0.0)

        self._button_rects = {}
        if self.config.show_hud:
            self._draw_status(frame, state, w, h, s)
            self._draw_badges(frame, state, w, h, s)
            dock_rect = self._draw_dock(frame, state, w, h, s, hover if not modal_active else None)
            toast_bottom = dock_rect[1] - int(round(14 * s))
        else:
            # Clean feed mode: no status cards, badges or menu dock.
            toast_bottom = h - int(round(18 * s))
        if not modal_active:
            self._draw_toast(frame, state, w, toast_bottom, s)

        if modal_active:
            modal = self._modal(state, w, h, s)
            if modal is not None:
                sprite, mx, my = modal
                blit_sprite(frame, sprite, mx, my)

        if state.flash > 0.01 and not modal_active:
            key = (w, h)
            white = self._white.get(key)
            if white is None:
                white = np.full((h, w, 3), 255, dtype=np.uint8)
                self._white.clear()
                self._white[key] = white
            alpha = float(min(0.62, 0.56 * state.flash))
            cv2.addWeighted(frame, 1.0, white, alpha, 0.0, dst=frame)

    def _draw_status(self, frame: np.ndarray, state: UIState, w: int, h: int, s: float) -> None:
        meta = _MODE_META.get(state.gesture, _MODE_META[GestureType.NONE])
        title = meta["title"]
        accent = meta["accent"]
        icon_name = meta["icon"]
        subtitle, subtitle_color = self._subtitle(state)
        if subtitle_color is None:
            subtitle_color = _MUTED

        pad_x = int(round(17 * s))
        pad_y = int(round(13 * s))
        icon_px = int(round(46 * s))
        gap = int(round(13 * s))
        title_px = max(12, int(round(22.5 * s)))
        sub_px = max(9, int(round(12.5 * s)))

        title_sprite = self._text_sprite(title, title_px, bold=True, color=_TEXT)
        sub_sprite = self._text_sprite(subtitle, sub_px, bold=False, color=subtitle_color)
        text_w = max(title_sprite.shape[1], sub_sprite.shape[1], int(round(242 * s)))
        show_progress = (
            state.candidate != GestureType.NONE
            and state.progress > 0.01
            and state.candidate != state.gesture
            and not state.paused
        )
        progress_h = int(round(4 * s))
        text_block_h = title_sprite.shape[0] + int(round(4 * s)) + sub_sprite.shape[0]
        content_h = max(icon_px, text_block_h + (int(round(9 * s)) + progress_h if show_progress else 0))
        panel_w = pad_x * 2 + icon_px + gap + text_w
        panel_h = pad_y * 2 + content_h

        x0 = int(round(22 * s))
        y0 = int(round(20 * s))
        radius = 20 * s
        panel = self._glass(panel_w, panel_h, radius, (8, 11, 20, 188), (255, 255, 255, 30), 1.0)
        blit_sprite(frame, panel, x0, y0)

        # Coloured icon tile.
        tile = self._status_tile(icon_name, accent, icon_px)
        tile_y = y0 + (panel_h - icon_px) // 2
        blit_sprite(frame, tile, x0 + pad_x, tile_y)

        # Title + subtitle.
        tx = x0 + pad_x + icon_px + gap
        ty = y0 + (panel_h - content_h) // 2
        blit_sprite(frame, title_sprite, tx, ty)
        sub_y = ty + title_sprite.shape[0] + int(round(4 * s))
        blit_sprite(frame, sub_sprite, tx, sub_y)

        if show_progress:
            bar_y = sub_y + sub_sprite.shape[0] + int(round(5 * s))
            bar_w = text_w
            self._draw_alpha_rect(frame, tx, bar_y, bar_w, progress_h, (255, 255, 255), 34)
            candidate_accent = _MODE_META.get(state.candidate, _MODE_META[GestureType.NONE])["accent"]
            fill_w = int(round(bar_w * max(0.0, min(1.0, state.progress))))
            if fill_w > 0:
                self._draw_alpha_rect(frame, tx, bar_y, fill_w, progress_h, _mix(candidate_accent, _WHITE, 0.15), 235)

    @staticmethod
    def _draw_alpha_rect(frame: np.ndarray, x: int, y: int, w: int, h: int, rgb: tuple[int, int, int], alpha: int) -> None:
        h_img, w_img = frame.shape[:2]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(w_img, int(x) + int(w)), min(h_img, int(y) + int(h))
        if x1 <= x0 or y1 <= y0 or alpha <= 0:
            return
        roi = frame[y0:y1, x0:x1]
        overlay = np.empty_like(roi)
        overlay[:] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        a = max(0.0, min(1.0, alpha / 255.0))
        cv2.addWeighted(roi, 1.0 - a, overlay, a, 0.0, dst=roi)

    def _draw_badges(self, frame: np.ndarray, state: UIState, w: int, h: int, s: float) -> None:
        fps = float(state.fps or 0.0)
        if fps >= 45.0:
            dot = _SUCCESS
        elif fps >= 25.0:
            dot = _WARNING
        else:
            dot = _DANGER
        fps_text = f"{int(round(fps))} FPS" if fps > 0.5 else "-- FPS"
        hands = int(max(0, state.hand_count))
        hands_text = f"{hands} HAND" if hands == 1 else f"{hands} HANDS"
        fps_badge = self._badge(fps_text, dot, s)
        hands_badge = self._badge(hands_text, _ACCENT, s)
        right = w - int(round(22 * s))
        top = int(round(20 * s))
        hx = right - hands_badge.shape[1]
        blit_sprite(frame, hands_badge, hx, top)
        fx = hx - int(round(8 * s)) - fps_badge.shape[1]
        blit_sprite(frame, fps_badge, fx, top)

    def _dock_specs(self, state: UIState, s: float) -> list[tuple[str, str, str, bool, bool, bool, tuple[int, int, int], int]]:
        sound_label = state.sound_label or "Sound Off"
        sound_disabled = not state.audio_usable
        camera_icon = "play" if state.paused else "pause"
        camera_label = "Resume Cam" if state.paused else "Pause Cam"
        sound_icon = "muted" if sound_label.strip().lower() in ("muted", "sound off") else "sound"
        fullscreen_icon = "windowed" if state.fullscreen else "fullscreen"
        fullscreen_label = "Windowed" if state.fullscreen else "Fullscreen"
        specs = {
            "camera": (camera_label, camera_icon, False, state.paused, False, _WARNING, 118),
            "skeleton": ("Skeleton", "skeleton", False, bool(state.skeleton), False, _ACCENT, 112),
            "sound": (sound_label, sound_icon, False, False, sound_disabled, _ACCENT, 112),
            "screenshot": ("Snapshot", "snapshot", False, False, False, _ACCENT, 118),
            "fullscreen": (
                fullscreen_label,
                fullscreen_icon,
                False,
                bool(state.fullscreen),
                not state.fullscreen_supported,
                _ACCENT,
                128,
            ),
            "exit": ("Exit", "exit", False, False, False, _DANGER, 88),
        }
        result: list[tuple[str, str, str, bool, bool, bool, tuple[int, int, int], int]] = []
        for button_id, _base_w in _DOCK_ITEMS:
            label, icon, hovered, active, disabled, accent, base_w = specs[button_id]
            result.append((button_id, label, icon, hovered, active, disabled, accent, base_w))
        return result

    def _draw_dock(
        self,
        frame: np.ndarray,
        state: UIState,
        w: int,
        h: int,
        s: float,
        hover: Optional[tuple[int, int]],
    ) -> tuple[int, int, int, int]:
        specs = self._dock_specs(state, s)
        button_h = int(round(46 * s))
        pad = int(round(8 * s))
        gap = int(round(6 * s))
        widths = [max(40, int(round(base_w * s))) for _id, _label, _icon, _hov, _act, _dis, _acc, base_w in specs]
        dock_w = sum(widths) + gap * (len(widths) - 1) + pad * 2
        # Safety for very narrow windows: shrink all widths proportionally.
        max_dock_w = int(w - 16 * s)
        if dock_w > max_dock_w and dock_w > 0:
            factor = max_dock_w / float(dock_w)
            widths = [max(26, int(round(bw * factor))) for bw in widths]
            gap = max(2, int(round(gap * factor)))
            pad = max(3, int(round(pad * factor)))
            dock_w = sum(widths) + gap * (len(widths) - 1) + pad * 2
        dock_h = button_h + pad * 2
        x0 = (w - dock_w) // 2
        y0 = h - int(round(22 * s)) - dock_h
        bg = self._glass(dock_w, dock_h, 22 * s, (9, 12, 21, 176), (255, 255, 255, 32), 1.0)
        blit_sprite(frame, bg, x0, y0)

        # Hover detection against the freshly computed layout.
        hovered_id: Optional[str] = None
        if hover is not None:
            hx, hy = hover
            bx = x0 + pad
            for (button_id, *_), bw in zip(specs, widths):
                rect = (bx, y0 + pad, bw, button_h)
                if rect[0] <= hx < rect[0] + rect[2] and rect[1] <= hy < rect[1] + rect[3]:
                    hovered_id = button_id
                    break
                bx += bw + gap

        self._button_rects = {}
        bx = x0 + pad
        for (button_id, label, icon, _hov, active, disabled, accent, _base_w), bw in zip(specs, widths):
            hovered = hovered_id == button_id
            sprite = self._button(
                button_id,
                label,
                bw,
                button_h,
                s,
                hovered=hovered,
                active=active,
                disabled=disabled,
                icon_name=icon,
                accent=accent,
            )
            by = y0 + pad
            blit_sprite(frame, sprite, bx, by)
            self._button_rects[button_id] = (bx, by, bw, button_h)
            bx += bw + gap
        return x0, y0, dock_w, dock_h

    def _draw_toast(self, frame: np.ndarray, state: UIState, w: int, bottom_y: int, s: float) -> None:
        if not state.toast or state.toast_alpha <= 0.01:
            return
        text = state.toast
        key = ("toast", text, round(s, 3), round(float(state.toast_alpha), 2))
        sprite = self._lru_get(
            self._sprite_cache,
            key,
            lambda: self._make_toast(text, s),
            24,
        )
        x = (w - sprite.shape[1]) // 2
        y = bottom_y - sprite.shape[0]
        y = max(int(round(12 * s)), y)
        blit_sprite(frame, sprite, x, y, opacity=float(state.toast_alpha))

    def _make_toast(self, text: str, s: float) -> np.ndarray:
        ss = 2
        font_px = max(9, int(round(13.0 * s)))
        font = self._font(font_px * ss, True)
        tb = font.getbbox(text, anchor="la")
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x = int(round(17 * s))
        height = max(28, int(round(38 * s)))
        width = int(math.ceil((tw / ss + pad_x * 2))) + 2
        W, H = width * ss, height * ss
        image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            [0, 0, W - 1, H - 1],
            radius=int(H / 2),
            fill=(10, 14, 24, 232),
            outline=(110, 231, 255, 130),
            width=max(1, ss),
        )
        tx = (W - tw) / 2.0 - tb[0]
        ty = (H - th) / 2.0 - tb[1]
        draw.text((tx, ty), text, font=font, fill=(244, 247, 255, 255), anchor="la")
        return _rgba_to_bgra(image.resize((width, height), Image.Resampling.LANCZOS))

    # ------------------------------------------------------------------ hit test
    def button_at(self, x: int, y: int) -> Optional[str]:
        """Return the dock button id under a window-space point, if any."""
        for button_id, (bx, by, bw, bh) in self._button_rects.items():
            if bx <= x < bx + bw and by <= y < by + bh:
                return button_id
        return None

    @property
    def button_rects(self) -> dict[str, tuple[int, int, int, int]]:
        return dict(self._button_rects)

    @property
    def last_size(self) -> tuple[int, int]:
        return self._last_size

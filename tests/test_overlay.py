"""Headless rendering and hit-testing tests for the OpenCV HUD overlay."""

from __future__ import annotations

import unittest
from typing import Any

import cv2
import numpy as np

from config import PALETTE, UIConfig
from detection.gesture_recognition import GestureType
from ui.overlay import OverlayUI, UIState


def _base_frame(width: int = 960, height: int = 540) -> np.ndarray:
    """A busy, mid-bright frame so overlays are clearly visible."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[..., 0] = np.clip(70 + 90 * x + 35 * y, 0, 255).astype(np.uint8)
    frame[..., 1] = np.clip(88 + 70 * y, 0, 255).astype(np.uint8)
    frame[..., 2] = np.clip(105 + 60 * (1.0 - x), 0, 255).astype(np.uint8)
    return frame


def _render_copy(overlay: OverlayUI, state: UIState, width: int = 960, height: int = 540,
                 hover: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    base = _base_frame(width, height)
    frame = base.copy()
    overlay.render(frame, state, hover)
    return base, frame


class OverlayRenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.overlay = OverlayUI(UIConfig(show_hud=True))

    def test_every_mode_shows_its_status_title(self) -> None:
        ui = self.overlay
        capture: list[str] = []
        original = ui._text_sprite

        def recording(text: str, *args: Any, **kwargs: Any) -> np.ndarray:
            capture.append(text)
            return original(text, *args, **kwargs)

        ui._text_sprite = recording  # type: ignore[method-assign]
        expected = {
            GestureType.NONE: "WAITING FOR GESTURE",
            GestureType.RAIN: "RAIN MODE",
            GestureType.LOVE: "LOVE MODE",
            GestureType.DISCO: "DISCO MODE",
        }
        for gesture, title in expected.items():
            capture.clear()
            state = UIState(gesture=gesture, confidence=0.9, fps=58.0, hand_count=2)
            base, frame = _render_copy(ui, state, 960, 540)
            self.assertIn(title, capture)
            self.assertEqual(frame.shape, base.shape)
            self.assertEqual(frame.dtype, np.uint8)
            self.assertFalse(np.array_equal(base, frame))
            self.assertEqual(ui.last_size, (960, 540))

    def test_candidate_progress_and_hand_count_subtitles(self) -> None:
        ui = self.overlay
        capture: list[str] = []
        original = ui._text_sprite

        def recording(text: str, *args: Any, **kwargs: Any) -> np.ndarray:
            capture.append(text)
            return original(text, *args, **kwargs)

        ui._text_sprite = recording  # type: ignore[method-assign]

        _render_copy(ui, UIState(gesture=GestureType.NONE, hand_count=0))
        self.assertIn("Show both thumbs down, a heart, or the rock sign.", capture)
        capture.clear()

        _render_copy(ui, UIState(gesture=GestureType.NONE, hand_count=1))
        self.assertIn("One hand in view - bring in your other hand for two-hand gestures.", capture)
        capture.clear()

        _render_copy(ui, UIState(gesture=GestureType.NONE, hand_count=2))
        self.assertIn("Hands in view - make a gesture and hold it for a moment.", capture)
        capture.clear()

        state = UIState(
            gesture=GestureType.NONE,
            candidate=GestureType.RAIN,
            progress=0.5,
            hand_count=2,
        )
        _render_copy(ui, state)
        self.assertTrue(any(t == "Hold steady - Rain mode 50%" for t in capture), capture)
        capture.clear()

        # Once confirmed, the subtitle reflects the active mode.
        _render_copy(ui, UIState(gesture=GestureType.RAIN, confidence=0.95, hand_count=2))
        self.assertTrue(any("Storm active" in t for t in capture), capture)
        capture.clear()
        _render_copy(ui, UIState(gesture=GestureType.LOVE, hand_count=2))
        self.assertTrue(any("Love is in the air" in t for t in capture), capture)
        capture.clear()
        _render_copy(ui, UIState(gesture=GestureType.DISCO, hand_count=1))
        self.assertTrue(any("floor is yours" in t for t in capture), capture)

    def test_all_states_smoke_render(self) -> None:
        ui = self.overlay
        states = [
            UIState(fps=60.0, hand_count=2),
            UIState(fps=30.0, hand_count=1, skeleton=True, fullscreen=True),
            UIState(fps=8.0, hand_count=0, sound_label="Muted", audio_usable=True),
            UIState(fps=0.0, hand_count=0, sound_label="Sound Off", audio_usable=False),
            UIState(gesture=GestureType.RAIN, fps=52.0, hand_count=2, toast="Camera reconnected", toast_alpha=0.8),
            UIState(gesture=GestureType.LOVE, fps=48.0, hand_count=2, flash=0.9),
            UIState(gesture=GestureType.DISCO, fps=60.0, hand_count=1, sound_label="Sound 55%"),
            UIState(paused=True, sound_label="Sound 55%"),
            UIState(camera_error="Camera 0 could not be opened. Check that it is not in use by another app."),
            UIState(tracker_error="The MediaPipe model file is missing. Reinstall the assets folder."),
            UIState(loading_text="Starting the camera and MediaPipe hand tracking..."),
            # Very long unbroken text must wrap/clamp instead of crashing.
            UIState(camera_error="X" * 400),
        ]
        for state in states:
            with self.subTest(state=state):
                base, frame = _render_copy(ui, state, 960, 540)
                self.assertEqual(frame.shape, (540, 960, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertFalse(np.array_equal(base, frame))

    def test_modal_cards_dim_footage_and_suppress_toast(self) -> None:
        ui = self.overlay
        plain = _base_frame(960, 540)
        base, modal = _render_copy(ui, UIState(camera_error="No camera found."))
        # Dimming lowers the average brightness (the dark modal card adds to it).
        self.assertLess(float(modal.mean()), float(plain.mean()) * 0.7)
        # A toast supplied together with a modal must not be drawn over it.
        with_toast = plain.copy()
        ui.render(
            with_toast,
            UIState(camera_error="No camera found.", toast="Should be hidden", toast_alpha=1.0),
        )
        np.testing.assert_array_equal(modal, with_toast)

        # Paused takes visual priority over a camera error, and each state renders.
        _, paused = _render_copy(ui, UIState(paused=True, camera_error="ignored while paused"))
        self.assertFalse(np.array_equal(modal, paused))

    def test_flash_brightens_more_than_baseline(self) -> None:
        ui = self.overlay
        _, plain = _render_copy(ui, UIState(gesture=GestureType.LOVE, hand_count=2))
        _, flashed = _render_copy(ui, UIState(gesture=GestureType.LOVE, hand_count=2, flash=1.0))
        self.assertGreater(float(flashed.mean()), float(plain.mean()) + 15.0)

    def test_other_resolutions_and_tiny_frames(self) -> None:
        ui = self.overlay
        for width, height in ((320, 180), (640, 360), (1280, 720), (1920, 1080), (64, 48), (16, 16), (7, 7)):
            with self.subTest(size=(width, height)):
                frame = np.full((height, width, 3), 100, dtype=np.uint8)
                ui.render(frame, UIState(gesture=GestureType.DISCO, fps=60.0, hand_count=2), (5, 5))
                self.assertEqual(frame.shape, (height, width, 3))
                self.assertEqual(frame.dtype, np.uint8)
        # Degenerate inputs are ignored safely.
        ui.render(np.zeros((0, 0, 3), dtype=np.uint8), UIState())
        ui.render(None, UIState())  # type: ignore[arg-type]

    def test_hover_changes_only_the_hovered_button(self) -> None:
        ui = self.overlay
        state = UIState(gesture=GestureType.NONE, hand_count=1, fps=60.0)
        base, plain = _render_copy(ui, state, 960, 540)
        rects = ui.button_rects
        self.assertEqual(set(rects), {"camera", "skeleton", "sound", "screenshot", "fullscreen", "exit"})
        bx, by, bw, bh = rects["skeleton"]
        hovered = base.copy()
        ui.render(hovered, state, (bx + bw // 2, by + bh // 2))
        self.assertFalse(np.array_equal(plain, hovered))
        # Hover state must not change the clickable layout.
        self.assertEqual(ui.button_rects, rects)


class HiddenHudTests(unittest.TestCase):
    def test_clean_feed_has_no_panels_badges_or_buttons(self) -> None:
        ui = OverlayUI(UIConfig())  # show_hud defaults to False
        base = _base_frame(960, 540)
        frame = base.copy()
        state = UIState(
            gesture=GestureType.RAIN,
            confidence=0.95,
            candidate=GestureType.LOVE,
            progress=0.6,
            fps=60.0,
            hand_count=2,
            skeleton=True,
            sound_label="Sound 55%",
        )
        ui.render(frame, state, (10, 10))
        # With no effect, toast, flash or modal, the clean feed is untouched.
        np.testing.assert_array_equal(frame, base)
        self.assertEqual(ui.button_rects, {})
        self.assertIsNone(ui.button_at(480, 520))
        self.assertEqual(ui.last_size, (960, 540))

    def test_hidden_hud_still_shows_toast_flash_and_error_modal(self) -> None:
        ui = OverlayUI(UIConfig())
        base = _base_frame(960, 540)

        toast_frame = base.copy()
        ui.render(toast_frame, UIState(toast="Snapshot saved - screenshots/test.png", toast_alpha=1.0))
        self.assertFalse(np.array_equal(base, toast_frame))
        self.assertEqual(ui.button_rects, {})

        flash_frame = base.copy()
        ui.render(flash_frame, UIState(flash=1.0))
        self.assertGreater(float(flash_frame.mean()), float(base.mean()) + 15.0)

        modal_frame = base.copy()
        ui.render(modal_frame, UIState(camera_error="No camera found."))
        self.assertFalse(np.array_equal(base, modal_frame))
        self.assertLess(float(modal_frame.mean()), float(base.mean()) * 0.7)
        self.assertEqual(ui.button_rects, {})


class OverlayHitTestingTests(unittest.TestCase):
    def _draw(self, width: int = 1280, height: int = 720, **state_kwargs: Any) -> tuple[OverlayUI, np.ndarray]:
        ui = OverlayUI(UIConfig(show_hud=True))
        frame = np.full((height, width, 3), 90, dtype=np.uint8)
        ui.render(frame, UIState(**state_kwargs))
        return ui, frame

    def test_six_dock_buttons_hit_test_at_common_resolutions(self) -> None:
        for width, height in ((1280, 720), (960, 540), (640, 360), (1920, 1080)):
            with self.subTest(size=(width, height)):
                ui, _ = self._draw(width, height, fps=60.0, hand_count=2)
                rects = ui.button_rects
                self.assertEqual(
                    list(rects),
                    ["camera", "skeleton", "sound", "screenshot", "fullscreen", "exit"],
                )
                previous_right = -1
                for name, (x, y, bw, bh) in rects.items():
                    self.assertGreaterEqual(x, 0, name)
                    self.assertGreaterEqual(y, 0, name)
                    self.assertLessEqual(x + bw, width, name)
                    self.assertLessEqual(y + bh, height, name)
                    self.assertGreaterEqual(x, previous_right, f"{name} overlaps previous button")
                    previous_right = x + bw
                    # Center and all four corners just inside map to the button.
                    for px, py in (
                        (x, y),
                        (x + bw - 1, y),
                        (x, y + bh - 1),
                        (x + bw - 1, y + bh - 1),
                        (x + bw // 2, y + bh // 2),
                    ):
                        self.assertEqual(ui.button_at(px, py), name, (name, px, py))

                # Gaps, outside points and the top of the screen are not buttons.
                items = list(rects.items())
                for (_, a), (_, b) in zip(items, items[1:]):
                    gap_x = a[0] + a[2]
                    self.assertLess(gap_x, b[0])
                    self.assertIsNone(ui.button_at(gap_x, a[1] + a[3] // 2))
                self.assertIsNone(ui.button_at(width // 2, 5))
                self.assertIsNone(ui.button_at(width // 2, height - 3))
                self.assertIsNone(ui.button_at(-1, rects["camera"][1]))
                self.assertIsNone(ui.button_at(width + 50, rects["exit"][1]))

    def test_button_rects_are_replaced_on_resize(self) -> None:
        ui, _ = self._draw(1280, 720, fps=60.0, hand_count=1)
        big = ui.button_rects
        frame = np.full((360, 640, 3), 80, dtype=np.uint8)
        ui.render(frame, UIState(fps=60.0, hand_count=1))
        small = ui.button_rects
        self.assertEqual(set(small), set(big))
        self.assertNotEqual(big["camera"], small["camera"])
        self.assertEqual(ui.last_size, (640, 360))
        cx, cy, cw, ch = small["exit"]
        self.assertEqual(ui.button_at(cx + cw // 2, cy + ch // 2), "exit")
        # Old coordinates from the larger window must not match.
        self.assertIsNone(ui.button_at(big["camera"][0] + 5, big["camera"][1] + 5))

    def test_controls_stay_clickable_in_modals_and_disabled_audio(self) -> None:
        # The dock is still laid out under modal cards; the app uses button_at
        # for Pause/Resume and keeps Exit available in error states.
        for kwargs in (
            {"paused": True},
            {"camera_error": "Camera unavailable"},
            {"tracker_error": "Tracker unavailable"},
            {"loading_text": "Waiting for the first camera frame..."},
            {"audio_usable": False, "sound_label": "Sound Off"},
        ):
            with self.subTest(state=kwargs):
                ui, _ = self._draw(1280, 720, **kwargs)
                rects = ui.button_rects
                self.assertEqual(len(rects), 6)
                for name, (x, y, bw, bh) in rects.items():
                    self.assertEqual(ui.button_at(x + bw // 2, y + bh // 2), name)

    def test_hud_palette_used_for_modes(self) -> None:
        # Keep the status accent mapping stable for docs/screenshots.
        self.assertEqual(PALETTE["rain"], (96, 170, 255))
        self.assertEqual(PALETTE["love"], (255, 92, 160))
        self.assertEqual(PALETTE["disco"], (196, 108, 255))


if __name__ == "__main__":
    unittest.main()

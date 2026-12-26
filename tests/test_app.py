"""End-to-end tests for GestureFXApp using fake camera/window/audio/overlay.

The real effects, HUD rendering, tracker worker and CLI config are exercised;
only the hardware-facing edges are simulated.  Scripted drivers act as the
user by clicking HUD buttons or sending keys once the rendered UI reaches the
expected state.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import app as app_module
from app import GestureFXApp, OpenCVWindow, save_screenshot
from config import (
    AppConfig,
    AudioConfig,
    CameraConfig,
    EffectsConfig,
    GestureConfig,
    TrackerConfig,
    UIConfig,
)
from detection.gesture_recognition import GestureType
from detection.hand_tracker import HandTrackerError
from detection.tracking_worker import HandTrackingWorker
from tests.synthetic_hands import (
    make_heart_hands,
    make_open_hands,
    make_rock_hand,
    make_thumbs_down_hands,
)
from ui.overlay import OverlayUI, UIState


# --------------------------------------------------------------------- test doubles
class RecordingOverlay(OverlayUI):
    """Real HUD renderer that remembers every state it was asked to draw."""

    def __init__(self, config: UIConfig | None = None) -> None:
        super().__init__(config)
        self.states: list[UIState] = []
        self.toasts: list[str] = []

    def render(self, frame, state, hover=None) -> None:  # type: ignore[override]
        self.states.append(state)
        if state.toast and state.toast_alpha > 0.01:
            self.toasts.append(state.toast)
        super().render(frame, state, hover)

    @property
    def last(self) -> UIState:
        return self.states[-1] if self.states else UIState()

    def saw_gesture(self, gesture: GestureType) -> bool:
        return any(s.gesture == gesture for s in self.states)


class FakeWindow:
    """Headless stand-in for the OpenCV HighGUI window."""

    def __init__(self, width: int = 640, height: int = 360, *, fail_fullscreen: bool = False) -> None:
        self.width = width
        self.height = height
        self.fail_fullscreen = fail_fullscreen
        self.open_calls = 0
        self.close_calls = 0
        self.closed = False
        self.mouse_handler = None
        self.fullscreen_calls: list[bool] = []
        self.fullscreen = False
        self.imshow_calls = 0
        self.last_frame: np.ndarray | None = None
        self.frame_shapes: set[tuple[int, ...]] = set()
        self._keys: list[int] = []
        self.on_poll = None

    def queue_key(self, key: int) -> None:
        self._keys.append(int(key))

    def open(self) -> None:
        self.open_calls += 1

    def set_mouse_handler(self, handler) -> None:
        self.mouse_handler = handler

    def viewport(self) -> tuple[int, int]:
        return self.width, self.height

    def imshow(self, frame: np.ndarray) -> None:
        if self.closed:
            return
        self.imshow_calls += 1
        self.last_frame = frame.copy()
        self.frame_shapes.add(tuple(frame.shape))

    def poll_key(self, delay_ms: int) -> int:
        if self.on_poll is not None:
            self.on_poll(self)
        if self._keys:
            return self._keys.pop(0)
        if self.closed:
            return -1
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        return -1

    def is_closed(self) -> bool:
        return self.closed

    def set_fullscreen(self, enabled: bool) -> bool:
        self.fullscreen_calls.append(bool(enabled))
        if self.fail_fullscreen:
            raise RuntimeError("backend has no fullscreen support")
        self.fullscreen = bool(enabled)
        return True

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class FakeCamera:
    """Synthetic camera sharing a mutable script with the fake hand tracker."""

    def __init__(self, script: dict, width: int = 640, height: int = 360, *, index: int = 0) -> None:
        self.script = script
        self.width = width
        self.height = height
        self.index = index
        self.frame_id = 0
        self.error: str | None = None
        self.paused = False
        self.start_calls = 0
        self.stop_calls = 0
        self.paused_calls: list[bool] = []
        self.index_calls: list[int] = []
        self.fail_start: BaseException | None = None
        self._frame: np.ndarray | None = None

    def _make_frame(self) -> np.ndarray:
        h, w = self.height, self.width
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        base = np.array(self.script.get("color", (45, 80, 140)), dtype=np.float32)[None, None, :]
        frame = base + 35.0 * x + 25.0 * y
        return np.clip(frame, 0, 255).astype(np.uint8)

    def start(self, wait_timeout: float = 2.5) -> None:
        self.start_calls += 1
        if self.fail_start is not None:
            # Like the real handler, a failed start leaves the camera in an
            # error state until the index is retried/cleared.
            self.error = str(self.fail_start)
            raise self.fail_start

    def stop(self) -> None:
        self.stop_calls += 1
        self.paused = True

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self.paused_calls.append(self.paused)
        if self.paused:
            self._frame = None

    def set_index(self, index: int) -> None:
        self.index = int(index)
        self.index_calls.append(int(index))
        self.error = None
        self.paused = False

    def read(self, copy: bool = True):
        if self.paused:
            return None, None
        if self.error is not None:
            # Mimic the real handler returning the previous frame alongside an
            # error: the app must not treat those stale pixels as live.
            return self._frame, self.error
        frame = self._make_frame()
        self._frame = frame
        self.frame_id += 1
        return (frame.copy() if copy else frame), None


class ScriptedTracker:
    def __init__(self, script: dict) -> None:
        self.script = script
        self.calls = 0
        self.reset_calls = 0
        self.close_calls = 0
        self.closed = False
        self.detect_shapes: list[tuple[int, ...]] = []

    def detect(self, frame, timestamp_ms=None):
        self.calls += 1
        self.detect_shapes.append(tuple(frame.shape))
        if self.script.get("fail_tracker"):
            raise RuntimeError(self.script.get("tracker_error", "tracker exploded"))
        return list(self.script["hands"])

    def reset(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class FakePlayer:
    """Stateful audio double with the same public surface as DiscoMusicPlayer."""

    def __init__(self, *, enabled: bool = True, available: bool = True, volume: float = 0.55) -> None:
        self.enabled = enabled
        self.available = available
        self.volume = volume
        self.muted = False
        self.reason = None if available else "audio device unavailable (no output device)"
        self.preparing = False
        self.playing = False
        self.want_active = False
        self.prepare_calls = 0
        self.active_calls: list[bool] = []
        self.shutdown_calls = 0
        self.volume_calls: list[float] = []

    @property
    def status_label(self) -> str:
        if not self.enabled or not self.available:
            return "Sound Off"
        if self.muted or self.volume <= 0.0:
            return "Muted"
        return f"Sound {int(round(self.volume * 100))}%"

    def _refresh(self) -> None:
        self.playing = bool(
            self.want_active and self.enabled and self.available and not self.muted and self.volume > 0.0
        )

    def prepare_async(self) -> None:
        self.prepare_calls += 1

    def set_active(self, active: bool) -> None:
        self.want_active = bool(active)
        self.active_calls.append(bool(active))
        self._refresh()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        self._refresh()
        return self.muted

    def set_volume(self, volume: float) -> float:
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self.volume_calls.append(self.volume)
        if self.volume > 0.0 and self.muted:
            self.muted = False
        self._refresh()
        return self.volume

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.want_active = False
        self.playing = False


# --------------------------------------------------------------------- helpers
def _config(**overrides) -> AppConfig:
    base = AppConfig()
    config = replace(
        base,
        camera=replace(base.camera, index=0, width=640, height=360, fps=60),
        ui=replace(base.ui, target_fps=120, show_hud=True),
        effects=EffectsConfig(),
        audio=AudioConfig(enabled=True, volume=0.55),
        audio_enabled=True,
    )
    return replace(config, **overrides) if overrides else config


def _click_button(win: FakeWindow, overlay: OverlayUI, button_id: str) -> None:
    x, y, w, h = overlay.button_rects[button_id]
    win.mouse_handler(cv2.EVENT_LBUTTONDOWN, x + w // 2, y + h // 2, 0, None)


def _timeout_guard(driver, win: FakeWindow) -> bool:
    """Queue a clean quit if a scripted UI test stalls."""
    if time.monotonic() - driver["start"] > driver["timeout"]:
        if not driver["timed_out"]:
            driver["timed_out"] = True
            win.queue_key(ord("q"))
        return True
    return False


# --------------------------------------------------------------------- tests
class FullAppFlowTests(unittest.TestCase):
    def test_all_modes_audio_screenshot_pause_resume_and_exit(self) -> None:
        script = {
            "hands": make_thumbs_down_hands(),
            "color": (45, 80, 140),
        }
        overlay = RecordingOverlay(UIConfig(show_hud=True))
        window = FakeWindow(640, 360)
        camera = FakeCamera(script, 640, 360)
        player = FakePlayer()
        created: list[ScriptedTracker] = []
        calls = {"tracker_factory": 0}

        def tracker_factory():
            calls["tracker_factory"] += 1
            tracker = ScriptedTracker(script)
            created.append(tracker)
            return tracker

        config = _config()
        app = GestureFXApp(
            config,
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=tracker_factory,
        )

        driver = {"start": time.monotonic(), "timeout": 25.0, "timed_out": False, "stage": 0}
        seen = {
            "rain_intensity": 0.0,
            "love_intensity": 0.0,
            "disco_intensity": 0.0,
            "resumed_disco": False,
            "screenshot_clean": None,
            "screenshot_path": None,
            "pause_state": None,
        }
        real_save = app_module.save_screenshot

        def capture_save(frame, directory, prefix="gesturefx"):
            seen["screenshot_clean"] = frame.copy()
            path = real_save(frame, directory, prefix)
            seen["screenshot_path"] = path
            return path

        def driver_poll(win: FakeWindow) -> None:
            if _timeout_guard(driver, win):
                return
            state = overlay.last
            stage = driver["stage"]

            if stage == 0:
                # RAIN: confirmed by the worker and visibly faded in.
                if state.gesture == GestureType.RAIN and app.effects.intensity(GestureType.RAIN) > 0.6:
                    seen["rain_intensity"] = app.effects.intensity(GestureType.RAIN)
                    self.assertEqual(app.effects.target, GestureType.RAIN)
                    win.queue_key(ord("s"))
                    driver["stage"] = 1
            elif stage == 1:
                # Screenshot toast confirms the file was written and flash began.
                if any(t.startswith("Snapshot saved - ") for t in overlay.toasts[-4:]):
                    script["hands"] = make_heart_hands()
                    script["color"] = (130, 55, 120)
                    driver["stage"] = 2
            elif stage == 2:
                # LOVE: wait for the new mode and its pink effect to appear.
                if state.gesture == GestureType.LOVE and app.effects.intensity(GestureType.LOVE) > 0.6:
                    seen["love_intensity"] = app.effects.intensity(GestureType.LOVE)
                    self.assertEqual(app.effects.target, GestureType.LOVE)
                    self.assertTrue(state.skeleton)  # visible by default
                    win.queue_key(ord("k"))
                    driver["stage"] = 3
            elif stage == 3:
                # Skeleton starts visible; K turns it off on the following frame.
                if not state.skeleton and any("skeleton overlay off" in t for t in overlay.toasts[-4:]):
                    win.queue_key(ord("k"))
                    driver["stage"] = 4
            elif stage == 4:
                # K again turns the skeleton back on.
                if state.skeleton and any("skeleton overlay on" in t for t in overlay.toasts[-4:]):
                    script["hands"] = make_rock_hand()
                    script["color"] = (35, 125, 80)
                    driver["stage"] = 5
            elif stage == 5:
                # DISCO: beat active, audio playing, neon effect present.
                if (
                    state.gesture == GestureType.DISCO
                    and app.effects.intensity(GestureType.DISCO) > 0.6
                    and player.playing
                ):
                    seen["disco_intensity"] = app.effects.intensity(GestureType.DISCO)
                    self.assertEqual(app.effects.target, GestureType.DISCO)
                    _click_button(win, overlay, "camera")
                    driver["stage"] = 6
            elif stage == 6:
                # Paused modal is visible; click the same button to resume.
                if state.paused and not player.playing:
                    seen["pause_state"] = state
                    _click_button(win, overlay, "camera")
                    driver["stage"] = 7
            elif stage == 7:
                # After resume the tracker resets, then DISCO is re-confirmed.
                if (
                    not state.paused
                    and state.gesture == GestureType.DISCO
                    and player.playing
                ):
                    seen["resumed_disco"] = True
                    _click_button(win, overlay, "exit")
                    driver["stage"] = 8

        window.on_poll = driver_poll
        with tempfile.TemporaryDirectory() as raw, mock.patch(
            "config.SCREENSHOTS_DIR", Path(raw) / "shots"
        ), mock.patch("app.save_screenshot", side_effect=capture_save):
            code = app.run()
            shots = sorted((Path(raw) / "shots").glob("*.png"))
            self.assertEqual(len(shots), 1)
            shot = cv2.imread(str(shots[0]), cv2.IMREAD_COLOR)

        self.assertFalse(driver["timed_out"], f"scripted flow stalled at stage {driver['stage']}")
        self.assertEqual(driver["stage"], 8)
        self.assertEqual(code, 0)
        self.assertTrue(app._closed)

        # Each mode was recognised, shown in the HUD and rendered by its effect.
        for gesture in (GestureType.RAIN, GestureType.LOVE, GestureType.DISCO):
            self.assertTrue(overlay.saw_gesture(gesture), f"{gesture} never reached the HUD")
        self.assertGreater(seen["rain_intensity"], 0.6)
        self.assertGreater(seen["love_intensity"], 0.6)
        self.assertGreater(seen["disco_intensity"], 0.6)
        self.assertTrue(seen["resumed_disco"])

        # HUD details: status sound label, skeleton active, screenshot toast/flash, pause card.
        self.assertTrue(
            any(
                s.gesture == GestureType.DISCO
                and s.sound_label == "Sound 55%"
                and s.audio_usable
                and s.hand_count == 1
                for s in overlay.states
            )
        )
        self.assertTrue(any(s.skeleton and s.gesture == GestureType.LOVE for s in overlay.states))
        shot_state = seen["pause_state"]
        self.assertIsNotNone(shot_state)
        assert shot_state is not None
        self.assertTrue(shot_state.skeleton)  # persisted through pause/resume
        self.assertTrue(
            any(
                s.toast
                and s.toast.startswith("Snapshot saved - ")
                and s.flash > 0.5
                for s in overlay.states
            )
        )

        # Screenshot is the clean, native-resolution pre-HUD frame.
        self.assertIsNotNone(seen["screenshot_clean"])
        self.assertIsNotNone(shot)
        assert seen["screenshot_clean"] is not None and shot is not None
        self.assertEqual(shot.shape, (360, 640, 3))
        self.assertEqual(seen["screenshot_clean"].shape, (360, 640, 3))
        np.testing.assert_array_equal(shot, seen["screenshot_clean"])
        self.assertFalse(np.array_equal(seen["screenshot_clean"], window.last_frame))
        self.assertIsNotNone(seen["screenshot_path"])
        assert seen["screenshot_path"] is not None
        self.assertEqual(seen["screenshot_path"], shots[0])

        # Audio follows DISCO only; pause/resume and shutdown keep it in sync.
        self.assertEqual(player.prepare_calls, 1)
        self.assertIn(True, player.active_calls)
        self.assertIn(False, player.active_calls)
        self.assertGreaterEqual(player.active_calls.count(True), 2)
        self.assertFalse(player.playing)
        self.assertEqual(player.shutdown_calls, 1)

        # Camera, worker and window are released exactly once.
        self.assertEqual(camera.start_calls, 1)
        self.assertEqual(camera.stop_calls, 1)
        self.assertEqual(camera.paused_calls, [True, False])
        self.assertEqual(window.open_calls, 1)
        self.assertEqual(window.close_calls, 1)
        self.assertTrue(window.closed)
        self.assertEqual(window.frame_shapes, {(360, 640, 3)})
        self.assertEqual(calls["tracker_factory"], 1)
        self.assertEqual(len(created), 1)
        tracker = created[0]
        self.assertEqual(tracker.close_calls, 1)
        self.assertGreaterEqual(tracker.reset_calls, 2)  # pause + resume
        self.assertGreater(tracker.calls, 30)
        self.assertIsNone(app._worker)


class AppErrorFlowTests(unittest.TestCase):
    def test_camera_error_then_automatic_reconnect(self) -> None:
        script = {"hands": make_open_hands()}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        camera = FakeCamera(script, 640, 360)
        camera.error = "Camera 0 could not be opened or access was denied."
        player = FakePlayer()
        app = GestureFXApp(
            _config(),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=lambda: ScriptedTracker(script),
        )
        driver = {"start": time.monotonic(), "timeout": 15.0, "timed_out": False, "stage": 0}

        def driver_poll(win: FakeWindow) -> None:
            if _timeout_guard(driver, win):
                return
            state = overlay.last
            if driver["stage"] == 0 and state.camera_error:
                self.assertEqual(state.gesture, GestureType.NONE)
                self.assertIsNone(state.loading_text)
                # Simulate the camera becoming available again.
                camera.error = None
                driver["stage"] = 1
            elif driver["stage"] == 1 and state.camera_error is None:
                if any("Camera reconnected" in t for t in overlay.toasts[-12:]):
                    self.assertTrue(
                        any(s.camera_error and "could not be opened" in s.camera_error for s in overlay.states)
                    )
                    win.queue_key(ord("q"))
                    driver["stage"] = 2

        window.on_poll = driver_poll
        code = app.run()
        self.assertFalse(driver["timed_out"])
        self.assertEqual(driver["stage"], 2)
        self.assertEqual(code, 0)
        self.assertEqual(camera.stop_calls, 1)
        self.assertEqual(player.shutdown_calls, 1)
        self.assertTrue(player.active_calls)  # set_active(False) during camera failure
        self.assertNotIn(True, player.active_calls)

    def test_camera_start_failure_shows_error_and_can_retry(self) -> None:
        script = {"hands": make_open_hands()}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        camera = FakeCamera(script, 640, 360)
        camera.fail_start = RuntimeError("camera open failed")
        player = FakePlayer()
        app = GestureFXApp(
            _config(),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=lambda: ScriptedTracker(script),
        )
        driver = {"start": time.monotonic(), "timeout": 15.0, "timed_out": False, "stage": 0}

        def driver_poll(win: FakeWindow) -> None:
            if _timeout_guard(driver, win):
                return
            state = overlay.last
            if driver["stage"] == 0 and state.camera_error:
                self.assertIn("camera open failed", state.camera_error)
                # R retries the camera; the fake index setter also un-pauses it.
                win.queue_key(ord("r"))
                driver["stage"] = 1
            elif (
                driver["stage"] == 1
                and state.camera_error is None
                and state.loading_text is None
                and any("Retrying camera" in t for t in overlay.toasts[-8:])
            ):
                self.assertEqual(state.gesture, GestureType.NONE)
                win.queue_key(ord("q"))
                driver["stage"] = 2

        window.on_poll = driver_poll
        code = app.run()
        self.assertFalse(driver["timed_out"], f"stalled at stage {driver['stage']}")
        self.assertEqual(driver["stage"], 2)
        self.assertEqual(code, 0)
        self.assertEqual(camera.index_calls, [0])
        self.assertTrue(any(s.camera_error for s in overlay.states))

    def test_tracker_startup_failure_then_retry_with_r(self) -> None:
        script = {"hands": make_thumbs_down_hands()}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        camera = FakeCamera(script, 640, 360)
        player = FakePlayer()
        created: list[ScriptedTracker] = []
        calls = {"factory": 0}

        def tracker_factory():
            calls["factory"] += 1
            if calls["factory"] == 1:
                raise HandTrackerError("MediaPipe model file is missing")
            tracker = ScriptedTracker(script)
            created.append(tracker)
            return tracker

        app = GestureFXApp(
            _config(),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=tracker_factory,
        )
        driver = {"start": time.monotonic(), "timeout": 15.0, "timed_out": False, "stage": 0}

        def driver_poll(win: FakeWindow) -> None:
            if _timeout_guard(driver, win):
                return
            state = overlay.last
            if driver["stage"] == 0 and state.tracker_error:
                self.assertIn("MediaPipe model file is missing", state.tracker_error)
                self.assertIsNone(app._worker)
                win.queue_key(ord("r"))
                driver["stage"] = 1
            elif (
                driver["stage"] == 1
                and state.tracker_error is None
                and state.loading_text is None
                and state.gesture == GestureType.RAIN
            ):
                self.assertTrue(any("Hand tracking ready" in t for t in overlay.toasts[-8:]))
                win.queue_key(ord("q"))
                driver["stage"] = 2

        window.on_poll = driver_poll
        code = app.run()
        self.assertFalse(driver["timed_out"], f"stalled at stage {driver['stage']}")
        self.assertEqual(driver["stage"], 2)
        self.assertEqual(code, 0)
        self.assertEqual(calls["factory"], 2)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].close_calls, 1)
        self.assertTrue(any(s.tracker_error for s in overlay.states))
        self.assertTrue(overlay.saw_gesture(GestureType.RAIN))

    def test_tracker_runtime_error_then_retry_replaces_tracker(self) -> None:
        script = {"hands": make_heart_hands(), "fail_tracker": True, "tracker_error": "inference exploded"}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        camera = FakeCamera(script, 640, 360)
        player = FakePlayer()
        created: list[ScriptedTracker] = []

        def tracker_factory():
            tracker = ScriptedTracker(script)
            created.append(tracker)
            return tracker

        app = GestureFXApp(
            _config(),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=tracker_factory,
        )
        driver = {"start": time.monotonic(), "timeout": 15.0, "timed_out": False, "stage": 0}

        def driver_poll(win: FakeWindow) -> None:
            if _timeout_guard(driver, win):
                return
            state = overlay.last
            if driver["stage"] == 0 and state.tracker_error:
                self.assertIn("inference exploded", state.tracker_error)
                script["fail_tracker"] = False
                win.queue_key(ord("r"))
                driver["stage"] = 1
            elif (
                driver["stage"] == 1
                and state.tracker_error is None
                and state.loading_text is None
                and state.gesture == GestureType.LOVE
            ):
                self.assertTrue(any("Hand tracking ready" in t for t in overlay.toasts[-8:]))
                win.queue_key(ord("q"))
                driver["stage"] = 2

        window.on_poll = driver_poll
        code = app.run()
        self.assertFalse(driver["timed_out"], f"stalled at stage {driver['stage']}")
        self.assertEqual(driver["stage"], 2)
        self.assertEqual(code, 0)
        self.assertEqual(len(created), 2)
        self.assertEqual(created[0].close_calls, 1)  # replaced on the worker thread
        self.assertEqual(created[1].close_calls, 1)  # closed during app.close()
        self.assertTrue(overlay.saw_gesture(GestureType.LOVE))

        # A failed retry keeps the error card up and explains that it is still unavailable.
        script["fail_tracker"] = True
        calls = {"factory": 0}

        def always_fail_factory():
            calls["factory"] += 1
            raise HandTrackerError("still broken")

        overlay2 = RecordingOverlay()
        window2 = FakeWindow(640, 360)
        app2 = GestureFXApp(
            _config(),
            camera=FakeCamera({"hands": make_open_hands()}, 640, 360),
            window=window2,
            overlay=overlay2,
            player=FakePlayer(),
            tracker_factory=always_fail_factory,
        )
        driver2 = {"start": time.monotonic(), "timeout": 12.0, "timed_out": False, "stage": 0}

        def driver_poll2(win: FakeWindow) -> None:
            if _timeout_guard(driver2, win):
                return
            state = overlay2.last
            if driver2["stage"] == 0 and state.tracker_error:
                self.assertIn("still broken", state.tracker_error)
                win.queue_key(ord("r"))
                driver2["stage"] = 1
            elif driver2["stage"] == 1 and state.tracker_error and "could not be restarted" in state.tracker_error:
                self.assertIn("still broken", state.tracker_error)
                win.queue_key(ord("q"))
                driver2["stage"] = 2

        window2.on_poll = driver_poll2
        with mock.patch.object(app_module.GestureFXApp, "_thread_safe_stderr", staticmethod(lambda text: None)):
            code2 = app2.run()
        self.assertFalse(driver2["timed_out"], f"stalled at stage {driver2['stage']}")
        self.assertEqual(driver2["stage"], 2)
        self.assertEqual(code2, 0)
        self.assertEqual(calls["factory"], 2)

    def test_fullscreen_unsupported_falls_back_to_window(self) -> None:
        script = {"hands": make_open_hands()}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360, fail_fullscreen=True)
        player = FakePlayer()
        app = GestureFXApp(
            replace(_config(), fullscreen=True),
            camera=FakeCamera(script, 640, 360),
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=lambda: ScriptedTracker(script),
        )
        driver = {"start": time.monotonic(), "timeout": 12.0, "timed_out": False, "stage": 0}

        def driver_poll(win: FakeWindow) -> None:
            if _timeout_guard(driver, win):
                return
            state = overlay.last
            if driver["stage"] == 0 and not state.loading_text and state.fps >= 0.0:
                self.assertFalse(state.fullscreen)
                self.assertFalse(state.fullscreen_supported)
                self.assertTrue(
                    any("Fullscreen is not available" in t for t in overlay.toasts[-12:])
                )
                win.queue_key(ord("f"))  # pressing F again explains the limitation
                driver["stage"] = 1
            elif driver["stage"] == 1 and any(
                "Fullscreen is not supported" in t for t in overlay.toasts[-6:]
            ):
                win.queue_key(ord("q"))
                driver["stage"] = 2

        window.on_poll = driver_poll
        code = app.run()
        self.assertFalse(driver["timed_out"], f"stalled at stage {driver['stage']}")
        self.assertEqual(driver["stage"], 2)
        self.assertEqual(code, 0)
        self.assertEqual(window.fullscreen_calls, [True])
        self.assertTrue(any(not s.fullscreen_supported for s in overlay.states))


class AppActionUnitTests(unittest.TestCase):
    """Direct action checks that do not need a full render loop."""

    def _build(self, **kwargs):
        script = {"hands": make_open_hands()}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        camera = kwargs.pop("camera", FakeCamera(script, 640, 360))
        player = kwargs.pop("player", FakePlayer())
        tracker = ScriptedTracker(script)
        app = GestureFXApp(
            _config(**kwargs),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=lambda: tracker,
        )
        self.addCleanup(app.close)
        return app, overlay, window, camera, player, tracker

    def test_screenshot_before_first_frame_and_unique_names(self) -> None:
        app, overlay, _window, _camera, _player, _tracker = self._build()
        now = time.perf_counter()
        app._take_screenshot(now)
        self.assertIn("Nothing to capture", app._toast_text or "")

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            frame = np.full((36, 64, 3), 123, dtype=np.uint8)
            # Freeze the clock so both calls collide on the same timestamp.
            with mock.patch("app.datetime") as fake_datetime:
                fake_datetime.now.return_value.strftime.return_value = "20260101_120000_123456"
                first = save_screenshot(frame, root, "gesturefx")
                second = save_screenshot(frame, root, "gesturefx")
            self.assertEqual(first.parent, root)
            self.assertEqual(second.parent, root)
            self.assertNotEqual(first.name, second.name)
            self.assertEqual(first.name, "gesturefx_20260101_120000_123.png")
            self.assertEqual(second.name, "gesturefx_20260101_120000_123_1.png")
            self.assertEqual(cv2.imread(str(first)).shape, (36, 64, 3))
            self.assertTrue(np.array_equal(cv2.imread(str(first)), frame))

            with mock.patch.object(app, "_screenshots_dir", return_value=root):
                app._last_clean_frame = frame
                app._take_screenshot(now)
                files = list(root.glob("*.png"))
                self.assertEqual(len(files), 3)
            self.assertTrue((app._toast_text or "").startswith("Snapshot saved - "))
            self.assertEqual(app._flash, 1.0)

            # An encoding/write failure produces a helpful toast, not a crash.
            with mock.patch.object(app, "_screenshots_dir", return_value=root), mock.patch(
                "app.save_screenshot", side_effect=OSError("disk full")
            ):
                app._take_screenshot(now)
            self.assertEqual(app._toast_text, "Snapshot failed - could not write the image.")

    def test_sound_controls_with_audio_disabled_unavailable_and_working(self) -> None:
        now = time.perf_counter()
        # Disabled by default (or when audio is not enabled).
        player = FakePlayer(enabled=False, available=False)
        app, _overlay, _window, _camera, _player, _tracker = self._build(player=player)
        self.assertFalse(app._audio_usable())
        self.assertEqual(app._sound_label(), "Sound Off")
        app._handle_key(ord("m"), now=now)
        self.assertIn("--audio", app._toast_text or "")
        app._handle_key(ord("-"), now=now)
        self.assertIn("--audio", app._toast_text or "")
        self.assertEqual(player.volume_calls, [])
        app.close()

        # Enabled but no audio device.
        unavailable = FakePlayer(available=False)
        app2, _o2, _w2, _c2, _p2, _t2 = self._build(player=unavailable)
        self.assertFalse(app2._audio_usable())
        self.assertEqual(app2._sound_label(), "Sound Off")
        app2._handle_key(ord("m"), now=now)
        self.assertIn("Audio unavailable - no audio output device", app2._toast_text or "")
        app2._handle_key(ord("+"), now=now)
        self.assertEqual(app2._toast_text, "Audio unavailable on this device.")
        app2.close()

        # Working audio: mute toggles, volume keys, wheel, and clamping.
        player3 = FakePlayer(volume=0.55)
        app3, _o3, _w3, _c3, _p3, _t3 = self._build(player=player3)
        self.assertTrue(app3._audio_usable())
        self.assertEqual(app3._sound_label(), "Sound 55%")
        app3._handle_key(ord("m"), now=now)
        self.assertTrue(player3.muted)
        self.assertEqual(app3._toast_text, "Sound muted")
        app3._handle_key(ord("m"), now=now)
        self.assertFalse(player3.muted)
        self.assertIn("Sound on - volume 55%", app3._toast_text or "")
        app3._handle_key(ord("+"), now=now)
        self.assertAlmostEqual(player3.volume, 0.60)
        self.assertEqual(app3._toast_text, "Volume 60%")
        app3._on_mouse(cv2.EVENT_MOUSEWHEEL, 0, 0, -120, None)
        app3._process_pending_input(now)
        self.assertAlmostEqual(player3.volume, 0.55)
        app3._handle_key(ord("-"), now=now)
        app3._handle_key(ord("-"), now=now)
        while player3.volume > 0.0:
            app3._handle_key(ord("-"), now=now)
        self.assertEqual(player3.volume, 0.0)
        self.assertEqual(app3._toast_text, "Volume 0% - sound muted")
        app3._on_mouse(cv2.EVENT_MOUSEWHEEL, 0, 0, 120, None)
        app3._process_pending_input(now)
        self.assertAlmostEqual(player3.volume, 0.05)
        self.assertFalse(player3.muted)
        self.assertEqual(app3._toast_text, "Volume 5%")
        app3.close()

    def test_refresh_camera_retry_when_camera_error_requires_multiple_attempts(self) -> None:
        # Camera setter fails once, so R reports that it could not restart.
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        script = {"hands": make_open_hands()}
        camera = FakeCamera(script, 640, 360)
        player = FakePlayer()
        app = GestureFXApp(
            _config(),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=lambda: ScriptedTracker(script),
        )
        self.addCleanup(app.close)
        now = time.perf_counter()
        app._enter_camera_failure("Camera 0 is unavailable", now)

        def refuse(_index):
            raise RuntimeError("device busy")

        with mock.patch.object(camera, "set_index", side_effect=refuse):
            app._handle_key(ord("r"), now=now)
        self.assertIn("Camera could not restart", app._camera_error or "")
        self.assertIn("device busy", app._camera_error or "")
        # With no camera or tracker error left, R gives a friendly no-op toast.
        app._camera_error = None
        app._tracker_error = None
        app._handle_action("retry", now)
        self.assertEqual(app._toast_text, "Nothing to retry right now.")

    def test_pause_and_resume_without_worker_or_with_failures(self) -> None:
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        camera = FakeCamera({"hands": []}, 640, 360)
        player = FakePlayer()
        app = GestureFXApp(
            _config(),
            camera=camera,
            window=window,
            overlay=overlay,
            player=player,
        )
        self.addCleanup(app.close)
        now = time.perf_counter()
        # Pause with no service started is safe.
        app._handle_action("camera", now)
        self.assertTrue(app._paused)
        self.assertEqual(camera.paused_calls, [True])
        app._handle_action("camera", now)
        self.assertFalse(app._paused)
        self.assertEqual(camera.paused_calls, [True, False])
        # Camera failing to resume surfaces the camera error state.
        with mock.patch.object(camera, "set_paused", side_effect=RuntimeError("resume failed")):
            app._paused = True
            app._handle_action("camera", now)
        self.assertFalse(app._paused)
        self.assertIn("Camera could not resume", app._camera_error or "")
        self.assertIn("resume failed", app._camera_error or "")

    def test_retry_tracking_when_existing_worker_is_dead(self) -> None:
        script = {"hands": make_rock_hand()}
        overlay = RecordingOverlay()
        window = FakeWindow(640, 360)
        player = FakePlayer()
        created: list[ScriptedTracker] = []

        def factory():
            tracker = ScriptedTracker(script)
            created.append(tracker)
            return tracker

        app = GestureFXApp(
            _config(),
            camera=FakeCamera(script, 640, 360),
            window=window,
            overlay=overlay,
            player=player,
            tracker_factory=factory,
        )
        self.addCleanup(app.close)
        # A dead worker stub is closed and replaced by a fresh one.
        class DeadWorker:
            alive = False
            closed = 0

            def close(self) -> None:
                self.closed += 1

            def start(self) -> None:
                pass

        dead = DeadWorker()
        app._worker = dead
        app._tracker_error = "worker stopped"
        now = time.perf_counter()
        self.assertTrue(app._retry_tracking(now))
        self.assertEqual(dead.closed, 1)
        self.assertIsNotNone(app._worker)
        self.assertNotEqual(app._worker, dead)
        self.assertTrue(app._worker.alive)
        self.assertIsNone(app._tracker_error)
        self.assertTrue(app._tracker_retrying)

        # The new worker receives submitted frames and confirms DISCO.
        worker = app._worker
        deadline = time.monotonic() + 2.0
        fid = 0
        ok = False
        while time.monotonic() < deadline:
            fid += 1
            worker.submit(np.zeros((360, 640, 3), dtype=np.uint8), fid)
            time.sleep(0.025)
            snap = worker.snapshot
            if snap.frame_id == fid and snap.stabilized.gesture == GestureType.DISCO:
                ok = True
                break
        self.assertTrue(ok)
        app.close()
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].close_calls, 1)
        self.assertEqual(dead.closed, 1)


class WindowAndScreenshotTests(unittest.TestCase):
    def test_save_screenshot_validates_input(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            with self.assertRaises(ValueError):
                save_screenshot(None, raw)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                save_screenshot(np.zeros((0, 0, 3), dtype=np.uint8), raw)

    def test_opencv_window_wrapper_without_native_backend(self) -> None:
        # Do not create a real HighGUI window here; verify safe pre-open state.
        window = OpenCVWindow("GestureFX test window", 320, 240)
        self.assertEqual(window.viewport(), (320, 240))
        self.assertTrue(window.is_closed())  # not opened yet
        window.imshow(np.zeros((10, 10, 3), dtype=np.uint8))  # no-op before open
        window.close()  # safe no-op
        self.assertFalse(window._opened)

    def test_ensure_directories_creates_runtime_folders(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with mock.patch("config.ASSETS_DIR", root / "assets"), mock.patch(
                "config.MODELS_DIR", root / "assets" / "models"
            ), mock.patch("config.SOUNDS_DIR", root / "assets" / "sounds"), mock.patch(
                "config.SCREENSHOTS_DIR", root / "screenshots"
            ):
                from config import ensure_directories

                ensure_directories()
            for sub in ("assets", "assets/models", "assets/sounds", "screenshots"):
                self.assertTrue((root / sub).is_dir(), sub)


if __name__ == "__main__":
    unittest.main()

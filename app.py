"""Application orchestrator for Gesture FX.

The render loop runs on the main thread and never blocks on camera capture,
MediaPipe inference or audio start-up:

* ``CameraHandler`` reads frames on its own thread.
* ``HandTrackingWorker`` runs MediaPipe, recognition and stabilisation on a
  second thread and exposes immutable snapshots.
* The main loop renders effects + HUD at the display refresh rate, using the
  freshest camera frame and latest tracking snapshot.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

# Keep native TensorFlow / MediaPipe / OpenCV log noise out of the console.
# These must be set before MediaPipe is imported.
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np

from audio.music_player import DiscoMusicPlayer
from camera.camera_handler import CameraHandler
from config import AppConfig, PROJECT_ROOT, SCREENSHOT_PREFIX, ensure_directories
from detection.gesture_recognition import GestureType, StabilizedGesture
from detection.hand_tracker import HandTracker, draw_hand_skeleton
from detection.tracking_worker import HandTrackingWorker, TrackingSnapshot, empty_stabilized
from effects.base import EffectContext
from effects.effect_manager import EffectManager
from ui.overlay import OverlayUI, UIState

_SNAPSHOT_POLL_INTERVAL = 0.006


# --------------------------------------------------------------------------- helpers
def save_screenshot(
    frame: np.ndarray,
    directory: Path | str,
    prefix: str = SCREENSHOT_PREFIX,
) -> Path:
    """Write ``frame`` as a PNG with a millisecond timestamp and return its path."""
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("No frame available to save")
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("OpenCV could not encode the screenshot as PNG")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = out_dir / f"{prefix}_{stamp}.png"
    counter = 1
    while path.exists():
        path = out_dir / f"{prefix}_{stamp}_{counter}.png"
        counter += 1
    path.write_bytes(buffer.tobytes())
    return path


def _format_error(exc: BaseException, prefix: str) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    if prefix and not text.lower().startswith(prefix.lower()):
        return f"{prefix}: {text}"
    return text


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


# --------------------------------------------------------------------------- window
class OpenCVWindow:
    """Small wrapper around OpenCV HighGUI so the app can be tested headlessly."""

    def __init__(self, name: str, width: int, height: int) -> None:
        self.name = name
        self._fallback = (max(160, int(width)), max(120, int(height)))
        self._opened = False
        self._fullscreen = False
        self.closed = False

    def open(self) -> None:
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.name, self._fallback[0], self._fallback[1])
        self._opened = True
        self.closed = False

    def set_mouse_handler(self, handler: Callable[..., None]) -> None:
        cv2.setMouseCallback(self.name, handler)

    def viewport(self) -> tuple[int, int]:
        """Return the current drawable image area in window pixels."""
        try:
            rect = cv2.getWindowImageRect(self.name)
            if rect is not None and len(rect) >= 4:
                width, height = int(rect[2]), int(rect[3])
                if width >= 32 and height >= 32:
                    return width, height
        except Exception:
            pass
        return self._fallback

    def imshow(self, frame: np.ndarray) -> None:
        if self.closed:
            return
        try:
            cv2.imshow(self.name, frame)
        except cv2.error:
            # The user closed the window between frames.
            self.closed = True

    def is_closed(self) -> bool:
        """True once the user closes the native window (e.g. with the X button)."""
        if not self._opened or self.closed:
            return True
        try:
            visible = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE)
            if visible is not None and float(visible) < 1.0:
                self.closed = True
        except Exception:
            self.closed = True
        return self.closed

    def poll_key(self, delay_ms: int) -> int:
        return int(cv2.waitKey(max(0, int(delay_ms))))

    def set_fullscreen(self, enabled: bool) -> bool:
        value = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, value)
        self._fullscreen = bool(enabled)
        if not enabled:
            # Some backends keep the maximised client area after leaving
            # fullscreen; restoring the requested window size avoids that.
            cv2.resizeWindow(self.name, self._fallback[0], self._fallback[1])
        return True

    def close(self) -> None:
        if not self._opened:
            return
        self._opened = False
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass


# --------------------------------------------------------------------------- app
class GestureFXApp:
    """Wires together camera, tracking worker, effects, audio and HUD."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        *,
        camera: Any = None,
        window: Any = None,
        overlay: Any = None,
        effects: Any = None,
        player: Any = None,
        tracker_factory: Optional[Callable[[], Any]] = None,
        worker_factory: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.camera = camera if camera is not None else CameraHandler(self.config.camera)
        self.window = (
            window
            if window is not None
            else OpenCVWindow(
                self.config.ui.window_name,
                self.config.camera.width,
                self.config.camera.height,
            )
        )
        self.overlay = overlay if overlay is not None else OverlayUI(self.config.ui)
        self.effects = (
            effects
            if effects is not None
            else EffectManager(
                self.config.camera.width,
                self.config.camera.height,
                self.config.effects,
            )
        )
        self.player = (
            player
            if player is not None
            else DiscoMusicPlayer(self.config.audio, enabled=self.config.audio.enabled)
        )
        self._tracker_factory = tracker_factory or self._default_tracker
        self._worker_factory = worker_factory or self._default_worker

        self._running = False
        self._closed = False
        self.exit_code = 0

        # UI / mode state
        self._paused = False
        self._fullscreen = False
        self._fullscreen_supported = True
        self._skeleton = bool(self.config.show_skeleton)
        self._fps = 0.0
        self._toast_text: Optional[str] = None
        self._toast_started = 0.0
        self._toast_until = 0.0
        self._flash = 0.0

        # Service / error state
        self._worker: Any = None
        self._camera_error: Optional[str] = None
        self._tracker_error: Optional[str] = None
        self._tracker_retrying = False
        self._has_frame = False
        self._last_submitted_id: Optional[int] = None

        # Frame buffers (all are independent copies or immutable camera frames)
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_clean_frame: Optional[np.ndarray] = None
        self._last_display: Optional[np.ndarray] = None
        self._placeholder_cache: dict[tuple[int, int], np.ndarray] = {}

        # Input state
        self._mouse_pos: Optional[tuple[int, int]] = None
        self._pending_click: Optional[tuple[int, int]] = None
        self._pending_wheel = 0

        # Loop timing
        self._last_loop_time: Optional[float] = None
        self._last_tick = 0.0

    # ------------------------------------------------------------- default factories
    def _default_tracker(self) -> HandTracker:
        return HandTracker(
            self.config.tracker,
            mirrored_input=bool(self.config.camera.mirror),
        )

    def _default_worker(self, tracker: Any) -> HandTrackingWorker:
        return HandTrackingWorker(
            tracker,
            tracker_config=self.config.tracker,
            gesture_config=self.config.gesture,
            max_input_width=int(self.config.tracker.max_input_width),
        )

    # ------------------------------------------------------------------ lifecycle
    def run(self) -> int:
        """Open the window and run until the user exits (blocking)."""
        if self._running:
            raise RuntimeError("GestureFXApp is already running")
        self._running = True
        try:
            self.window.open()
            self.window.set_mouse_handler(self._on_mouse)
            if self.config.fullscreen:
                if not self._apply_fullscreen(True, initial=True):
                    self._show_toast(
                        "Fullscreen is not available - using a window instead.",
                        time.perf_counter(),
                    )
            self._show_boot_frame()
            self._start_services()
            self._loop()
        finally:
            self._running = False
            self.close()
        return int(self.exit_code)

    def close(self) -> None:
        """Release camera, tracker, audio and window resources (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._running = False

        try:
            self.player.set_active(False)
        except Exception:
            pass
        try:
            self.player.shutdown()
        except Exception:
            pass

        worker, self._worker = self._worker, None
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass

        try:
            self.camera.stop()
        except Exception:
            pass

        try:
            self.window.close()
        except Exception:
            pass
        self._pending_click = None
        self._pending_wheel = 0

    # --------------------------------------------------------------- start-up
    def _start_services(self) -> None:
        ensure_directories()

        try:
            self.player.prepare_async()
        except Exception:
            pass  # audio is optional; DISCO still runs silently

        try:
            self.camera.start(wait_timeout=0.0)
        except Exception as exc:
            self._enter_camera_failure(
                _format_error(exc, "Camera could not start"), time.perf_counter()
            )

        self._bootstrap_tracker()

    def _bootstrap_tracker(self) -> None:
        tracker: Any = None
        worker: Any = None
        try:
            tracker = self._tracker_factory()
            worker = self._worker_factory(tracker)
            worker.start()
            self._worker = worker
            worker = None
            tracker = None  # ownership transferred to the worker
            self._tracker_error = None
        except Exception as exc:
            if worker is not None:
                try:
                    worker.close()
                except Exception:
                    pass
            elif tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            message = str(exc).strip() or exc.__class__.__name__
            self._tracker_error = message
            self._thread_safe_stderr(f"Gesture FX: hand tracking unavailable: {message}")

    @staticmethod
    def _thread_safe_stderr(text: str) -> None:
        try:
            print(text, file=sys.stderr, flush=True)
        except Exception:
            pass

    def _show_boot_frame(self) -> None:
        """Paint a loading card immediately so launch never looks frozen."""
        width, height = self._viewport()
        frame = self._placeholder(width, height).copy()
        state = UIState(
            fps=0.0,
            skeleton=self._skeleton,
            fullscreen=self._fullscreen,
            fullscreen_supported=self._fullscreen_supported,
            loading_text="Starting the camera and MediaPipe hand tracking...",
            sound_label=self._sound_label(),
            audio_usable=self._audio_usable(),
        )
        self.overlay.render(frame, state, None)
        self.window.imshow(frame)
        self.window.poll_key(1)

    # --------------------------------------------------------------------- main loop
    def _loop(self) -> None:
        now = time.perf_counter()
        self._last_loop_time = now
        self._last_tick = now
        target_dt = 1.0 / max(1, int(self.config.ui.target_fps))

        while self._running and not self._closed:
            if getattr(self.window, "closed", False):
                self._running = False
                break
            is_closed = getattr(self.window, "is_closed", None)
            if callable(is_closed):
                try:
                    if is_closed():
                        self._running = False
                        break
                except Exception:
                    pass
            loop_start = time.perf_counter()
            raw_dt = loop_start - (self._last_loop_time or loop_start)
            self._last_loop_time = loop_start

            if raw_dt > 0.25:
                # A long stall (window drag, tracker retry) should not create a
                # huge animation jump or permanently skew the FPS readout.
                dt = 1.0 / max(1, int(self.config.ui.target_fps))
                self._fps *= 0.5
            else:
                dt = max(0.0, raw_dt)
                if dt > 0.0:
                    inst = 1.0 / dt
                    self._fps = inst if self._fps <= 0.0 else self._fps * 0.9 + inst * 0.1

            self._flash = max(0.0, self._flash - dt / 0.42)
            self._process_pending_input(loop_start)
            if not self._running:
                break

            self._draw_frame(loop_start, min(dt, 0.1))

            remaining = target_dt - (time.perf_counter() - loop_start)
            if remaining > 0.002:
                raw_key = self.window.poll_key(max(1, int(remaining * 1000.0)))
            else:
                raw_key = self.window.poll_key(0 if raw_dt > 0.25 else 1)
            if raw_key != -1:
                self._handle_key(int(raw_key) & 0xFF)

    # ------------------------------------------------------------------ frame draw
    def _draw_frame(self, now: float, dt: float) -> None:
        if self._paused:
            self._draw_paused(now)
            return

        raw: Optional[np.ndarray] = None
        cam_err: Optional[str] = None
        try:
            raw, cam_err = self.camera.read(copy=False)
        except Exception as exc:
            raw = None
            cam_err = _format_error(exc, "Camera read failed")

        if raw is not None and (not isinstance(raw, np.ndarray) or raw.size == 0):
            raw = None
        if cam_err and raw is not None:
            # The reader keeps the previous frame after a failure; never show or
            # submit stale pixels as if they were live.
            raw = None

        if cam_err:
            if self._camera_error is None:
                self._enter_camera_failure(str(cam_err), now)
            self._draw_camera_error(now)
            return

        if self._camera_error is not None:
            # Reconnected: the handler only clears the error with a fresh frame.
            self._camera_error = None
            self._show_toast("Camera reconnected", now)

        frame_valid = raw is not None

        if frame_valid:
            frame_id = int(getattr(self.camera, "frame_id", -1))
            if frame_id != self._last_submitted_id:
                self._last_submitted_id = frame_id
                if self._worker is not None and self._tracker_error is None:
                    try:
                        self._worker.submit(raw, frame_id)
                    except Exception as exc:
                        self._enter_tracker_failure(
                            _format_error(exc, "Could not queue a frame for tracking"), now
                        )
            self._has_frame = True
            self._last_raw_frame = raw  # camera frames are never mutated in place

        snapshot = self._read_snapshot(now)

        if snapshot is not None and snapshot.error:
            if self._tracker_error is None:
                self._enter_tracker_failure(str(snapshot.error), now)
        if snapshot is not None and self._tracker_retrying:
            if not snapshot.error and snapshot.frame_id >= 0:
                self._tracker_retrying = False
                self._show_toast("Hand tracking ready", now)

        if not frame_valid:
            # No frame yet (start-up / resume) or waiting for reconnection.
            self._draw_waiting(now, snapshot)
            return

        stab: StabilizedGesture = empty_stabilized()
        if snapshot is not None and not snapshot.error and self._tracker_error is None:
            stab = snapshot.stabilized
            if stab.gesture == GestureType.NONE and self._tracker_retrying:
                stab = empty_stabilized()

        gesture = stab.gesture
        self.effects.set_gesture(gesture)
        context = EffectContext(
            hand_centers=tuple(stab.hand_centers),
            hand_count=int(stab.hand_count),
        )
        self.effects.update(dt, context)
        self._last_tick = now

        frame = raw.copy()  # type: ignore[union-attr]
        self.effects.render(frame)

        hands = ()
        if (
            self._skeleton
            and snapshot is not None
            and not snapshot.error
            and self._tracker_error is None
        ):
            hands = snapshot.hands
            if hands:
                draw_hand_skeleton(frame, hands)

        self._last_clean_frame = frame
        display = self._fit_to_viewport(frame)
        self._last_display = display.copy()

        loading = self._loading_text()
        state = self._build_state(
            now,
            gesture=gesture,
            confidence=float(stab.confidence),
            candidate=stab.candidate,
            progress=float(stab.progress),
            hand_count=int(stab.hand_count),
            paused=False,
            camera_error=None,
            tracker_error=self._tracker_error,
            loading_text=loading,
        )

        try:
            self.player.set_active(
                gesture == GestureType.DISCO
                and self._camera_error is None
                and self._tracker_error is None
                and not self._paused
            )
        except Exception:
            pass

        self._present(display, state, store=False)

    def _read_snapshot(self, now: float) -> Optional[TrackingSnapshot]:
        worker = self._worker
        if worker is None:
            return None
        try:
            if not getattr(worker, "alive", True) and self._tracker_error is None:
                self._enter_tracker_failure(
                    "The hand tracking worker stopped unexpectedly. Press R to restart it.",
                    now,
                )
            return worker.snapshot  # type: ignore[no-any-return]
        except Exception as exc:
            if self._tracker_error is None:
                self._enter_tracker_failure(
                    _format_error(exc, "Hand tracking failed"), now
                )
            return None

    def _draw_paused(self, now: float) -> None:
        try:
            self.player.set_active(False)
        except Exception:
            pass
        width, height = self._viewport()
        if self._last_display is not None and self._last_display.size:
            display = self._resize_frame(self._last_display, width, height)
        else:
            display = self._placeholder(width, height).copy()
        state = self._build_state(
            now,
            paused=True,
            camera_error=None,
            tracker_error=None,
            loading_text=None,
        )
        self._present(display, state, store=False)

    def _draw_camera_error(self, now: float) -> None:
        try:
            self.player.set_active(False)
        except Exception:
            pass
        width, height = self._viewport()
        if self._last_raw_frame is not None and self._last_raw_frame.size:
            base = self._resize_frame(self._last_raw_frame, width, height)
        else:
            base = self._placeholder(width, height).copy()
        state = self._build_state(
            now,
            paused=False,
            camera_error=self._camera_error,
            tracker_error=self._tracker_error,
            loading_text=None,
        )
        self._present(base, state, store=False)

    def _draw_waiting(self, now: float, snapshot: Optional[TrackingSnapshot]) -> None:
        """No live frame yet: show a loading card over the last raw frame."""
        try:
            self.player.set_active(False)
        except Exception:
            pass
        width, height = self._viewport()
        if self._last_raw_frame is not None and self._last_raw_frame.size:
            base = self._resize_frame(self._last_raw_frame, width, height)
        else:
            base = self._placeholder(width, height).copy()

        if snapshot is not None and snapshot.error and self._tracker_error is None:
            self._enter_tracker_failure(str(snapshot.error), now)

        state = self._build_state(
            now,
            paused=False,
            camera_error=None,
            tracker_error=self._tracker_error,
            loading_text=self._loading_text(),
        )
        self._present(base, state, store=False)

    # -------------------------------------------------------------- state helpers
    def _viewport(self) -> tuple[int, int]:
        try:
            width, height = self.window.viewport()
            width, height = int(width), int(height)
            if width >= 32 and height >= 32:
                return width, height
        except Exception:
            pass
        return int(self.config.camera.width), int(self.config.camera.height)

    def _fit_to_viewport(self, frame: np.ndarray) -> np.ndarray:
        width, height = self._viewport()
        if frame.shape[1] == width and frame.shape[0] == height:
            return frame.copy()
        return self._resize_frame(frame, width, height)

    @staticmethod
    def _resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
        if frame.shape[1] == width and frame.shape[0] == height:
            return frame.copy()
        shrinking = width < frame.shape[1] or height < frame.shape[0]
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
        return cv2.resize(frame, (width, height), interpolation=interpolation)

    def _placeholder(self, width: int, height: int) -> np.ndarray:
        key = (max(2, int(width)), max(2, int(height)))
        cached = self._placeholder_cache.get(key)
        if cached is not None:
            return cached
        w, h = key
        if len(self._placeholder_cache) > 6:
            self._placeholder_cache.clear()
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        frame = np.empty((h, w, 3), dtype=np.uint8)
        glow = np.clip(1.0 - ((x - 0.5) ** 2 * 2.2 + (y - 0.42) ** 2 * 2.8), 0.0, 1.0)
        v = 11.0 + 10.0 * glow + 6.0 * (1.0 - y)
        frame[..., 0] = np.clip(v * 1.16, 0, 255).astype(np.uint8)
        frame[..., 1] = np.clip(v * 0.88, 0, 255).astype(np.uint8)
        frame[..., 2] = np.clip(v * 0.72, 0, 255).astype(np.uint8)
        self._placeholder_cache[key] = frame
        return frame

    def _loading_text(self) -> Optional[str]:
        if self._paused or self._camera_error or self._tracker_error:
            return None
        if self._tracker_retrying:
            return "Restarting MediaPipe hand tracking..."
        if not self._has_frame:
            return "Waiting for the first camera frame..."
        return None

    def _build_state(
        self,
        now: float,
        *,
        gesture: GestureType = GestureType.NONE,
        confidence: float = 0.0,
        candidate: GestureType = GestureType.NONE,
        progress: float = 0.0,
        hand_count: int = 0,
        paused: bool = False,
        camera_error: Optional[str] = None,
        tracker_error: Optional[str] = None,
        loading_text: Optional[str] = None,
    ) -> UIState:
        toast_text, toast_alpha = self._toast_state(now)
        modal_active = bool(paused or camera_error or tracker_error or loading_text)
        if modal_active:
            # Modal cards own the screen; never draw a stale toast or flash over them.
            toast_text, toast_alpha = None, 0.0
        flash = 0.0 if modal_active else float(_clamp01(self._flash))
        return UIState(
            gesture=gesture,
            confidence=confidence,
            candidate=candidate,
            progress=progress,
            fps=float(self._fps),
            hand_count=int(hand_count),
            paused=bool(paused),
            camera_error=camera_error,
            tracker_error=tracker_error,
            loading_text=loading_text,
            toast=toast_text,
            toast_alpha=float(toast_alpha),
            flash=flash,
            skeleton=bool(self._skeleton),
            fullscreen=bool(self._fullscreen),
            fullscreen_supported=bool(self._fullscreen_supported),
            sound_label=self._sound_label(),
            audio_usable=bool(self._audio_usable()),
        )

    def _present(self, display: np.ndarray, state: UIState, *, store: bool) -> None:
        if store:
            self._last_display = display.copy()
        hover = self._hover_point()
        self.overlay.render(display, state, hover)
        self.window.imshow(display)

    def _hover_point(self) -> Optional[tuple[int, int]]:
        pos = self._mouse_pos
        if pos is None:
            return None
        return int(pos[0]), int(pos[1])

    # ------------------------------------------------------------------ toasts
    def _show_toast(self, text: str, now: Optional[float] = None, duration: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else float(now)
        seconds = float(self.config.ui.toast_seconds if duration is None else duration)
        self._toast_text = str(text)
        self._toast_started = now
        self._toast_until = now + max(0.1, seconds)

    def _toast_state(self, now: float) -> tuple[Optional[str], float]:
        text = self._toast_text
        if not text or now >= self._toast_until:
            return None, 0.0
        fade_in = _clamp01((now - self._toast_started) / 0.14)
        fade_out = _clamp01((self._toast_until - now) / 0.36)
        alpha = min(fade_in, fade_out)
        if alpha <= 0.01:
            return None, 0.0
        return text, alpha

    # ------------------------------------------------------------------ audio info
    def _audio_usable(self) -> bool:
        try:
            return bool(self.player.enabled and self.player.available)
        except Exception:
            return False

    def _sound_label(self) -> str:
        try:
            return str(self.player.status_label)
        except Exception:
            return "Sound Off"

    # --------------------------------------------------------------- error handling
    def _reset_worker(self) -> None:
        worker = self._worker
        if worker is None:
            return
        try:
            worker.reset()
        except Exception as exc:
            self._thread_safe_stderr(f"Gesture FX: could not reset tracker: {exc}")

    def _enter_camera_failure(self, message: str, now: float) -> None:
        self._camera_error = str(message).strip() or "Camera unavailable"
        self._has_frame = False
        self._last_submitted_id = None
        self._tracker_retrying = False
        self._toast_until = 0.0
        self._reset_worker()
        # Let the tracker try again once the camera is back.
        self._tracker_error = None
        try:
            self.effects.clear()
        except Exception:
            pass
        try:
            self.player.set_active(False)
        except Exception:
            pass
        self._thread_safe_stderr(f"Gesture FX: {self._camera_error}")

    def _enter_tracker_failure(self, message: str, now: float) -> None:
        self._tracker_error = str(message).strip() or "Hand tracking unavailable"
        self._tracker_retrying = False
        self._toast_until = 0.0
        try:
            self.player.set_active(False)
        except Exception:
            pass
        self._thread_safe_stderr(f"Gesture FX: {self._tracker_error}")

    def _retry_tracking(self, now: float) -> bool:
        """Create a fresh tracker and hand it to the worker (or start a worker)."""
        tracker: Any = None
        worker: Any = None
        try:
            tracker = self._tracker_factory()
            old = self._worker
            if old is not None and getattr(old, "alive", True):
                old.replace_tracker(tracker)
                worker = old
            else:
                if old is not None:
                    try:
                        old.close()
                    except Exception:
                        pass
                    self._worker = None
                worker = self._worker_factory(tracker)
                worker.start()
                self._worker = worker
            tracker = None  # ownership transferred to the worker
            self._tracker_error = None
            self._tracker_retrying = True
            self._last_submitted_id = None
            return True
        except Exception as exc:
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            self._tracker_error = _format_error(exc, "Hand tracking could not be restarted")
            self._tracker_retrying = False
            self._show_toast("Hand tracking is still unavailable.", now)
            self._thread_safe_stderr(f"Gesture FX: {self._tracker_error}")
            return False

    def _retry_action(self, now: float) -> None:
        did_something = False
        if self._camera_error is not None:
            did_something = True
            self._camera_error = None
            self._has_frame = False
            self._last_submitted_id = None
            self._reset_worker()
            self._tracker_error = None
            self._tracker_retrying = False
            try:
                self.camera.set_index(int(self.camera.index))
                self._show_toast("Retrying camera...", now, 1.4)
            except Exception as exc:
                self._enter_camera_failure(_format_error(exc, "Camera could not restart"), now)
        if self._tracker_error is not None:
            did_something = True
            self._retry_tracking(now)
        if not did_something:
            self._show_toast("Nothing to retry right now.", now)

    # -------------------------------------------------------------- input actions
    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: Any = None) -> None:
        if self._closed:
            return
        if event == cv2.EVENT_MOUSEMOVE:
            self._mouse_pos = (int(x), int(y))
        elif event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_pos = (int(x), int(y))
            self._pending_click = (int(x), int(y))
        elif event == cv2.EVENT_MOUSEWHEEL:
            delta = 0
            try:
                delta = int(cv2.getMouseWheelDelta(int(flags)))
            except Exception:
                delta = 120 if int(flags) > 0 else (-120 if int(flags) < 0 else 0)
            if delta:
                steps = int(round(delta / 120.0))
                if steps == 0:
                    steps = 1 if delta > 0 else -1
                self._pending_wheel += steps

    def _process_pending_input(self, now: float) -> None:
        wheel, self._pending_wheel = self._pending_wheel, 0
        if wheel:
            self._change_volume(wheel * 0.05, now)

        click, self._pending_click = self._pending_click, None
        if click is not None:
            button: Optional[str] = None
            try:
                button = self.overlay.button_at(int(click[0]), int(click[1]))
            except Exception:
                button = None
            if button:
                self._handle_action(button, now)

    def _handle_key(self, key: int, *, now: Optional[float] = None) -> None:
        if key < 0:
            return
        now = time.perf_counter() if now is None else float(now)
        key = int(key)
        if key == 27 or key in (ord("q"), ord("Q")):
            self._handle_action("exit", now)
        elif key in (ord("c"), ord("C"), 32):
            self._handle_action("camera", now)
        elif key in (ord("k"), ord("K")):
            self._handle_action("skeleton", now)
        elif key in (ord("m"), ord("M")):
            self._handle_action("sound", now)
        elif key in (ord("s"), ord("S")):
            self._handle_action("screenshot", now)
        elif key in (ord("f"), ord("F")):
            self._handle_action("fullscreen", now)
        elif key in (ord("r"), ord("R")):
            self._handle_action("retry", now)
        elif key in (ord("-"), ord("_")):
            self._change_volume(-0.05, now)
        elif key in (ord("="), ord("+"), 43):
            self._change_volume(0.05, now)

    def _handle_action(self, action: str, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else float(now)
        if action == "exit":
            self._running = False
        elif action == "camera":
            self._toggle_pause(now)
        elif action == "skeleton":
            self._toggle_skeleton(now)
        elif action == "sound":
            self._toggle_sound(now)
        elif action == "screenshot":
            self._take_screenshot(now)
        elif action == "fullscreen":
            self._toggle_fullscreen(now)
        elif action == "retry":
            self._retry_action(now)

    def _toggle_pause(self, now: float) -> None:
        if self._paused:
            # Resume: the camera thread reopens the device; the next frames
            # arrive asynchronously and show a loading card until then.
            self._paused = False
            self._camera_error = None
            self._has_frame = False
            self._last_submitted_id = None
            self._last_tick = now
            try:
                self.camera.set_paused(False)
            except Exception as exc:
                self._enter_camera_failure(_format_error(exc, "Camera could not resume"), now)
            self._reset_worker()
            self._tracker_error = None
            self._tracker_retrying = False
            try:
                self.effects.clear()
            except Exception:
                pass
        else:
            self._paused = True
            self._has_frame = False
            self._last_submitted_id = None
            self._camera_error = None
            self._tracker_retrying = False
            self._toast_until = 0.0
            try:
                self.camera.set_paused(True)
            except Exception:
                pass
            self._reset_worker()
            self._tracker_error = None
            try:
                self.effects.set_gesture(GestureType.NONE)
                self.effects.clear()
            except Exception:
                pass
            try:
                self.player.set_active(False)
            except Exception:
                pass

    def _toggle_skeleton(self, now: float) -> None:
        self._skeleton = not self._skeleton
        self._show_toast(
            "Hand skeleton overlay on" if self._skeleton else "Hand skeleton overlay off",
            now,
        )

    def _toggle_fullscreen(self, now: float) -> None:
        if not self._fullscreen_supported:
            self._show_toast("Fullscreen is not supported by this window.", now)
            return
        target = not self._fullscreen
        if self._apply_fullscreen(target, now=now):
            self._show_toast("Fullscreen on" if target else "Windowed mode", now)

    def _apply_fullscreen(self, enabled: bool, *, initial: bool = False, now: Optional[float] = None) -> bool:
        try:
            result = self.window.set_fullscreen(bool(enabled))
            if result is False:
                raise RuntimeError("window backend refused fullscreen")
            self._fullscreen = bool(enabled)
            return True
        except Exception:
            self._fullscreen_supported = False
            self._fullscreen = False
            if not initial and now is not None:
                self._show_toast("Fullscreen is not supported by this window.", now)
            return False

    def _audio_reason_toast(self) -> str:
        reason = str(getattr(self.player, "reason", "") or "").lower()
        if "pygame" in reason and "not installed" in reason:
            return "Audio unavailable - pygame is not installed."
        if "device" in reason or "mixer" in reason or "alsa" in reason or "audio" in reason:
            return "Audio unavailable - no audio output device found."
        return "Audio unavailable on this device."

    def _toggle_sound(self, now: float) -> None:
        try:
            enabled = bool(self.player.enabled)
        except Exception:
            enabled = False
        if not enabled:
            self._show_toast("Audio is turned off. Start with --audio to enable it.", now)
            return
        if not self._audio_usable():
            if bool(getattr(self.player, "preparing", False)):
                self._show_toast("Audio is still starting up - try again in a moment.", now)
                try:
                    self.player.prepare_async()
                except Exception:
                    pass
            else:
                if getattr(self.player, "reason", None) is None:
                    try:
                        self.player.prepare_async()
                    except Exception:
                        pass
                    self._show_toast("Audio is still starting up - try again in a moment.", now)
                    return
                self._show_toast(self._audio_reason_toast(), now)
            return
        try:
            muted = bool(self.player.toggle_mute())
            if not muted and float(getattr(self.player, "volume", 0.0)) <= 0.001:
                self.player.set_volume(0.05)
        except Exception:
            self._show_toast("Audio unavailable on this device.", now)
            return
        if muted:
            self._show_toast("Sound muted", now)
        else:
            volume = int(round(float(getattr(self.player, "volume", 0.0)) * 100.0))
            self._show_toast(f"Sound on - volume {volume}%", now)

    def _change_volume(self, delta: float, now: float) -> None:
        if not bool(getattr(self.player, "enabled", False)):
            self._show_toast("Audio is turned off. Start with --audio to enable it.", now)
            return
        if not self._audio_usable():
            self._show_toast("Audio unavailable on this device.", now)
            return
        try:
            current = float(getattr(self.player, "volume", 0.0))
            new_volume = round(_clamp01(current + float(delta)), 2)
            self.player.set_volume(new_volume)
            volume = int(round(float(getattr(self.player, "volume", new_volume)) * 100.0))
        except Exception:
            self._show_toast("Audio unavailable on this device.", now)
            return
        if volume <= 0:
            self._show_toast("Volume 0% - sound muted", now)
        elif bool(getattr(self.player, "muted", False)):
            self._show_toast("Sound muted", now)
        else:
            self._show_toast(f"Volume {volume}%", now)

    def _take_screenshot(self, now: float) -> None:
        frame = self._last_clean_frame
        if frame is None or getattr(frame, "size", 0) == 0:
            self._show_toast("Nothing to capture yet - waiting for the camera.", now)
            return
        try:
            path = save_screenshot(frame, self._screenshots_dir())
        except Exception as exc:
            self._thread_safe_stderr(f"Gesture FX: screenshot failed: {exc}")
            self._show_toast("Snapshot failed - could not write the image.", now)
            return
        self._flash = 1.0
        try:
            label = path.relative_to(PROJECT_ROOT).as_posix()
        except Exception:
            label = path.name
        message = f"Snapshot saved - {label}"
        if len(message) > 62:
            message = f"Snapshot saved - {path.name}"
        self._show_toast(message, now)

    @staticmethod
    def _screenshots_dir() -> Path:
        # Imported lazily so tests can monkeypatch config.SCREENSHOTS_DIR.
        import config as config_module

        return Path(config_module.SCREENSHOTS_DIR)


# --------------------------------------------------------------------------- public helper
def app_from_config(config: AppConfig) -> GestureFXApp:
    return GestureFXApp(config)

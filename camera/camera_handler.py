"""Threaded webcam capture with automatic reconnection.

A dedicated reader thread keeps only the freshest frame, which keeps latency
low even when visual effects take longer than the camera's frame interval.
"""

from __future__ import annotations

import platform
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

from config import CameraConfig, WINDOW_BACKENDS


class CameraUnavailableError(RuntimeError):
    """Raised when no usable camera frame can be obtained."""


def _backend_candidates() -> list[int]:
    names = WINDOW_BACKENDS.get(sys.platform, ["CAP_ANY"])
    result: list[int] = []
    for name in names:
        value = getattr(cv2, name, None)
        if value is not None and value not in result:
            result.append(int(value))
    return result or [0]


def camera_error_message(index: int) -> str:
    system = platform.system()
    if system == "Windows":
        hint = (
            "Close other apps that may be using the webcam, then check "
            "Settings > Privacy & security > Camera and allow desktop apps."
        )
    elif system == "Darwin":
        hint = (
            "Close other apps using the camera, then allow camera access in "
            "System Settings > Privacy & Security > Camera."
        )
    else:
        hint = (
            "Check that /dev/video* exists, that your user is in the video "
            "group, and that no other app is using the camera."
        )
    return (
        f"Camera {index} could not be opened or access was denied. {hint} "
        f"Try another camera with --camera 1."
    )


class CameraHandler:
    """Reads a webcam on a background thread and exposes the latest frame."""

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        *,
        index: Optional[int] = None,
        backend: Optional[int] = None,
    ) -> None:
        self.config = config or CameraConfig()
        self.index = self.config.index if index is None else int(index)
        self.backend = backend
        self.width = int(self.config.width)
        self.height = int(self.config.height)
        self.fps = int(self.config.fps)
        self.mirror = bool(self.config.mirror)

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._reopen_requested = threading.Event()
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

        self._latest: Optional[np.ndarray] = None
        self._latest_time = 0.0
        self._frame_id = 0
        self._error: Optional[str] = None
        self._connected = False

    # ------------------------------------------------------------------ state
    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected and self._latest is not None

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    @property
    def frame_id(self) -> int:
        with self._lock:
            return self._frame_id

    # --------------------------------------------------------------- lifecycle
    def start(self, wait_timeout: float = 2.5) -> None:
        """Start the reader thread and wait briefly for the first frame."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._paused.clear()
        self._reopen_requested.clear()
        with self._condition:
            self._error = None
            self._connected = False
            self._latest = None
        self._thread = threading.Thread(
            target=self._reader_loop, name="gesturefx-camera", daemon=True
        )
        self._thread.start()
        deadline = time.monotonic() + max(0.0, wait_timeout)
        with self._condition:
            while (
                self._latest is None
                and self._error is None
                and time.monotonic() < deadline
            ):
                self._condition.wait(timeout=max(0.01, deadline - time.monotonic()))

    def stop(self) -> None:
        self._stop_event.set()
        self._paused.clear()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._condition:
            self._connected = False
            self._latest = None
            self._condition.notify_all()

    def set_paused(self, paused: bool) -> None:
        """Release the camera while paused and reopen it on resume."""
        if paused:
            self._paused.set()
            with self._condition:
                self._latest = None
                self._connected = False
                self._condition.notify_all()
        else:
            self._paused.clear()

    def set_index(self, index: int) -> None:
        """Switch camera index; the reader thread reopens on its next pass."""
        self.index = int(index)
        self._reopen_requested.set()
        with self._condition:
            self._latest = None
            self._connected = False
            self._error = None
            self._condition.notify_all()

    # ------------------------------------------------------------------- reader
    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.backend is not None:
            candidates = [int(self.backend)]
        else:
            candidates = _backend_candidates()

        for backend in candidates:
            cap = None
            try:
                cap = cv2.VideoCapture(self.index, backend)
                if not cap.isOpened():
                    raise CameraUnavailableError("capture did not open")
                # Configure after opening: some backends reset options otherwise.
                if self.config.fourcc:
                    fourcc = cv2.VideoWriter_fourcc(*self.config.fourcc)
                    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, max(1, int(self.config.buffer_size)))
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    raise CameraUnavailableError("no frame returned")
                # The verification frame is discarded; the loop reads a fresh one.
                return cap
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return None

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _reader_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._paused.is_set():
                    self._release_capture()
                    self._stop_event.wait(0.05)
                    continue

                if self._reopen_requested.is_set():
                    self._reopen_requested.clear()
                    self._release_capture()

                if self._cap is None:
                    self._cap = self._open_capture()
                    if self._cap is None:
                        with self._condition:
                            self._connected = False
                            self._error = camera_error_message(self.index)
                            self._condition.notify_all()
                        self._stop_event.wait(max(0.25, self.config.reconnect_delay))
                        continue

                ok, frame = self._cap.read()
                if not ok or frame is None or frame.size == 0:
                    self._release_capture()
                    with self._condition:
                        self._connected = False
                        self._error = (
                            f"Camera {self.index} stopped sending frames. "
                            "Reconnecting automatically..."
                        )
                        self._condition.notify_all()
                    self._stop_event.wait(0.35)
                    continue

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                with self._condition:
                    self._latest = frame
                    self._latest_time = time.monotonic()
                    self._frame_id += 1
                    self._connected = True
                    self._error = None
                    self._condition.notify_all()
        finally:
            self._release_capture()
            with self._condition:
                self._connected = False
                self._condition.notify_all()

    # -------------------------------------------------------------------- public
    def read(self, copy: bool = True) -> tuple[Optional[np.ndarray], Optional[str]]:
        """Return ``(frame, error)``.

        ``frame`` is the newest frame or ``None`` while paused / reconnecting.
        A copy is returned by default because the caller draws effects in place.
        """
        if self._paused.is_set():
            return None, None
        with self._lock:
            frame = self._latest
            error = self._error
            if frame is not None and copy:
                frame = frame.copy()
        return frame, error

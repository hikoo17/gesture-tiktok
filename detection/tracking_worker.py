"""Background hand-tracking worker.

MediaPipe inference is the most expensive step in the pipeline and its latency
varies with CPU load.  Running detection on a dedicated thread lets the render
loop keep effects animating at the display refresh rate while always using the
freshest camera frame and the latest completed tracking result.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Optional

import cv2
import numpy as np

from config import GestureConfig, TrackerConfig
from detection.gesture_recognition import (
    GestureDetection,
    GestureRecognizer,
    GestureStabilizer,
    GestureType,
    StabilizedGesture,
)
from detection.hand_tracker import Hand, HandTracker, HandTrackerError


def empty_stabilized() -> StabilizedGesture:
    return StabilizedGesture(
        gesture=GestureType.NONE,
        raw_gesture=GestureType.NONE,
        candidate=GestureType.NONE,
        progress=0.0,
        confidence=0.0,
        changed=False,
        hand_count=0,
        hand_labels=(),
        hand_centers=(),
    )


@dataclass(frozen=True)
class TrackingSnapshot:
    """Latest immutable tracking result, safe to read from the render thread."""

    frame_id: int = -1
    generation: int = 0
    hands: tuple[Hand, ...] = ()
    detection: GestureDetection = field(default_factory=GestureDetection)
    stabilized: StabilizedGesture = field(default_factory=empty_stabilized)
    error: Optional[str] = None
    detection_ms: float = 0.0


class HandTrackingWorker:
    """Runs ``HandTracker`` + gesture recognition in a daemon thread."""

    def __init__(
        self,
        tracker: HandTracker,
        *,
        tracker_config: Optional[TrackerConfig] = None,
        gesture_config: Optional[GestureConfig] = None,
        max_input_width: int = 640,
    ) -> None:
        self._tracker = tracker
        self._tracker_config = tracker_config or getattr(tracker, "config", TrackerConfig())
        self._recognizer = GestureRecognizer(gesture_config or GestureConfig())
        self._stabilizer = GestureStabilizer(gesture_config or GestureConfig())
        self._max_input_width = max(160, int(max_input_width))
        self._generation = 0

        self._cond = threading.Condition()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_frame_id = -1
        self._has_pending = False
        self._reset_pending = False
        self._retry_pending = False
        self._pending_tracker: Optional[HandTracker] = None
        self._stop = False
        self._failed = False
        self._snapshot = TrackingSnapshot()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------- properties
    @property
    def snapshot(self) -> TrackingSnapshot:
        with self._cond:
            return self._snapshot

    @property
    def error(self) -> Optional[str]:
        with self._cond:
            return self._snapshot.error

    @property
    def alive(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def failed(self) -> bool:
        with self._cond:
            return self._failed

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self.alive:
            return
        with self._cond:
            self._stop = False
        self._thread = threading.Thread(
            target=self._run, name="gesturefx-tracking", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._stop = True
            self._has_pending = False
            self._pending_frame = None
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(max(0.0, float(timeout)))
        self._thread = None

    def close(self) -> None:
        """Stop the worker and release the MediaPipe tracker on its thread."""
        self.stop()
        with self._cond:
            tracker, self._tracker = self._tracker, None  # type: ignore[assignment]
            pending, self._pending_tracker = self._pending_tracker, None
        for item in (pending, tracker):
            if item is not None:
                try:
                    item.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------ inputs
    def submit(self, frame: np.ndarray, frame_id: int) -> None:
        """Queue ``frame`` (not copied; must stay unmodified until processed)."""
        if frame is None or frame.size == 0:
            return
        with self._cond:
            if self._stop or self._failed:
                return
            self._pending_frame = frame
            self._pending_frame_id = int(frame_id)
            self._has_pending = True
            self._cond.notify_all()

    def reset(self) -> None:
        """Forget queued/stale results and reset smoothing and debouncing."""
        with self._cond:
            self._generation += 1
            self._has_pending = False
            self._pending_frame = None
            self._reset_pending = True
            self._failed = False
            self._snapshot = self._empty_snapshot(self._generation)
            self._cond.notify_all()

    def retry(self) -> None:
        """Resume after a transient tracking error using the same tracker."""
        with self._cond:
            self._failed = False
            self._retry_pending = True
            self._reset_pending = True
            self._has_pending = False
            self._pending_frame = None
            self._generation += 1
            self._snapshot = self._empty_snapshot(self._generation)
            self._cond.notify_all()

    def replace_tracker(self, tracker: HandTracker) -> None:
        """Hand a freshly created tracker to the worker thread."""
        with self._cond:
            self._pending_tracker = tracker
            self._failed = False
            self._retry_pending = True
            self._reset_pending = True
            self._has_pending = False
            self._pending_frame = None
            self._generation += 1
            self._snapshot = self._empty_snapshot(self._generation)
            self._cond.notify_all()

    def _empty_snapshot(self, generation: int, frame_id: int = -1) -> TrackingSnapshot:
        return TrackingSnapshot(
            frame_id=frame_id,
            generation=generation,
            stabilized=empty_stabilized(),
        )

    # ------------------------------------------------------------------- worker
    def _run(self) -> None:
        old_tracker: Optional[HandTracker] = None
        try:
            while True:
                with self._cond:
                    while not self._stop and not (
                        self._has_pending
                        or self._reset_pending
                        or self._retry_pending
                        or self._pending_tracker is not None
                    ):
                        self._cond.wait()
                    if self._stop:
                        break
                    if self._pending_tracker is not None:
                        old_tracker = self._tracker
                        self._tracker = self._pending_tracker
                        self._pending_tracker = None
                        self._failed = False
                    if self._reset_pending:
                        self._reset_pending = False
                        self._retry_pending = False
                        try:
                            self._tracker.reset()
                            self._stabilizer.reset()
                        except Exception:
                            pass
                    if self._retry_pending:
                        self._retry_pending = False
                        self._failed = False
                        try:
                            self._tracker.reset()
                            self._stabilizer.reset()
                        except Exception:
                            pass
                    if self._failed or not self._has_pending:
                        frame = None
                        generation = self._generation
                    else:
                        frame = self._pending_frame
                        frame_id = self._pending_frame_id
                        self._pending_frame = None
                        self._has_pending = False
                        generation = self._generation

                if old_tracker is not None:
                    try:
                        old_tracker.close()
                    except Exception:
                        pass
                    old_tracker = None

                if frame is None:
                    continue

                try:
                    result = self._process(frame, frame_id, generation)
                except HandTrackerError as exc:
                    result = self._failure_snapshot(frame_id, generation, str(exc))
                    failed = True
                except Exception as exc:  # keep the app alive on unexpected data
                    result = self._failure_snapshot(
                        frame_id, generation, f"Hand tracking failed: {exc}"
                    )
                    failed = True
                else:
                    failed = False

                with self._cond:
                    if self._stop:
                        break
                    if failed:
                        self._failed = True
                    if generation == self._generation:
                        self._snapshot = result
                    self._cond.notify_all()
        finally:
            if old_tracker is not None:
                try:
                    old_tracker.close()
                except Exception:
                    pass

    def _failure_snapshot(self, frame_id: int, generation: int, message: str) -> TrackingSnapshot:
        return TrackingSnapshot(
            frame_id=frame_id,
            generation=generation,
            error=message,
            stabilized=empty_stabilized(),
        )

    def _process(self, frame: np.ndarray, frame_id: int, generation: int) -> TrackingSnapshot:
        t0 = time.perf_counter()
        detect_frame = frame
        height, width = frame.shape[:2]
        if width > self._max_input_width:
            new_h = max(2, int(round(height * self._max_input_width / float(width))))
            detect_frame = cv2.resize(
                frame, (self._max_input_width, new_h), interpolation=cv2.INTER_AREA
            )
        hands = self._tracker.detect(detect_frame, timestamp_ms=time.monotonic() * 1000.0)
        detection = self._recognizer.recognize(hands, (height, width))
        stabilized = self._stabilizer.update(detection, time.monotonic())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TrackingSnapshot(
            frame_id=frame_id,
            generation=generation,
            hands=tuple(hands),
            detection=detection,
            stabilized=replace(stabilized, hand_count=detection.hand_count),
            detection_ms=float(elapsed_ms),
        )

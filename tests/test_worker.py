"""Tests for the background HandTrackingWorker (using scripted fake trackers)."""

from __future__ import annotations

import threading
import time
import unittest

import cv2
import numpy as np

from config import GestureConfig, TrackerConfig
from detection.gesture_recognition import GestureType
from detection.hand_tracker import HandTrackerError
from detection.tracking_worker import HandTrackingWorker, TrackingSnapshot
from tests.synthetic_hands import (
    make_heart_hands,
    make_open_hands,
    make_rock_hand,
    make_thumbs_down_hands,
)


def _wait_for(predicate, timeout: float = 3.0, interval: float = 0.004) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _frame(width: int = 640, height: int = 360, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


class ScriptedTracker:
    """Fake trackers: records calls, can block, return hands or raise errors."""

    def __init__(self, responder=None) -> None:
        self.responder = responder or (lambda frame: [])
        self.calls: list[tuple[tuple[int, ...], float | None]] = []
        self.frames: list[np.ndarray] = []
        self.reset_calls = 0
        self.close_calls = 0
        self.closed = False
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self._lock = threading.Lock()

    def detect(self, frame: np.ndarray, timestamp_ms: float | None = None):
        with self._lock:
            self.calls.append((tuple(frame.shape), timestamp_ms))
            self.frames.append(frame)
        self.entered.set()
        gate = self.gate
        if gate is not None:
            gate.wait(timeout=3.0)
        result = self.responder(frame)
        if isinstance(result, BaseException):
            raise result
        return result

    def reset(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        if self.gate is not None:
            self.gate.set()


class WorkerTestCase(unittest.TestCase):
    def make_worker(self, tracker, **kwargs) -> HandTrackingWorker:
        params = dict(
            tracker_config=TrackerConfig(),
            gesture_config=GestureConfig(),
            max_input_width=640,
        )
        params.update(kwargs)
        worker = HandTrackingWorker(tracker, **params)
        self.addCleanup(worker.close)
        worker.start()
        self.assertTrue(worker.alive)
        return worker

    def submit_and_wait(
        self,
        worker: HandTrackingWorker,
        frame: np.ndarray,
        frame_id: int,
        timeout: float = 3.0,
    ) -> TrackingSnapshot:
        worker.submit(frame, frame_id)
        self.assertTrue(
            _wait_for(lambda: worker.snapshot.frame_id == frame_id, timeout),
            f"worker did not process frame {frame_id}; snapshot={worker.snapshot}",
        )
        return worker.snapshot

    def hold_until(
        self,
        worker: HandTrackingWorker,
        frame: np.ndarray,
        start_id: int,
        target: GestureType,
        timeout: float = 2.2,
    ) -> tuple[int, TrackingSnapshot]:
        """Keep submitting frames until ``target`` is confirmed."""
        deadline = time.monotonic() + timeout
        frame_id = start_id
        snapshot = worker.snapshot
        while time.monotonic() < deadline:
            frame_id += 1
            snapshot = self.submit_and_wait(worker, frame, frame_id)
            if snapshot.stabilized.gesture == target:
                return frame_id, snapshot
            time.sleep(0.022)
        self.fail(
            f"gesture {target.name} was not confirmed; last={snapshot.stabilized}"
        )


class WorkerPipelineTests(WorkerTestCase):
    def test_snapshot_frames_downscale_and_close(self) -> None:
        tracker = ScriptedTracker(lambda frame: make_rock_hand())
        worker = self.make_worker(tracker, max_input_width=640)
        frame = _frame(1280, 720)
        snap = self.submit_and_wait(worker, frame, 1)

        self.assertEqual(snap.frame_id, 1)
        self.assertEqual(snap.generation, 0)
        self.assertIsNone(snap.error)
        self.assertEqual(len(snap.hands), 1)
        self.assertGreaterEqual(snap.detection_ms, 0.0)
        self.assertEqual(snap.detection.gesture, GestureType.DISCO)
        self.assertEqual(snap.stabilized.hand_count, 1)
        # Detection used a downscaled 640x360 copy, not the full 1280x720 frame.
        self.assertEqual(tracker.calls[0][0], (360, 640, 3))
        self.assertIsNotNone(tracker.calls[0][1])
        # The original submission is not resized in place.
        self.assertEqual(frame.shape, (720, 1280, 3))
        # Repeated frames with the same ID are still processed if submitted.
        snap2 = self.submit_and_wait(worker, _frame(640, 360, seed=2), 2)
        self.assertEqual(tracker.calls[1][0], (360, 640, 3))
        self.assertEqual(snap2.frame_id, 2)

        worker.close()
        self.assertTrue(tracker.closed)
        self.assertEqual(tracker.close_calls, 1)
        self.assertFalse(worker.alive)
        # Closing again is safe and does not double-close the tracker.
        worker.close()
        self.assertEqual(tracker.close_calls, 1)

    def test_small_frames_are_not_upscaled_or_resized(self) -> None:
        tracker = ScriptedTracker(lambda frame: [])
        worker = self.make_worker(tracker, max_input_width=640)
        self.submit_and_wait(worker, _frame(320, 240), 1)
        self.assertEqual(tracker.calls[0][0], (240, 320, 3))

    def test_invalid_and_post_close_submissions_are_ignored(self) -> None:
        tracker = ScriptedTracker(lambda frame: [])
        worker = self.make_worker(tracker)
        worker.submit(np.zeros((0, 0, 3), dtype=np.uint8), 1)
        worker.submit(None, 2)  # type: ignore[arg-type]
        worker.submit(np.zeros((0, 4, 3), dtype=np.uint8), 3)
        snap = self.submit_and_wait(worker, _frame(), 4)
        self.assertEqual(snap.frame_id, 4)
        self.assertEqual(len(tracker.calls), 1)

        # After stop()/close(), queued input is ignored.
        worker.close()
        worker.submit(_frame(seed=7), 99)
        time.sleep(0.03)
        self.assertEqual(len(tracker.calls), 1)

    def test_full_gesture_sequence_through_worker(self) -> None:
        holder = {"value": make_thumbs_down_hands()}
        tracker = ScriptedTracker(lambda frame: holder["value"])
        worker = self.make_worker(tracker)
        frame = _frame()

        fid, snap = self.hold_until(worker, frame, 0, GestureType.RAIN)
        self.assertEqual(snap.stabilized.gesture, GestureType.RAIN)
        self.assertEqual(snap.detection.hand_count, 2)
        self.assertEqual(snap.stabilized.hand_count, 2)
        self.assertEqual(len(snap.stabilized.hand_labels), 2)
        self.assertEqual(len(snap.stabilized.hand_centers), 2)
        self.assertGreater(snap.stabilized.confidence, 0.5)

        # Switch through the remaining modes; stricter switching rules need a
        # little more hold time than the initial confirmation.
        holder["value"] = make_heart_hands()
        fid, snap = self.hold_until(worker, frame, fid, GestureType.LOVE, timeout=3.0)
        self.assertEqual(snap.stabilized.gesture, GestureType.LOVE)
        self.assertEqual(snap.stabilized.hand_count, 2)

        holder["value"] = make_rock_hand()
        fid, snap = self.hold_until(worker, frame, fid, GestureType.DISCO, timeout=3.0)
        self.assertEqual(snap.stabilized.gesture, GestureType.DISCO)
        self.assertEqual(snap.stabilized.hand_count, 1)
        self.assertEqual(len(snap.hands), 1)

        holder["value"] = make_open_hands()
        fid, snap = self.hold_until(worker, frame, fid, GestureType.NONE, timeout=3.0)
        self.assertEqual(snap.stabilized.gesture, GestureType.NONE)
        self.assertEqual(snap.stabilized.hand_count, 2)

        # The worker handled many sequential frames without errors.
        self.assertIsNone(worker.snapshot.error)
        self.assertGreaterEqual(len(tracker.calls), 10)

    def test_tracker_error_then_retry(self) -> None:
        outcomes = {"mode": "error"}
        tracker = ScriptedTracker(
            lambda frame: (
                RuntimeError("detector exploded")
                if outcomes["mode"] == "error"
                else make_rock_hand()
            )
        )
        worker = self.make_worker(tracker)
        snap = self.submit_and_wait(worker, _frame(seed=1), 1)
        self.assertTrue(worker.failed)
        self.assertEqual(snap.frame_id, 1)
        self.assertIn("detector exploded", snap.error or "")
        self.assertIn("Hand tracking failed", snap.error or "")
        self.assertEqual(snap.stabilized.gesture, GestureType.NONE)
        self.assertEqual(snap.hands, ())

        # While failed, newly submitted frames are dropped.
        worker.submit(_frame(seed=2), 2)
        time.sleep(0.04)
        self.assertEqual(len(tracker.calls), 1)
        self.assertEqual(worker.snapshot.frame_id, 1)

        # retry() clears the failure and resets tracking state.
        outcomes["mode"] = "ok"
        worker.retry()
        self.assertFalse(worker.failed)
        snap2 = self.submit_and_wait(worker, _frame(seed=3), 3)
        self.assertIsNone(snap2.error)
        self.assertEqual(snap2.frame_id, 3)
        self.assertGreaterEqual(snap2.generation, 1)
        self.assertEqual(snap2.detection.gesture, GestureType.DISCO)
        self.assertGreaterEqual(tracker.reset_calls, 1)

    def test_hand_tracker_error_message_is_preserved(self) -> None:
        tracker = ScriptedTracker(
            lambda frame: HandTrackerError("MediaPipe runtime is unavailable")
        )
        worker = self.make_worker(tracker)
        snap = self.submit_and_wait(worker, _frame(), 1)
        self.assertEqual(snap.error, "MediaPipe runtime is unavailable")
        self.assertTrue(worker.failed)

    def test_reset_discards_in_flight_result_and_resets_stabilizer(self) -> None:
        holder = {"value": make_rock_hand(), "calls": 0}

        def responder(frame):
            holder["calls"] += 1
            return holder["value"]

        tracker = ScriptedTracker(responder)
        gate = threading.Event()
        tracker.gate = gate
        worker = self.make_worker(tracker)

        frame = _frame(seed=1)
        worker.submit(frame, 1)
        self.assertTrue(tracker.entered.wait(2.0), "worker never entered detect()")
        self.assertTrue(worker.alive)

        # Reset while detection is still in flight.
        worker.reset()
        after_reset = worker.snapshot
        self.assertEqual(after_reset.frame_id, -1)
        self.assertEqual(after_reset.stabilized.gesture, GestureType.NONE)
        self.assertGreaterEqual(after_reset.generation, 1)
        # Let the stale detection finish. It must not overwrite the reset
        # snapshot, and the worker then applies the queued tracker reset.
        gate.set()
        tracker.gate = None
        self.assertTrue(
            _wait_for(lambda: tracker.reset_calls >= 1, 1.0),
            "worker never applied the queued reset",
        )
        time.sleep(0.04)
        stale = worker.snapshot
        self.assertEqual(stale.frame_id, -1)
        self.assertEqual(stale.generation, after_reset.generation)
        self.assertEqual(stale.stabilized.gesture, GestureType.NONE)
        self.assertEqual(stale.hands, ())

        # New frames are tagged with the new generation and processed normally.
        snap = self.submit_and_wait(worker, _frame(seed=2), 2)
        self.assertEqual(snap.generation, after_reset.generation)
        self.assertEqual(snap.frame_id, 2)
        self.assertIsNone(snap.error)
        self.assertEqual(snap.detection.gesture, GestureType.DISCO)
        self.assertEqual(holder["calls"], 2)

    def test_replace_tracker_closes_old_and_uses_new(self) -> None:
        old = ScriptedTracker(lambda frame: make_open_hands())
        new = ScriptedTracker(lambda frame: make_rock_hand(two_handed=True))
        worker = self.make_worker(old)

        snap = self.submit_and_wait(worker, _frame(seed=1), 1)
        self.assertEqual(snap.stabilized.hand_count, 2)
        self.assertEqual(snap.detection.gesture, GestureType.NONE)
        calls_before = len(old.calls)

        worker.replace_tracker(new)
        self.assertTrue(_wait_for(lambda: old.closed, 2.0), "old tracker was not closed")
        self.assertEqual(old.close_calls, 1)
        self.assertFalse(new.closed)
        time.sleep(0.03)
        # The replacement itself already reset the snapshot generation.
        self.assertEqual(worker.snapshot.frame_id, -1)
        self.assertEqual(worker.snapshot.hands, ())

        snap2 = self.submit_and_wait(worker, _frame(seed=2), 2)
        self.assertIsNone(snap2.error)
        self.assertEqual(len(snap2.hands), 2)
        self.assertEqual(snap2.detection.gesture, GestureType.DISCO)
        self.assertEqual(len(old.calls), calls_before)  # old tracker no longer used
        self.assertEqual(len(new.calls), 1)
        self.assertGreaterEqual(new.reset_calls, 1)
        self.assertTrue(worker.alive)

        worker.close()
        self.assertTrue(new.closed)
        self.assertEqual(new.close_calls, 1)
        self.assertEqual(old.close_calls, 1)  # never closed twice


if __name__ == "__main__":
    unittest.main()

"""MediaPipe Hands wrapper with model management, smoothing and drawing."""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from config import (
    HAND_LANDMARKER_MODEL,
    HAND_LANDMARKER_URL,
    MODELS_DIR,
    TrackerConfig,
)

# MediaPipe is imported defensively so the UI can still show a helpful error
# card when the optional runtime is missing or broken.
_MP_IMPORT_ERROR: Optional[BaseException] = None
try:  # pragma: no cover - exercised implicitly by the environment
    os.environ.setdefault("GLOG_minloglevel", "2")
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception as exc:  # pragma: no cover
    mp = None  # type: ignore[assignment]
    mp_python = None  # type: ignore[assignment]
    mp_vision = None  # type: ignore[assignment]
    _MP_IMPORT_ERROR = exc


class HandTrackerError(RuntimeError):
    """Raised when MediaPipe cannot be initialized or fails while tracking."""


@dataclass
class Hand:
    """One detected hand in normalized image and world coordinates."""

    landmarks: np.ndarray  # (21, 3): x, y in [0, 1], relative z
    world_landmarks: np.ndarray  # (21, 3): meters, origin at hand center
    handedness: str  # "Left" or "Right"
    score: float

    @property
    def label(self) -> str:
        return "L" if self.handedness.lower().startswith("l") else "R"

    def center(self) -> tuple[float, float]:
        """Palm center in normalized image coordinates."""
        palm = self.landmarks[[0, 5, 9, 13, 17], :2]
        center = palm.mean(axis=0)
        return float(center[0]), float(center[1])


# Standard MediaPipe hand skeleton connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def ensure_model(
    model_path: Path | str = HAND_LANDMARKER_MODEL,
    url: str = HAND_LANDMARKER_URL,
    timeout: float = 30.0,
) -> Path:
    """Return a local model path, downloading the official model if needed."""
    path = Path(model_path)
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "GestureFX/1.0 (hand landmarker download)"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as fh:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
        if tmp.stat().st_size < 1_000_000:
            raise OSError("downloaded model is unexpectedly small")
        tmp.replace(path)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise HandTrackerError(
            "The MediaPipe hand landmarker model is missing and could not be "
            f"downloaded. Place 'hand_landmarker.task' in '{MODELS_DIR}' "
            f"(download URL: {url}). Details: {exc}"
        ) from exc
    return path


class HandTracker:
    """Persistent MediaPipe HandLandmarker with light landmark smoothing."""

    def __init__(
        self,
        config: Optional[TrackerConfig] = None,
        *,
        mirrored_input: bool = True,
        model_path: Optional[Path | str] = None,
        smoothing: Optional[float] = None,
    ) -> None:
        if _MP_IMPORT_ERROR is not None or mp is None or mp_vision is None or mp_python is None:
            raise HandTrackerError(
                "MediaPipe could not be imported. Install a compatible build "
                f"with 'pip install mediapipe'. Details: {_MP_IMPORT_ERROR}"
            )

        self.config = config or TrackerConfig()
        self.mirrored_input = bool(mirrored_input)
        self.smoothing = (
            float(self.config.landmark_smoothing) if smoothing is None else float(smoothing)
        )
        self.smoothing = float(np.clip(self.smoothing, 0.0, 0.95))

        path = ensure_model(model_path or HAND_LANDMARKER_MODEL)
        self.model_path = path
        self._last_timestamp_ms = -1
        self._previous: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._closed = False

        try:
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=int(self.config.max_hands),
                min_hand_detection_confidence=float(self.config.min_detection_confidence),
                min_hand_presence_confidence=float(self.config.min_presence_confidence),
                min_tracking_confidence=float(self.config.min_tracking_confidence),
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise HandTrackerError(
                "MediaPipe Hands could not be initialized. The model file may "
                f"be corrupted or this MediaPipe build may be incompatible. Details: {exc}"
            ) from exc

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _swap_handedness(label: str) -> str:
        low = label.lower()
        if low.startswith("l"):
            return "Right"
        if low.startswith("r"):
            return "Left"
        return label

    def _smooth(self, raw_hands: list[Hand]) -> list[Hand]:
        if self.smoothing <= 0.0 or not raw_hands:
            self._previous = [
                (h.handedness, h.landmarks.copy(), h.world_landmarks.copy())
                for h in raw_hands
            ]
            return raw_hands

        prev = self._previous
        used: set[int] = set()
        next_previous: list[tuple[str, np.ndarray, np.ndarray]] = []
        result_hands: list[Hand] = []
        max_jump = float(self.config.smoothing_max_jump)
        alpha = self.smoothing  # weight of the previous sample

        for hand in raw_hands:
            wrist = hand.landmarks[0, :2]
            best_index = -1
            best_distance = float("inf")
            # Prefer the same handedness, then fall back to nearest wrist.
            for pass_same in (True, False):
                for i, (label, lm, _world) in enumerate(prev):
                    if i in used:
                        continue
                    if pass_same and label != hand.handedness:
                        continue
                    distance = float(np.linalg.norm(lm[0, :2] - wrist))
                    if distance < best_distance:
                        best_distance = distance
                        best_index = i
                if best_index >= 0:
                    break

            if best_index >= 0 and best_distance <= max_jump:
                used.add(best_index)
                prev_lm = prev[best_index][1]
                prev_world = prev[best_index][2]
                blended_lm = hand.landmarks.copy()
                blended_world = hand.world_landmarks.copy()
                blended_lm[:, :2] = prev_lm[:, :2] * alpha + hand.landmarks[:, :2] * (1.0 - alpha)
                blended_lm[:, 2] = prev_lm[:, 2] * alpha + hand.landmarks[:, 2] * (1.0 - alpha)
                blended_world = prev_world * alpha + hand.world_landmarks * (1.0 - alpha)
                hand = Hand(
                    landmarks=blended_lm.astype(np.float32),
                    world_landmarks=blended_world.astype(np.float32),
                    handedness=hand.handedness,
                    score=hand.score,
                )

            result_hands.append(hand)
            next_previous.append(
                (hand.handedness, hand.landmarks.copy(), hand.world_landmarks.copy())
            )

        self._previous = next_previous
        return result_hands

    # ------------------------------------------------------------------- public
    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: Optional[float] = None
    ) -> list[Hand]:
        """Detect up to ``max_hands`` hands in a BGR frame."""
        if self._closed:
            raise HandTrackerError("Hand tracker has already been closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        if timestamp_ms is None:
            timestamp_ms = time.monotonic() * 1000.0
        timestamp = int(timestamp_ms)
        if timestamp <= self._last_timestamp_ms:
            timestamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp

        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, timestamp)
        except Exception as exc:
            raise HandTrackerError(
                f"Hand tracking failed on this frame. Details: {exc}"
            ) from exc

        raw_hands: list[Hand] = []
        landmark_sets = getattr(result, "hand_landmarks", None) or []
        world_sets = getattr(result, "hand_world_landmarks", None) or []
        handedness_sets = getattr(result, "handedness", None) or []

        for i, landmarks in enumerate(landmark_sets):
            lm = np.asarray(
                [[p.x, p.y, p.z] for p in landmarks], dtype=np.float32
            ).reshape(21, 3)
            if i < len(world_sets) and world_sets[i]:
                world = np.asarray(
                    [[p.x, p.y, p.z] for p in world_sets[i]], dtype=np.float32
                ).reshape(21, 3)
            else:
                world = np.zeros((21, 3), dtype=np.float32)

            label = "Right"
            score = 1.0
            if i < len(handedness_sets) and handedness_sets[i]:
                category = handedness_sets[i][0]
                label = str(getattr(category, "category_name", "Right") or "Right")
                score = float(getattr(category, "score", 1.0) or 0.0)

            # MediaPipe assumes mirrored selfie input. Swap when the frame was
            # fed un-mirrored so labels still match the user's real hands.
            if not self.mirrored_input:
                label = self._swap_handedness(label)

            raw_hands.append(
                Hand(
                    landmarks=lm,
                    world_landmarks=world,
                    handedness=label,
                    score=score,
                )
            )

        raw_hands = raw_hands[: int(self.config.max_hands)]
        return self._smooth(raw_hands)

    def reset(self) -> None:
        """Forget smoothing history (useful after pausing or switching cameras)."""
        self._previous = []

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def draw_hand_skeleton(
    frame_bgr: np.ndarray,
    hands: Sequence[Hand],
    *,
    alpha: float = 0.9,
) -> np.ndarray:
    """Draw a glowing skeleton for detected hands onto ``frame_bgr`` in place."""
    if not hands:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    overlay = np.zeros_like(frame_bgr)

    colors = {
        "L": (255, 214, 84),  # cyan-blue in BGR
        "R": (190, 96, 255),  # pink in BGR
    }
    for hand in hands:
        color = colors.get(hand.label, (235, 235, 235))
        pts = [(int(x * width), int(y * height)) for x, y, _ in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            if 0 <= a < len(pts) and 0 <= b < len(pts):
                cv2.line(overlay, pts[a], pts[b], color, max(2, int(round(height / 300))), cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(overlay, (x, y), max(2, int(round(height / 360))), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(overlay, (x, y), max(4, int(round(height / 170))), color, max(1, int(round(height / 500))), cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, frame_bgr, 1.0, 0.0, dst=frame_bgr)
    return frame_bgr

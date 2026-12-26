"""Landmark-based hand gesture recognition and temporal stabilisation.

The recogniser turns raw MediaPipe landmarks into three high-level gestures:

* RAIN  - both hands making a thumbs-down fist
* LOVE  - two hands forming a heart with index fingers and thumbs
* DISCO - a rock / horns sign with one or both hands

``GestureStabilizer`` adds frame confirmation, release hysteresis, cooldowns
and debouncing so the effects never flicker.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional, Sequence

import numpy as np

from config import GestureConfig
from detection.hand_tracker import Hand


class GestureType(str, Enum):
    NONE = "none"
    RAIN = "rain"
    LOVE = "love"
    DISCO = "disco"

    @property
    def title(self) -> str:
        return {
            GestureType.NONE: "WAITING FOR GESTURE",
            GestureType.RAIN: "RAIN MODE",
            GestureType.LOVE: "LOVE MODE",
            GestureType.DISCO: "DISCO MODE",
        }[self]


_FINGER_JOINTS: dict[str, tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


@dataclass(frozen=True)
class FingerState:
    name: str
    extended: bool
    folded: bool
    pip_angle: float
    dip_angle: float
    reach: float
    extension_score: float
    fold_score: float


@dataclass(frozen=True)
class HandAnalysis:
    handedness: str
    side: str
    points: np.ndarray  # (21, 2) isotropic image coordinates (height = 1)
    palm: float
    fingers: dict[str, FingerState]
    thumb_ip_angle: float
    thumb_reach: float
    thumb_extended: bool
    thumb_down_score: float
    thumbs_down_confidence: float
    rock_confidence: float
    center: tuple[float, float]  # normalized image coordinates

    def finger(self, name: str) -> FingerState:
        return self.fingers[name]


@dataclass
class GestureDetection:
    gesture: GestureType = GestureType.NONE
    confidence: float = 0.0
    hand_count: int = 0
    scores: dict[GestureType, float] = field(default_factory=dict)
    hand_labels: tuple[str, ...] = ()
    hand_centers: tuple[tuple[float, float], ...] = ()
    analyses: tuple[HandAnalysis, ...] = ()


@dataclass(frozen=True)
class StabilizedGesture:
    gesture: GestureType
    raw_gesture: GestureType
    candidate: GestureType
    progress: float
    confidence: float
    changed: bool
    hand_count: int
    hand_labels: tuple[str, ...]
    hand_centers: tuple[tuple[float, float], ...]


# --------------------------------------------------------------------------- math
def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_value = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(_clamp(cos_value, -1.0, 1.0)))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ------------------------------------------------------------------- hand analysis
def analyze_hand(hand: Hand, aspect: float = 16.0 / 9.0) -> HandAnalysis:
    """Compute finger states and gesture scores for a single hand."""
    lm = np.asarray(hand.landmarks, dtype=np.float64)
    if lm.shape != (21, 3):
        raise ValueError(f"Expected 21 landmarks, got shape {lm.shape}")

    aspect = float(aspect) if aspect and aspect > 0 else 16.0 / 9.0
    points = np.empty((21, 2), dtype=np.float64)
    points[:, 0] = lm[:, 0] * aspect
    points[:, 1] = lm[:, 1]

    palm = _dist(points[0], points[9])
    if palm < 1e-6:
        # Degenerate landmarks: estimate scale from the bounding box.
        span = np.ptp(points, axis=0)
        palm = max(float(np.linalg.norm(span)) * 0.25, 1e-4)

    world = np.asarray(hand.world_landmarks, dtype=np.float64)
    world_scale = float(np.linalg.norm(world[9] - world[0])) if world.shape == (21, 3) else 0.0
    if world_scale > 1e-6:
        joint_space = world
    else:
        joint_space = np.column_stack((points, lm[:, 2] * aspect))

    fingers: dict[str, FingerState] = {}
    for name, (mcp_i, pip_i, dip_i, tip_i) in _FINGER_JOINTS.items():
        pip_angle = _angle_deg(joint_space[mcp_i], joint_space[pip_i], joint_space[tip_i])
        dip_angle = _angle_deg(joint_space[pip_i], joint_space[dip_i], joint_space[tip_i])
        pip_distance = _dist(points[pip_i], points[0])
        reach = _dist(points[tip_i], points[0]) / max(pip_distance, 1e-6)

        extended = pip_angle >= 148.0 and dip_angle >= 130.0 and reach >= 1.04
        folded = pip_angle <= 122.0 and reach <= 1.03

        extension_score = (
            _clamp((pip_angle - 130.0) / 45.0)
            * _clamp((dip_angle - 110.0) / 50.0)
            * _clamp((reach - 0.98) / 0.22)
        )
        fold_score = _clamp((132.0 - pip_angle) / 42.0) * _clamp((1.06 - reach) / 0.12)

        fingers[name] = FingerState(
            name=name,
            extended=bool(extended),
            folded=bool(folded),
            pip_angle=float(pip_angle),
            dip_angle=float(dip_angle),
            reach=float(reach),
            extension_score=float(extension_score),
            fold_score=float(fold_score),
        )

    # ------------------------------------------------------------- thumb analysis
    thumb_ip_angle = _angle_deg(joint_space[2], joint_space[3], joint_space[4])
    thumb_reach = _dist(points[4], points[2]) / palm
    thumb_ext_score = _clamp((thumb_ip_angle - 105.0) / 50.0) * _clamp(
        (thumb_reach - 0.35) / 0.28
    )
    thumb_extended = bool(thumb_ip_angle >= 125.0 and thumb_reach >= 0.48)

    thumb_vec = points[4] - points[2]
    vec_norm = float(np.linalg.norm(thumb_vec))
    dy = float(thumb_vec[1])
    dx = abs(float(thumb_vec[0]))
    cos_down = dy / vec_norm if vec_norm > 1e-6 else 0.0
    down = dy / palm
    lateral = dx / max(abs(dy), 1e-6)

    direction_score = _clamp((cos_down - 0.55) / 0.35) * _clamp((down - 0.30) / 0.35)
    thumb_down_score = direction_score * _clamp(thumb_ext_score * 1.15)

    # ------------------------------------------------------------- thumbs down
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]
    index = fingers["index"]

    index_closed = (
        index.folded
        or (index.pip_angle <= 132.0 and index.reach <= 1.03 and not index.extended)
    )
    no_finger_extended = not any(f.extended for f in fingers.values())
    folded_core = middle.folded and ring.folded and pinky.folded
    thumb_points_down = (
        thumb_extended
        and down >= 0.38
        and cos_down >= 0.68
        and points[4, 1] >= points[0, 1] - 0.05 * palm
    )

    if (
        no_finger_extended
        and index_closed
        and folded_core
        and thumb_points_down
        and thumb_down_score >= 0.36
    ):
        index_fold = max(
            index.fold_score,
            0.6 * _clamp((135.0 - index.pip_angle) / 30.0) * _clamp((1.04 - index.reach) / 0.1),
        )
        fold_average = (index_fold + middle.fold_score + ring.fold_score + pinky.fold_score) / 4.0
        thumbs_down_confidence = 0.62 * thumb_down_score + 0.38 * fold_average
    else:
        thumbs_down_confidence = 0.0

    # ------------------------------------------------------------- rock / horns
    if (
        index.extended
        and pinky.extended
        and middle.folded
        and ring.folded
    ):
        rock_confidence = float(
            np.mean(
                [
                    index.extension_score,
                    pinky.extension_score,
                    middle.fold_score,
                    ring.fold_score,
                ]
            )
        )
    else:
        rock_confidence = 0.0

    center = points[[0, 5, 9, 13, 17]].mean(axis=0)
    center_norm = (
        float(np.clip(center[0] / aspect, 0.0, 1.0)),
        float(np.clip(center[1], 0.0, 1.0)),
    )
    side = "L" if points[0, 0] < aspect * 0.5 else "R"

    return HandAnalysis(
        handedness=hand.handedness,
        side=side,
        points=points,
        palm=float(palm),
        fingers=fingers,
        thumb_ip_angle=float(thumb_ip_angle),
        thumb_reach=float(thumb_reach),
        thumb_extended=thumb_extended,
        thumb_down_score=float(thumb_down_score),
        thumbs_down_confidence=float(np.clip(thumbs_down_confidence, 0.0, 1.0)),
        rock_confidence=float(np.clip(rock_confidence, 0.0, 1.0)),
        center=center_norm,
    )


# ------------------------------------------------------------------------ heart
def heart_score(
    hand_a: HandAnalysis,
    hand_b: HandAnalysis,
    config: Optional[GestureConfig] = None,
) -> float:
    """Return a confidence in [0, 1] for two hands forming a heart shape.

    A heart requires four independent geometric facts, not just proximity:
    index fingertips meet at the top, thumb tips meet at the bottom, the two
    contact points are vertically separated, and the wrists sit apart below
    them.  The outer fingers may either stay curled out of the way (classic
    heart) or all stay straight and extended like the index finger (open
    full-finger heart); every hand in a pair must use the same variant.
    """
    cfg = config or GestureConfig()
    palm = 0.5 * (hand_a.palm + hand_b.palm)
    if palm <= 1e-6:
        return 0.0

    left, right = (hand_a, hand_b) if hand_a.points[0, 0] <= hand_b.points[0, 0] else (hand_b, hand_a)
    lp = left.points
    rp = right.points

    index_gap = _dist(lp[8], rp[8])
    thumb_gap = _dist(lp[4], rp[4])
    if index_gap > cfg.heart_index_gap * palm:
        return 0.0
    if thumb_gap > cfg.heart_thumb_gap * palm:
        return 0.0

    index_mid = 0.5 * (lp[8] + rp[8])
    thumb_mid = 0.5 * (lp[4] + rp[4])
    height = float(thumb_mid[1] - index_mid[1])  # image y grows downward
    if height < cfg.heart_min_height * palm or height > cfg.heart_max_height * palm:
        return 0.0

    wrist_sep = float(rp[0, 0] - lp[0, 0])
    if wrist_sep < cfg.heart_min_wrist_sep * palm:
        return 0.0

    wrist_below = float(min(lp[0, 1], rp[0, 1]) - index_mid[1])
    if wrist_below < 0.12 * palm:
        return 0.0

    inward_scores: list[float] = []
    upward_scores: list[float] = []
    index_reach_scores: list[float] = []
    index_bend_scores: list[float] = []
    thumb_scores: list[float] = []
    classic_outer_scores: list[Optional[float]] = []
    open_outer_scores: list[Optional[float]] = []

    for hand, sign in ((left, 1.0), (right, -1.0)):
        pts = hand.points
        index = hand.fingers["index"]
        outer = (hand.fingers["middle"], hand.fingers["ring"], hand.fingers["pinky"])

        # Index finger reaches up toward the centre, arching over the heart.
        index_reach = _dist(pts[8], pts[0]) / palm
        if index_reach < 1.02:
            return 0.0
        if index.pip_angle < 95.0:
            return 0.0
        inward = sign * float(pts[8, 0] - pts[5, 0])
        if inward < 0.05 * palm:
            return 0.0
        upward = float(pts[5, 1] - pts[8, 1])
        if upward < 0.02 * palm:
            return 0.0

        # Thumbs reach down/inward and are extended.
        if hand.thumb_reach < 0.42 or hand.thumb_ip_angle < 98.0:
            return 0.0

        # Outer fingers have two valid heart styles:
        #   * classic: middle/ring/pinky curled out of the way;
        #   * open: all three stay straight and point upward like the index.
        folded_count = sum(1 for f in outer if f.folded)
        classic_score: Optional[float] = None
        if folded_count >= 2 and not any(f.extended for f in outer):
            classic_score = float(np.mean([f.fold_score for f in outer]))

        open_scores: list[float] = []
        for name in ("middle", "ring", "pinky"):
            finger = hand.fingers[name]
            mcp_i, _, _, tip_i = _FINGER_JOINTS[name]
            tip_up = float(pts[mcp_i, 1] - pts[tip_i, 1])
            straight = (
                finger.pip_angle >= 135.0
                and finger.dip_angle >= 118.0
                and finger.reach >= 1.02
                and tip_up >= 0.10 * palm
                and not finger.folded
            )
            if not straight:
                open_scores = []
                break
            open_scores.append(_clamp(finger.extension_score))
        open_score: Optional[float] = float(np.mean(open_scores)) if open_scores else None
        if classic_score is None and open_score is None:
            return 0.0

        inward_scores.append(_clamp((inward - 0.05 * palm) / (0.35 * palm)))
        upward_scores.append(_clamp((upward - 0.02 * palm) / (0.35 * palm)))
        index_reach_scores.append(_clamp((index_reach - 1.02) / 0.45))
        index_bend_scores.append(_clamp((index.pip_angle - 95.0) / 45.0))
        thumb_scores.append(hand.thumb_extended and _clamp(hand.thumb_reach / 0.65) or 0.25)
        classic_outer_scores.append(classic_score)
        open_outer_scores.append(open_score)

    # Both hands must agree on the heart style. Mixing a folded hand with an
    # open one is usually a transition frame, not a deliberate heart.
    outer_shape_variants: list[float] = []
    if all(score is not None for score in classic_outer_scores):
        outer_shape_variants.append(float(np.mean(classic_outer_scores)))  # type: ignore[arg-type]
    if all(score is not None for score in open_outer_scores):
        outer_shape_variants.append(float(np.mean(open_outer_scores)))  # type: ignore[arg-type]
    if not outer_shape_variants:
        return 0.0
    outer_shape_score = max(outer_shape_variants)

    index_touch = 1.0 - _clamp((index_gap - 0.12 * palm) / (0.60 * palm))
    thumb_touch = 1.0 - _clamp((thumb_gap - 0.15 * palm) / (0.75 * palm))
    height_score = _clamp((height - 0.25 * palm) / (0.45 * palm)) * _clamp(
        (3.2 * palm - height) / (0.8 * palm)
    )
    side_score = _clamp((wrist_sep - 0.70 * palm) / (0.70 * palm))
    below_score = _clamp((wrist_below - 0.05 * palm) / (0.45 * palm))

    index_shape = float(
        np.mean(
            [
                np.mean(inward_scores),
                np.mean(upward_scores),
                np.mean(index_reach_scores),
                np.mean(index_bend_scores),
            ]
        )
    )

    confidence = (
        0.20 * index_touch
        + 0.20 * thumb_touch
        + 0.13 * height_score
        + 0.12 * side_score
        + 0.10 * below_score
        + 0.10 * index_shape
        + 0.08 * outer_shape_score
        + 0.07 * float(np.mean(thumb_scores))
    )
    return float(_clamp(confidence))


# -------------------------------------------------------------------- recogniser
class GestureRecognizer:
    """Stateless per-frame gesture classifier."""

    def __init__(self, config: Optional[GestureConfig] = None) -> None:
        self.config = config or GestureConfig()

    def recognize(
        self,
        hands: Sequence[Hand],
        frame_shape: Optional[tuple[int, ...]] = None,
    ) -> GestureDetection:
        aspect = 16.0 / 9.0
        if frame_shape is not None and len(frame_shape) >= 2 and frame_shape[0]:
            aspect = float(frame_shape[1]) / float(frame_shape[0])

        hands = list(hands)[:2]
        analyses = tuple(analyze_hand(hand, aspect) for hand in hands)
        hand_count = len(analyses)
        labels = tuple(hand.handedness for hand in hands)
        centers = tuple(a.center for a in analyses)

        # ------------------------------------------------------------- LOVE
        love_score = 0.0
        for i in range(hand_count):
            for j in range(i + 1, hand_count):
                love_score = max(love_score, heart_score(analyses[i], analyses[j], self.config))

        # ------------------------------------------------------------- DISCO
        disco_score = max((a.rock_confidence for a in analyses), default=0.0)

        # -------------------------------------------------------------- RAIN
        rain_score = 0.0
        if hand_count >= 2:
            a, b = analyses[0], analyses[1]
            pair_palm = 0.5 * (a.palm + b.palm)
            # Two detections on the same physical hand should not count twice.
            if _dist(a.points[0], b.points[0]) >= 0.55 * pair_palm:
                rain_score = min(a.thumbs_down_confidence, b.thumbs_down_confidence)

        scores = {
            GestureType.RAIN: float(rain_score),
            GestureType.LOVE: float(love_score),
            GestureType.DISCO: float(disco_score),
        }

        gesture = GestureType.NONE
        confidence = 0.0
        # Love is checked first: heart hands have downward thumbs and could
        # otherwise resemble two thumbs-down fists.
        if love_score >= self.config.love_threshold:
            gesture, confidence = GestureType.LOVE, love_score
        elif disco_score >= self.config.disco_threshold:
            gesture, confidence = GestureType.DISCO, disco_score
        elif rain_score >= self.config.rain_threshold:
            gesture, confidence = GestureType.RAIN, rain_score

        return GestureDetection(
            gesture=gesture,
            confidence=float(confidence),
            hand_count=hand_count,
            scores=scores,
            hand_labels=labels,
            hand_centers=centers,
            analyses=analyses,
        )


# -------------------------------------------------------------------- stabilizer
class GestureStabilizer:
    """Debounce raw per-frame detections into a stable gesture state."""

    def __init__(self, config: Optional[GestureConfig] = None) -> None:
        self.config = config or GestureConfig()
        self.active: GestureType = GestureType.NONE
        self._active_since = 0.0
        self._active_confidence = 0.0
        self._cooldown_until = 0.0
        self._candidate: GestureType = GestureType.NONE
        self._candidate_count = 0
        self._candidate_since = 0.0
        self._candidate_confidence = 0.0
        self._missing_count = 0
        self._missing_since = 0.0
        self._last_now = 0.0

    def reset(self) -> None:
        self.active = GestureType.NONE
        self._active_since = 0.0
        self._active_confidence = 0.0
        self._cooldown_until = 0.0
        self._reset_candidate()
        self._missing_count = 0
        self._missing_since = 0.0

    # ------------------------------------------------------------------ internal
    def _reset_candidate(self) -> None:
        self._candidate = GestureType.NONE
        self._candidate_count = 0
        self._candidate_since = 0.0
        self._candidate_confidence = 0.0

    def _track_candidate(self, raw: GestureType, now: float, confidence: float) -> None:
        if raw == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = raw
            self._candidate_count = 1
            self._candidate_since = now
        self._candidate_confidence = confidence

    def _candidate_progress(
        self, now: float, frames: int, seconds: float
    ) -> float:
        if self._candidate == GestureType.NONE:
            return 0.0
        frame_progress = self._candidate_count / max(1, frames)
        time_progress = (now - self._candidate_since) / max(1e-6, seconds)
        return float(_clamp(min(frame_progress, time_progress)))

    def _candidate_ready(self, now: float, frames: int, seconds: float) -> bool:
        return (
            self._candidate != GestureType.NONE
            and self._candidate_count >= frames
            and (now - self._candidate_since) >= seconds
        )

    # -------------------------------------------------------------------- public
    def update(
        self, detection: Optional[GestureDetection] = None, now: Optional[float] = None
    ) -> StabilizedGesture:
        if now is None:
            now = time.monotonic()
        now = float(now)
        self._last_now = now
        if detection is None:
            detection = GestureDetection()
        raw = detection.gesture
        confidence = float(detection.confidence)
        cfg = self.config
        changed = False
        candidate_for_ui = GestureType.NONE
        progress = 0.0

        if self.active == GestureType.NONE:
            self._missing_count = 0
            if raw == GestureType.NONE:
                self._reset_candidate()
            else:
                self._track_candidate(raw, now, confidence)
                if self._candidate_ready(now, cfg.confirm_frames, cfg.confirm_seconds):
                    progress = 1.0
                    if now >= self._cooldown_until:
                        self.active = raw
                        self._active_since = now
                        self._active_confidence = confidence
                        self._cooldown_until = now + cfg.cooldown_seconds
                        changed = True
                        self._reset_candidate()
                if not changed and self._candidate != GestureType.NONE:
                    candidate_for_ui = self._candidate
                    progress = self._candidate_progress(
                        now, cfg.confirm_frames, cfg.confirm_seconds
                    )
        else:
            if raw == self.active:
                self._missing_count = 0
                self._reset_candidate()
                self._active_confidence = (
                    0.75 * self._active_confidence + 0.25 * confidence
                )
                progress = 1.0
            elif raw == GestureType.NONE:
                self._reset_candidate()
                if self._missing_count == 0:
                    self._missing_since = now
                self._missing_count += 1
                progress = 1.0
                if (
                    self._missing_count >= cfg.release_frames
                    and (now - self._missing_since) >= cfg.release_seconds
                ):
                    self.active = GestureType.NONE
                    self._active_since = now
                    self._active_confidence = 0.0
                    self._cooldown_until = now + cfg.cooldown_seconds
                    self._missing_count = 0
                    changed = True
                    progress = 0.0
            else:
                # A different gesture is challenging the active one.
                self._missing_count = 0
                self._track_candidate(raw, now, confidence)
                candidate_for_ui = self._candidate
                progress = self._candidate_progress(
                    now, cfg.switch_frames, cfg.switch_seconds
                )
                if (
                    self._candidate_ready(now, cfg.switch_frames, cfg.switch_seconds)
                    and (now - self._active_since) >= cfg.min_hold_seconds
                    and now >= self._cooldown_until
                ):
                    self.active = raw
                    self._active_since = now
                    self._active_confidence = confidence
                    self._cooldown_until = now + cfg.cooldown_seconds
                    changed = True
                    progress = 1.0
                    self._reset_candidate()
                    candidate_for_ui = GestureType.NONE

        if self.active == GestureType.NONE:
            shown_confidence = confidence if raw != GestureType.NONE else 0.0
        else:
            shown_confidence = self._active_confidence

        return StabilizedGesture(
            gesture=self.active,
            raw_gesture=raw,
            candidate=candidate_for_ui,
            progress=float(_clamp(progress)),
            confidence=float(_clamp(shown_confidence)),
            changed=changed,
            hand_count=int(detection.hand_count),
            hand_labels=tuple(detection.hand_labels),
            hand_centers=tuple(detection.hand_centers),
        )

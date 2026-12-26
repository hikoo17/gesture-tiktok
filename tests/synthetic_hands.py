"""Synthetic landmark builders used by the test-suite.

The helpers construct anatomically plausible 21-point hands so that gesture
logic can be verified deterministically without a webcam.
"""

from __future__ import annotations

import math

import numpy as np

from detection.hand_tracker import Hand

ASPECT = 16.0 / 9.0
PALM = 0.18  # palm length in height-normalised units

_FINGER_SPECS = {
    "index": ((-0.30, -0.90), (-0.10, -0.995), (0.42, 0.28, 0.22)),
    "middle": ((0.00, -1.00), (0.00, -1.000), (0.46, 0.30, 0.24)),
    "ring": ((0.26, -0.94), (0.08, -0.997), (0.43, 0.28, 0.22)),
    "pinky": ((0.48, -0.84), (0.18, -0.984), (0.34, 0.22, 0.18)),
}


def _rotate(points: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return points @ rot.T


def _to_hand(points_metric: np.ndarray, handedness: str) -> Hand:
    norm = np.zeros((21, 3), dtype=np.float32)
    norm[:, 0] = points_metric[:, 0] / ASPECT
    norm[:, 1] = points_metric[:, 1]
    world = np.zeros((21, 3), dtype=np.float32)
    world[:, :2] = points_metric
    return Hand(landmarks=norm, world_landmarks=world, handedness=handedness, score=0.98)


def make_hand(
    wrist: tuple[float, float] = (0.78, 0.30),
    *,
    palm_angle: float = 0.0,
    fingers: dict[str, str] | None = None,
    thumb: str = "folded",
    handedness: str = "Right",
) -> Hand:
    """Build a hand from a canonical local frame.

    ``palm_angle`` rotates the whole hand (radians, clockwise on screen since
    image y points down). 0 means fingers point up, pi means they point down.
    Finger states are ``"extended"`` or ``"folded"``.
    """
    states = {
        "index": "extended",
        "middle": "extended",
        "ring": "extended",
        "pinky": "extended",
    }
    if fingers:
        states.update(fingers)

    local = np.zeros((21, 2), dtype=np.float64)
    # Wrist at origin, thumb CMC/CMC/MCP etc. filled below.
    for name, (mcp, direction, lengths) in _FINGER_SPECS.items():
        mcp_i, pip_i, dip_i, tip_i = {
            "index": (5, 6, 7, 8),
            "middle": (9, 10, 11, 12),
            "ring": (13, 14, 15, 16),
            "pinky": (17, 18, 19, 20),
        }[name]
        m = np.array(mcp) * PALM
        d = np.array(direction)
        d = d / np.linalg.norm(d)
        t = np.array([-d[1], d[0]])
        l1, l2, l3 = (v * PALM for v in lengths)
        local[mcp_i] = m
        if states[name] == "extended":
            pip = m + d * l1
            dip = pip + d * l2
            tip = dip + d * l3
        else:
            pip = m + d * (0.30 * PALM)
            dip = pip - d * (0.02 * PALM) + t * (0.08 * PALM)
            tip = pip - d * (0.18 * PALM) + t * (0.04 * PALM)
        local[pip_i] = pip
        local[dip_i] = dip
        local[tip_i] = tip

    # Thumb chain (points 1..4).
    if thumb == "extended_up":
        local[1] = np.array([-0.38, -0.22]) * PALM
        local[2] = np.array([-0.55, -0.34]) * PALM
        local[3] = np.array([-0.63, -0.70]) * PALM
        local[4] = np.array([-0.65, -1.06]) * PALM
    elif thumb == "extended_side":
        local[1] = np.array([-0.38, -0.22]) * PALM
        local[2] = np.array([-0.58, -0.38]) * PALM
        local[3] = np.array([-0.86, -0.48]) * PALM
        local[4] = np.array([-1.10, -0.55]) * PALM
    else:  # folded across the palm
        local[1] = np.array([-0.38, -0.22]) * PALM
        local[2] = np.array([-0.52, -0.40]) * PALM
        local[3] = np.array([-0.40, -0.58]) * PALM
        local[4] = np.array([-0.18, -0.52]) * PALM

    rotated = _rotate(local, palm_angle)
    rotated[:, 0] += wrist[0]
    rotated[:, 1] += wrist[1]
    return _to_hand(rotated, handedness)


def make_rock_hand(
    wrist: tuple[float, float] = (0.85, 0.72), *, handedness: str = "Right", two_handed: bool = False
) -> list[Hand]:
    hand = make_hand(
        wrist,
        fingers={"index": "extended", "middle": "folded", "ring": "folded", "pinky": "extended"},
        thumb="folded",
        handedness=handedness,
    )
    if not two_handed:
        return [hand]
    other = make_hand(
        (wrist[0] + 0.38, wrist[1]),
        fingers={"index": "extended", "middle": "folded", "ring": "folded", "pinky": "extended"},
        thumb="folded",
        handedness="Left",
    )
    return [hand, other]


def make_thumbs_down_hands(
    center: tuple[float, float] = (0.89, 0.25), separation: float = 0.42
) -> list[Hand]:
    kwargs = dict(
        palm_angle=math.pi,
        fingers={
            "index": "folded",
            "middle": "folded",
            "ring": "folded",
            "pinky": "folded",
        },
        thumb="extended_up",
    )
    left = make_hand((center[0] - separation / 2, center[1]), handedness="Right", **kwargs)
    right = make_hand((center[0] + separation / 2, center[1]), handedness="Left", **kwargs)
    return [left, right]


def make_heart_hands(
    center: tuple[float, float] = (0.888, 0.34),
    gap: float = 0.10,
    *,
    all_fingers: bool = False,
) -> list[Hand]:
    """Two hands whose index tips and thumb tips meet to form a heart.

    By default the outer fingers are folded into the palm (valid heart).
    With ``all_fingers=True`` the middle, ring and pinky are raised like the
    index; this builder is only for testing hearts that must be rejected.
    """
    cx, cy = center
    p = PALM
    hands: list[Hand] = []
    for sign, handedness in ((-1.0, "Right"), (1.0, "Left")):
        pts = np.zeros((21, 2), dtype=np.float64)

        def at(x: float, y: float) -> np.ndarray:
            return np.array([cx + sign * x * p, cy + y * p], dtype=np.float64)

        if all_fingers:
            pts[0] = at(-1.05, 1.05)
            # Index finger reaching the top centre point.
            pts[5] = at(-0.30, 0.10)
            pts[6] = at(-0.24, -0.28)
            pts[7] = at(-0.14, -0.44)
            pts[8] = np.array([cx - sign * gap * 0.5 * p, cy - 0.54 * p])

            # Thumb extending inward to the bottom meeting point.
            pts[1] = at(-0.66, 0.74)
            pts[2] = at(-0.53, 0.91)
            pts[3] = at(-0.22, 0.95)
            pts[4] = np.array([cx - sign * gap * 0.5 * p, cy + 0.80 * p])

            # Middle, ring and pinky stay straight, fanning around the top
            # like the index instead of curling into the palm.
            for indices, chain in (
                (
                    (9, 10, 11, 12),
                    ((-0.45, 0.13), (-0.38, -0.25), (-0.29, -0.46), (-0.22, -0.59)),
                ),
                (
                    (13, 14, 15, 16),
                    ((-0.60, 0.20), (-0.56, -0.14), (-0.48, -0.34), (-0.41, -0.49)),
                ),
                (
                    (17, 18, 19, 20),
                    ((-0.75, 0.30), (-0.72, 0.01), (-0.65, -0.17), (-0.58, -0.32)),
                ),
            ):
                for index, (x, y) in zip(indices, chain):
                    pts[index] = at(x, y)

            hands.append(_to_hand(pts, handedness))
            continue

        # Wrist, palm, and the folded outer fingers.
        wrist = at(-0.95, 1.15)
        pts[0] = wrist
        palm_dir = at(-0.20, -0.98) - wrist
        palm_dir = palm_dir / np.linalg.norm(palm_dir)
        tangent = np.array([-palm_dir[1], palm_dir[0]]) * sign

        # Index finger arching up and inward to the top meeting point.
        pts[5] = at(-0.64, 0.06)
        pts[6] = at(-0.50, -0.20)
        pts[7] = at(-0.24, -0.43)
        pts[8] = np.array([cx - sign * gap * 0.5 * p, cy - 0.54 * p])

        # Thumb extending inward to the bottom meeting point.
        pts[1] = at(-0.66, 0.82)
        pts[2] = at(-0.55, 0.92)
        pts[3] = at(-0.30, 0.95)
        pts[4] = np.array([cx - sign * gap * 0.5 * p, cy + 0.80 * p])

        # Middle, ring and pinky curled out of the way.
        for mcp_i, (mcp_x, mcp_y), out_scale in (
            (9, (-0.44, 0.20), 0.34),
            (13, (-0.22, 0.36), 0.31),
            (17, (-0.02, 0.52), 0.25),
        ):
            mcp = at(mcp_x, mcp_y)
            pts[mcp_i] = mcp
            pts[mcp_i + 1] = mcp + palm_dir * (out_scale * p)
            pts[mcp_i + 2] = pts[mcp_i + 1] - palm_dir * (0.03 * p) + tangent * (0.07 * p)
            pts[mcp_i + 3] = pts[mcp_i + 1] - palm_dir * (0.18 * p) + tangent * (0.05 * p)

        hands.append(_to_hand(pts, handedness))
    return hands


def make_open_hands(center: tuple[float, float] = (0.888, 0.40)) -> list[Hand]:
    left = make_hand((center[0] - 0.2, center[1] + 0.3), handedness="Right")
    right = make_hand((center[0] + 0.2, center[1] + 0.3), handedness="Left")
    return [left, right]

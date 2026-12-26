"""Gesture classification and temporal stabilisation tests (no webcam)."""

from __future__ import annotations

import unittest

from config import GestureConfig
from detection.gesture_recognition import (
    GestureDetection,
    GestureRecognizer,
    GestureStabilizer,
    GestureType,
)
from tests.synthetic_hands import (
    make_heart_hands,
    make_open_hands,
    make_rock_hand,
    make_thumbs_down_hands,
)


def _detection(gesture: GestureType, confidence: float = 0.9) -> GestureDetection:
    return GestureDetection(
        gesture=gesture,
        confidence=confidence,
        hand_count=2 if gesture != GestureType.NONE else 0,
        hand_centers=((0.4, 0.5), (0.6, 0.5)),
    )


class GestureRecognizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.recognizer = GestureRecognizer(GestureConfig())

    def test_rain_double_thumbs_down(self) -> None:
        result = self.recognizer.recognize(make_thumbs_down_hands(), (720, 1280))
        self.assertEqual(result.gesture, GestureType.RAIN)
        self.assertGreaterEqual(result.confidence, 0.9)
        self.assertEqual(result.hand_count, 2)
        self.assertEqual(len(result.hand_centers), 2)
        for x, y in result.hand_centers:
            self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)

    def test_love_two_hand_heart(self) -> None:
        for hands in (make_heart_hands(), make_heart_hands(all_fingers=True)):
            result = self.recognizer.recognize(hands, (720, 1280))
            self.assertEqual(result.gesture, GestureType.LOVE)
            self.assertGreaterEqual(result.confidence, 0.9)
            self.assertEqual(result.hand_count, 2)

    def test_love_accepts_all_fingers_extended_like_index(self) -> None:
        hands = make_heart_hands(all_fingers=True)
        result = self.recognizer.recognize(hands, (720, 1280))
        self.assertEqual(result.gesture, GestureType.LOVE)
        for analysis in result.analyses:
            for name in ("middle", "ring", "pinky"):
                finger = analysis.fingers[name]
                self.assertTrue(finger.extended, msg=name)
                self.assertLess(finger.pip_angle, 180.0)  # straight, not hyperextended
                self.assertGreaterEqual(finger.reach, 1.04)

    def test_love_rejects_half_open_and_mixed_heart_styles(self) -> None:
        full = make_heart_hands(all_fingers=True)
        classic = make_heart_hands()
        cases = (
            full[:1],
            classic[:1],
            [classic[0], full[1]],
            [full[0], classic[1]],
        )
        for hands in cases:
            result = self.recognizer.recognize(hands, (720, 1280))
            self.assertEqual(result.gesture, GestureType.NONE, msg=f"hands={len(hands)}")

    def test_disco_single_and_double_rock(self) -> None:
        one = self.recognizer.recognize(make_rock_hand(), (720, 1280))
        self.assertEqual(one.gesture, GestureType.DISCO)
        self.assertGreaterEqual(one.confidence, 0.9)
        self.assertEqual(one.hand_count, 1)

        two = self.recognizer.recognize(make_rock_hand(two_handed=True), (720, 1280))
        self.assertEqual(two.gesture, GestureType.DISCO)
        self.assertEqual(two.hand_count, 2)

    def test_open_hands_are_not_a_gesture(self) -> None:
        result = self.recognizer.recognize(make_open_hands(), (720, 1280))
        self.assertEqual(result.gesture, GestureType.NONE)
        self.assertEqual(result.confidence, 0.0)
        self.assertEqual(result.hand_count, 2)

    def test_negative_partial_gestures_do_not_trigger(self) -> None:
        # Half a heart, a single thumbs-down or an empty frame must not fire.
        half_heart = make_heart_hands()[:1]
        single_thumbs_down = make_thumbs_down_hands()[:1]
        empty = []
        for hands in (half_heart, single_thumbs_down, empty):
            result = self.recognizer.recognize(hands, (720, 1280))
            self.assertEqual(result.gesture, GestureType.NONE, msg=f"hands={len(hands)}")

    def test_aspect_ratio_and_shape_variants(self) -> None:
        # Both (h, w) and (h, w, 3) frame shapes are accepted.
        hands = make_thumbs_down_hands()
        a = self.recognizer.recognize(hands, (720, 1280))
        b = self.recognizer.recognize(hands, (720, 1280, 3))
        self.assertEqual(a.gesture, GestureType.RAIN)
        self.assertEqual(b.gesture, GestureType.RAIN)


class GestureStabilizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GestureConfig()
        self.stab = GestureStabilizer(self.cfg)

    def test_confirm_requires_frames_and_time(self) -> None:
        t = 100.0
        # Frames arrive quickly at first: five frames in 0.04 s is not enough.
        for _ in range(self.cfg.confirm_frames - 1):
            out = self.stab.update(_detection(GestureType.RAIN), t)
            self.assertEqual(out.gesture, GestureType.NONE)
            self.assertEqual(out.candidate, GestureType.RAIN)
            t += 0.01
        self.assertGreater(out.progress, 0.0)

        # Sixth frame completes the frame count, but elapsed time is only 0.05 s.
        out = self.stab.update(_detection(GestureType.RAIN), t)
        self.assertEqual(out.gesture, GestureType.NONE)
        self.assertEqual(out.candidate, GestureType.RAIN)

        # Once both frames and confirm_seconds have elapsed it activates.
        out = self.stab.update(_detection(GestureType.RAIN), 100.0 + self.cfg.confirm_seconds + 0.005)
        self.assertEqual(out.gesture, GestureType.RAIN)
        self.assertTrue(out.changed)
        self.assertAlmostEqual(out.progress, 1.0)

        # Holding the same gesture keeps it active (no flicker).
        out = self.stab.update(_detection(GestureType.RAIN), 100.3)
        self.assertEqual(out.gesture, GestureType.RAIN)
        self.assertFalse(out.changed)

    def test_release_hysteresis_and_cooldown(self) -> None:
        t = 10.0
        for _ in range(self.cfg.confirm_frames + 1):
            self.stab.update(_detection(GestureType.LOVE), t)
            t += 0.03
        self.assertEqual(self.stab.active, GestureType.LOVE)
        active_time = t - 0.03

        # Misses are brief at first: effects must survive until both the
        # release frame count and release time are satisfied.
        first_miss = None
        misses = 0
        released_at = None
        while misses < 12:
            t += 0.03
            if first_miss is None:
                first_miss = t
            misses += 1
            out = self.stab.update(_detection(GestureType.NONE), t)
            if out.gesture == GestureType.NONE:
                released_at = t
                self.assertTrue(out.changed)
                break
            if misses < self.cfg.release_frames:
                self.assertEqual(out.gesture, GestureType.LOVE)
        self.assertIsNotNone(released_at)
        assert released_at is not None and first_miss is not None
        self.assertGreaterEqual(misses, self.cfg.release_frames)
        self.assertGreaterEqual(released_at - first_miss, self.cfg.release_seconds)
        release_time = released_at

        # Immediately re-forming must respect the post-release cooldown.
        reacquired_at = None
        for _ in range(25):
            t += 0.03
            out = self.stab.update(_detection(GestureType.LOVE), t)
            if out.gesture == GestureType.LOVE:
                reacquired_at = t
                break
            self.assertGreaterEqual(t, release_time)
        self.assertIsNotNone(reacquired_at)
        assert reacquired_at is not None
        self.assertGreaterEqual(reacquired_at, release_time + self.cfg.cooldown_seconds)
        self.assertGreater(reacquired_at, active_time)

    def test_switch_between_active_gestures_is_debounced(self) -> None:
        t = 50.0
        while self.stab.active != GestureType.RAIN:
            self.stab.update(_detection(GestureType.RAIN), t)
            t += 0.03
        active_since = t - 0.03

        switched_at = None
        for _ in range(30):
            t += 0.03
            out = self.stab.update(_detection(GestureType.DISCO), t)
            if out.gesture == GestureType.DISCO:
                switched_at = t
                self.assertTrue(out.changed)
                break
        self.assertIsNotNone(switched_at)
        assert switched_at is not None
        self.assertGreaterEqual(switched_at, active_since + self.cfg.min_hold_seconds)
        self.assertGreaterEqual(switched_at, active_since + self.cfg.cooldown_seconds)

        out = self.stab.update(_detection(GestureType.DISCO), t + 0.03)
        self.assertEqual(out.gesture, GestureType.DISCO)
        self.assertFalse(out.changed)

    def test_single_stray_frame_never_activates(self) -> None:
        out = self.stab.update(_detection(GestureType.DISCO), 1.0)
        self.assertEqual(out.gesture, GestureType.NONE)
        out = self.stab.update(_detection(GestureType.NONE), 1.03)
        self.assertEqual(out.gesture, GestureType.NONE)
        self.assertEqual(out.candidate, GestureType.NONE)
        self.assertEqual(out.progress, 0.0)

    def test_reset_clears_all_state(self) -> None:
        t = 5.0
        for _ in range(10):
            self.stab.update(_detection(GestureType.RAIN), t)
            t += 0.03
        self.assertEqual(self.stab.active, GestureType.RAIN)
        self.stab.reset()
        out = self.stab.update(_detection(GestureType.NONE), t)
        self.assertEqual(out.gesture, GestureType.NONE)
        self.assertEqual(out.candidate, GestureType.NONE)
        self.assertFalse(out.changed)


if __name__ == "__main__":
    unittest.main()

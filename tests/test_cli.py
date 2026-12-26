"""Tests for the command-line interface and startup/error reporting in main.py."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from config import AppConfig, AudioConfig, CameraConfig, SCREENSHOTS_DIR
from main import build_config, build_parser, main, parse_args, startup_message

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_error(argv: list[str]) -> str:
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        with unittest.TestCase().assertRaises(SystemExit) as ctx:
            parse_args(argv)
    if ctx.exception.code != 2:
        raise AssertionError(f"expected argparse exit code 2, got {ctx.exception.code}")
    return stderr.getvalue()


class CliParsingTests(unittest.TestCase):
    def test_defaults_match_app_config(self) -> None:
        config = build_config(parse_args([]))
        base = AppConfig()
        self.assertEqual(config.camera, base.camera)
        self.assertEqual(config.tracker, base.tracker)
        self.assertEqual(config.audio, base.audio)
        self.assertEqual(config.ui, base.ui)
        self.assertEqual(config.gesture, base.gesture)
        self.assertEqual(config.effects, base.effects)
        self.assertFalse(config.demo)
        self.assertTrue(config.show_skeleton)  # skeleton is visible by default
        self.assertFalse(config.fullscreen)
        self.assertFalse(config.audio_enabled)  # sound is off by default
        self.assertFalse(config.audio.enabled)
        self.assertFalse(config.ui.show_hud)  # clean feed: no top panels or dock

    def test_all_flags_are_merged(self) -> None:
        args = parse_args(
            [
                "--camera", "2",
                "--width", "1600",
                "--height", "900",
                "--fps", "30",
                "--max-detect-width", "480",
                "--no-mirror",
                "--fullscreen",
                "--hud",
                "--no-skeleton",
                "--audio",
                "--volume", "0.25",
            ]
        )
        config = build_config(args)
        self.assertEqual(config.camera.index, 2)
        self.assertEqual(config.camera.width, 1600)
        self.assertEqual(config.camera.height, 900)
        self.assertEqual(config.camera.fps, 30)
        self.assertFalse(config.camera.mirror)
        self.assertEqual(config.tracker.max_input_width, 480)
        self.assertTrue(config.fullscreen)
        self.assertTrue(config.ui.show_hud)
        self.assertFalse(config.show_skeleton)
        self.assertTrue(config.audio.enabled)
        self.assertTrue(config.audio_enabled)
        self.assertAlmostEqual(config.audio.volume, 0.25)
        # Unrelated settings are carried over untouched.
        self.assertEqual(config.effects, AppConfig().effects)
        self.assertEqual(config.gesture, AppConfig().gesture)

    def test_build_config_honours_base_and_mirror_is_only_disabled(self) -> None:
        base = replace(
            AppConfig(),
            camera=replace(CameraConfig(), index=3, width=800, height=600, fps=24, mirror=False),
            tracker=replace(AppConfig().tracker, max_input_width=320),
            audio=replace(AudioConfig(), enabled=True, volume=0.7),
            audio_enabled=True,
            ui=replace(AppConfig().ui, show_hud=True),
            fullscreen=True,
            show_skeleton=True,
        )
        parser = build_parser()
        # Parser defaults are derived from the supplied base only when passed.
        defaults = parser.parse_args([])
        self.assertEqual(defaults.camera, 0)  # no base passed -> AppConfig defaults
        base_parser = build_parser(base)
        args = base_parser.parse_args(["--volume", "0.1"])
        config = build_config(args, base)
        self.assertEqual(config.camera.index, 3)
        self.assertEqual((config.camera.width, config.camera.height, config.camera.fps), (800, 600, 24))
        self.assertFalse(config.camera.mirror)  # base mirror=False stays False
        self.assertEqual(config.tracker.max_input_width, 320)
        self.assertTrue(config.audio.enabled)  # base enabled is preserved
        self.assertTrue(config.audio_enabled)
        self.assertAlmostEqual(config.audio.volume, 0.1)
        self.assertTrue(config.fullscreen)
        self.assertTrue(config.show_skeleton)
        self.assertTrue(config.ui.show_hud)  # base HUD setting is preserved

        # A mirroring base becomes non-mirrored when --no-mirror is given.
        mirror_base = replace(base, camera=replace(base.camera, mirror=True))
        config2 = build_config(
            build_parser(mirror_base).parse_args(["--no-mirror"]), mirror_base
        )
        self.assertFalse(config2.camera.mirror)

        # --audio and --hud turn optional features on from the clean defaults.
        default_base = AppConfig()
        config3 = build_config(
            build_parser(default_base).parse_args(["--audio", "--hud"]), default_base
        )
        self.assertTrue(config3.audio.enabled)
        self.assertTrue(config3.audio_enabled)
        self.assertTrue(config3.ui.show_hud)
        # --no-skeleton hides the skeleton that is on by default.
        config4 = build_config(
            build_parser(default_base).parse_args(["--no-skeleton"]), default_base
        )
        self.assertFalse(config4.show_skeleton)

    def test_boundary_values_are_accepted(self) -> None:
        args = parse_args(
            [
                "--camera", "0", "--width", "160", "--height", "120", "--fps", "5",
                "--max-detect-width", "160", "--volume", "0",
            ]
        )
        config = build_config(args)
        self.assertEqual((config.camera.width, config.camera.height, config.camera.fps), (160, 120, 5))
        self.assertEqual(config.tracker.max_input_width, 160)
        self.assertEqual(config.audio.volume, 0.0)

        args = parse_args(
            [
                "--camera", "99", "--width", "7680", "--height", "4320", "--fps", "120",
                "--max-detect-width", "1920", "--volume", "1.0",
            ]
        )
        config = build_config(args)
        self.assertEqual(config.camera.index, 99)
        self.assertEqual(config.tracker.max_input_width, 1920)
        self.assertEqual(config.audio.volume, 1.0)

    def test_invalid_values_are_rejected_with_clear_messages(self) -> None:
        cases = [
            (["--camera", "-1"], "camera must be between 0 and 99"),
            (["--camera", "100"], "camera must be between 0 and 99"),
            (["--camera", "abc"], "camera must be a whole number"),
            (["--width", "100"], "width must be between 160 and 7680"),
            (["--height", "5000"], "height must be between 120 and 4320"),
            (["--fps", "1"], "fps must be between 5 and 120"),
            (["--fps", "12.5"], "fps must be a whole number"),
            (["--max-detect-width", "10"], "max-detect-width must be between 160 and 1920"),
            (["--volume", "-0.1"], "volume must be between 0 and 1"),
            (["--volume", "1.01"], "volume must be between 0 and 1"),
            (["--volume", "loud"], "volume must be a number between 0 and 1"),
            (["--unknown-flag"], "unrecognized arguments"),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                self.assertIn(expected, _parse_error(argv))

    def test_help_lists_options_and_controls(self) -> None:
        help_text = build_parser().format_help()
        for option in (
            "--camera", "--width", "--height", "--fps", "--max-detect-width",
            "--no-mirror", "--fullscreen", "--hud", "--no-skeleton", "--audio", "--volume",
        ):
            self.assertIn(option, help_text)
        self.assertIn("RAIN", help_text)
        self.assertIn("LOVE", help_text)
        self.assertIn("DISCO", help_text)
        self.assertIn("Q / Esc", help_text)
        self.assertTrue(all(ord(ch) < 128 for ch in help_text))

    def test_help_runs_as_a_lightweight_subprocess(self) -> None:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "main.py", "--help"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Gesture FX", result.stdout)
        self.assertIn("--audio", result.stdout)
        self.assertIn("--hud", result.stdout)
        self.assertIn("--no-skeleton", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


class StartupAndEntryTests(unittest.TestCase):
    def test_startup_message_is_ascii_and_informative(self) -> None:
        config = AppConfig()
        text = startup_message(config)
        self.assertTrue(all(ord(ch) < 128 for ch in text), "startup output must be console-safe")
        self.assertIn("Gesture FX is starting", text)
        self.assertIn("Camera 0: requested 1280x720 @ 60 fps, mirror on", text)
        self.assertIn("both thumbs down = RAIN", text)
        self.assertIn("two-hand heart = LOVE", text)
        self.assertIn("rock/horns = DISCO", text)
        self.assertIn(str(SCREENSHOTS_DIR), text)
        self.assertIn("--camera 1", text)
        self.assertIn("Skeleton: on", text)
        self.assertIn("Audio: off (start with --audio", text)
        self.assertIn("HUD: hidden", text)

        enabled = startup_message(build_config(parse_args(["--audio", "--hud"])))
        self.assertNotIn("Audio: off", enabled)
        self.assertNotIn("HUD: hidden", enabled)
        self.assertTrue(all(ord(ch) < 128 for ch in enabled))

    def test_main_constructs_app_with_merged_config_and_returns_code(self) -> None:
        fake_app = mock.MagicMock()
        fake_app.run.return_value = 7
        stdout = io.StringIO()
        with mock.patch("app.GestureFXApp", return_value=fake_app) as cls, contextlib.redirect_stdout(stdout):
            code = main(["--camera", "1", "--width", "800", "--height", "600", "--audio", "--fps", "30"])
        self.assertEqual(code, 7)
        cls.assert_called_once()
        config = cls.call_args.args[0]
        self.assertEqual(config.camera.index, 1)
        self.assertEqual((config.camera.width, config.camera.height, config.camera.fps), (800, 600, 30))
        self.assertTrue(config.audio.enabled)
        self.assertFalse(config.ui.show_hud)
        self.assertTrue(config.show_skeleton)
        fake_app.run.assert_called_once_with()
        self.assertIn("Gesture FX is starting", stdout.getvalue())

    def test_main_handles_keyboard_interrupt_cleanly(self) -> None:
        fake_app = mock.MagicMock()
        fake_app.run.side_effect = KeyboardInterrupt
        stdout = io.StringIO()
        with mock.patch("app.GestureFXApp", return_value=fake_app), contextlib.redirect_stdout(stdout):
            code = main([])
        self.assertEqual(code, 0)
        self.assertIn("Gesture FX closed.", stdout.getvalue())

    def test_main_reports_startup_exceptions_and_gui_hint(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch("app.GestureFXApp", side_effect=RuntimeError("The function is not implemented. Rebuild the library")), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main([])
        self.assertEqual(code, 1)
        err = stderr.getvalue()
        self.assertIn("Gesture FX could not start or stopped unexpectedly", err)
        self.assertIn("not implemented", err)
        self.assertIn("pip install --force-reinstall opencv-python", err)
        self.assertNotIn("Traceback (most recent call last)", err)

        # Generic errors do not show the GUI hint; debug mode includes a traceback.
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch("app.GestureFXApp", side_effect=RuntimeError("generic failure")), \
                mock.patch.dict(os.environ, {"GESTURE_FX_DEBUG": "1"}, clear=False), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main([])
        self.assertEqual(code, 1)
        err = stderr.getvalue()
        self.assertIn("generic failure", err)
        self.assertNotIn("force-reinstall", err)
        self.assertIn("Traceback (most recent call last)", err)

    def test_main_with_empty_message_uses_class_name(self) -> None:
        stderr = io.StringIO()
        with mock.patch("app.GestureFXApp", side_effect=RuntimeError()), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            code = main(["--audio"])
        self.assertEqual(code, 1)
        self.assertIn("RuntimeError", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Gesture FX - real-time gesture-controlled visual effects.

Usage:
    pip install -r requirements.txt
    python main.py

Show both thumbs down for a thunderstorm, form a heart with both hands for a
pink love overlay, or throw a rock/horns sign for a disco party.  The app uses
the default webcam, mirrors it, tracks up to two hands with MediaPipe and
renders at the display refresh rate.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import replace
from typing import Optional, Sequence

from config import AppConfig, SCREENSHOTS_DIR


# --------------------------------------------------------------------------- CLI
def _bounded_int(name: str, low: int, high: int):
    def parse(value: str) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(f"{name} must be a whole number")
        if not (low <= number <= high):
            raise argparse.ArgumentTypeError(f"{name} must be between {low} and {high}")
        return number

    return parse


def _volume(value: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("volume must be a number between 0 and 1")
    if not (0.0 <= number <= 1.0):
        raise argparse.ArgumentTypeError("volume must be between 0 and 1")
    return number


def build_parser(base: Optional[AppConfig] = None) -> argparse.ArgumentParser:
    base = base or AppConfig()
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            "Gesture FX - real-time TikTok-style hand-gesture effects: "
            "thumbs-down rainstorm, two-hand heart, and rock-sign disco."
        ),
        epilog=(
            "Gestures:\n"
            "  RAIN   both hands make a thumbs-down fist\n"
            "  LOVE   both hands form a heart (index + thumbs, all fingers straight\n"
            "         like the index, or outer fingers folded)\n"
            "  DISCO  rock / horns sign with one or both hands\n"
            "\n"
            "In-app controls:\n"
            "  C / Space / HUD Pause Cam      pause or resume the camera\n"
            "  K                              toggle the hand skeleton overlay\n"
            "  M                              mute or unmute disco music (with --audio)\n"
            "  + / - or mouse wheel           change music volume\n"
            "  S                              save a clean snapshot to screenshots/\n"
            "  F                              toggle fullscreen\n"
            "  R                              retry camera / hand tracking after an error\n"
            "  Q / Esc / HUD Exit             quit\n"
            "\n"
            "The hand skeleton is shown by default; sound and the HUD menus are off.\n"
            "Run python main.py --camera 1 if your webcam is not device 0."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--camera",
        type=_bounded_int("camera", 0, 99),
        default=base.camera.index,
        metavar="N",
        help=f"camera device index (default: {base.camera.index})",
    )
    parser.add_argument(
        "--width",
        type=_bounded_int("width", 160, 7680),
        default=base.camera.width,
        metavar="PX",
        help=f"requested capture width (default: {base.camera.width})",
    )
    parser.add_argument(
        "--height",
        type=_bounded_int("height", 120, 4320),
        default=base.camera.height,
        metavar="PX",
        help=f"requested capture height (default: {base.camera.height})",
    )
    parser.add_argument(
        "--fps",
        type=_bounded_int("fps", 5, 120),
        default=base.camera.fps,
        metavar="N",
        help=f"requested camera frame rate (default: {base.camera.fps})",
    )
    parser.add_argument(
        "--max-detect-width",
        type=_bounded_int("max-detect-width", 160, 1920),
        default=base.tracker.max_input_width,
        metavar="PX",
        help=(
            "downscale frames wider than this before MediaPipe inference; "
            f"lower is faster (default: {base.tracker.max_input_width})"
        ),
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not mirror the camera preview (handedness detection adapts)",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="start in fullscreen mode",
    )
    parser.add_argument(
        "--hud",
        action="store_true",
        default=base.ui.show_hud,
        help="show the top status/badges and the bottom menu dock (hidden by default)",
    )
    parser.add_argument(
        "--no-skeleton",
        action="store_true",
        help="hide the 21-point hand skeleton overlay (shown by default)",
    )
    parser.add_argument(
        "--audio",
        action="store_true",
        default=base.audio.enabled,
        help="enable disco music, sound keys and volume controls (off by default)",
    )
    parser.add_argument(
        "--volume",
        type=_volume,
        default=base.audio.volume,
        metavar="0..1",
        help=f"initial disco music volume when --audio is used (default: {base.audio.volume:.2f})",
    )
    return parser


def build_config(args: argparse.Namespace, base: Optional[AppConfig] = None) -> AppConfig:
    """Merge parsed command-line arguments into a frozen ``AppConfig``."""
    base = base or AppConfig()
    camera = replace(
        base.camera,
        index=int(args.camera),
        width=int(args.width),
        height=int(args.height),
        fps=int(args.fps),
        mirror=bool(base.camera.mirror and not args.no_mirror),
    )
    tracker = replace(base.tracker, max_input_width=int(args.max_detect_width))
    audio_enabled = bool(base.audio.enabled or args.audio)
    audio = replace(
        base.audio,
        enabled=audio_enabled,
        volume=float(args.volume),
    )
    ui = replace(base.ui, show_hud=bool(base.ui.show_hud or args.hud))
    return replace(
        base,
        camera=camera,
        tracker=tracker,
        audio=audio,
        ui=ui,
        audio_enabled=audio_enabled,
        fullscreen=bool(base.fullscreen or args.fullscreen),
        show_skeleton=bool(base.show_skeleton and not args.no_skeleton),
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def startup_message(config: AppConfig) -> str:
    """ASCII-only startup summary (Windows consoles often cannot print emoji)."""
    lines = [
        "Gesture FX is starting...",
        (
            f"  Camera {config.camera.index}: requested {config.camera.width}x"
            f"{config.camera.height} @ {config.camera.fps} fps, "
            f"mirror {'on' if config.camera.mirror else 'off'}"
        ),
        "  Gestures: both thumbs down = RAIN | two-hand heart = LOVE | rock/horns = DISCO",
        "  Skeleton: on | HUD menus: hidden | Sound: off by default",
        "  Keys: C pause | K skeleton | S snapshot | F fullscreen | R retry | Q quit",
        f"  Snapshots: {SCREENSHOTS_DIR}",
    ]
    if not config.audio.enabled:
        lines.append("  Audio: off (start with --audio to enable music and sound keys)")
    if not config.ui.show_hud:
        lines.append("  HUD: hidden (start with --hud to show the top panels and bottom menu)")
    lines.append("  Tip: if there is no picture, try another camera with --camera 1.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- entry
def _configure_console() -> None:
    """Avoid UnicodeEncodeError from unusual paths on legacy Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_console()
    args = parse_args(argv)
    config = build_config(args)
    print(startup_message(config), flush=True)

    try:
        # Imported after argument parsing so --help stays lightweight.
        from app import GestureFXApp

        app = GestureFXApp(config)
        return int(app.run())
    except KeyboardInterrupt:
        print("\nGesture FX closed.", flush=True)
        return 0
    except Exception as exc:
        message = str(exc).strip() or exc.__class__.__name__
        print(f"\nGesture FX could not start or stopped unexpectedly:\n  {message}", file=sys.stderr)
        lowered = message.lower()
        if "not implemented" in lowered or "gui" in lowered or "highgui" in lowered or "display" in lowered:
            print(
                "  Hint: a desktop session and an OpenCV build with GUI support are "
                "required. Try 'pip install --force-reinstall opencv-python'.",
                file=sys.stderr,
            )
        if os.environ.get("GESTURE_FX_DEBUG"):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

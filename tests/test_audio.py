"""Tests for the procedural disco soundtrack and optional audio player.

No physical sound device is required: the player tests use a small in-memory
pygame stand-in so playback state, mute and volume logic stay fully covered.
"""

from __future__ import annotations

import sys
import tempfile
import time
import types
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from audio.music_player import (
    DiscoMusicPlayer,
    ensure_loop_file,
    synthesize_disco_loop,
)
from config import AudioConfig


class _FakeChannel:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.volume = 1.0

    def set_volume(self, value: float) -> None:
        self.volume = float(value)
        self.events.append(("volume", self.volume))

    def fadeout(self, ms: int) -> None:
        self.events.append(("fadeout", int(ms)))

    def stop(self) -> None:
        self.events.append(("stop",))

    def play(self, sound, loops: int = 0, fade_ms: int = 0):
        self.events.append(("play", loops, fade_ms))
        return self


class _FakeSound:
    def __init__(self, path: str) -> None:
        self.path = path
        self.volume = 1.0
        self.channel = _FakeChannel()
        self.stopped = False

    def set_volume(self, value: float) -> None:
        self.volume = float(value)

    def play(self, loops: int = 0, fade_ms: int = 0):
        self.channel.events.append(("play", loops, fade_ms))
        return self.channel

    def stop(self) -> None:
        self.stopped = True


class _FakeMixer:
    def __init__(self) -> None:
        self.initialised = False
        self.quit_called = False
        self.init_kwargs: dict = {}

    def get_init(self):
        return (44100, -16, 2) if self.initialised else None

    def init(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.initialised = True

    def quit(self) -> None:
        self.quit_called = True
        self.initialised = False

    def Sound(self, path: str) -> _FakeSound:
        return _FakeSound(path)

    def find_channel(self, force: bool = False):
        return None


def _fake_pygame() -> types.ModuleType:
    module = types.ModuleType("pygame")
    module.mixer = _FakeMixer()  # type: ignore[attr-defined]
    module.Sound = module.mixer.Sound  # type: ignore[attr-defined]
    return module


class LoopSynthesisTests(unittest.TestCase):
    def test_synthesize_writes_valid_stereo_wav(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            path = root / "nested" / "loop.wav"
            cfg = AudioConfig(bpm=150.0, sample_rate=16000, bars=1)
            result = synthesize_disco_loop(
                path, bpm=cfg.bpm, bars=cfg.bars, sample_rate=cfg.sample_rate
            )
            self.assertEqual(result, path)
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix(".wav.tmp").exists())

            with wave.open(str(path), "rb") as wav:
                self.assertEqual(wav.getnchannels(), 2)
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertEqual(wav.getframerate(), 16000)
                frames = wav.getnframes()
                # Four beats per bar at 150 BPM = 1.6 seconds.
                self.assertEqual(frames, int(round(1.6 * 16000)))
                data = np.frombuffer(wav.readframes(frames), dtype="<i2")
            pcm = data.reshape(-1, 2).astype(np.float32) / 32768.0
            self.assertGreater(float(np.sqrt(np.mean(pcm**2))), 0.03)
            self.assertLessEqual(float(np.max(np.abs(pcm))), 1.0)
            self.assertGreater(float(np.max(np.abs(pcm))), 0.4)
            # Stereo image should have real width, not a duplicated mono signal.
            self.assertGreater(float(np.mean(np.abs(pcm[:, 0] - pcm[:, 1]))), 0.002)
            # Seamless loop: no huge sample jump at the wrap point.
            seam = float(np.max(np.abs(pcm[0] - pcm[-1])))
            typical = float(np.percentile(np.abs(np.diff(pcm, axis=0)), 99.9))
            self.assertLess(seam, max(0.25, typical * 1.5))

    def test_ensure_loop_file_generates_missing_or_tiny_file(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "loop.wav"
            cfg = AudioConfig(bpm=150.0, sample_rate=16000, bars=1)
            path.write_bytes(b"not a wave")
            result = ensure_loop_file(path, cfg)
            self.assertEqual(result, path)
            self.assertGreater(path.stat().st_size, 60_000)
            first = path.read_bytes()

            # A valid, large-enough file is reused without regenerating.
            with mock.patch(
                "audio.music_player.synthesize_disco_loop",
                side_effect=AssertionError("should not regenerate"),
            ):
                again = ensure_loop_file(path, cfg)
            self.assertEqual(again, path)
            self.assertEqual(path.read_bytes(), first)


class PlayerControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "loop.wav"
        self.path.write_bytes(b"\0" * 70_000)
        self.config = AudioConfig(enabled=True, volume=0.5, sample_rate=16000, bars=1)
        self.fake_pygame = _fake_pygame()
        patcher = mock.patch.dict(sys.modules, {"pygame": self.fake_pygame})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_disabled_player_is_inert(self) -> None:
        player = DiscoMusicPlayer(self.config, path=self.path, enabled=False)
        player.prepare_async()
        self.assertFalse(player.preparing)
        self.assertFalse(player.available)
        self.assertFalse(player.prepare(timeout=0.05))
        self.assertFalse(player.start())
        self.assertFalse(player.playing)
        self.assertEqual(player.status_label, "Sound Off")
        self.assertEqual(player.effective_volume, 0.0)
        # Mute/volume operations remain safe when audio is disabled.
        player.toggle_mute()
        player.set_volume(0.3)
        self.assertFalse(player.playing)
        self.assertFalse(self.fake_pygame.mixer.initialised)
        player.shutdown()

    def test_playback_mute_volume_and_shutdown(self) -> None:
        player = DiscoMusicPlayer(self.config, path=self.path)
        self.assertTrue(player.prepare(timeout=2.0))
        self.assertTrue(player.available)
        self.assertFalse(player.playing)  # nothing requested yet
        self.assertEqual(player.status_label, "Sound 50%")
        mixer = self.fake_pygame.mixer
        self.assertTrue(mixer.initialised)
        self.assertEqual(mixer.init_kwargs["frequency"], 16000)
        sound = player._sound
        assert sound is not None
        self.assertEqual(sound.path, str(self.path))

        player.set_active(True)
        self.assertTrue(player.playing)
        self.assertIn(("play", -1, 180), sound.channel.events)
        self.assertAlmostEqual(sound.channel.volume, 0.5)

        # Changing volume updates the live channel.
        self.assertAlmostEqual(player.set_volume(0.8), 0.8)
        self.assertAlmostEqual(sound.channel.volume, 0.8)
        self.assertEqual(player.status_label, "Sound 80%")

        # Mute stops the channel and reports it clearly.
        self.assertTrue(player.toggle_mute())
        self.assertFalse(player.playing)
        self.assertEqual(player.effective_volume, 0.0)
        self.assertEqual(player.status_label, "Muted")
        self.assertTrue(any(ev[0] == "fadeout" for ev in sound.channel.events))

        # Unmuting while DISCO is still active restarts playback.
        events_before = len(sound.channel.events)
        self.assertFalse(player.toggle_mute())
        self.assertTrue(player.playing)
        self.assertIn(("play", -1, 180), sound.channel.events[events_before:])
        self.assertEqual(sound.channel.events[-1], ("volume", 0.8))
        self.assertGreater(len(sound.channel.events), events_before)

        # Leaving DISCO stops playback; returning starts it again.
        player.set_active(False)
        self.assertFalse(player.playing)
        player.set_active(True)
        self.assertTrue(player.playing)

        # Volume 0 behaves like a mute and raising it resumes.
        player.set_volume(0.0)
        self.assertFalse(player.playing)
        player.set_volume(0.4)
        self.assertTrue(player.playing)

        player.shutdown()
        self.assertTrue(sound.stopped)
        self.assertTrue(mixer.quit_called)
        self.assertFalse(player.available)
        self.assertFalse(player.playing)
        self.assertEqual(player.status_label, "Sound Off")
        player.shutdown()  # idempotent

    def test_prepare_async_and_failure_are_non_fatal(self) -> None:
        class FailingPlayer(DiscoMusicPlayer):
            def _ensure_ready_locked(self) -> bool:
                self.reason = "audio device unavailable (no output device)"
                self.available = False
                return False

        player = FailingPlayer(self.config, path=self.path)
        player.prepare_async()
        deadline = time.monotonic() + 2.0
        while player.preparing and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(player.preparing)
        self.assertFalse(player.available)
        self.assertIn("no output device", player.reason or "")
        player.set_active(True)  # must not raise or retry forever
        self.assertFalse(player.playing)
        self.assertEqual(player.status_label, "Sound Off")
        player.shutdown()

    def test_unexpected_worker_exception_is_contained(self) -> None:
        class ExplodingPlayer(DiscoMusicPlayer):
            def _ensure_ready_locked(self) -> bool:
                raise RuntimeError("boom in audio init")

        player = ExplodingPlayer(self.config, path=self.path)
        player.prepare_async()
        deadline = time.monotonic() + 2.0
        while player.preparing and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(player.preparing)
        self.assertFalse(player.available)
        self.assertIn("boom in audio init", player.reason or "")
        player.shutdown()

    def test_missing_file_is_rebuilt_on_demand(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            missing = Path(raw) / "disco_loop.wav"
            cfg = replace(self.config, sample_rate=16000, bars=1)
            # prepare() is synchronous once the worker completes; give the
            # tiny one-bar synthesis time to finish.
            player = DiscoMusicPlayer(cfg, path=missing)
            self.assertTrue(player.prepare(timeout=4.0))
            self.assertTrue(missing.is_file())
            self.assertGreater(missing.stat().st_size, 60_000)
            player.set_active(True)
            self.assertTrue(player.playing)
            player.shutdown()


if __name__ == "__main__":
    unittest.main()

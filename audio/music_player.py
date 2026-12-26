"""Optional disco soundtrack for the DISCO effect.

The soundtrack is a small, procedurally generated, royalty-free loop.  If the
WAV file is missing (or was deleted), it is rebuilt on demand.  Pygame is an
optional dependency: when it is unavailable or no audio device exists, the
application simply continues without sound.
"""

from __future__ import annotations

import math
import os
import threading
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from config import DISCO_LOOP_PATH, AudioConfig

TAU = math.pi * 2.0


# --------------------------------------------------------------------- synthesis
def _midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((float(note) - 69.0) / 12.0))


def _add_wrapped(
    buffer: np.ndarray,
    start: float,
    signal: np.ndarray,
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    """Mix ``signal`` into a stereo ring buffer so loop tails wrap cleanly."""
    n = buffer.shape[0]
    start_i = int(round(start)) % n
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim == 1:
        left_gain = float(gain * math.sqrt(0.5 * (1.0 - pan)))
        right_gain = float(gain * math.sqrt(0.5 * (1.0 + pan)))
        segments = [(sig, left_gain, 0), (sig, right_gain, 1)]
    else:
        segments = [
            (sig[:, 0], float(gain), 0),
            (sig[:, 1], float(gain), 1),
        ]
    for source, channel_gain, channel in segments:
        offset = 0
        while offset < len(source):
            take = min(len(source) - offset, n - ((start_i + offset) % n))
            if take <= 0:
                break
            begin = (start_i + offset) % n
            buffer[begin : begin + take, channel] += source[offset : offset + take] * channel_gain
            offset += take


def _kick(sr: int) -> np.ndarray:
    t = np.arange(int(0.36 * sr), dtype=np.float32) / sr
    # Pitch drops quickly from a punchy click to a deep disco thump.
    phase = TAU * (46.0 * t + (150.0 - 46.0) * (1.0 - np.exp(-t * 32.0)) / 32.0)
    body = np.sin(phase) * np.exp(-t * 10.5)
    click = np.sin(TAU * 1900.0 * t) * np.exp(-t * 230.0) * 0.18
    return np.tanh((body + click) * 1.55).astype(np.float32) * 0.86


def _clap(sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(0.24 * sr), dtype=np.float32) / sr
    noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    # Cheap high-pass by differencing, then a multi-tap clap envelope.
    noise = np.diff(noise, prepend=noise[0])
    env = np.zeros_like(t)
    for delay, level in ((0.0, 0.55), (0.012, 0.75), (0.026, 1.0)):
        mask = t >= delay
        env[mask] += level * np.exp(-(t[mask] - delay) * 34.0)
    tone = np.sin(TAU * 185.0 * t) * np.exp(-t * 28.0) * 0.45
    snare = np.tanh(noise * env * 0.95 + tone)
    return (snare * 0.42).astype(np.float32)


def _hat(sr: int, rng: np.random.Generator, decay: float = 85.0) -> np.ndarray:
    t = np.arange(int(0.09 * sr), dtype=np.float32) / sr
    noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    # Second difference gives a bright, metallic high-frequency hiss.
    noise = np.diff(noise, n=2, prepend=[noise[0], noise[0]])
    noise += 0.35 * np.sin(TAU * 7400.0 * t)
    return (noise * np.exp(-t * decay) * 0.14).astype(np.float32)


def _bass_note(sr: int, hz: float, duration: float) -> np.ndarray:
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    attack = np.clip(t / 0.006, 0.0, 1.0)
    decay = np.exp(-t * 5.2)
    env = attack * decay
    # Fundamental plus two soft harmonics for a round, warm disco bass.
    tone = (
        np.sin(TAU * hz * t)
        + 0.32 * np.sin(TAU * hz * 2.0 * t)
        + 0.12 * np.sin(TAU * hz * 3.0 * t)
    )
    return (np.tanh(tone * 1.25) * env * 0.46).astype(np.float32)


def _chord_stab(
    sr: int,
    notes: tuple[int, ...],
    duration: float,
    *,
    bright: float = 1.0,
) -> np.ndarray:
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    env = np.clip(t / 0.008, 0.0, 1.0) * np.exp(-t * 8.5)
    tone = np.zeros_like(t)
    for note in notes:
        hz = _midi_to_hz(note)
        tone += np.sin(TAU * hz * t + 0.3) + bright * 0.25 * np.sin(TAU * hz * 2.0 * t)
    return (tone / max(1, len(notes)) * env * 0.32).astype(np.float32)


def _pad_chord(sr: int, notes: tuple[int, ...], duration: float) -> np.ndarray:
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    attack = np.clip(t / 0.35, 0.0, 1.0)
    release = np.clip((duration - t) / 0.28, 0.0, 1.0)
    env = (attack * release) ** 1.4
    left = np.zeros_like(t)
    right = np.zeros_like(t)
    for i, note in enumerate(notes):
        hz = _midi_to_hz(note)
        detune = 1.0 + 0.0025 * (1 if i % 2 == 0 else -1)
        wobble_l = np.sin(TAU * hz * detune * t + i * 0.6)
        wobble_r = np.sin(TAU * hz / detune * t + i * 1.1 + 0.5)
        soft = 0.2 * np.sin(TAU * hz * 2.0 * t)
        left += wobble_l + soft
        right += wobble_r + soft
    scale = 1.0 / max(1, len(notes)) * 0.20
    stereo = np.stack([left * env * scale, right * env * scale], axis=1)
    # Gentle slow tremolo gives the pad a string-machine shimmer.
    stereo *= (1.0 + 0.10 * np.sin(TAU * 0.65 * t))[:, None]
    return stereo.astype(np.float32)


def synthesize_disco_loop(
    path: Path | str = DISCO_LOOP_PATH,
    *,
    bpm: float = 124.0,
    bars: int = 4,
    sample_rate: int = 44100,
) -> Path:
    """Create a seamless, royalty-free four-on-the-floor disco loop (44.1 kHz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = int(sample_rate)
    bpm = float(max(60.0, min(200.0, bpm)))
    bars = int(max(1, bars))
    beat = 60.0 / bpm
    beat_samples = beat * sr
    total_beats = bars * 4
    n = int(round(total_beats * beat_samples))
    buf = np.zeros((n, 2), dtype=np.float32)
    rng = np.random.default_rng(424242)

    kick = _kick(sr)
    clap = _clap(sr, rng)
    hat_closed = _hat(sr, rng, 92.0)
    hat_open = _hat(sr, rng, 28.0)
    hat_shaker = _hat(sr, rng, 130.0)

    # Drums ---------------------------------------------------------------
    for b in range(total_beats):
        start = b * beat_samples
        _add_wrapped(buf, start, kick, 1.0)
        if b % 2 == 1:
            _add_wrapped(buf, start, clap, 1.0, pan=0.05)
        _add_wrapped(buf, start + 0.5 * beat_samples, hat_open, 0.95, pan=-0.18)
        _add_wrapped(buf, start + 0.25 * beat_samples, hat_shaker, 0.55, pan=0.32)
        _add_wrapped(buf, start + 0.75 * beat_samples, hat_shaker, 0.50, pan=-0.30)
        if b % 2 == 1:
            _add_wrapped(buf, start + 0.5 * beat_samples, hat_closed, 0.65, pan=0.22)

    # Bassline (one octave pattern per bar) --------------------------------
    # A minor / F / C / G roots with octave and fifth jumps for a funky pulse.
    bass_steps = np.array(
        [
            33, 33, 45, 33, 33, 40, 45, 33,
            29, 29, 41, 29, 29, 36, 41, 29,
            36, 36, 48, 36, 36, 43, 48, 36,
            31, 31, 43, 31, 38, 31, 43, 35,
        ],
        dtype=np.int32,
    )
    step_seconds = beat / 4.0
    for bar in range(bars):
        for step in range(16):
            note = int(bass_steps[(bar * 16 + step) % len(bass_steps)])
            start = (bar * 16 + step) * step_seconds * sr
            accent = 1.0 if step % 4 == 0 else 0.82
            _add_wrapped(
                buf,
                start,
                _bass_note(sr, _midi_to_hz(note), step_seconds * 0.94),
                0.82 * accent,
            )

    # String-machine pad and syncopated chord stabs -----------------------
    bar_chords = (
        (57, 60, 64, 67),  # Am7
        (53, 57, 60, 64),  # Fmaj7
        (48, 52, 55, 59),  # Cmaj7
        (55, 59, 62, 66),  # Gmaj7
    )
    for bar in range(bars):
        chord = bar_chords[bar % len(bar_chords)]
        bar_start = bar * 4 * beat_samples
        _add_wrapped(buf, bar_start, _pad_chord(sr, chord[:3], 4 * beat), 0.60)
        for offbeat in (0.5, 1.5, 2.5, 3.5):
            start = bar_start + offbeat * beat_samples
            _add_wrapped(
                buf,
                start,
                _chord_stab(sr, tuple(n + 12 for n in chord[:3]), beat * 0.42),
                0.70,
                pan=0.12 if offbeat < 2 else -0.12,
            )

    # Master: remove DC, soft limit and normalise with headroom.
    buf -= buf.mean(axis=0, keepdims=True)
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = np.tanh(buf / peak * 1.55) / math.tanh(1.55)
    buf *= 0.86 / max(1e-6, float(np.max(np.abs(buf))))
    pcm = np.clip(buf * 32767.0, -32768, 32767).astype("<i2")

    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with wave.open(str(tmp), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(sr)
            wav.writeframes(pcm.tobytes())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def ensure_loop_file(
    path: Path | str = DISCO_LOOP_PATH,
    config: Optional[AudioConfig] = None,
) -> Path:
    """Return a usable loop WAV, generating it when absent or too small."""
    cfg = config or AudioConfig()
    path = Path(path)
    if path.is_file() and path.stat().st_size > 60_000:
        return path
    return synthesize_disco_loop(
        path, bpm=cfg.bpm, bars=cfg.bars, sample_rate=cfg.sample_rate
    )


# ------------------------------------------------------------------------ player
class DiscoMusicPlayer:
    """Lazy, failure-tolerant pygame wrapper for the DISCO soundtrack.

    Mixer start-up can take a second or two on some systems, so it is prepared
    on a background thread.  The main render loop never blocks on audio.
    """

    def __init__(
        self,
        config: Optional[AudioConfig] = None,
        *,
        path: Path | str = DISCO_LOOP_PATH,
        enabled: Optional[bool] = None,
    ) -> None:
        self.config = config or AudioConfig()
        self.path = Path(path)
        self.enabled = bool(self.config.enabled if enabled is None else enabled)
        self.volume = float(np.clip(self.config.volume, 0.0, 1.0))
        self.muted = False
        self.available = False
        self.reason: Optional[str] = None
        self.playing = False
        self._wants_play = False
        self._pygame = None
        self._sound = None
        self._channel = None
        self._mixer_ready = False
        self._lock = threading.RLock()
        self._preparing = False
        self._closed = False
        self._init_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ state
    @property
    def effective_volume(self) -> float:
        if not self.enabled or self.muted:
            return 0.0
        return self.volume

    @property
    def status_label(self) -> str:
        if not self.enabled or not self.available:
            return "Sound Off"
        if self.muted or self.volume <= 0.0:
            return "Muted"
        return f"Sound {int(round(self.volume * 100))}%"

    @property
    def preparing(self) -> bool:
        return self._preparing

    # --------------------------------------------------------------- lifecycle
    def _ensure_ready_locked(self) -> bool:
        """Initialise pygame/mixer.  The caller must hold ``self._lock``."""
        if not self.enabled or self._closed:
            return False
        if self.available and self._mixer_ready:
            return True
        if self.reason is not None and self._pygame is None:
            return False
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            import pygame  # imported lazily: pygame is optional
        except Exception as exc:  # pragma: no cover - depends on install
            self.reason = f"pygame is not installed ({exc})"
            return False
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(
                    frequency=int(self.config.sample_rate),
                    size=-16,
                    channels=2,
                    buffer=1024,
                )
            self._pygame = pygame
            self._mixer_ready = True
            loop_path = ensure_loop_file(self.path, self.config)
            sound = pygame.mixer.Sound(str(loop_path))
            sound.set_volume(1.0)
            self._sound = sound
            self.available = True
            self.reason = None
            return True
        except Exception as exc:  # no audio device, bad file, permissions...
            self.reason = f"audio device unavailable ({exc})"
            self.available = False
            self._mixer_ready = False
            self._sound = None
            return False

    def _prepare_worker(self) -> None:
        try:
            with self._lock:
                try:
                    if self._closed:
                        return
                    self._ensure_ready_locked()
                    if (
                        self.available
                        and self._wants_play
                        and not self.muted
                        and self.volume > 0.0
                        and not self._closed
                    ):
                        self._start_locked()
                finally:
                    self._preparing = False
        except Exception as exc:  # defensive: never let a worker crash the app
            self.reason = f"audio initialisation failed ({exc})"
            self._preparing = False
            self.available = False

    def _prepare_async_locked(self) -> None:
        if (
            self._closed
            or not self.enabled
            or self._preparing
            or self.reason is not None
            or (self.available and self._mixer_ready)
        ):
            return
        self._preparing = True
        thread = threading.Thread(
            target=self._prepare_worker, name="gesturefx-audio", daemon=True
        )
        self._init_thread = thread
        try:
            thread.start()
        except Exception as exc:
            self._preparing = False
            self.reason = f"could not start audio thread ({exc})"

    def _start_locked(self) -> bool:
        if (
            self._closed
            or self.playing
            or self.muted
            or self.volume <= 0.0
            or not self.enabled
        ):
            return self.playing
        if not (self.available and self._mixer_ready) or self._sound is None:
            return False
        try:
            if self._channel is not None:
                self._channel.stop()
            channel = self._sound.play(loops=-1, fade_ms=180)
            if channel is None:
                channel = self._pygame.mixer.find_channel(True)
                if channel is not None:
                    channel.play(self._sound, loops=-1, fade_ms=180)
            self._channel = channel
            if channel is not None:
                channel.set_volume(self.effective_volume)
            self.playing = channel is not None
        except Exception as exc:
            self.reason = f"could not start playback ({exc})"
            self.playing = False
            self._channel = None
        return self.playing

    def _stop_locked(self, fade_ms: int = 220) -> None:
        self.playing = False
        channel, self._channel = self._channel, None
        if channel is not None:
            try:
                channel.fadeout(max(0, int(fade_ms)))
            except Exception:
                try:
                    channel.stop()
                except Exception:
                    pass

    def _request_playback_locked(self) -> None:
        if (
            not self._wants_play
            or self._closed
            or not self.enabled
            or self.muted
            or self.volume <= 0.0
        ):
            return
        if self.available and self._mixer_ready:
            self._start_locked()
        elif self._preparing:
            return  # the worker starts playback once initialisation finishes
        elif self.reason is None:
            self._prepare_async_locked()

    def prepare_async(self) -> None:
        """Warm up the audio device in the background so DISCO starts instantly."""
        with self._lock:
            if not self.enabled or self.reason is not None:
                return
            if not (self.available and self._mixer_ready):
                self._prepare_async_locked()

    def prepare(self, timeout: float = 5.0) -> bool:
        """Synchronously initialise audio (used by tests and diagnostic tools)."""
        with self._lock:
            if self.reason is not None and self._pygame is None:
                return False
        thread: Optional[threading.Thread] = None
        with self._lock:
            self._prepare_async_locked()
            thread = self._init_thread
        if thread is not None:
            thread.join(max(0.0, float(timeout)))
        with self._lock:
            return bool(self.available and self._mixer_ready)

    # ----------------------------------------------------------------- public
    def set_active(self, active: bool) -> None:
        """Called by the main loop whenever the DISCO mode state changes."""
        with self._lock:
            self._wants_play = bool(active)
            if active:
                self._request_playback_locked()
            elif self.playing or self._channel is not None:
                self._stop_locked()

    def start(self) -> bool:
        with self._lock:
            self._wants_play = True
            self._request_playback_locked()
            return self.playing

    def stop(self, fade_ms: int = 220) -> None:
        with self._lock:
            self._stop_locked(fade_ms)

    def toggle_mute(self) -> bool:
        """Toggle mute and return the new muted state."""
        with self._lock:
            self.muted = not self.muted
            if self.muted:
                self._stop_locked()
            else:
                self._request_playback_locked()
            return self.muted

    def set_volume(self, volume: float) -> float:
        with self._lock:
            self.volume = float(np.clip(volume, 0.0, 1.0))
            if self.volume > 0.0 and self.muted:
                self.muted = False
            if self.playing and self._channel is not None:
                try:
                    self._channel.set_volume(self.effective_volume)
                except Exception:
                    pass
            if self.muted or self.volume <= 0.0:
                self._stop_locked(fade_ms=80)
            elif self._wants_play and not self.playing:
                self._request_playback_locked()
            return self.volume

    def shutdown(self) -> None:
        with self._lock:
            self._wants_play = False
            self._closed = True
            self._stop_locked(fade_ms=0)
            sound, self._sound = self._sound, None
            pygame, self._pygame = self._pygame, None
            try:
                if sound is not None:
                    sound.stop()
            except Exception:
                pass
            try:
                if pygame is not None and pygame.mixer.get_init():
                    pygame.mixer.quit()
            except Exception:
                pass
            self._mixer_ready = False
            self.available = False
            self.playing = False
            self._channel = None

    def __enter__(self) -> "DiscoMusicPlayer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()

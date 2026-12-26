# Gesture FX

Real-time, TikTok-style hand-gesture visual effects for your webcam, built with Python, OpenCV, MediaPipe Hands and NumPy.

Hold a gesture in front of the camera and the live feed transforms with cinematic overlays and particles. The default view is a clean camera feed with the hand skeleton visible, no menu overlays and no sound. Three gestures are supported:

| Gesture | How to make it | Effect | HUD status |
| --- | --- | --- | --- |
| **Rainstorm** | Both hands in a fist with both thumbs pointing **down** | Storm colour grade, rolling clouds, fog, driving rain, splashes and lightning flashes | `🌧️ RAIN MODE` |
| **Love** | Both hands forming a heart — index fingertips meet at the top and thumb tips meet at the bottom, while the **middle, ring and pinky fingers curl into a fist** on both hands (not only the index finger). Extended/splayed extra fingers reject LOVE. | Pink neon glow around the hands, floating heart emojis, bokeh and sparkles | `❤️ LOVE MODE` |
| **Disco** | Rock / horns sign with **one or both** hands (index and pinky extended, middle and ring folded) | Beat-synced RGB spotlights, sweeping lasers, neon floor, equaliser bars, stars and optional disco music | `🪩 DISCO MODE` |
| Nothing yet | Relaxed hands / partial gestures | Live camera with skeleton overlay | `👋 WAITING FOR GESTURE` |

Partial gestures (for example, a single thumbs-down or one half of a heart) deliberately do **not** activate an effect. Gestures are confirmed over multiple frames and time, so brief tracking noise never flickers the screen.

---

## Quick start

**Requirements:** a desktop session with a webcam, Python 3.11+ (tested on Python 3.13 on Windows). A CPU is sufficient; no GPU is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

On macOS / Linux, activate with `source .venv/bin/activate` instead.

The first launch may take a few seconds while OpenCV opens the camera and MediaPipe initialises; a loading card is shown during that time. Everything after that runs live.

Out of the box `python main.py` shows the skeleton overlay, hides all HUD menus and keeps audio off. Add `--hud` to bring back the status panels and bottom menu, or add `--audio` if you want disco music.

`requirements.txt` installs NumPy, OpenCV, MediaPipe, Pillow and (optionally) Pygame. The app itself starts and runs **without Pygame or an audio device** — only optional disco music is skipped.

### Bundled / self-healing assets

- `assets/models/hand_landmarker.task` — the MediaPipe hand landmarker model. If it is missing or tiny, the app downloads it automatically from the official MediaPipe URL on startup; if that fails, a readable error card explains how to restore it.
- `assets/sounds/disco_loop.wav` — a procedurally generated, royalty-free 124 BPM disco loop. If it is deleted, it is rebuilt automatically the next time audio starts with `--audio`. You can optionally replace it with your own WAV loop.
- `screenshots/` — created automatically; snapshots are saved here as PNG files.

---

## Command-line options

```text
python main.py [options]
```

| Option | Default | Description |
| --- | --- | --- |
| `--camera N` | `0` | Camera device index (0–99). Use `1`, `2`, … for a second webcam. |
| `--width PX` | `1280` | Requested capture width (160–7680). |
| `--height PX` | `720` | Requested capture height (120–4320). |
| `--fps N` | `60` | Requested camera frame rate (5–120). |
| `--max-detect-width PX` | `640` | Frames wider than this are downscaled before MediaPipe inference. Lower values are faster (160–1920). |
| `--no-mirror` | off | Do not mirror the camera preview. |
| `--fullscreen` | off | Start in fullscreen (falls back to a window with a toast if unsupported). |
| `--hud` | off | Show the optional HUD: top-left status card, top-right FPS/hand badges and bottom menu dock. Hidden by default for a clean feed. |
| `--no-skeleton` | off | Hide the 21-point hand skeleton overlay (the skeleton is shown by default). |
| `--audio` | off | Enable disco music, the sound controls and volume keys. Audio is off by default. |
| `--volume 0..1` | `0.55` | Initial music volume when `--audio` is used. |
| `-h`, `--help` | — | Print all options, gesture instructions and in-app controls. |

Examples:

```powershell
python main.py --camera 1 --width 960 --height 540
python main.py --hud --audio --volume 0.35
python main.py --fullscreen --no-skeleton
python main.py --max-detect-width 480 --no-mirror
```

Invalid values are rejected before the camera opens, with a message such as `volume must be between 0 and 1`.

---

## Controls

| Action | Keyboard | HUD button |
| --- | --- | --- |
| Pause / resume the camera | `C`, `Space` | **Pause Cam** / **Resume Cam** |
| Toggle the hand skeleton | `K` | **Skeleton** |
| Mute / unmute disco music (with `--audio`) | `M` | **Sound** (with `--hud`) |
| Change music volume (with `--audio`) | `+` / `-`, or mouse wheel over the window | — |
| Save a snapshot | `S` | **Snapshot** |
| Toggle fullscreen | `F` | **Fullscreen** / **Windowed** |
| Retry camera / hand tracking after an error | `R` | — |
| Quit | `Q`, `Esc`, or close the window | **Exit** |

With `--hud`, click HUD buttons with the mouse; hovering highlights the button under the pointer. Modals (loading, paused, camera unavailable, tracking unavailable) always appear, even with the HUD hidden. Temporarily toggling `K` hides/shows the skeleton; the default on launch is visible.

The HUD is **off by default**. Start with `--hud` to enable the elements below; loading/error modals and temporary toasts still work in either mode.

### HUD at a glance

- **Top left** — glass status card: mode icon and title, a contextual subtitle, and a progress bar while a candidate gesture is being held.
- **Top right** — rounded badges for live **FPS** (green ≥ 45, amber ≥ 25, red below) and the number of detected **hands** (`0 HANDS`, `1 HAND`, `2 HANDS`).
- **Bottom centre** — six-button glass dock: `Pause Cam`, `Skeleton`, `Sound`, `Snapshot`, `Fullscreen`, `Exit`. Active toggles light up; unavailable controls are dimmed.
- **Above the dock** — temporary toast messages (for example `Snapshot saved - screenshots/gesturefx_….png`, `Volume 60%`, `Camera reconnected`).
- **Modal cards** — centred cards for `STARTING GESTURE FX`, `CAMERA PAUSED`, `CAMERA UNAVAILABLE` and `HAND TRACKING UNAVAILABLE`. They dim the background and take priority over toasts and screenshot flashes.
- **Sound label** — `Sound 55%` while playing, `Muted` when muted or at 0%, and `Sound Off` when audio is disabled (the default) or no audio device is available. Use `--audio` to turn sound on.

All icons, glass panels, badges and text sprites are rendered locally with Pillow/OpenCV and cached. No emoji characters are printed to the Windows console.

### Snapshots

`S` or **Snapshot** saves the **clean rendered frame** — native camera resolution, current effect applied, plus the skeleton if enabled, but **without the HUD** — to:

```text
screenshots/gesturefx_YYYYMMDD_HHMMSS_mmm.png
```

If two snapshots land on the same path, `_1`, `_2`, … is appended. A short white flash and a toast confirm the save. If there is no frame yet or the disk write fails, a toast explains the problem instead of crashing.

---

## How it works

### Real-time pipeline

```text
Camera thread                    Tracking worker thread                 Render thread (main)
─────────────                    ──────────────────────                 ────────────────────
CameraHandler.start()      ──▶   wait for newest frame            ──▶   read camera frame
capture → mirror → latest        resize for inference (≤640 px)         submit new frame_id
frame + frame_id + error         HandTracker.detect()                   read latest immutable snapshot
                                 GestureRecognizer.recognize()          EffectManager cross-fade
                                 GestureStabilizer.update()             effects.render(frame)
                                 publish TrackingSnapshot               optional skeleton
                                                                        fit viewport → OverlayUI.render()
                                                                        window.imshow()
                                                                        handle input / audio
```

- **Camera capture** runs in its own thread (`camera/camera_handler.py`). It keeps only the freshest frame and reconnects automatically if the device stops sending frames.
- **Hand tracking** runs in a second thread (`detection/tracking_worker.py`). MediaPipe inference, gesture classification and temporal stabilisation never block rendering. The renderer always reads a frozen `TrackingSnapshot`, so there are no shared-array races.
- **Audio preparation and playback** use a lazy background worker (`audio/music_player.py`). They never block the frame loop.
- **The render loop** (`app.py`) targets 60 FPS by default, paces frames, and adapts cleanly to long stalls. Only new camera frames are submitted for tracking.

### Tracking and gesture stability

- `HandTracker` wraps MediaPipe's `HandLandmarker` in `VIDEO` mode with up to two hands and 21 landmarks per hand. It smooths landmarks between frames with a capped jump distance, and adapts handedness labels when the preview is not mirrored.
- `GestureRecognizer` uses landmark geometry rather than image templates:
  - finger extension/fold state from joint angles and reach;
  - thumbs-down scoring for RAIN;
  - index-tip and thumb-tip geometry plus hand separation for the two-hand heart (LOVE); all three outer fingers (middle, ring, pinky) must be curled into a fist on both hands, so an open extra finger never counts as LOVE;
  - index/pinky extension with folded middle/ring fingers for the rock sign (DISCO), valid with one or two hands.
- `GestureStabilizer` adds temporal hysteresis (defaults in `config.py`):
  - confirmation: 6 consecutive frames **and** 0.11 s;
  - switching to another gesture: 8 frames and 0.16 s, with a minimum hold of 0.25 s and a 0.35 s cooldown/debounce;
  - release: 4 frames and 0.11 s without the gesture;
  - a single stray frame is ignored, and reset clears all state.
- `EffectManager` cross-fades between effects over 0.38 s (in) and 0.50 s (out), then releases pooled particles when the fade completes.
- Pausing, resuming or retrying resets the tracker smoothing and stabiliser and discards in-flight results from before the reset.

### Effects and particles

Each effect is an independent module implementing `effects.base.BaseEffect`:

- `effects/rain_effect.py` — storm colour transform and vignette, procedural cloud/fog texture layers, pooled rain streak particles, splash ring particles and periodic multi-stroke lightning with screen flashes and follow-up pulses.
- `effects/love_effect.py` — coloured heart emoji sprites (five heart variants, rendered with the system emoji font when available and a drawn fallback otherwise), additive pink glow tracking the hands, bokeh hearts and twinkling stars.
- `effects/disco_effect.py` — RGB spotlight beams, rotating laser fans, perspective neon floor grid, beat-driven equaliser bars, star burst particles and beat-pulsing colour grade. Beat timing follows `EffectsConfig.disco_bpm`.

Shared building blocks live in `effects/particle_system.py`:

- pooled particles with lifetime, fade-in/out, gravity, drag, rotation, size interpolation, twinkle and optional additive blending;
- fixed capacity per system, pooled object reuse (no per-particle allocation churn) and full cleanup on `clear()`;
- sprite pre-multiplication and bounded caches for quantised rotation, scale and opacity levels;
- `uint8` OpenCV/NumPy blending for speed.

### Audio

- The built-in loop is synthesised in code (kick, clap, hats, bassline, chord stabs, string-machine pad), normalised with headroom and written as a seamless 44.1 kHz stereo, 16-bit WAV. It contains no third-party recordings.
- `DiscoMusicPlayer` imports Pygame lazily, initialises the mixer on a background thread, and loops the WAV while the stabilised gesture is DISCO and the app is not paused or in an error state.
- Audio is **off by default**. Start with `--audio` to enable disco music and the sound controls; without it the player stays completely inert and silent.
- With `--audio`, the player is pre-warmed asynchronously during startup so the first DISCO confirmation starts music promptly.
- If Pygame is missing, no audio device exists, or initialisation fails, the app continues silently. The HUD shows `Sound Off`; pressing sound controls shows a specific explanation (`Audio unavailable - no audio output device found.`, `Audio unavailable - pygame is not installed.`, or that audio is disabled with `--audio`).
- The loop file is regenerated automatically if it is missing or too small.

### Error handling summary

| Situation | What happens |
| --- | --- |
| Camera denied, busy or missing at startup | `CAMERA UNAVAILABLE` card with platform-specific privacy hints; the camera thread keeps retrying; `R` retries immediately. |
| Camera stops mid-session | `CAMERA UNAVAILABLE` card; stale pixels are never shown or submitted as live frames; when frames return, the effects restart cleanly and a `Camera reconnected` toast appears. |
| Camera fails to start or resume | The error is surfaced in the same camera card (with the underlying reason); the app stays responsive. |
| MediaPipe / model initialisation fails | `HAND TRACKING UNAVAILABLE` card with the reason; live camera remains visible; `R` creates a fresh tracker and worker without restarting the app. |
| Tracking raises on a specific frame | Failure snapshot is published once; the worker stops processing frames and flags itself failed; after `R` a new tracker is swapped in and the old one is closed. |
| Retry itself fails | The tracking card updates with `Hand tracking could not be restarted: …`; the app keeps running. |
| Fullscreen unsupported | Falls back to windowed mode and shows a toast; later `F` presses explain that fullscreen is unavailable. |
| Audio disabled (default) / unavailable | Silent operation; with `--hud` the label shows `Sound Off` and sound keys/toasts explain that `--audio` enables it or that the device is unavailable. No crash. |
| Snapshot encode/write failure | `Snapshot failed - could not write the image.` toast and a stderr detail; no crash. |
| Window closed with the X button or `Esc` / `Q` | Clean shutdown of camera, worker, tracker, audio and window. |

Exit codes from `main.py`: `0` for normal exit or `Ctrl+C`, `1` for an unexpected startup failure (with a hint for missing HighGUI/GUI support), `2` for invalid CLI arguments.

---

## Project structure

```text
gesture-tiktok/
├── main.py                      CLI parsing, merged AppConfig, startup text, entry point
├── app.py                       OpenCVWindow wrapper, GestureFXApp render loop, screenshot helper
├── config.py                    Frozen dataclass configs, palette, paths, ensure_directories()
├── requirements.txt
├── assets/
│   ├── models/hand_landmarker.task
│   └── sounds/disco_loop.wav
├── camera/
│   └── camera_handler.py        Threaded capture, frame ids, pause, reconnect
├── detection/
│   ├── hand_tracker.py          MediaPipe wrapper, smoothing, skeleton drawing, model download
│   ├── gesture_recognition.py   Landmark classifier + GestureStabilizer
│   └── tracking_worker.py       Daemon tracking thread and immutable TrackingSnapshot
├── effects/
│   ├── base.py                  BaseEffect and EffectContext interfaces
│   ├── particle_system.py       Pooled ParticleSystem, SpriteBank, sprite helpers
│   ├── rain_effect.py           RAIN
│   ├── love_effect.py           LOVE
│   ├── disco_effect.py          DISCO
│   └── effect_manager.py        Cross-fades, fade-out cleanup, resize
├── audio/
│   └── music_player.py          Procedural loop synthesis + failure-tolerant Pygame player
├── ui/
    └── overlay.py               Optional glass HUD, badges, dock, modals, toasts, hit testing
├── screenshots/                 Snapshot output (created on demand)
    └── tests/                       78 unit/integration tests — no webcam or audio device required
    ├── synthetic_hands.py       Synthetic 21-landmark hand builders
    ├── test_gesture_recognition.py
    ├── test_effects.py
    ├── test_audio.py
    ├── test_overlay.py
    ├── test_worker.py
    ├── test_app.py
    └── test_cli.py
```

### Configuration

Everything tunable is in `config.py`:

- `CameraConfig` — index, size, FPS, mirroring, FOURCC, buffer size, reconnect delay.
- `TrackerConfig` — max hands, detection/presence/tracking confidence, smoothing factor, maximum smoothing jump, `max_input_width`.
- `GestureConfig` — confirmation/switch/release frame counts and times, minimum hold, cooldown, gesture thresholds, heart geometry.
- `EffectsConfig` — fade times, BPM, rain drop/splash counts, love heart/glow/sparkle rates and capacity, disco star rate/capacity.
- `UIConfig` — window name, target FPS, `show_hud` (False by default), status/dock layout values, toast duration.
- `AudioConfig` — enabled (False by default), volume, BPM, sample rate, bars.
- `AppConfig.show_skeleton` defaults to True; `AppConfig.audio_enabled` defaults to False.

CLI flags override the corresponding groups; other defaults stay untouched during the merge.

---

## Performance notes

- Default target is 60 FPS; use `--width 960 --height 540` on slower machines for a lighter render load.
- Frame pairing is automatic: if rendering is slower than the camera, only the freshest frame is shown and only new frame ids are submitted for tracking.
- MediaPipe inference runs at most 640 px wide by default (`--max-detect-width`). Lower it to 480 or 400 if detection latency is high on your CPU.
- Effects use `uint8` OpenCV SIMD-friendly operations, cached Pillow sprites and pooled particles; effects are only rendered while their fade intensity is above zero.
- Audio initialisation is asynchronous, so a slow mixer start does not freeze the first frames.
- On the development machine (Windows, CPU-only, 1280×720): rain rendering measured about 13 ms/frame and disco about 27 ms/frame, within the 16.7 ms frame budget for rain and near it for disco. Actual performance depends on your CPU, camera backend, resolution and lighting. If it feels choppy, lower the camera resolution or `--max-detect-width`, and close other camera apps.

---

## Testing

The suite needs **no webcam, no microphone and no audio device**. It drives the real effects, HUD, effect manager, tracking worker, app loop and CLI through synthetic landmarks, scripted fake trackers, a fake camera/window/audio layer and an in-memory pygame stand-in.

```powershell
python -m unittest discover -s tests -v
```

78 tests currently cover:

- **Gesture recognition and stabilisation** — every positive gesture (one- and two-handed DISCO), partial-gesture negatives, open hands/empty frames, all-extended hearts and hearts with only one or two outer fingers folded are rejected, frame+time confirmation, release hysteresis, cooldown/minimum hold, switching debounce, stray frames, reset, and accepted frame shapes.
- **Effects and particles** — pooling, capacity, lifetimes, semi-implicit integration, tiny-lifetime sanitising, sprite helpers/cache, fade transitions, clear/idempotence, resize, invalid `dt`, and all three real effects rendering + cleaning up.
- **Audio** — WAV validity (stereo, 16-bit, duration, non-silent, stereo width, seamless loop boundary), regeneration of missing/tiny files, disabled inert player, prepare/play/mute/volume/level transitions, shutdown, and contained init failures.
- **HUD** — clean-feed hidden-HUD mode (no panels, badges or buttons; toasts, flashes and modals still work), all four status titles with HUD enabled, contextual subtitles, candidate progress, all modal states, toast/flash suppression under modals, tiny and common resolutions, hover highlighting, and hit-testing every dock button at 640×360, 960×540, 1280×720 and 1920×1080.
- **Tracking worker** — downscaling without mutating the source frame, snapshots and close semantics, full RAIN → LOVE → DISCO → NONE sequence, runtime errors and retry, `HandTrackerError` messages, reset discarding in-flight results, and tracker replacement closing the old tracker exactly once.
- **App integration** — a full scripted run through RAIN, LOVE and DISCO with screenshot, skeleton toggle, pause/resume by clicking the HUD, audio activation/deactivation and exit by clicking the HUD; camera error and automatic reconnect; camera start failure and `R` retry; tracking startup/runtime failure and retry; fullscreen fallback; screenshot naming/collisions/failures; disabled/unavailable audio controls; and cleanup of window/camera/worker/player.
- **CLI** — defaults, every flag, config merging, boundary values, invalid values and messages, `--help` subprocess, ASCII-only startup message, successful entry, `KeyboardInterrupt`, failure reporting and GUI hints.

A real webcam smoke run (`python main.py --width 960 --height 540`) is still useful on your machine because camera backends and lighting vary by hardware.

---

## Troubleshooting

**The window opens but there is no picture / a camera card appears**
- Close other apps using the webcam (video-call apps, browsers, OBS).
- On Windows, check *Settings → Privacy & security → Camera* and allow desktop apps.
- Try another device: `python main.py --camera 1`.
- When the camera becomes available again, the app reconnects automatically; press `R` to retry immediately.

**The hand skeleton is missing or controls do not respond**
- The skeleton is on by default; press `K` if it was toggled off. Make sure hands are well lit and fully in frame; keep the camera at arm's length. Without `--hud`, keyboard shortcuts and optional toasts are the only controls.
- Wait a moment after startup; the first MediaPipe initialisation can take a few seconds.
- If the tracking card appears, press `R`. For a permanently broken model, delete `assets/models/hand_landmarker.task` and relaunch to re-download it.

**No disco music**
- Start with `--audio`; sound is off by default. Add `--hud` if you want the Sound button, or use `M`, `+` and `-` from the keyboard.
- Check that `pygame` installed correctly: `python -c "import pygame"`.
- Make sure an audio output device exists and the system volume is up.
- Press `M` or click **Sound**; the toast tells you whether audio is disabled, still starting, unavailable or muted.
- `--volume 0` starts silent; press `+` or scroll the wheel to raise the volume.
- Check `assets/sounds/disco_loop.wav` exists; the app rebuilds it if it is missing or too small, and you can replace it with another WAV loop.

**Fullscreen does not work**
- Some window managers/backends do not support OpenCV fullscreen. The app falls back to a window and explains why; drag-resize the window freely.

**Low frame rate**
- Try `python main.py --width 960 --height 540 --max-detect-width 480`.
- Close other camera/CPU-heavy apps. With `--hud`, the FPS badge turns amber below 45 FPS and red below 25 FPS.

**Console messages**
- MediaPipe/TensorFlow/LiteRT can print a few informational lines despite log-level settings; they are harmless.
- For more detail on an unexpected failure, run with `GESTURE_FX_DEBUG=1` so a traceback is printed.

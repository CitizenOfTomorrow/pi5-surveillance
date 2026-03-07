# rpicam-stream

A lightweight camera surveillance web app built for the **Raspberry Pi 5 + Camera Module 3** combination — hardware that the original motionEye project does not support (motionEye relies on the legacy `motion` daemon which predates the Pi 5's camera stack and has no libcamera/Picamera2 support).

This app is built from scratch using [Picamera2](https://github.com/raspberrypi/picamera2), OpenCV, and Flask.

---

## Features

### Live stream
- MJPEG stream served over HTTP at `/video_feed`
- 1920×1080 resolution
- Manual focus control with adjustable lens position (Camera Module 3 autofocus motor)

### Motion detection
- Runs as a background thread, independent of whether anyone is watching the stream
- Algorithm modelled on the [Motion](https://motion-project.github.io/) daemon's approach:
  - Grayscale-only pixel differencing against an **exponential moving average** reference frame (`½·N + ¼·N-1 + ⅛·N-2 …`) — naturally adapts to slow lighting changes
  - Per-pixel **noise gate** to ignore camera sensor noise
  - **Erode → dilate** despeckle pass to remove isolated noise and merge real motion regions
  - Configurable changed-pixel count threshold
- Saves a JPEG snapshot to `motion_events/` on each trigger
- Sends an automatic **Telegram alert with the snapshot** attached

### Telegram integration
- On-demand alerts: send yourself a text message or a live snapshot via a bot from the web UI
- Automatic motion alerts: photo message sent whenever motion is detected (with debounce to avoid spam)

### Recording
- Manual start/stop recording to H.264, auto-converted to MP4 via ffmpeg
- Recordings saved to `videos/`

### File browser
- Web UI to browse, view, and delete recordings and motion event snapshots

---

## Hardware

| Component | Details |
|---|---|
| Board | Raspberry Pi 5 |
| Camera | Camera Module 3 (IMX708, autofocus) |
| Interface | libcamera / Picamera2 |

---

## Setup

### 1. Install dependencies
```bash
pip install flask picamera2 opencv-python-headless requests python-dotenv
sudo apt install ffmpeg
```

### 2. Configure credentials
Copy `.env.example` to `.env` and fill in your Telegram bot details:
```bash
cp .env.example .env
```

```ini
TELEGRAM_API_KEY=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
```

To obtain these:
- **Bot token**: message [@BotFather](https://t.me/BotFather) on Telegram → `/newbot`
- **Chat ID**: send your bot any message, then visit `https://api.telegram.org/botYOUR_TOKEN/getUpdates` and look for `"chat":{"id": ...}`

### 3. Run
```bash
python3 camera_stream.py
```

The web interface is available at `http://<pi-ip>:5000`.

---

## Configuration

All tuning parameters are set via `.env`:

| Variable | Default | Description |
|---|---|---|
| `TELEGRAM_API_KEY` | — | Telegram bot token |
| `TELEGRAM_CHAT_ID` | — | Your Telegram chat ID |
| `MOTION_NOISE_LEVEL` | `32` | Per-pixel change (0–255) that must be exceeded to count as changed. Raise to reduce false triggers from sensor noise. |
| `MOTION_AREA_THRESHOLD` | `5000` | Number of changed pixels required to declare a motion event. Raise to ignore small/distant movement. |
| `MOTION_EMA_ALPHA` | `0.5` | Weight of the current frame in the reference EMA. Lower = reference adapts more slowly (better for very stable scenes). |
| `MOTION_DEBOUNCE_TIME` | `10.0` | Minimum seconds between Telegram alerts for consecutive motion events. |

---

## Project structure

```
camera_stream.py   — main Flask app, all routes and background threads
sendtelegram.py    — Telegram helper (send_message / send_photo)
templates/
  base.html        — shared navbar layout
  index.html       — live view, surveillance/motion/recording controls
  files.html       — file browser
  focus.html       — manual focus control
.env               — credentials and tuning (not committed)
motion_events/     — auto-saved motion snapshots
videos/            — manual recordings
```

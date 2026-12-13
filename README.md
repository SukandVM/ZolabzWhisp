# ZolabzASR

**AI Interview Assistant** — Session recording with real-time face detection and speaker-diarized transcription.

ZolabzASR runs in your browser and on a local FastAPI server. It streams webcam frames for live face detection, records the interview audio, and — when you stop — produces a full transcript with each segment attributed to a speaker.

## Features

- **Real-time face detection** — JPEG frames sent over WebSocket (~24 fps), OpenCV Haar cascade, bounding boxes drawn live on the video feed.
- **Session-based audio recording** — browser `MediaRecorder` captures WebM chunks every 3 seconds; the server buffers them until you stop.
- **Speech-to-text** — [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) `small` model (CPU, `int8`) with VAD filtering, word timestamps, and automatic language detection.
- **Speaker diarization** — [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) labels who spoke when; transcription segments are matched to speakers by timestamp.
- **Results UI** — summary stats (speakers, segments, duration, language), full transcript, per-speaker segment list, and one-click `.txt` download.
- **Health endpoint** — `GET /status` reports model availability and active recording sessions.

## Architecture

```
Browser (index.html + script.js)
  │
  ├─ WS /face-detection ── JPEG frames ──► OpenCV Haar cascade ──► face boxes ──► overlay
  │
  └─ WS /speech-recording ── WebM chunks ──► session buffer
                                              │
                                     STOP_RECORDING
                                              ▼
                              ┌─ Faster-Whisper (transcription + timestamps)
                              ├─ pyannote (speaker diarization)
                              └─ match segments → speakers
                                              ▼
                                   JSON result → results UI
```

## Project Structure

| File              | Purpose                                                        |
| ----------------- | -------------------------------------------------------------- |
| `app.py`          | FastAPI server: model loading, WebSockets, diarization pipeline |
| `index.html`      | Bootstrap UI: controls, live video, results display            |
| `script.js`       | Client logic: permissions, frame/audio streaming, results      |
| `requirements.txt`| Pinned Python dependencies                                     |
| `__init__.py`     | Package marker                                                 |

## Prerequisites

- **Python 3.10+** with a virtual environment
- **FFmpeg** — required by `pydub` for WebM decoding. On Windows, `app.py` loads FFmpeg DLLs from a **hardcoded path** (line 5). Edit it to match your install:
  ```python
  ffmpeg_bin_path = r"D:\path\to\ffmpeg\bin"
  ```
- **Hugging Face token** with access to the pyannote speaker-diarization models, exposed as `HF_TOKEN`. Without it the server still runs, but diarization (and therefore speaker labels) is unavailable.
- **Camera and microphone** — the browser will prompt for permission. Serve over `localhost` (a secure context) so `getUserMedia` works.

## Installation

```bash
# clone and enter the project
cd OurModel2

# create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# install dependencies
pip install -r requirements.txt

# provide your Hugging Face token (required for speaker diarization)
set HF_TOKEN=hf_xxx          # Windows
# export HF_TOKEN=hf_xxx     # macOS/Linux
```

Then update `ffmpeg_bin_path` in `app.py` if FFmpeg is not at the default location.

## Running

```bash
python app.py
```

The server starts at **http://localhost:8000**. On startup it loads:

1. OpenCV Haar cascade (face detection)
2. Faster-Whisper `small` model
3. pyannote diarization pipeline (if `HF_TOKEN` is set)

Watch the console for `✓` / `⚠` lines confirming which models loaded.

## Usage

1. Open **http://localhost:8000** and allow camera/microphone permissions.
2. **Select a camera** from the dropdown.
3. Click **Start Interview** — the live feed appears with face boxes, and audio recording begins (duration counter updates as chunks arrive).
4. Speak clearly. Record at least **2 seconds** of non-silent audio.
5. Click **Stop & Process** — the UI shows a spinner while the server transcribes and runs diarization.
6. Review the results: summary, full transcript, and detailed per-speaker segments.
7. **Download Transcript** saves a `.txt` file; **New Recording** resets the results panel.

## API Reference

### HTTP

| Method | Path           | Description                                              |
| ------ | -------------- | -------------------------------------------------------- |
| `GET`  | `/`            | Serves `index.html`                                      |
| `GET`  | `/script.js`   | Serves the client script                                 |
| `GET`  | `/status`      | `{ whisper_available, diarization_available, active_sessions }` |

### WebSocket `/face-detection`

- **Client → server:** binary JPEG frame (captured every ~42 ms)
- **Server → client:** `{"faces": [[x, y, w, h], ...]}` — pixel coordinates for each detected face

### WebSocket `/speech-recording`

- **Client → server (binary):** WebM audio chunk (~3 s)
- **Client → server (text):** `STOP_RECORDING` — ends capture and triggers processing
- **Server → client (JSON):**
  - `{"type": "recording", "duration": ..., "message": ...}` — progress while recording
  - `{"type": "processing", "message": ...}` — diarization started
  - `{"type": "result", ...}` — on completion:
    ```json
    {
      "type": "result",
      "success": true,
      "segments": [{"text": "...", "start": 0.0, "end": 2.4, "speaker": "SPEAKER_00"}],
      "full_text": "[SPEAKER_00]: ...",
      "num_speakers": 2,
      "language": "en",
      "duration": 42.5
    }
    ```
  - `{"type": "result", "error": "..."}` — on failure (silent audio, too short, no speech, etc.)

## Configuration

| Setting                    | Where                    | Default     | Notes                                   |
| -------------------------- | ------------------------ | ----------- | --------------------------------------- |
| Whisper model size         | `app.py` (`MODEL_SIZE`)  | `"small"`   | Larger = better quality, slower on CPU  |
| FFmpeg bin path            | `app.py` (line 5)        | local path  | Must exist on Windows for DLL loading   |
| Port                       | `app.py` (`uvicorn.run`) | `8000`      |                                         |
| Frame capture interval     | `script.js`              | `42 ms`     | ~24 fps to the face-detection socket    |
| Audio chunk interval       | `script.js`              | `3000 ms`   | WebM segment length                     |
| Diarization model          | `app.py`                 | `pyannote/speaker-diarization-3.1` | Requires `HF_TOKEN` |
| Minimum audio length       | `app.py`                 | 2.0 s       | Shorter recordings are rejected         |

## Troubleshooting

| Symptom | Fix |
| ------- | --- |
| `✗ Warning: FFmpeg bin folder not found` | Update `ffmpeg_bin_path` in `app.py` to your FFmpeg `bin` directory. |
| `⚠ HF_TOKEN not set. Diarization unavailable.` | Export `HF_TOKEN` with a token that has access to the pyannote models, then restart. |
| `⚠ Whisper failed` | Check network access for the first-time model download; ensure `faster-whisper` installed correctly. |
| `Audio appears to be silent or corrupted` | Check microphone permission and that no other app holds the mic; speak louder during recording. |
| `Insufficient audio... Required: 2.0s minimum` | Record longer before pressing Stop & Process. |
| `No speech detected` | Ensure speech is clear; VAD may filter very quiet or noisy audio. |
| `No cameras found!` | Reconnect the camera, close other apps using it, and reload the page. |
| Permission denied alerts | Click the camera/microphone icon in the address bar → Allow → reload. |
| Face boxes not drawn | Confirm the WebSocket connected (status indicator green) and the selected camera is active. |

## License

No license file is included in this repository.

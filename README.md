# Deepfake with Voice Cloning

A real-time deepfake application that performs simultaneous face swapping and voice cloning. This project features a FastAPI server acting as the backend, handling bi-directional WebSocket streams for both video and audio.

## Features

*   **Real-time Face Swapping:** Uses InsightFace (`inswapper_128.onnx`) with GPU support for high-performance, real-time face replacement on video frames.
*   **Real-time Voice Cloning:** Integrates `faster-whisper` for Speech-to-Text (STT) and Chatterbox TTS for voice cloning.
*   **WebSockets:** Bi-directional streaming for video (JPEG frames) and audio (PCM float32).
*   **REST API:** Endpoints to upload target face images, reference voice audio files, and check system health.

## Endpoints

*   `GET /`: Serves the frontend web interface.
*   `GET /api/status`: Returns system health and readiness status.
*   `POST /api/upload-face`: Uploads the target face image for face swapping.
*   `POST /api/upload-voice`: Uploads the reference audio file for voice cloning.
*   `POST /api/generate-tts`: Generates text-to-speech audio using the cloned voice.
*   `WS /ws/video`: WebSocket endpoint for real-time video stream processing.
*   `WS /ws/audio`: WebSocket endpoint for real-time audio stream processing.

## Setup and Installation

### Prerequisites

*   Python 3.10+
*   CUDA and PyTorch (for GPU acceleration)

### Installation

1.  Clone the repository.
2.  Install the required packages from `requirements.txt`:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: For GPU support, make sure to install the appropriate PyTorch version with CUDA (e.g., `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124`).*

### Running the Server

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

The server will load the ML models (this might take a minute on the first run as it downloads required models). Once ready, the web interface will be accessible at `http://localhost:8000`.

## Model Loading

The application automatically downloads the necessary models on the first run:
*   `inswapper_128.onnx` for face swapping.
*   Chatterbox TTS for voice generation.
*   OpenVoice models (ToneColorConverter) are required for voice cloning.

**Note:** The downloaded models and OpenVoice checkpoints are stored locally and are excluded from version control to prevent pushing large files.

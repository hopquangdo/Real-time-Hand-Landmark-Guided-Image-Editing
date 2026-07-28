# Real-time Gesture-Guided Image Editing

Edit images in real time using hand gestures: hold both hands in an **L shape** (thumb + index finger) to form a rectangular frame — at any angle — around a subject. The area inside the frame gets edited by **FLUX.2 Klein 4B**, and the result follows the frame's position/rotation live.

Two pipelines:

- **Vision pipeline** (client, local): Webcam → MediaPipe Hands → gesture classification → rotated frame fitting — via OpenCV.
- **Generative pipeline** (server, GPU): FastAPI → FLUX.2 Klein 4B inpainting — via `diffusers`.

## Architecture

```
 ┌─────────────────────────────┐          ┌──────────────────────────────┐
 │  client/webcam_client.py    │          │  server/app.py (FastAPI)      │
 │                              │  HTTP    │                                │
 │  Webcam ─▶ MediaPipe Hands   │ ───────▶ │  POST /api/edit               │
 │  ─▶ gesture classify         │  crop +  │  ─▶ FLUX.2 Klein 4B           │
 │  ─▶ fit rotated frame        │  mask +  │      (diffusers inpainting)   │
 │  ─▶ throttle when stable     │  prompt  │  ─▶ edited image (PNG)        │
 │  ◀─ overlay result on frame  │ ◀─────── │                                │
 └─────────────────────────────┘          └──────────────────────────────┘
     runs locally, lightweight               runs on a GPU machine (can be remote)
```

Hand tracking is cheap and needs to run every frame to stay smooth, so it stays local. FLUX diffusion is heavy, so it runs as a separate API — the client only calls it when the frame gesture is held **stable**, not on every frame.

## Setup

```bash
# GPU machine (server)
pip install -r requirements-server.txt

# Webcam machine (client) — can be a different machine
pip install -r requirements-client.txt
```

Copy `.env.example` to `.env` and fill in `API_URL` and `HF_TOKEN` (if the model needs Hugging Face auth).

## Run

```bash
# Server
python -m server.app

# Client
python client/webcam_client.py
```

## Usage

1. Raise both hands, each forming an **L** (thumb + index extended, other fingers curled).
2. Bring the two hands together to form a rectangle around the subject — works at any rotation.
3. Hold still — status turns `stable` and the client sends a request automatically.
4. The edited result is overlaid onto the frame's live position; it hides itself if the frame moves too far from where it was captured.
5. A random prompt from `PROMPT_PRESETS` is picked once per framing session (not on every request).
6. Press `q` to quit.

## Key config (`config.yaml`)

| Setting | Meaning |
|---|---|
| `server.default_strength` | How much the masked area is regenerated vs. kept — lower keeps the original structure/position |
| `server.default_num_inference_steps` | FLUX.2 Klein is step-distilled — needs only a few steps, not 20+ |
| `client.frame_throttle_seconds` | Minimum time between edit requests while the frame is held |
| `client.overlay_max_drift_px` | How far the frame can move before the stale overlay is dropped |
| `client.edit_target_size` | Size (px) the cropped frame is downscaled to before sending |

## API

`POST /api/edit` (multipart/form-data): `image`, `mask`, `prompt`, plus optional `negative_prompt`, `strength`, `guidance_scale`, `num_inference_steps`, `seed`. Returns a PNG with `X-Seed` / `X-Inference-Time-Ms` headers.

`GET /api/health`: returns `status`, `device`, `model_id`.

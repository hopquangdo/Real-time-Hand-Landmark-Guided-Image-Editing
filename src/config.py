import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
    _raw = yaml.safe_load(f)


class ServerSettings(BaseModel):
    """Model/server parameters (config.yaml -> server)."""

    host: str
    port: int

    model_id: str
    device: str | None = None  # None = auto-detect (cuda if available, else cpu)
    torch_dtype: str = "bfloat16"  # bfloat16 | float16 | float32

    default_strength: float = 0.8
    default_guidance_scale: float = 3.5
    default_num_inference_steps: int = 20


class ClientSettings(BaseModel):
    """Webcam client parameters (config.yaml -> client), plus API_URL from .env."""

    camera_index: int = 0
    api_url: str = "http://localhost:8000/api/edit"

    frame_stability_window: int = 8
    frame_stability_threshold_px: float = 15
    frame_min_size_px: int = 60
    frame_throttle_seconds: float = 1.5
    overlay_max_drift_px: float = 40  # if the quad moves past this since capture, drop the stale overlay

    edit_crop_padding_ratio: float = 0.15
    edit_target_size: int = 512


server_settings = ServerSettings(**_raw["server"])
client_settings = ClientSettings(**_raw["client"], api_url=os.environ["API_URL"])

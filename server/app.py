import io
import sys
import time
import random
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from config import server_settings  # noqa: E402
from editing.flux_editor import FluxEditor  # noqa: E402
from prompt import DEFAULT_NEGATIVE_PROMPT  # noqa: E402

from server.schemas import HealthResponse  # noqa: E402

app = FastAPI(title="Gesture-Guided Image Editing API", version="0.1.0")

_editor: FluxEditor | None = None


def get_editor() -> FluxEditor:
    global _editor
    if _editor is None:
        _editor = FluxEditor()
    return _editor


@app.on_event("startup")
def load_model_on_startup():
    print(f"Loading {server_settings.model_id} onto {server_settings.device or 'auto'}...")
    get_editor()
    print("Model loaded, server ready.")


@app.get("/api/health", response_model=HealthResponse)
def health():
    editor = get_editor()
    return HealthResponse(status="ok", device=editor.device, model_id=editor.model_id)


@app.post("/api/edit")
async def edit_image(
    image: UploadFile = File(..., description="Source frame, PNG/JPEG"),
    mask: UploadFile = File(..., description="Grayscale mask, white = region to edit"),
    prompt: str = Form(..., description="Text instruction describing the desired edit"),
    negative_prompt: str | None = Form(None, description="What to avoid in the result"),
    strength: float = Form(server_settings.default_strength, ge=0.0, le=1.0, description="0=no change, 1=full regeneration of masked area"),
    guidance_scale: float = Form(server_settings.default_guidance_scale, ge=0.0, le=20.0, description="Prompt adherence strength"),
    num_inference_steps: int = Form(server_settings.default_num_inference_steps, ge=1, le=100, description="Diffusion steps, higher=slower/better"),
    seed: int | None = Form(None, description="RNG seed; random if omitted"),
):
    try:
        image_bytes = await image.read()
        mask_bytes = await mask.read()
        src_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image/mask upload: {e}")

    used_seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    resolved_negative_prompt = negative_prompt if negative_prompt is not None else DEFAULT_NEGATIVE_PROMPT
    editor = get_editor()

    start = time.perf_counter()
    result = editor.edit(
        image=src_img,
        mask=mask_img,
        prompt=prompt,
        negative_prompt=resolved_negative_prompt,
        strength=strength,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    buf.seek(0)

    headers = {
        "X-Seed": str(used_seed),
        "X-Inference-Time-Ms": f"{elapsed_ms:.1f}",
        "X-Width": str(result.width),
        "X-Height": str(result.height),
    }
    return StreamingResponse(buf, media_type="image/png", headers=headers)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=server_settings.host, port=server_settings.port)

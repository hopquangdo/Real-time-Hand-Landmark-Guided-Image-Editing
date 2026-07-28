from pydantic import BaseModel, Field


class EditParams(BaseModel):
    """Parameters accepted alongside the image/mask multipart fields on POST /api/edit."""

    prompt: str = Field(..., description="Text instruction describing the desired edit, e.g. 'turn sky into sunset'")
    negative_prompt: str | None = Field(None, description="Optional text describing what to avoid in the result")
    strength: float = Field(0.8, ge=0.0, le=1.0, description="How much the masked region is allowed to change (0=no change, 1=full regeneration)")
    guidance_scale: float = Field(3.5, ge=0.0, le=20.0, description="How strictly the model follows the prompt; higher = more literal, less creative")
    num_inference_steps: int = Field(20, ge=1, le=100, description="Diffusion denoising steps; higher = better quality, slower")
    seed: int | None = Field(None, description="Optional RNG seed for reproducible results")


class EditResponse(BaseModel):
    """Metadata returned in the response header/JSON sidecar; the edited image itself is the response body (image/png)."""

    width: int
    height: int
    prompt: str
    seed: int
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    device: str
    model_id: str

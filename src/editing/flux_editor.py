import inspect

import torch
from PIL import Image
from diffusers import AutoPipelineForInpainting, DiffusionPipeline

from config import server_settings

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class FluxEditor:
    def __init__(self, model_id=None, device=None, dtype=None):
        self.model_id = model_id or server_settings.model_id
        self.device = device or server_settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
        resolved_dtype = _DTYPE_MAP[dtype or server_settings.torch_dtype]

        try:
            self.pipe = AutoPipelineForInpainting.from_pretrained(self.model_id, torch_dtype=resolved_dtype)
        except ValueError:
            # AutoPipelineForInpainting only works for pipeline classes it has a task
            # mapping for. Brand-new releases (e.g. FLUX.2 Klein) may not be registered
            # yet, so fall back to resolving whatever pipeline class the repo declares
            # in its model_index.json directly.
            self.pipe = DiffusionPipeline.from_pretrained(self.model_id, torch_dtype=resolved_dtype)

        self.pipe.to(self.device)
        self._call_params = set(inspect.signature(self.pipe.__call__).parameters)

    def edit(self, image: Image.Image, mask: Image.Image, prompt: str, negative_prompt=None,
              strength=None, guidance_scale=None, num_inference_steps=None):
        kwargs = {
            "prompt": prompt,
            "image": image,
            "mask_image": mask,
            "strength": strength if strength is not None else server_settings.default_strength,
            "guidance_scale": guidance_scale if guidance_scale is not None else server_settings.default_guidance_scale,
            "num_inference_steps": num_inference_steps if num_inference_steps is not None else server_settings.default_num_inference_steps,
            "negative_prompt": negative_prompt,
        }
        # Drop kwargs the resolved pipeline class doesn't actually accept
        # (e.g. some pipelines have no mask_image/negative_prompt param).
        kwargs = {k: v for k, v in kwargs.items() if v is not None and k in self._call_params}

        result = self.pipe(**kwargs)
        return result.images[0]

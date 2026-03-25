"""
ai_model.py — AI (Inpainting) Module

Loads the Stable Diffusion Inpainting model and performs
outpainting (gap filling) inferences.
"""

import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from typing import Optional


class InpaintingModel:
    """Manages the Stable Diffusion Inpainting model.

    Runs on CUDA if a GPU is available, else on CPU.
    Loads using float16 (GPU) or float32 (CPU) precision.

    Attributes:
        device: The device the model runs on ("cuda" or "cpu").
        pipe: The StableDiffusionInpaintPipeline object.
    """

    # Target model ID (Hugging Face)
    MODEL_ID: str = "runwayml/stable-diffusion-inpainting"
    # Local model path (checks here first before downloading)
    LOCAL_MODEL_PATH: str = "./models/runwayml/stable-diffusion-inpainting"

    def __init__(self) -> None:
        """Loads the model to the detected device (GPU/CPU). Prefers local model."""
        import os
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Check for local folder first
        if os.path.exists(self.LOCAL_MODEL_PATH):
            model_path = self.LOCAL_MODEL_PATH
            print(f"[ai_model] Local model found, loading: {model_path}")
        else:
            model_path = self.MODEL_ID
            print(f"[ai_model] Local model not found, downloading from Hugging Face: {model_path}")

        print(f"[ai_model] Device: {self.device} | Data type: {dtype}")

        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
        self.pipe = self.pipe.to(self.device)

        # Memory optimization
        if self.device == "cuda":
            self.pipe.enable_attention_slicing()

        print("[ai_model] Model successfully loaded.")

    def generate(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        target_size: Optional[tuple] = None,
    ) -> Image.Image:
        """Performs inpainting/outpainting inference.

        Args:
            image: Model input (512x512 RGB canvas).
            mask: Inpainting mask (512x512, white=fill, black=preserve).
            prompt: Text description for the content to generate.
            negative_prompt: Negative prompt for undesired elements.
            num_inference_steps: Number of diffusion steps (default 50).
            guidance_scale: Classifier-free guidance scale (default 7.5).
            target_size: Target size to resize the result (w, h).
                         If None, returns 512x512.

        Returns:
            Generated PIL Image object.
        """
        # Ensure inputs are in RGB format
        image = image.convert("RGB")
        mask = mask.convert("RGB")

        # Default negative prompt
        if negative_prompt is None:
            negative_prompt = (
                "blurry, low quality, distorted, artifacts, "
                "watermark, text, logo"
            )

        print(f"[ai_model] Inference starting — steps: {num_inference_steps}, "
              f"guidance: {guidance_scale}")

        # Pipeline call
        result = self.pipe(
            prompt=prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
        ).images[0]

        # Resize to target size (if provided)
        if target_size is not None:
            result = result.resize(target_size, Image.LANCZOS)
            print(f"[ai_model] Result scaled to {target_size}.")

        print("[ai_model] Inference completed.")
        return result

"""
image_utils.py — Image Processing Module

This module contains functions for resizing images, expanding the canvas 
(for outpainting), and generating masks for the inpainting model.
"""

from PIL import Image, ImageFilter
from typing import Tuple


# Stable Diffusion Inpainting model expects a 512x512 resolution input
MODEL_INPUT_SIZE: int = 512


def resize_image(image: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resizes the image to the target dimensions (simple resize).

    Args:
        image: Source PIL Image object.
        target_w: Target width in pixels.
        target_h: Target height in pixels.

    Returns:
        Resized PIL Image object.
    """
    resized = image.resize((target_w, target_h), Image.LANCZOS)
    return resized


def expand_canvas(
    image: Image.Image,
    target_w: int,
    target_h: int,
) -> Tuple[Image.Image, Image.Image, Tuple[int, int]]:
    """Centers the image on a larger canvas and generates an inpainting mask.

    The original image is placed in the center of the canvas. The empty areas
    are filled with a blurred version of the image to provide the model with
    better color and structural context for generation.

    Mask rules:
        - White (255): Area to be generated/filled (empty edges).
        - Black (0): Area to be preserved (original image).

    Args:
        image: Source PIL Image object.
        target_w: Target canvas width in pixels.
        target_h: Target canvas height in pixels.

    Returns:
        Tuple[Image.Image, Image.Image, Tuple[int, int]]:
            - canvas: The canvas with the original image centered.
            - mask: The inpainting mask (white=fill, black=keep).
            - offset: The (x, y) placement coordinates of the original image.
    """
    orig_w, orig_h = image.size

    # If the original image is already larger than or equal to the target size, just resize it
    if orig_w >= target_w and orig_h >= target_h:
        return image.resize((target_w, target_h), Image.LANCZOS), \
            Image.new("RGB", (target_w, target_h), (0, 0, 0)), (0, 0)

    # Calculate offset to center the image
    offset_x = max(0, (target_w - orig_w) // 2)
    offset_y = max(0, (target_h - orig_h) // 2)

    # --- Canvas Creation ---
    # We fill the background with a stretched and heavily blurred version of the original image.
    # This helps the model maintain consistent colors and textures near the edges.
    background = image.resize((target_w, target_h), Image.LANCZOS)
    background = background.filter(ImageFilter.GaussianBlur(radius=20))

    canvas = background.copy()
    canvas.paste(image, (offset_x, offset_y))

    # --- Mask Creation ---
    # Start with a fully white canvas (generate everywhere), then make the original image area black (preserve)
    mask = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    black_rect = Image.new("RGB", (orig_w, orig_h), (0, 0, 0))
    mask.paste(black_rect, (offset_x, offset_y))

    return canvas, mask, (offset_x, offset_y)


def process_image(
    image: Image.Image,
    target_w: int,
    target_h: int,
) -> dict:
    """Processes the image based on the target dimensions and prepares data for next steps.

    If shrinking, it directly returns the resized result.
    If expanding, it prepares the canvas, mask, and model inputs for outpainting.

    Args:
        image: Source PIL Image object.
        target_w: Target width in pixels.
        target_h: Target height in pixels.

    Returns:
        dict:
            - "action": "shrink" or "expand"
            - "result": The final image if shrinking.
            - "model_input", "model_mask", "target_size", "offset":
              Model inputs and original image offset if expanding.
            - "canvas_preview", "mask_preview":
              Previews in original target dimensions if expanding.
    """
    image = image.convert("RGB")
    orig_w, orig_h = image.size

    # Shrink check (if target dimension is smaller or equal)
    if target_w <= orig_w and target_h <= orig_h:
        return {
            "action": "shrink",
            "result": resize_image(image, target_w, target_h),
        }

    # Expanding required — outpainting
    canvas, mask, offset = expand_canvas(image, target_w, target_h)
    
    # Scale inputs to the size expected by the model (512x512)
    model_input = canvas.resize(
        (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.LANCZOS
    )
    model_mask = mask.resize(
        (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.NEAREST
    )

    return {
        "action": "expand",
        "model_input": model_input,
        "model_mask": model_mask,
        "target_size": (target_w, target_h),
        "offset": offset,
        "canvas_preview": canvas,
        "mask_preview": mask,
    }

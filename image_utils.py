"""
This module contains functions for resizing images, expanding the canvas 
(for outpainting), and generating masks for the inpainting model.
"""

from PIL import Image, ImageFilter
from typing import Tuple
import cv2
import numpy as np
import time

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


def expand_with_opencv(
    image: Image.Image,
    target_w: int,
    target_h: int,
    border_mode: str
) -> Image.Image:
    """Uses OpenCV copyMakeBorder to extrapolate borders without AI.

    Args:
        image: Source PIL Image object.
        target_w: Target width.
        target_h: Target height.
        border_mode: One of "replicate", "reflect", or "wrap".

    Returns:
        The bordered PIL Image object.
    """
    orig_w, orig_h = image.size

    # Simply resize if boundaries are within bounds
    if orig_w >= target_w and orig_h >= target_h:
        return image.resize((target_w, target_h), Image.LANCZOS)

    # Convert PIL Image to OpenCV (NumPy array RGB -> BGR)
    img_np = np.array(image)
    if img_np.shape[2] == 4: # If true RGBA, convert to RGB
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB)
    
    cv_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Calculate padding
    pad_w = max(0, target_w - orig_w)
    pad_h = max(0, target_h - orig_h)

    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    # Determine OpenCV border type
    border_type = cv2.BORDER_CONSTANT
    if border_mode == "replicate":
        border_type = cv2.BORDER_REPLICATE
    elif border_mode == "reflect":
        border_type = cv2.BORDER_REFLECT_101
    elif border_mode == "wrap":
        border_type = cv2.BORDER_WRAP

    # Apply padding
    bordered_img = cv2.copyMakeBorder(
        cv_img, top, bottom, left, right, border_type
    )

    # Convert back to PIL Image (BGR -> RGB)
    rgb_img = cv2.cvtColor(bordered_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_img)


# ────────────────────────────────────────────
# Manual Resize Algorithms (Educational)
# ────────────────────────────────────────────

def resize_nearest(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Nearest Neighbor Interpolation — manual implementation.

    For each pixel in the output image, finds the spatially closest pixel
    in the source image and copies its color directly.

    Algorithm:
        output[i, j] = input[round(i * src_h / new_h), round(j * src_w / new_w)]

    Fast but produces blocky/pixelated results when enlarging.

    Args:
        image: Source image as NumPy array (H, W, C).
        new_w: Target width in pixels.
        new_h: Target height in pixels.

    Returns:
        Resized NumPy array (new_h, new_w, C).
    """
    h, w, c = image.shape
    result = np.zeros((new_h, new_w, c), dtype=np.uint8)

    for i in range(new_h):
        for j in range(new_w):
            # Map output pixel (j, i) back to source pixel coordinates
            x = int(j * w / new_w)
            y = int(i * h / new_h)
            # Directly copy the nearest pixel value
            result[i, j] = image[y, x]

    return result


def resize_bilinear(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Bilinear Interpolation — manual implementation.

    For each output pixel, calculates a weighted average of the 4 surrounding
    source pixels (Q11, Q21, Q12, Q22) based on fractional distances (dx, dy).

    Formula:
        result = Q11*(1-dx)*(1-dy) + Q21*dx*(1-dy) + Q12*(1-dx)*dy + Q22*dx*dy

    Where:
        - (x, y) is the mapped floating-point coordinate in the source image
        - Q11 = source[y1, x1]  (top-left neighbor)
        - Q21 = source[y1, x2]  (top-right neighbor)
        - Q12 = source[y2, x1]  (bottom-left neighbor)
        - Q22 = source[y2, x2]  (bottom-right neighbor)
        - dx = x - x1  (horizontal fractional offset)
        - dy = y - y1  (vertical fractional offset)

    Produces smooth color gradients but is slower due to 4-pixel interpolation.

    Args:
        image: Source image as NumPy array (H, W, C).
        new_w: Target width in pixels.
        new_h: Target height in pixels.

    Returns:
        Resized NumPy array (new_h, new_w, C).
    """
    h, w, c = image.shape
    result = np.zeros((new_h, new_w, c), dtype=np.uint8)

    for i in range(new_h):
        for j in range(new_w):
            # Map output pixel to floating-point source coordinates
            x = (j * (w - 1)) / (new_w - 1) if new_w > 1 else 0
            y = (i * (h - 1)) / (new_h - 1) if new_h > 1 else 0

            # Integer part — top-left corner of the 2x2 neighborhood
            x1 = int(x)
            y1 = int(y)
            # Bottom-right corner (clamped to image boundary)
            x2 = min(x1 + 1, w - 1)
            y2 = min(y1 + 1, h - 1)

            # Fractional offsets (how far from the top-left corner)
            dx = x - x1
            dy = y - y1

            # The 4 neighboring pixels
            Q11 = image[y1, x1]  # top-left
            Q21 = image[y1, x2]  # top-right
            Q12 = image[y2, x1]  # bottom-left
            Q22 = image[y2, x2]  # bottom-right

            # Weighted average based on distances
            result[i, j] = (
                Q11 * (1 - dx) * (1 - dy) +
                Q21 * dx * (1 - dy) +
                Q12 * (1 - dx) * dy +
                Q22 * dx * dy
            )

    return result


def resize_with_algorithm(
    image: Image.Image,
    target_w: int,
    target_h: int,
    algorithm: str
) -> Tuple[Image.Image, float]:
    """Resizes an image using the specified manual algorithm.

    Wraps resize_nearest and resize_bilinear with PIL↔NumPy conversion
    and execution time measurement.

    Args:
        image: Source PIL Image object.
        target_w: Target width.
        target_h: Target height.
        algorithm: "nearest" or "bilinear".

    Returns:
        Tuple of (resized PIL Image, elapsed time in seconds).
    """
    # PIL -> NumPy (RGB)
    img_np = np.array(image.convert("RGB"))

    start = time.perf_counter()

    if algorithm == "nearest":
        result_np = resize_nearest(img_np, target_w, target_h)
    else:
        result_np = resize_bilinear(img_np, target_w, target_h)

    elapsed = time.perf_counter() - start

    return Image.fromarray(result_np), elapsed

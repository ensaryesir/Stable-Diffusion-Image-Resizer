"""
Takes an image, target dimensions, and prompt from the user.
Manages expanding (AI outpainting) or shrinking processes.
"""

import gradio as gr
from PIL import Image
from typing import Optional, Tuple

from image_utils import process_image
from ai_model import InpaintingModel


# ────────────────────────────────────────────
# Model — lazy loaded on first request
# ────────────────────────────────────────────
_model: Optional[InpaintingModel] = None


def _get_model() -> InpaintingModel:
    """Lazy-loads the model (loads on first call, then returns from cache)."""
    global _model
    if _model is None:
        _model = InpaintingModel()
    return _model


# ────────────────────────────────────────────
# Helper Functions
# ────────────────────────────────────────────
def on_image_upload(image: Optional[Image.Image]):
    """Displays original size and updates sliders when an image is uploaded.

    Args:
        image: Uploaded source image.

    Returns:
        (size_info, target_w, target_h)
    """
    if image is None:
        return "No image uploaded yet.", 768, 768

    w, h = image.size
    info = f"📷 Original Size: **{w} × {h}** pixels"
    return info, w, h


# ────────────────────────────────────────────
# Business Logic Functions
# ────────────────────────────────────────────
def preview_handler(
    image: Optional[Image.Image],
    target_w: int,
    target_h: int,
    expansion_method: str = "AI Outpainting",
) -> Tuple[Optional[Image.Image], Optional[Image.Image], str]:
    """Preview: Generates canvas and mask images or performs border extrapolation.

    Args:
        image: Uploaded source image.
        target_w: Target width.
        target_h: Target height.
        expansion_method: How to expand borders.

    Returns:
        (canvas_preview | resized, mask_preview | None, info_text)
    """
    if image is None:
        return None, None, "⚠️ Please upload an image."

    orig_w, orig_h = image.size
    result = process_image(image, target_w, target_h)

    if result["action"] == "shrink":
        info = (
            f"📐 Shrink: {orig_w}×{orig_h} → {target_w}×{target_h}\n"
            "✅ No AI needed — result is ready. "
            "Right-click the image to download."
        )
        return result["result"], None, info

    if expansion_method.startswith("Resize:"):
        algorithm = "nearest" if "Nearest" in expansion_method else "bilinear"
        from image_utils import resize_with_algorithm
        resized_result, elapsed = resize_with_algorithm(image, target_w, target_h, algorithm)
        info = (
            f"📐 Resize ({algorithm}): {orig_w}×{orig_h} → {target_w}×{target_h}\n"
            f"⏱️ Processing time: {elapsed:.4f} seconds\n"
            "✅ Result is ready. Right-click the image to download."
        )
        return resized_result, None, info

    if expansion_method.startswith("Border:"):
        border_mode = expansion_method.split(": ")[-1].lower()
        from image_utils import expand_with_opencv
        bordered_result = expand_with_opencv(image, target_w, target_h, border_mode)
        info = (
            f"📐 Expand ({border_mode}): {orig_w}×{orig_h} → {target_w}×{target_h}\n"
            "✅ Result is ready. Right-click the image to download."
        )
        return bordered_result, None, info

    # Expand — preview
    info = (
        f"🔍 Expand: {orig_w}×{orig_h} → {target_w}×{target_h}\n"
        "White areas will be filled by AI.\n"
        "Enter a prompt and click the '🚀 Generative Fill' button."
    )
    return result["canvas_preview"], result["mask_preview"], info


def generate_handler(
    image: Optional[Image.Image],
    target_w: int,
    target_h: int,
    expansion_method: str,
    prompt: str,
    negative_prompt: str,
    num_steps: int,
    guidance_scale: float,
) -> Tuple[Optional[Image.Image], str]:
    """Starts the outpainting process and returns the result.

    Args:
        image: Source image.
        target_w: Target width.
        target_h: Target height.
        expansion_method: How to expand borders.
        prompt: Text description for AI.
        negative_prompt: Undesired elements.
        num_steps: Number of diffusion steps.
        guidance_scale: Guidance scale.

    Returns:
        (result_image, status_text)
    """
    if image is None:
        return None, "⚠️ Please upload an image."

    orig_w, orig_h = image.size
    result = process_image(image, target_w, target_h)

    # If shrinking, return immediately
    if result["action"] == "shrink":
        return (
            result["result"],
            f"✅ Shrink completed: {orig_w}×{orig_h} → "
            f"{target_w}×{target_h} (AI not needed).",
        )

    # If manual resize algorithm is chosen
    if expansion_method.startswith("Resize:"):
        algorithm = "nearest" if "Nearest" in expansion_method else "bilinear"
        from image_utils import resize_with_algorithm
        resized_result, elapsed = resize_with_algorithm(image, target_w, target_h, algorithm)
        return (
            resized_result,
            f"✅ Resize ({algorithm}) completed: {orig_w}×{orig_h} → "
            f"{target_w}×{target_h} | ⏱️ {elapsed:.4f}s",
        )

    # If OpenCV border expansion is chosen
    if expansion_method.startswith("Border:"):
        border_mode = expansion_method.split(": ")[-1].lower()
        from image_utils import expand_with_opencv
        bordered_result = expand_with_opencv(image, target_w, target_h, border_mode)
        return (
            bordered_result,
            f"✅ Expand ({border_mode}) completed: {orig_w}×{orig_h} → "
            f"{target_w}×{target_h}",
        )

    # Expanding — run model
    if not prompt.strip():
        return None, "⚠️ Please enter a prompt for expanding."

    model = _get_model()
    output = model.generate(
        image=result["model_input"],
        mask=result["model_mask"],
        prompt=prompt,
        negative_prompt=negative_prompt if negative_prompt.strip() else None,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        target_size=result["target_size"],
    )

    # Paste the original high-resolution image precisely over the generated
    # result to preserve 100% of the original pixels and dimensions.
    output.paste(image, result["offset"])

    return (
        output,
        f"✅ Outpainting completed: {orig_w}×{orig_h} → "
        f"{target_w}×{target_h}",
    )


# ────────────────────────────────────────────
# Gradio UI
# ────────────────────────────────────────────
def create_ui() -> gr.Blocks:
    """Creates and returns the Gradio Blocks UI."""

    with gr.Blocks() as demo:

        gr.Markdown(
            "# 🎨 Stable Diffusion Image Resizer\n"
            "**Shrink** or **Expand** your images — let **AI** fill "
            "the empty spaces during expansion!"
        )

        with gr.Row():
            # ── Left panel: Inputs ──
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="📷 Upload Image",
                    type="pil",
                )

                # Original size display
                size_info = gr.Markdown(
                    value="No image uploaded yet.",
                )

                gr.Markdown("### 📐 Target Dimensions")
                gr.Markdown(
                    "*Smaller than original → Shrink | "
                    "Larger than original → AI Expand*"
                )
                target_w = gr.Slider(
                    label="Width (px)",
                    minimum=64,
                    maximum=2048,
                    step=8,
                    value=768,
                )
                target_h = gr.Slider(
                    label="Height (px)",
                    minimum=64,
                    maximum=2048,
                    step=8,
                    value=768,
                )

                expansion_method = gr.Dropdown(
                    choices=[
                        "AI Outpainting",
                        "Resize: Nearest Neighbor",
                        "Resize: Bilinear",
                        "Border: Replicate",
                        "Border: Reflect",
                        "Border: Wrap",
                    ],
                    value="AI Outpainting",
                    label="Expansion Method",
                    info=(
                        "AI Outpainting: Generates new content with Stable Diffusion.\n"
                        "Resize: Scales the entire image (Nearest=fast/pixelated, Bilinear=smooth).\n"
                        "Border: Extends image edges using mathematical rules (Replicate/Reflect/Wrap)."
                    )
                )

                with gr.Row():
                    preview_btn = gr.Button(
                        "👁️ Preview Canvas", variant="secondary"
                    )
                    generate_btn = gr.Button(
                        "🚀 Generative Fill", variant="primary"
                    )

                with gr.Accordion(
                    "🤖 AI Settings (only required for expansion)", open=False
                ):
                    prompt = gr.Textbox(
                        label="Prompt",
                        placeholder=(
                            "Describe the empty areas, e.g: "
                            "'a beautiful landscape with mountains'"
                        ),
                        lines=2,
                    )
                    negative_prompt = gr.Textbox(
                        label="Negative Prompt",
                        placeholder="Undesired elements, e.g: 'blurry, text, watermark'",
                        lines=1,
                    )
                    num_steps = gr.Slider(
                        label="Inference Steps",
                        minimum=10,
                        maximum=150,
                        step=5,
                        value=60,
                    )
                    guidance_scale = gr.Slider(
                        label="Guidance Scale (CFG)",
                        minimum=1.0,
                        maximum=20.0,
                        step=0.5,
                        value=7.5,
                    )

            # ── Right panel: Outputs ──
            with gr.Column(scale=1):
                info_text = gr.Textbox(
                    label="ℹ️ Status",
                    interactive=False,
                    lines=3,
                )
                canvas_output = gr.Image(
                    label="🖼️ Result / Output",
                )
                mask_output = gr.Image(
                    label="🎭 Mask Preview (during expansion)",
                )

        # ── Trigger size info and slider update on upload ──
        input_image.change(
            fn=on_image_upload,
            inputs=[input_image],
            outputs=[size_info, target_w, target_h],
        )

        # ── Button events ──
        preview_btn.click(
            fn=preview_handler,
            inputs=[input_image, target_w, target_h, expansion_method],
            outputs=[canvas_output, mask_output, info_text],
        )

        generate_btn.click(
            fn=generate_handler,
            inputs=[
                input_image,
                target_w,
                target_h,
                expansion_method,
                prompt,
                negative_prompt,
                num_steps,
                guidance_scale,
            ],
            outputs=[canvas_output, info_text],
        )

    return demo


# ────────────────────────────────────────────
# Entry Point
# ────────────────────────────────────────────
if __name__ == "__main__":
    ui = create_ui()
    ui.launch(share=False)

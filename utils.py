"""
Utility functions for MPS-accelerated image generation.
"""
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List
import torch
from PIL import Image, PngImagePlugin


def setup_mps_device() -> torch.device:
    """
    Configure and return the MPS device for Apple Silicon.

    Returns:
        torch.device: MPS device if available, otherwise CPU
    """
    if not torch.backends.mps.is_available():
        print("⚠️  MPS not available. Falling back to CPU.")
        if not torch.backends.mps.is_built():
            print("   MPS not built into PyTorch. Please install PyTorch with MPS support.")
        return torch.device("cpu")

    print("✓ MPS device detected and configured")
    return torch.device("mps")


def check_memory_available() -> float:
    """
    Check available system memory (in GB).

    Returns:
        float: Available memory in gigabytes
    """
    import psutil
    available_gb = psutil.virtual_memory().available / (1024 ** 3)
    return available_gb


def setup_output_directory(base_dir: str = "outputs") -> Path:
    """
    Create and return output directory with timestamp.

    Args:
        base_dir: Base directory name for outputs

    Returns:
        Path: Path to the created output directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_image_with_metadata(
    image: Image.Image,
    output_path: Path,
    prompt: str,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    **kwargs
) -> Path:
    """
    Save image with generation metadata embedded.

    Args:
        image: PIL Image to save
        output_path: Path where image should be saved
        prompt: Generation prompt
        negative_prompt: Negative prompt if used
        seed: Random seed used
        steps: Number of inference steps
        guidance_scale: Guidance scale value
        **kwargs: Additional metadata to embed

    Returns:
        Path: Path to saved image
    """
    # Create PNG metadata
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("prompt", prompt)

    if negative_prompt:
        metadata.add_text("negative_prompt", negative_prompt)
    if seed is not None:
        metadata.add_text("seed", str(seed))
    if steps is not None:
        metadata.add_text("steps", str(steps))
    if guidance_scale is not None:
        metadata.add_text("guidance_scale", str(guidance_scale))

    # Add any additional metadata
    for key, value in kwargs.items():
        metadata.add_text(key, str(value))

    metadata.add_text("generated_at", datetime.now().isoformat())
    metadata.add_text("device", "mps")

    # Save image
    image.save(output_path, pnginfo=metadata)
    return output_path


def generate_filename(
    prefix: str = "generated",
    seed: Optional[int] = None,
    index: Optional[int] = None
) -> str:
    """
    Generate a filename for the output image.

    Args:
        prefix: Prefix for the filename
        seed: Random seed (included in filename if provided)
        index: Image index for batch generation

    Returns:
        str: Generated filename
    """
    parts = [prefix]

    if seed is not None:
        parts.append(f"seed{seed}")
    if index is not None:
        parts.append(f"{index:04d}")

    parts.append(datetime.now().strftime("%H%M%S"))

    return "_".join(parts) + ".png"


def optimize_for_mps():
    """
    Apply optimizations for MPS backend.
    """
    # Disable TF32 for MPS (not applicable but good practice)
    torch.backends.cuda.matmul.allow_tf32 = False

    # Set memory allocation strategy
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"


def print_generation_info(
    mode: str,
    prompt: str,
    negative_prompt: Optional[str],
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    num_images: int,
    seed: Optional[int] = None
):
    """
    Print formatted generation information.
    """
    print("\n" + "=" * 70)
    print(f"🎨 Generation Mode: {mode.upper()}")
    print("=" * 70)
    print(f"Prompt: {prompt}")
    if negative_prompt:
        print(f"Negative: {negative_prompt}")
    print(f"Size: {width}x{height}")
    print(f"Steps: {steps} | Guidance: {guidance_scale}")
    print(f"Images: {num_images}")
    if seed is not None:
        print(f"Seed: {seed}")
    print("=" * 70 + "\n")


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.

    Args:
        seconds: Time in seconds

    Returns:
        str: Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"

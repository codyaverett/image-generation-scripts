#!/usr/bin/env python3
"""
MPS-Accelerated Stable Diffusion Image Generation for Apple Silicon.

Supports text-to-image, image-to-image, and batch generation optimized for M1/M2/M3 Macs.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Optional, List

import torch
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from PIL import Image

from utils import (
    setup_mps_device,
    setup_output_directory,
    save_image_with_metadata,
    generate_filename,
    optimize_for_mps,
    print_generation_info,
    format_time,
)


class MPSImageGenerator:
    """Main class for MPS-accelerated image generation."""

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the image generator.

        Args:
            model_id: HuggingFace model ID
            device: Torch device (auto-detected if None)
        """
        self.model_id = model_id
        self.device = device or setup_mps_device()
        self.txt2img_pipe = None
        self.img2img_pipe = None

        # Apply MPS optimizations
        optimize_for_mps()

    def load_txt2img_pipeline(self):
        """Load the text-to-image pipeline."""
        if self.txt2img_pipe is None:
            print(f"📦 Loading Stable Diffusion model: {self.model_id}")
            print("   (This may take a few minutes on first run...)")

            self.txt2img_pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.device.type == "mps" else torch.float32,
                safety_checker=None,  # Disable for performance
            )
            self.txt2img_pipe = self.txt2img_pipe.to(self.device)

            # Enable memory optimizations
            self.txt2img_pipe.enable_attention_slicing()

            print("✓ Model loaded successfully\n")

    def load_img2img_pipeline(self):
        """Load the image-to-image pipeline."""
        if self.img2img_pipe is None:
            print(f"📦 Loading Stable Diffusion img2img model: {self.model_id}")
            print("   (This may take a few minutes on first run...)")

            self.img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.device.type == "mps" else torch.float32,
                safety_checker=None,
            )
            self.img2img_pipe = self.img2img_pipe.to(self.device)

            # Enable memory optimizations
            self.img2img_pipe.enable_attention_slicing()

            print("✓ Model loaded successfully\n")

    def generate_text_to_image(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images: int = 1,
        seed: Optional[int] = None,
        output_dir: Optional[Path] = None,
    ) -> List[Path]:
        """
        Generate images from text prompts.

        Args:
            prompt: Text description of desired image
            negative_prompt: Things to avoid in the image
            width: Image width (must be multiple of 8)
            height: Image height (must be multiple of 8)
            num_inference_steps: Number of denoising steps (more = better quality)
            guidance_scale: How closely to follow prompt (7-12 recommended)
            num_images: Number of images to generate
            seed: Random seed for reproducibility
            output_dir: Directory to save images

        Returns:
            List of paths to generated images
        """
        self.load_txt2img_pipeline()

        if output_dir is None:
            output_dir = setup_output_directory()

        print_generation_info(
            "text-to-image",
            prompt,
            negative_prompt,
            width,
            height,
            num_inference_steps,
            guidance_scale,
            num_images,
            seed,
        )

        generated_paths = []
        total_start = time.time()

        for i in range(num_images):
            # Set seed for this image
            current_seed = seed + i if seed is not None else None
            generator = None
            if current_seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(current_seed)

            print(f"🎨 Generating image {i+1}/{num_images}...", end=" ", flush=True)
            start_time = time.time()

            # Generate image
            with torch.inference_mode():
                result = self.txt2img_pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )

            image = result.images[0]
            elapsed = time.time() - start_time

            # Save image
            filename = generate_filename("txt2img", current_seed, i)
            output_path = output_dir / filename
            save_image_with_metadata(
                image,
                output_path,
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=current_seed,
                steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                mode="txt2img",
            )

            generated_paths.append(output_path)
            print(f"✓ Done in {format_time(elapsed)}")
            print(f"   Saved: {output_path}")

        total_time = time.time() - total_start
        print(f"\n✅ Generated {num_images} image(s) in {format_time(total_time)}")
        print(f"📁 Output directory: {output_dir}\n")

        return generated_paths

    def generate_image_to_image(
        self,
        prompt: str,
        input_image: Image.Image,
        negative_prompt: Optional[str] = None,
        strength: float = 0.75,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images: int = 1,
        seed: Optional[int] = None,
        output_dir: Optional[Path] = None,
    ) -> List[Path]:
        """
        Transform existing images based on text prompts.

        Args:
            prompt: Text description of desired transformation
            input_image: PIL Image to transform
            negative_prompt: Things to avoid in the transformation
            strength: How much to transform (0.0-1.0, higher = more change)
            num_inference_steps: Number of denoising steps
            guidance_scale: How closely to follow prompt
            num_images: Number of variations to generate
            seed: Random seed for reproducibility
            output_dir: Directory to save images

        Returns:
            List of paths to generated images
        """
        self.load_img2img_pipeline()

        if output_dir is None:
            output_dir = setup_output_directory()

        width, height = input_image.size
        print_generation_info(
            "image-to-image",
            prompt,
            negative_prompt,
            width,
            height,
            num_inference_steps,
            guidance_scale,
            num_images,
            seed,
        )
        print(f"Strength: {strength}\n")

        generated_paths = []
        total_start = time.time()

        for i in range(num_images):
            # Set seed for this image
            current_seed = seed + i if seed is not None else None
            generator = None
            if current_seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(current_seed)

            print(f"🎨 Generating image {i+1}/{num_images}...", end=" ", flush=True)
            start_time = time.time()

            # Generate image
            with torch.inference_mode():
                result = self.img2img_pipe(
                    prompt=prompt,
                    image=input_image,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )

            image = result.images[0]
            elapsed = time.time() - start_time

            # Save image
            filename = generate_filename("img2img", current_seed, i)
            output_path = output_dir / filename
            save_image_with_metadata(
                image,
                output_path,
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=current_seed,
                steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
                width=width,
                height=height,
                mode="img2img",
            )

            generated_paths.append(output_path)
            print(f"✓ Done in {format_time(elapsed)}")
            print(f"   Saved: {output_path}")

        total_time = time.time() - total_start
        print(f"\n✅ Generated {num_images} image(s) in {format_time(total_time)}")
        print(f"📁 Output directory: {output_dir}\n")

        return generated_paths


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="MPS-Accelerated Stable Diffusion for Apple Silicon",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate image from text
  python generate.py txt2img "a beautiful sunset over mountains"

  # Generate with specific parameters
  python generate.py txt2img "a cat in space" --steps 30 --width 768 --height 768

  # Generate multiple variations
  python generate.py txt2img "abstract art" --num-images 4 --seed 42

  # Transform an existing image
  python generate.py img2img "turn into watercolor painting" --input photo.jpg --strength 0.7

  # Batch generation with different settings
  python generate.py txt2img "cyberpunk city" --num-images 10 --steps 50 --guidance 8.5
        """,
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest="mode", required=True, help="Generation mode")

    # Text-to-image arguments
    txt2img_parser = subparsers.add_parser("txt2img", help="Generate images from text")
    txt2img_parser.add_argument("prompt", type=str, help="Text prompt describing the image")
    txt2img_parser.add_argument(
        "--negative-prompt",
        type=str,
        default="",
        help="Negative prompt (things to avoid)",
    )
    txt2img_parser.add_argument(
        "--width", type=int, default=512, help="Image width (must be multiple of 8)"
    )
    txt2img_parser.add_argument(
        "--height", type=int, default=512, help="Image height (must be multiple of 8)"
    )
    txt2img_parser.add_argument(
        "--steps", type=int, default=50, help="Number of inference steps"
    )
    txt2img_parser.add_argument(
        "--guidance", type=float, default=7.5, help="Guidance scale (7-12 recommended)"
    )
    txt2img_parser.add_argument(
        "--num-images", type=int, default=1, help="Number of images to generate"
    )
    txt2img_parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility"
    )
    txt2img_parser.add_argument(
        "--output-dir", type=str, default=None, help="Output directory"
    )
    txt2img_parser.add_argument(
        "--model", type=str, default="runwayml/stable-diffusion-v1-5", help="Model ID"
    )

    # Image-to-image arguments
    img2img_parser = subparsers.add_parser("img2img", help="Transform existing images")
    img2img_parser.add_argument("prompt", type=str, help="Text prompt for transformation")
    img2img_parser.add_argument(
        "--input", type=str, required=True, help="Input image path"
    )
    img2img_parser.add_argument(
        "--negative-prompt",
        type=str,
        default="",
        help="Negative prompt (things to avoid)",
    )
    img2img_parser.add_argument(
        "--strength",
        type=float,
        default=0.75,
        help="Transformation strength (0.0-1.0)",
    )
    img2img_parser.add_argument(
        "--steps", type=int, default=50, help="Number of inference steps"
    )
    img2img_parser.add_argument(
        "--guidance", type=float, default=7.5, help="Guidance scale"
    )
    img2img_parser.add_argument(
        "--num-images", type=int, default=1, help="Number of variations to generate"
    )
    img2img_parser.add_argument(
        "--seed", type=int, default=None, help="Random seed"
    )
    img2img_parser.add_argument(
        "--output-dir", type=str, default=None, help="Output directory"
    )
    img2img_parser.add_argument(
        "--model", type=str, default="runwayml/stable-diffusion-v1-5", help="Model ID"
    )

    args = parser.parse_args()

    # Initialize generator
    try:
        generator = MPSImageGenerator(model_id=args.model)
    except Exception as e:
        print(f"❌ Error initializing generator: {e}")
        sys.exit(1)

    # Execute based on mode
    try:
        if args.mode == "txt2img":
            output_dir = Path(args.output_dir) if args.output_dir else None
            generator.generate_text_to_image(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt or None,
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                num_images=args.num_images,
                seed=args.seed,
                output_dir=output_dir,
            )

        elif args.mode == "img2img":
            # Load input image
            try:
                input_image = Image.open(args.input).convert("RGB")
            except Exception as e:
                print(f"❌ Error loading input image: {e}")
                sys.exit(1)

            output_dir = Path(args.output_dir) if args.output_dir else None
            generator.generate_image_to_image(
                prompt=args.prompt,
                input_image=input_image,
                negative_prompt=args.negative_prompt or None,
                strength=args.strength,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                num_images=args.num_images,
                seed=args.seed,
                output_dir=output_dir,
            )

    except KeyboardInterrupt:
        print("\n\n⚠️  Generation interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

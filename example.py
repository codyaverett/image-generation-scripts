#!/usr/bin/env python3
"""
Example script demonstrating programmatic usage of the MPS Image Generator.
"""
from pathlib import Path
from generate import MPSImageGenerator


def main():
    """Run example generations."""
    print("🎨 MPS Image Generator - Example Usage\n")

    # Initialize generator
    generator = MPSImageGenerator()

    # Example 1: Simple text-to-image
    print("Example 1: Basic text-to-image generation")
    print("-" * 50)
    generator.generate_text_to_image(
        prompt="a serene mountain landscape at sunset",
        num_inference_steps=30,  # Faster for testing
        seed=42,  # For reproducibility
    )

    # Example 2: Text-to-image with parameters
    print("\nExample 2: Text-to-image with custom parameters")
    print("-" * 50)
    generator.generate_text_to_image(
        prompt="a futuristic city with flying cars",
        negative_prompt="blurry, low quality",
        width=768,
        height=768,
        num_inference_steps=50,
        guidance_scale=8.5,
        seed=123,
    )

    # Example 3: Batch generation
    print("\nExample 3: Batch generation with multiple variations")
    print("-" * 50)
    generator.generate_text_to_image(
        prompt="abstract geometric patterns",
        num_images=3,
        num_inference_steps=30,
        seed=999,
    )

    # Example 4: Image-to-image (if you have an input image)
    # Uncomment and provide an input image path to test
    """
    from PIL import Image

    print("\nExample 4: Image-to-image transformation")
    print("-" * 50)
    input_image = Image.open("path/to/your/image.jpg")
    generator.generate_image_to_image(
        prompt="turn into watercolor painting",
        input_image=input_image,
        strength=0.7,
        num_inference_steps=40,
        seed=456,
    )
    """

    print("\n✅ All examples completed!")
    print("Check the 'outputs/' directory for generated images.\n")


if __name__ == "__main__":
    main()

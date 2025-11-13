# MPS-Accelerated Image Generation for Apple Silicon

High-performance AI image generation optimized for M1/M2/M3 Macs using PyTorch's Metal Performance Shaders (MPS) backend.

## Features

- **Text-to-Image Generation**: Create images from text descriptions
- **Image-to-Image Transformation**: Modify existing images with AI
- **Batch Processing**: Generate multiple variations efficiently
- **MPS Acceleration**: Leverages Apple Silicon GPU for fast inference
- **CLI Interface**: Simple command-line tool with extensive options
- **Metadata Preservation**: Embeds generation parameters in output files

## Requirements

- Apple Silicon Mac (M1, M2, or M3)
- macOS 12.3 or later
- Python 3.10 or later
- ~6-8 GB of free RAM
- ~10 GB of disk space (for model cache)

## Installation

### 1. Clone or Download

```bash
cd /Users/caavere/Projects/images
```

### 2. Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: On first run, the script will automatically download the Stable Diffusion model (~4-5 GB). This is cached locally and only needs to happen once.

## Quick Start

### Text-to-Image

Generate an image from a text prompt:

```bash
python generate.py txt2img "a beautiful sunset over mountains"
```

### Image-to-Image

Transform an existing image:

```bash
python generate.py img2img "turn into watercolor painting" --input photo.jpg
```

## Usage Guide

### Text-to-Image Generation

```bash
python generate.py txt2img "YOUR_PROMPT" [OPTIONS]
```

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--negative-prompt` | "" | Things to avoid in the image |
| `--width` | 512 | Image width (must be multiple of 8) |
| `--height` | 512 | Image height (must be multiple of 8) |
| `--steps` | 50 | Inference steps (20-100, more = better quality) |
| `--guidance` | 7.5 | Guidance scale (7-12 recommended) |
| `--num-images` | 1 | Number of images to generate |
| `--seed` | random | Random seed for reproducibility |
| `--output-dir` | auto | Custom output directory |
| `--model` | SD 1.5 | HuggingFace model ID |

**Examples:**

```bash
# Basic generation
python generate.py txt2img "a cat wearing a hat"

# High quality with specific size
python generate.py txt2img "cyberpunk city at night" \
  --width 768 --height 768 --steps 80 --guidance 8.5

# Batch generation with seed
python generate.py txt2img "abstract geometric patterns" \
  --num-images 4 --seed 42

# With negative prompt
python generate.py txt2img "portrait of a person" \
  --negative-prompt "blurry, distorted, low quality"
```

### Image-to-Image Transformation

```bash
python generate.py img2img "YOUR_PROMPT" --input IMAGE_PATH [OPTIONS]
```

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | required | Input image path |
| `--negative-prompt` | "" | Things to avoid |
| `--strength` | 0.75 | Transformation strength (0.0-1.0) |
| `--steps` | 50 | Inference steps |
| `--guidance` | 7.5 | Guidance scale |
| `--num-images` | 1 | Number of variations |
| `--seed` | random | Random seed |
| `--output-dir` | auto | Custom output directory |

**Strength Guide:**
- `0.1-0.3`: Subtle changes, preserves most of original
- `0.4-0.6`: Moderate transformation
- `0.7-0.9`: Strong transformation
- `0.9-1.0`: Almost complete regeneration

**Examples:**

```bash
# Convert photo to painting style
python generate.py img2img "oil painting style" \
  --input photo.jpg --strength 0.7

# Generate variations of an image
python generate.py img2img "same image, different lighting" \
  --input base.jpg --strength 0.3 --num-images 5

# Dramatic transformation
python generate.py img2img "surreal dreamlike atmosphere" \
  --input landscape.jpg --strength 0.9 --steps 100
```

## Tips for Best Results

### Prompt Engineering

**Good prompts are:**
- Specific and descriptive
- Include style/medium (e.g., "digital art", "photograph", "oil painting")
- Mention lighting/mood (e.g., "dramatic lighting", "soft ambient")
- Describe composition (e.g., "centered", "close-up", "wide angle")

**Examples:**
```bash
# Vague
"a cat"

# Better
"a fluffy orange cat sitting on a windowsill, soft natural lighting, photorealistic"

# Even better
"a fluffy orange tabby cat sitting on a wooden windowsill, golden hour lighting,
bokeh background, professional photography, 4k, detailed fur texture"
```

### Parameter Tuning

**Inference Steps:**
- 20-30: Fast, decent quality
- 40-60: Good balance
- 70-100: High quality, slower

**Guidance Scale:**
- 5-7: More creative, less literal
- 7.5-9: Balanced (recommended)
- 10-15: Very literal to prompt

**Image Size:**
- 512x512: Fast, standard quality
- 768x768: Better detail, more VRAM
- 1024x1024: Best quality (requires 16GB+ RAM)

## Performance

Typical generation times on M1 Mac:

| Configuration | Time per Image |
|--------------|----------------|
| 512x512, 30 steps | ~15-20 seconds |
| 512x512, 50 steps | ~25-30 seconds |
| 768x768, 50 steps | ~45-60 seconds |
| 1024x1024, 50 steps | ~90-120 seconds |

*M2/M3 Macs will be faster due to improved Neural Engine and GPU.*

## Output

Generated images are saved in timestamped directories:

```
outputs/
  └── 20250113_143022/
      ├── txt2img_seed42_0001_143025.png
      ├── txt2img_seed43_0002_143042.png
      └── ...
```

Metadata (prompt, seed, parameters) is embedded in each PNG file and can be viewed with image metadata tools.

## Troubleshooting

### "MPS not available"
- Ensure you're on macOS 12.3+
- Verify PyTorch installation: `python -c "import torch; print(torch.backends.mps.is_available())"`
- Reinstall PyTorch: `pip install --upgrade torch torchvision`

### Out of Memory Errors
- Reduce image size: use 512x512 instead of 768x768
- Close other applications
- Reduce batch size (--num-images)
- Try lower inference steps

### Slow Generation
- First run downloads models (~5GB) and may take time
- Subsequent runs should be much faster
- M1 base (8GB RAM) is slower than Pro/Max/Ultra

### Poor Quality Results
- Increase inference steps (50-80)
- Adjust guidance scale (try 8-10)
- Improve prompt specificity
- Try different seeds
- Use negative prompts to exclude unwanted elements

## Advanced Usage

### Using Different Models

You can use any Stable Diffusion model from HuggingFace:

```bash
# Use SD 2.1
python generate.py txt2img "your prompt" \
  --model "stabilityai/stable-diffusion-2-1"

# Use community fine-tune
python generate.py txt2img "your prompt" \
  --model "prompthero/openjourney"
```

### Reproducible Generation

Use seeds to generate the same image:

```bash
python generate.py txt2img "mountain landscape" --seed 42
```

For variations, increment the seed:

```bash
python generate.py txt2img "mountain landscape" --seed 42 --num-images 5
# Generates with seeds: 42, 43, 44, 45, 46
```

### Custom Output Directory

```bash
python generate.py txt2img "your prompt" --output-dir "./my_images"
```

## Project Structure

```
.
├── generate.py         # Main CLI script
├── utils.py           # Helper functions
├── requirements.txt   # Python dependencies
├── README.md         # This file
├── .gitignore        # Git ignore rules
└── outputs/          # Generated images (created automatically)
```

## Model Information

**Default Model**: Stable Diffusion v1.5
- Size: ~4 GB
- Resolution: Optimized for 512x512
- License: CreativeML Open RAIL-M

The model is downloaded from HuggingFace on first run and cached locally in:
- `~/.cache/huggingface/`

## License

This code is provided as-is for educational and personal use.

The Stable Diffusion model has its own license (CreativeML Open RAIL-M). Please review the model card on HuggingFace for usage restrictions.

## Acknowledgments

- [Stability AI](https://stability.ai/) for Stable Diffusion
- [HuggingFace](https://huggingface.co/) for the Diffusers library
- Apple for MPS backend in PyTorch

## Support

For issues with:
- **This code**: Check troubleshooting section above
- **PyTorch MPS**: [PyTorch GitHub](https://github.com/pytorch/pytorch/issues)
- **Diffusers library**: [Diffusers GitHub](https://github.com/huggingface/diffusers/issues)

## Examples Gallery

Try these prompts for impressive results:

```bash
# Photorealistic
python generate.py txt2img "a steaming cup of coffee on a wooden table, morning light,
shallow depth of field, professional photography" --steps 60

# Digital Art
python generate.py txt2img "a cyberpunk street market at night, neon lights,
highly detailed, digital art, trending on artstation" --steps 60

# Fantasy
python generate.py txt2img "a magical forest with glowing mushrooms, fantasy art,
ethereal lighting, detailed environment" --steps 60

# Portrait
python generate.py txt2img "portrait of a wise wizard, long white beard,
detailed face, cinematic lighting, digital painting" --steps 60 --guidance 9

# Abstract
python generate.py txt2img "abstract geometric shapes, vibrant colors,
minimalist composition, 3d render" --steps 50
```

Happy generating!

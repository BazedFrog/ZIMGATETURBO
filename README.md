# Z-Image-Turbo

High-quality text-to-image generation using the Z-Image-Turbo 6B parameter model from Alibaba's Tongyi-MAI team.

## Features

- **6B Parameter Model**: High-quality image generation with robust instruction adherence
- **Fast Inference**: 8 NFEs (Number of Function Evaluations) for quick generation
- **Bilingual Support**: Works with both English and Chinese prompts
- **Low VRAM Mode**: CPU offloading for GPUs with less than 16GB VRAM
- **Cross-Platform**: Supports Windows, macOS (MPS), and Linux

## Requirements

- **VRAM**: 16GB recommended, works with 8GB+ using CPU offloading
- **RAM**: 32GB recommended for CPU offloading mode
- **GPU**: NVIDIA CUDA, AMD ROCm, or Apple MPS

## Usage

### Web Interface

1. Click **Install** to set up dependencies
2. Click **Start** to launch the web interface
3. Enter your prompt and click **Generate**

### Settings

- **Width/Height**: Image dimensions (512-1536, default 1024x1024)
- **Inference Steps**: Number of denoising steps (default 9, recommended for Turbo)
- **Seed**: Use -1 for random, or set a specific seed for reproducibility
- **CPU Offloading**: Enable for GPUs with less than 16GB VRAM

## API Usage

### Python

```python
import torch
from diffusers import ZImagePipeline

# Load pipeline
pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
)

# Enable CPU offloading for low VRAM
pipe.enable_model_cpu_offload()

# Generate image
image = pipe(
    prompt="A majestic mountain landscape at sunset",
    height=1024,
    width=1024,
    num_inference_steps=9,
    guidance_scale=0.0,  # Must be 0 for Turbo models
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]

image.save("output.png")
```

### JavaScript (via API endpoint)

```javascript
// When the Gradio server is running, you can use the API
const response = await fetch("http://127.0.0.1:7860/api/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    data: [
      "A beautiful sunset over mountains",  // prompt
      "",                                     // negative_prompt
      1024,                                   // width
      1024,                                   // height
      9,                                      // steps
      -1,                                     // seed
      true                                    // cpu_offload
    ]
  })
});
const result = await response.json();
```

### cURL

```bash
curl -X POST http://127.0.0.1:7860/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "data": [
      "A beautiful sunset over mountains",
      "",
      1024,
      1024,
      9,
      -1,
      true
    ]
  }'
```

## Tips for Best Results

1. **Be Descriptive**: Include details about lighting, style, and composition
2. **Use Quality Keywords**: Add "photorealistic", "8k", "detailed" for higher quality
3. **Chinese Prompts**: The model supports native Chinese text rendering
4. **Seed Control**: Use the same seed to reproduce or iterate on results

## Example Prompts

- `A young Chinese woman wearing traditional red Hanfu with intricate gold embroidery, standing in a bamboo forest, soft natural lighting`
- `A futuristic cyberpunk cityscape at night, neon lights reflecting on wet streets, cinematic lighting`
- `一位身穿汉服的少女在樱花树下弹琴，春天的阳光透过花瓣洒落`

## Links

- [Model Page](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
- [Paper](https://arxiv.org/abs/2511.22699)
- [GitHub](https://github.com/Tongyi-MAI/Z-Image)
- [Online Demo](https://huggingface.co/spaces/Tongyi-MAI/Z-Image-Turbo)

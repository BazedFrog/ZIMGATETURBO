import gradio as gr
import torch
import gc
import time

def log(msg):
    print(msg, flush=True)

log("="*60)
log("Z-Image-Turbo - Starting")
log("="*60)

# Check GPU
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    vram = gpu.total_memory / (1024**3)
    log(f"GPU: {gpu.name} ({vram:.0f}GB VRAM)")
else:
    log("ERROR: No CUDA GPU found!")
    exit(1)

# Import
log("Loading diffusers...")
from diffusers import ZImagePipeline
log("Done!")

# Global
pipe = None

def load_model():
    global pipe
    if pipe is not None:
        return

    log("\n>>> Loading Z-Image-Turbo model...")
    log(">>> This downloads ~12GB on first run...")

    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo",
        torch_dtype=torch.bfloat16,
    )
    log(">>> Moving to GPU...")
    pipe.to("cuda")
    log(">>> Ready!")

def generate(prompt, negative_prompt, width, height, steps, seed):
    global pipe

    log(f"\n>>> Generate: {width}x{height}, {steps} steps")

    if pipe is None:
        load_model()

    gc.collect()
    torch.cuda.empty_cache()

    if seed == -1:
        seed = int(time.time()) % (2**32)

    log(f">>> Seed: {seed}")
    log(">>> Running...")

    gen = torch.Generator("cuda").manual_seed(seed)
    start = time.time()

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        height=int(height),
        width=int(width),
        num_inference_steps=int(steps),
        guidance_scale=0.0,
        generator=gen,
    )

    elapsed = time.time() - start
    img = result.images[0]
    log(f">>> Done in {elapsed:.1f}s")

    img.save("last_image.png")
    return img, f"{elapsed:.1f}s (seed: {seed})"

def clear():
    global pipe
    pipe = None
    gc.collect()
    torch.cuda.empty_cache()
    log(">>> Memory cleared")
    return "Cleared"

# UI
log("Starting UI...")

with gr.Blocks(title="Z-Image-Turbo") as demo:
    gr.Markdown("# Z-Image-Turbo\n\nRTX 3090 24GB - Full BF16 Model")

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", lines=3, value="A majestic mountain at sunset, photorealistic, 8k")
            neg = gr.Textbox(label="Negative", lines=2)
            with gr.Row():
                w = gr.Slider(512, 1536, 1024, step=64, label="Width")
                h = gr.Slider(512, 1536, 1024, step=64, label="Height")
            with gr.Row():
                steps = gr.Slider(4, 12, 8, step=1, label="Steps")
                seed = gr.Number(-1, label="Seed", precision=0)
            with gr.Row():
                btn = gr.Button("Generate", variant="primary")
                clr = gr.Button("Clear")
            status = gr.Textbox(label="Status")
        with gr.Column():
            out = gr.Image(label="Output", type="pil")

    btn.click(generate, [prompt, neg, w, h, steps, seed], [out, status])
    clr.click(clear, outputs=[status])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")

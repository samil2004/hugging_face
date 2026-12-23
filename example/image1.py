
import torch
from diffusers import DiffusionPipeline
import time
start=time.process_time()

MODEL_ID = "stabilityai/sd-turbo"

print("Loading Stable Diffusion Turbo...")

if torch.cuda.is_available():
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16"
    )
    pipe.enable_model_cpu_offload()
else:
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )
    pipe.to("cpu")

pipe.enable_attention_slicing()

print("Image generation model loaded!")


def generate_image(prompt):
    if not prompt or not prompt.strip():
        raise ValueError("Please enter an image prompt.")

    image = pipe(
        prompt.strip(),
        num_inference_steps=1,
        guidance_scale=0.0,
        height=512,
        width=512
    ).images[0]

    output_file = "result1.png"
    image.save(output_file)

    return output_file
end=time.process_time()
print(f"processtime{end-start:.2f}")

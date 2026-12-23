import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/sd-turbo",
    dtype=torch.float16,
    variant="fp16",    # downloads the smaller files
)

pipe.enable_model_cpu_offload()
pipe.enable_attention_slicing()

image = pipe(
    "a photo of a quiet Kerala backwater at sunrise, an empty wooden boat by the bank, "
    "coconut palms reflected in still water, light morning mist, "
    "soft golden light, 35mm lens, natural colors",
    num_inference_steps=1,
    guidance_scale=0.0,
    height=512,
    width=512,
).images[0]

image.save("result1.png")
print("Saved result1.png")
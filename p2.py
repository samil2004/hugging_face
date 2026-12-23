import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel

model_id = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"

transformer = QwenImage21Transformer2DModel.from_pretrained(
    model_id,
    subfolder="qwen-image-2.1-step90000-NF4-bnb",
    torch_dtype=torch.float16
)

pipe = QwenImage21Pipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1",
    transformer=transformer,
    torch_dtype=torch.float16
)

pipe.enable_model_cpu_offload()

print("Model loaded!")
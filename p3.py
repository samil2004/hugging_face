import os
import gradio as gr
from transformers import pipeline

# Reads your token from the HF_TOKEN environment variable when configured.
HF_TOKEN = os.getenv("HF_TOKEN")
classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224",
    token=HF_TOKEN  # <-- Token goes here
)

def analyze_image(image):
    if image is None:
        return {}
    results = classifier(image)
    return {item["label"]: item["score"] for item in results}

demo = gr.Interface(
    fn=analyze_image,
    inputs=gr.Image(type="pil", sources=["upload", "webcam"], label="Upload or Capture an Image"),
    outputs=gr.Label(num_top_classes=5, label="Top Predictions"),
    title="AI Image Analyzer (Local)"
)

if __name__ == "__main__":
    demo.launch()
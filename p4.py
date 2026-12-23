
import os
import gradio as gr
from transformers import pipeline
from gtts import gTTS

# Reads your token from the HF_TOKEN environment variable when configured.
HF_TOKEN = os.getenv("HF_TOKEN")
# Load image classification model
classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224",
    token=HF_TOKEN
)

# Image analysis function
def analyze_image(image):

    if image is None:
        return {}, None

    results = classifier(image)

    predictions = {
        item["label"]: item["score"]
        for item in results[:5]
    }

    # Create speech text
    speech_text = "The image contains "

    speech_text += ", ".join(
        item["label"] for item in results[:3]
    )

    speech_text += "."

    # Generate speech
    tts = gTTS(text=speech_text, lang="en")

    audio_path = "image_result.mp3"
    tts.save(audio_path)

    return predictions, audio_path


# Gradio interface
demo = gr.Interface(
    fn=analyze_image,

    inputs=gr.Image(
        type="pil",
        sources=["upload", "webcam"],
        label="Upload or Capture an Image"
    ),

    outputs=[
        gr.Label(
            num_top_classes=5,
            label="Top Predictions"
        ),
        gr.Audio(label="Text-to-Speech Result", type="filepath")
    ],

    title="AI Image Analyzer with Text-to-Speech",
    description="Upload an image and listen to the AI predictions."
)

if __name__ == "__main__":
    demo.launch()

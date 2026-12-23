
import os
import gradio as gr
from transformers import pipeline

# Reads your token from the HF_TOKEN environment variable when configured.
HF_TOKEN = os.getenv("HF_TOKEN")
# Load Whisper speech recognition model
speech_recognizer = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    token=HF_TOKEN
)

# Voice recognition function
def recognize_voice(audio):

    if audio is None:
        return "Please record your voice."

    result = speech_recognizer(audio)

    return result["text"]


# Gradio interface
demo = gr.Interface(
    fn=recognize_voice,

    inputs=gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="Speak or Upload Audio"
    ),

    outputs=gr.Textbox(
        label="Recognized Text"
    ),

    title="AI Voice Recognition",
    description="Speak into your microphone and convert speech into text."
)

if __name__ == "__main__":
    demo.launch()

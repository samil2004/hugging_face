
import gradio as gr

from speech1 import speech_to_text
from llm1 import generate_text
from image1 import generate_image


def process_input(choice, audio_path, user_text, image_prompt):

    if choice == "Audio":

        if audio_path is None:
            return "Please upload or record audio.", None

        text = speech_to_text(audio_path)

        if text.startswith(("Error:", "API Error:", "Speech not")):
            return text, None

        response = generate_text(text)

        return (
            f"Audio Transcription:\n{text}\n\nGPT-2 Response:\n{response}",
            None
        )

    elif choice == "Text":

        if not user_text or not user_text.strip():
            return "Please enter some text.", None

        response = generate_text(user_text.strip())

        return (
            f"Input Text:\n{user_text}\n\nGPT-2 Response:\n{response}",
            None
        )

    elif choice == "Image Generation":

        if not image_prompt or not image_prompt.strip():
            return "Please enter an image prompt.", None

        try:
            image_path = generate_image(image_prompt)
            return "Image generated successfully!", image_path

        except Exception as e:
            return f"Image generation error: {e}", None

    return "Please select an input type.", None



with gr.Blocks(title="AI Multi-Modal Assistant") as demo:

    gr.Markdown("# AI Multi-Modal Assistant")
    gr.Markdown("Choose Audio, Text, or Image Generation.")

    choice = gr.Radio(
        choices=["Audio", "Text", "Image Generation"],
        label="Choose Your Input",
        value="Text"
    )

    audio_input = gr.Audio(
        sources=["upload", "microphone"],
        type="filepath",
        label="Upload or Record Audio",
        visible=False
    )

    text_input = gr.Textbox(
        label="Enter Your Text",
        placeholder="Type your message...",
        lines=4,
        visible=True
    )

    image_prompt = gr.Textbox(
        label="Describe Your Image",
        placeholder="Example: A beautiful Kerala backwater at sunrise...",
        lines=4,
        visible=False
    )

    submit = gr.Button("Generate", variant="primary")

    output = gr.Textbox(
        label="AI Response / Status",
        lines=6
    )

    image_output = gr.Image(
        label="Generated Image",
        type="filepath"
    )

    def change_input(selected):
        return (
            gr.update(visible=(selected == "Audio")),
            gr.update(visible=(selected == "Text")),
            gr.update(visible=(selected == "Image Generation"))
        )

    choice.change(
        fn=change_input,
        inputs=choice,
        outputs=[audio_input, text_input, image_prompt]
    )

    submit.click(
        fn=process_input,
        inputs=[
            choice,
            audio_input,
            text_input,
            image_prompt
        ],
        outputs=[output, image_output]
    )


demo.launch()

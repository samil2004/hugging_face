
import gradio as gr
from transformers import pipeline


generator = pipeline(
    "text-generation",
    model="gpt2"
)


def generate_text(prompt):
    result = generator(
        prompt,
        max_new_tokens=50,
        num_return_sequences=1,
        truncation=True,
        pad_token_id=generator.tokenizer.eos_token_id
    )

    return result[0]["generated_text"]



demo = gr.Interface(
    fn=generate_text,
    inputs=gr.Textbox(
        placeholder="Enter a starting sentence...",
        label="Input Text"
    ),
    outputs=gr.Textbox(
        label="Generated Text"
    ),
    title="GPT-2 AI Text Generator",
    description="Generate text using the GPT-2 language model."
)


demo.launch()

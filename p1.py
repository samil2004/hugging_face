# First install: pip install gradio transformers torch
import gradio as gr
from transformers import pipeline

# 1. Load your NLP model
classifier = pipeline("sentiment-analysis")

# 2. Define the function Gradio will run
def analyze_sentiment(text):
    result = classifier(text)[0]
    return f"{result['label']} (Confidence: {result['score']:.2%})"

# 3. Create and launch the web UI
demo = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(placeholder="Enter a sentence to analyze..."),
    outputs="text",
    title="Sentiment Analyzer"
)

demo.launch()
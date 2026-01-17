import gradio as gr
from llama_cpp import Llama

# Load the model from your GGUF file
# Ensure you have uploaded your .gguf file to the Space
llm = Llama(
    model_path="Llama-3.2-1B-Instruct.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=2 # Free tier CPUs usually have 2 cores
)

def generate_response(instruction, input_text):
    # Recreate the Alpaca prompt template you used for training
    prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
    output = llm(prompt, max_tokens=256, stop=["###"], echo=False)
    return output["choices"][0]["text"].strip()

# Build the Gradio UI
demo = gr.Interface(
    fn=generate_response,
    inputs=[
        gr.Textbox(label="Instruction", placeholder="e.g., Explain gravity."),
        gr.Textbox(label="Input (Optional)", placeholder="Context or data...")
    ],
    outputs=gr.Textbox(label="Model Response"),
    title="My Fine-tuned Llama 3.2 (Alpaca)",
    description="This model was fine-tuned using QLoRA and exported to GGUF for CPU inference."
)

demo.launch()
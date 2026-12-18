"""Web app: describe a Python function -> the RL-trained model writes it."""
import re
import sys
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID =  "anfel425/qwen2.5-0.5b-mbpp-grpo"   # your model on the HF Hub

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return m[0] if m else text


def generate(task: str, example_test: str, temperature: float):
    user = task.strip()
    if example_test.strip():
        user += f"\nYour code must pass this test:\n{example_test.strip()}"
    user += "\nReturn only the Python function in a ```python code block."
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )
    enc = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=256,
            do_sample=temperature > 0, temperature=max(temperature, 0.01),
            pad_token_id=tok.eos_token_id,
        )
    text = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return extract_code(text)


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Task description", lines=3,
                   placeholder="Write a function that returns the largest number in a list."),
        gr.Textbox(label="Example test (optional, gives the function name)",
                   placeholder="assert largest([3, 9, 2]) == 9"),
        gr.Slider(0, 1, value=0, step=0.1, label="Temperature (0 = deterministic)"),
    ],
    outputs=gr.Code(label="Generated Python code", language="python"),
    title="MBPP code generator (trained with GRPO)",
    description="Small Qwen2.5-0.5B model fine-tuned by reinforcement learning, "
                "with the fraction of passed unit tests as reward.",
    examples=[
        ["Write a function that returns the largest number in a list.", "assert largest([3, 9, 2]) == 9", 0],
        ["Write a function to check if a number is prime.", "assert is_prime(7) == True", 0],
    ],
)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)


import os

import gradio as gr
import torch
from tokenizers import Tokenizer

from model import GPTConfig, MiniGPT

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "model_weights.pt")
TOKENIZER = os.path.join(HERE, "tokenizer.json")

# --- CPU settings -----------------------------------------------------------
# The free Space has 2 vCPUs. Using about that many threads is fastest for a tiny model;
# more threads than cores only slows things down.
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# --- load tokenizer and model (once, when the app starts) -------------------
tok = Tokenizer.from_file(TOKENIZER)
EOS_ID = tok.token_to_id("<|endoftext|>")

ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
model = MiniGPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
del ckpt
BLOCK_SIZE = model.cfg.block_size

DESCRIPTION = """
# 📖 MiniGPT-14M story teller
A **13.9M-parameter GPT** (6 layers, 6 heads, 384 dims, 256-token context) trained **from scratch**
on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.
Give it the start of a story and it will continue it. It is tiny, so expect simple,
child-style stories that sometimes wander off.
"""

EXAMPLES = [
    ["Once upon a time, there was a little dog named"],
    ["One sunny morning, Lily found a shiny red ball in the garden."],
    ["Tom and his robot friend wanted to build a boat."],
    ["The little bird was afraid to fly, but"],
]


def tell_story(prompt, length, temperature, top_p):
    """Generator: yields the story so far, so Gradio streams it into the textbox."""
    prompt = (prompt or "").strip()
    if not prompt:
        yield "Please type the beginning of a story first."
        return

    ids = tok.encode(prompt).ids
    # keep room in the context window for at least one new token
    ids = ids[-(BLOCK_SIZE - 1):]
    x = torch.tensor([ids], dtype=torch.long)

    new_ids = list(ids)
    temperature = float(temperature)
    top_p = float(top_p)
    for next_id in model.generate_stream(
        x, int(length), temperature=temperature, top_p=top_p, eos_id=EOS_ID
    ):
        t = next_id.item()
        if t == EOS_ID:
            break
        new_ids.append(t)
        text = tok.decode(new_ids)
        # a multi-byte character can be split across tokens; wait until it is complete
        if text.endswith("�"):
            continue
        yield text
    yield tok.decode(new_ids)


with gr.Blocks(title="MiniGPT-14M story teller") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Start of your story",
                lines=3,
                placeholder="Once upon a time, there was a little dog named",
            )
            length = gr.Slider(20, 250, value=200, step=10, label="Length (max new tokens)")
            temperature = gr.Slider(
                0.1, 1.5, value=0.8, step=0.05, label="Temperature (higher = more surprising)"
            )
            top_p = gr.Slider(
                0.1, 1.0, value=0.9, step=0.05, label="Top-p (lower = safer word choices)"
            )
            with gr.Row():
                generate_btn = gr.Button("Generate", variant="primary")
                clear_btn = gr.Button("Clear")
        with gr.Column(scale=1):
            story = gr.Textbox(label="Story", lines=16, interactive=False)

    gr.Examples(examples=EXAMPLES, inputs=[prompt], label="Try an example prompt")

    inputs = [prompt, length, temperature, top_p]
    generate_btn.click(tell_story, inputs=inputs, outputs=story)
    prompt.submit(tell_story, inputs=inputs, outputs=story)
    clear_btn.click(lambda: ("", ""), inputs=None, outputs=[prompt, story])

# queue() is what makes streaming work; keep it small so the free CPU isn't overloaded
demo.queue(max_size=8)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))

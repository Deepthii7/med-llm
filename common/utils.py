
from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"


def load_config():
    """Load shared project configuration."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def generate(model_id, prompt, max_new_tokens=256):
    """
    Generate a response using either a Hugging Face model
    or an Ollama model.

    For Ollama, prefix model_id with 'ollama:'.
    """
    if model_id.startswith("ollama:"):
        import ollama

        ollama_model = model_id.removeprefix("ollama:")

        response = ollama.chat(
            model=ollama_model,
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": max_new_tokens},
        )
        return response["message"]["content"]

    from transformers import pipeline

    generator = pipeline(
        "text-generation",
        model=model_id,
        tokenizer=model_id,
        device_map="auto",
    )

    response = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        return_full_text=False,
    )

    return response[0]["generated_text"]

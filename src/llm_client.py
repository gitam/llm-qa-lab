import ollama

# Runs locally via Ollama — no API key, no credits, no rate limits.
# Pull a model first:  ollama pull llama3.2
DEFAULT_MODEL = "llama3.2"

def generate(prompt: str, temperature: float = 1.0, model: str = DEFAULT_MODEL) -> str:
    """Call the model once return the text response"""
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature, "num_predict": 50},
    )
    return response["message"]["content"]

import ollama

# Runs locally via Ollama — no API key, no credits, no rate limits.
DEFAULT_MODEL = "llama3.2"

def generate(
    prompt: str,
    temperature: float = 1.0,
    model: str = DEFAULT_MODEL,
    num_predict: int = 50, # caps response length; raise for structured answers
    system: str | None = None,
) -> str:

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature, "num_predict": num_predict},
    )
    return response["message"]["content"]

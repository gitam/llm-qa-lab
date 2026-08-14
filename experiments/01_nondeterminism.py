import json
from concurrent.futures import ThreadPoolExecutor
from src.llm_client import generate

PROMPT = "In on sentence, describe the color blue to someone who has never seen it"
TEMPERATURES = [0.0, 0.1, 0.2, 0.3, 1.0]

""" Run probes in parallel to speed up execution """
def run_probe(temperature: float, n: int = 10) -> list[str]:
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda _: generate(PROMPT, temperature=temperature), range(n)))

if __name__ == "__main__":
    results = {}
    for temp in TEMPERATURES:
        outputs = run_probe(temp)
        unique = len(set(outputs))
        results[str(temp)] = {"outputs": outputs, "unique_count": unique}
        print(f"temperature={temp}: {unique}/10 unique responses")

    with open("experiments/01_nondeterminism_results.jsonl", "w") as f:
        for temp, data in results.items():
            f.write(json.dumps({"temperature": temp, **data}) + "\n")
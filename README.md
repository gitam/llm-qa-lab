# llm-qa-lab
A pet project to play with QA / Python / AI / LLM tools 

# Notes
Runs **Ollama** locally, so there is no need for api keys, credits and rate limits

# Experiments
**01** - LLM response depending on temperature

**02** - Rubric design and inter-annotator agreement on edge cases

Checks whether a better-written rubric makes two annotators agree more. Two LLM personas (a literal compliance reviewer and a pragmatic domain expert) label the same edge cases (extracted document fields and LLM answers) twice: once with a `thin` rubric that has only one-line definitions, and once with a `full` rubric that adds boundary examples, tolerances and an escalation rule. Temperature is 0, so any disagreement comes from how the rubric reads. For each rubric dimension the script reports exact agreement, tolerant agreement and Cohen's kappa, and flags results where an annotator used the same label for every case.

```bash
python -m experiments.02_rubric_agreement             # full run, 64 model calls
python -m experiments.02_rubric_agreement --limit 3   # quick run
```

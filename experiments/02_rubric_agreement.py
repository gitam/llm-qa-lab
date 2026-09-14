"""Experiment 02 — does a better-written rubric make two annotators agree?

  - Two LLM "people" grade the same edge cases: a literal-minded compliance reviewer and a pragmatic expert.
  - Temperature=0, so any disagreement comes from how each persona reads the rubric, not from random sampling.
  - Each persona grades the cases twice, once with the 'thin' rubric and once with the 'full' one.
  - If the full rubric raises agreement (especially kappa), then boundary examples, tolerances and escalation actually help.

Usage:
    python -m experiments.02_rubric_agreement
    python -m experiments.02_rubric_agreement --limit 3   # quick run
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from src.exp02_rubric_agreement import agreement, rubrics
from src.llm_client import generate

# Where the edge-case datasets live and where results get written
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "exp02_rubric_agreement" / "edge_cases"
RESULTS_PATH = ROOT / "experiments" / "02_rubric_agreement_results.jsonl"

# Cap on reply length: enough for the one-line JSON the rubric asks for
MAX_TOKENS = 220

# Two "different people": same rubric, same temperature, different reading habits.
ANNOTATOR_A = (
    "You are a compliance reviewer. You apply written rules literally and you do not "
    "give credit for intent. If a rule does not cover a case, you say so."
)
ANNOTATOR_B = (
    "You are a pragmatic domain expert. You care whether the output is usable by the "
    "team downstream, and you fill gaps in written rules with your own judgement."
)


def main() -> None:
    # Command-line options: --limit trims each dataset for a quick run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="use only the first N cases per data type")
    args = parser.parse_args()

    results = []
    # Run the experiment 1x per data type: document and llm_output
    for data_type in rubrics.DATA_TYPES:
        # Load the edge cases for this data type
        cases = json.loads((DATA_DIR / f"{data_type}.json").read_text())["cases"][: args.limit]

        # STEP 1: build the text what annotators see (why_hard is left out because it leaks the answer)
        texts = []
        for case in cases:
            # Documents: source text plus the extracted fields to be checked
            if data_type == "document":
                fields = "\n".join(f'  {k} = "{v}"' for k, v in case["extracted"].items())
                texts.append(f"SOURCE TEXT:\n{case['source']}\n\nEXTRACTED FIELDS:\n{fields}")
            # LLM outputs: the user prompt plus the model answer to graded
            else:
                texts.append(f"USER PROMPT:\n{case['prompt']}\n\nMODEL RESPONSE:\n{case['response']}")

        # Grade the same cases twice for each version: thin and full
        for version in rubrics.VERSIONS:
            rubric = rubrics.get(data_type, version)
            print(f"\n=== {data_type} / {version}: {len(cases) * 2} annotations ===")

            # STEP 2: both annotators label every case with the same rubric, in parallel
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs_a = pool.map(partial(annotate, rubric, ANNOTATOR_A), texts)
                jobs_b = pool.map(partial(annotate, rubric, ANNOTATOR_B), texts)
                labels_a, labels_b = list(jobs_a), list(jobs_b)

            # STEP 3: keep only cases where both annotators gave usable labels
            usable = [i for i in range(len(cases)) if labels_a[i] and labels_b[i]]
            case_ids = [cases[i]["id"] for i in usable]
            # Share of usable cases where at least one annotator asked for a third reviewer
            escalation_rate = agreement.escalation_rate(
                [labels_a[i]["escalate"] for i in usable],
                [labels_b[i]["escalate"] for i in usable],
            )
            print(f"usable={len(usable)}/{len(cases)}  escalation_rate={escalation_rate:.2f}")

            # STEP 4: compare the two annotators' labels, one dimension at a time
            per_dimension = {}
            for dim in rubric.dimensions:
                # This dimension's labels as two parallel lists, one per annotator
                a = [labels_a[i][dim.name] for i in usable]
                b = [labels_b[i][dim.name] for i in usable]
                # 1-5 scales punish big gaps more (quadratic); categorical labels are all-or-nothing
                weights = "quadratic" if dim.kind == "ordinal" else "unweighted"
                # Agreement metrics for this dimension (see src/exp02_rubric_agreement/agreement.py)
                stats = {
                    "exact": agreement.exact_agreement(a, b),
                    "tolerant": agreement.tolerant_agreement(a, b, dim.scale, dim.tolerance_steps),
                    "kappa": agreement.cohens_kappa(a, b, dim.scale, weights=weights),
                    # True if an annotator used one label for every case: the scores above mean nothing
                    "degenerate": agreement.is_degenerate(a, b),
                    # Cases where the two labels are further apart than the rubric's tolerance
                    "disagreements": agreement.disagreements(
                        case_ids, a, b, dim.scale, dim.tolerance_steps
                    ),
                }
                per_dimension[dim.name] = stats
                # One summary line per dimension, flagged if degenerate
                print(
                    f"  {dim.name:<28} exact={stats['exact']:.2f}  "
                    f"tolerant={stats['tolerant']:.2f}  kappa={stats['kappa']:.2f}"
                    + ("  !! DEGENERATE" if stats["degenerate"] else "")
                )

            # Record this rubric version's metrics and raw labels
            results.append(
                {
                    "data_type": data_type,
                    "version": version,
                    "n_cases": len(cases),
                    "n_usable": len(usable),
                    "escalation_rate": escalation_rate,
                    "per_dimension": per_dimension,
                    "labels": {"annotator_a": labels_a, "annotator_b": labels_b},
                }
            )

    # STEP 5: save all results so they can be re-analysed without calling the model again
    RESULTS_PATH.write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)}")


def annotate(rubric: rubrics.Rubric, persona: str, text: str) -> dict | None:
    """Label one case: rubric + case -> prompt -> model -> parsed labels (None if unusable)."""
    prompt = rubrics.render_prompt(rubric, text)
    model_response = generate(prompt, temperature=0.0, num_predict=MAX_TOKENS, system=persona)
    return parse_labels(model_response, rubric)


def parse_labels(model_response: str, rubric: rubrics.Rubric) -> dict | None:
    """Pull the JSON object out of a model reply. None if unparsable or a label is off-scale."""
    # Find the first {...} in the reply and parse it as JSON; bad JSON means the reply is unusable
    match = re.search(r"\{.*?\}", model_response, re.DOTALL)
    try:
        parsed = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return None

    labels = {"escalate": bool(parsed.get("escalate", False))}
    # Every dimension needs a label the rubric allows, otherwise the whole reply is rejected
    for dim in rubric.dimensions:
        value = str(parsed.get(dim.name, "")).strip().strip('"').upper()
        if dim.kind == "ordinal":  # "4", "4/5" or "score 4" -> "4"
            digit = re.search(r"[1-5]", value)
            value = digit.group(0) if digit else value
        if value not in dim.scale:
            return None
        labels[dim.name] = value
    return labels


if __name__ == "__main__":
    main()

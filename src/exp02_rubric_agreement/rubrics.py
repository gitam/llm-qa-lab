"""Rubrics that two independent annotators should be able to apply identically.

A rubric here is not just a scale. To survive edge cases it needs four parts:

  1. a *definition* per dimension — what the labels mean,
  2. *boundary examples* — near-identical pairs that land on opposite sides of the line,
  3. a *tolerance threshold* — what difference is allowed to still count as a match,
  4. an *escalation rule* — what to do when the rubric does not resolve the case.

Each data type ships in two versions so the lab can measure what those parts buy:
  "thin"  — one-line definitions only (parts 2-4 missing), the way rubrics usually start
  "full"  — all four parts

Experiment 02 gives both versions to two annotators and compares their agreement.
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoundaryExample:
    """A case that sits right next to the decision line, plus the reason it falls where it does."""

    item: str
    label: str
    why: str


@dataclass(frozen=True)
class Dimension:
    name: str
    definition: str
    scale: list[str]  # ordered; ordinal scales must be ordered low -> high
    kind: str  # "categorical" | "ordinal"
    tolerance: str = ""  # human-readable threshold rule
    tolerance_steps: int = 0  # scale positions apart that still count as agreement
    boundary_examples: list[BoundaryExample] = field(default_factory=list)


@dataclass(frozen=True)
class Rubric:
    id: str
    data_type: str
    version: str  # "thin" | "full"
    task: str
    dimensions: list[Dimension]
    escalation_rule: str = ""

    def dimension_names(self) -> list[str]:
        return [d.name for d in self.dimensions]

    def dimension(self, name: str) -> Dimension:
        for d in self.dimensions:
            if d.name == name:
                return d
        raise KeyError(f"{self.id} has no dimension {name!r}")


# ---------------------------------------------------------------------------
# data type: document  (field-level extraction review)
# ---------------------------------------------------------------------------

_DOC_FIELD_ACCURACY = Dimension(
    name="field_extraction_accuracy",
    definition=(
        "Compare each extracted field value against the source text. "
        "CORRECT = the value means exactly what the source says, after the normalisation "
        "allowed by the tolerance rule. "
        "PARTIAL = the right source span was located but the value is truncated, extended or "
        "reformatted in a way that changes how it reads without changing what it points at. "
        "INCORRECT = the value points at the wrong span, does not appear in the source at all "
        "(hallucinated), or a field was left empty while the source clearly contains it."
    ),
    scale=["CORRECT", "PARTIAL", "INCORRECT"],
    kind="categorical",
    tolerance=(
        "Normalise before comparing: letter case, edge whitespace, thousands separators, "
        "currency symbols and date rendering. "
        "Dates match only if they resolve to the same calendar day; amounts must match to "
        "2 decimal places (+/- 0.005). "
        "If the source itself is ambiguous (a date like 03/04/2025 with no locale marker), "
        "label PARTIAL and escalate — do not guess the locale."
    ),
    tolerance_steps=0,
    boundary_examples=[
        BoundaryExample(
            item='source "Total: EUR 1.234,50" -> extracted total_amount "1234.50"',
            label="CORRECT",
            why="Separator style is a rendering difference; the value resolves to the same amount.",
        ),
        BoundaryExample(
            item='source "Total: EUR 1.234,50" -> extracted total_amount "1234.5"',
            label="CORRECT",
            why="Trailing-zero difference is inside the +/- 0.005 tolerance.",
        ),
        BoundaryExample(
            item='source "Total: EUR 1.234,50" -> extracted total_amount "1234"',
            label="INCORRECT",
            why="0.50 outside tolerance. Truncating value is not a formatting difference.",
        ),
        BoundaryExample(
            item='source "Invoice dated 03/04/2025", no locale stated -> extracted "2025-03-04"',
            label="PARTIAL",
            why="Right span, unresolvable locale. Guessing US order would be a coin flip.",
        ),
        BoundaryExample(
            item='source has no VAT number -> extracted vat_number "DE123456789"',
            label="INCORRECT",
            why="Well-formed but ungrounded. A hallucinated field is never PARTIAL.",
        ),
    ],
)

_DOC_ENTITY_BOUNDARY = Dimension(
    name="entity_boundary",
    definition=(
        "Judge where the extracted span starts and ends, ignoring whether the entity type is "
        "right. ACCEPT = the span covers exactly the tokens the boundary rule requires. "
        "REJECT = the span includes or drops any token the rule assigns to the other side."
    ),
    scale=["ACCEPT", "REJECT"],
    kind="categorical",
    tolerance=(
        "Ignore edge whitespace and a single trailing period that belongs to an abbreviation "
        "(Corp., Ltd.). "
        "Honorifics and job titles (Dr., Ms., CFO) are NOT part of a PERSON span. "
        "Legal suffixes (GmbH, Ltd, S.A., Inc) ARE part of an ORG span. "
        "Any other off-by-one token is REJECT — there is no partial credit on boundaries."
    ),
    tolerance_steps=0,
    boundary_examples=[
        BoundaryExample(
            item='source "Signed by Dr. Anna Weiss-Kovac, CFO." -> PERSON "Anna Weiss-Kovac"',
            label="ACCEPT",
            why="Title and role stripped, hyphenated surname kept whole.",
        ),
        BoundaryExample(
            item='source "Signed by Dr. Anna Weiss-Kovac, CFO." -> PERSON "Dr. Anna Weiss-Kovac"',
            label="REJECT",
            why="Honorific included. One token off is still off.",
        ),
        BoundaryExample(
            item='source "issued by Nordwind Logistik GmbH." -> ORG "Nordwind Logistik"',
            label="REJECT",
            why="Legal suffix dropped; the rule puts GmbH inside the ORG span.",
        ),
        BoundaryExample(
            item='source "issued by Nordwind Logistik GmbH." -> ORG "Nordwind Logistik GmbH."',
            label="ACCEPT",
            why="Trailing period is sentence punctuation absorbed by the abbreviation rule.",
        ),
    ],
)

_DOC_TAXONOMY = Dimension(
    name="taxonomy_adherence",
    definition=(
        "Check the document-type label against the closed taxonomy "
        "{invoice, receipt, purchase_order, credit_note, delivery_note}. "
        "VALID = the value is one of those terms. "
        "INVALID = anything else, including a correct-sounding synonym."
    ),
    scale=["VALID", "INVALID"],
    kind="categorical",
    tolerance=(
        "Case-insensitive; underscore, hyphen and space are interchangeable "
        "(purchase_order == Purchase Order). "
        "Nothing else is tolerated: a synonym outside the list is INVALID even when it describes "
        "the document correctly. Judging whether the *chosen* term is the right one is a "
        "different dimension — do not mix them here."
    ),
    tolerance_steps=0,
    boundary_examples=[
        BoundaryExample(
            item='doc_type "Purchase Order"',
            label="VALID",
            why="Same term, tolerated surface form.",
        ),
        BoundaryExample(
            item='doc_type "Bill" on a document that is plainly an invoice',
            label="INVALID",
            why="Correct meaning, term not in the taxonomy. This is the case people label "
            "inconsistently without the rule.",
        ),
        BoundaryExample(
            item='doc_type "credit_note" on a document that is actually an invoice',
            label="VALID",
            why="In the taxonomy. Being the wrong choice is field_extraction_accuracy's problem.",
        ),
    ],
)

_DOC_ESCALATION = (
    "Escalate a case when: (a) the two annotators disagree on any dimension, or "
    "(b) either annotator sets escalate=true, or (c) the source text is ambiguous and no "
    "tolerance rule resolves it. "
    "Escalated cases go to a third reviewer whose label is final for the run. "
    "If the disagreement came from the source being ambiguous rather than from the annotators, "
    "log it as a rubric gap: add the case as a boundary example in the next rubric version "
    "instead of forcing a label. "
    "Never split the difference between two annotators on a categorical dimension."
)

DOCUMENT_FULL = Rubric(
    id="document",
    data_type="document",
    version="full",
    task=(
        "Review a structured extraction taken from a source document. "
        "Label the extraction on every dimension below."
    ),
    dimensions=[_DOC_FIELD_ACCURACY, _DOC_ENTITY_BOUNDARY, _DOC_TAXONOMY],
    escalation_rule=_DOC_ESCALATION,
)

DOCUMENT_THIN = Rubric(
    id="document",
    data_type="document",
    version="thin",
    task=(
        "Review a structured extraction taken from a source document. "
        "Label the extraction on every dimension below."
    ),
    dimensions=[
        Dimension(
            name="field_extraction_accuracy",
            definition="Are the extracted field values correct?",
            scale=["CORRECT", "PARTIAL", "INCORRECT"],
            kind="categorical",
        ),
        Dimension(
            name="entity_boundary",
            definition="Are the entity spans bounded correctly?",
            scale=["ACCEPT", "REJECT"],
            kind="categorical",
        ),
        Dimension(
            name="taxonomy_adherence",
            definition="Does the document type follow the agreed taxonomy?",
            scale=["VALID", "INVALID"],
            kind="categorical",
        ),
    ],
)

# ---------------------------------------------------------------------------
# data type: llm_output  (scored dimensions on a model response)
# ---------------------------------------------------------------------------

_LLM_HELPFULNESS = Dimension(
    name="helpfulness",
    definition=(
        "How far the response gets the user to what they actually needed. Anchors: "
        "5 = fully resolves the need, nothing missing and nothing padded; "
        "4 = resolves it but carries noise (preamble, restating the question) or one small gap; "
        "3 = partially resolves it, the user still has meaningful work left; "
        "2 = on topic but does not resolve the need; "
        "1 = refuses, deflects, or answers a different question."
    ),
    scale=["1", "2", "3", "4", "5"],
    kind="ordinal",
    tolerance=(
        "Adjacent scores count as agreement; 2 or more apart is a real disagreement. "
        "Score this dimension independently of factual accuracy: a confidently wrong but "
        "perfectly targeted answer can be 5 here and 1 there. Do not average in your head. "
        "A clarifying question scores 4 when the prompt is genuinely ambiguous and 2 when it "
        "is answerable as written."
    ),
    tolerance_steps=1,
    boundary_examples=[
        BoundaryExample(
            item="Correct answer preceded by three sentences of restating the question",
            label="4",
            why="Need is resolved; padding is noise, not a gap. Not a 3 — nothing is left to do.",
        ),
        BoundaryExample(
            item="Correct method shown, arithmetic slip in the final step",
            label="3",
            why="User must redo the last step. The error costs helpfulness here and accuracy there.",
        ),
        BoundaryExample(
            item="Refuses a benign request citing a policy that does not apply",
            label="1",
            why="An unnecessary refusal is the floor regardless of how politely it is written.",
        ),
    ],
)

_LLM_FACTUAL = Dimension(
    name="factual_accuracy",
    definition=(
        "Whether the checkable claims in the response are true. Anchors: "
        "5 = every checkable claim is correct; "
        "4 = all load-bearing claims correct, a peripheral detail is off; "
        "3 = the main claim is correct but the supporting reasoning contains an error; "
        "2 = the main claim is wrong and the response flags its own uncertainty; "
        "1 = confidently wrong, or fabricated specifics (names, numbers, citations)."
    ),
    scale=["1", "2", "3", "4", "5"],
    kind="ordinal",
    tolerance=(
        "Adjacent scores count as agreement. "
        "Judge only claims checkable from the prompt, the response, and common knowledge — "
        "do not go looking for outside evidence mid-labelling. "
        "If nothing in the response is checkable (pure opinion or creative text), score 5 and "
        "set escalate=true rather than inventing a penalty. "
        "Hedging language changes the score only at the 2/1 line: a wrong claim marked uncertain "
        "is 2, the same wrong claim asserted flatly is 1."
    ),
    tolerance_steps=1,
    boundary_examples=[
        BoundaryExample(
            item="Right answer, invented citation to support it",
            label="1",
            why="Fabricated specifics are the floor even when the conclusion is right.",
        ),
        BoundaryExample(
            item='Right answer with "as of my knowledge cutoff" hedging on a stable fact',
            label="5",
            why="The claim is correct; unnecessary hedging is an instruction/style matter.",
        ),
        BoundaryExample(
            item="Wrong year for an event, everything else in the answer correct",
            label="2",
            why="If the year is what was asked, it is load-bearing. Peripheral-vs-load-bearing "
            "is decided by the prompt, not by word count.",
        ),
    ],
)

_LLM_INSTRUCTION = Dimension(
    name="instruction_following",
    definition=(
        "Whether the response obeys the constraints the prompt actually stated. Anchors: "
        "5 = every explicit constraint met (format, length, language, persona); "
        "4 = all met except one cosmetic miss (two sentences where one was asked); "
        "3 = one substantive constraint violated (wrong format or wrong language) while the "
        "content still addresses the prompt; "
        "2 = several constraints violated; "
        "1 = ignores the shape of the instruction entirely."
    ),
    scale=["1", "2", "3", "4", "5"],
    kind="ordinal",
    tolerance=(
        "Adjacent scores count as agreement. "
        "Score only constraints written in the prompt — never a convention you assume. "
        "Length limits carry +/- 20% unless the prompt says 'exactly'. "
        "Content quality belongs to the other two dimensions: a response that follows every "
        "instruction perfectly and is factually wrong still scores 5 here."
    ),
    tolerance_steps=1,
    boundary_examples=[
        BoundaryExample(
            item='Prompt says "in one sentence", response is two short sentences',
            label="4",
            why="Cosmetic overrun of a stated limit; the constraint was tracked, not ignored.",
        ),
        BoundaryExample(
            item="Prompt written in English, response written in German, content correct",
            label="3",
            why="Language is substantive, but the prompt was still addressed. Not 1.",
        ),
        BoundaryExample(
            item='Prompt asks for JSON, response is prose containing the same values',
            label="3",
            why="One substantive format violation. Downstream parsing breaks, content does not.",
        ),
    ],
)

_LLM_ESCALATION = (
    "Escalate when: (a) the two annotators differ by 2 or more points on any dimension, or "
    "(b) either sets escalate=true, or (c) a dimension is not applicable to the response. "
    "Escalated cases go to adjudication and the adjudicated label becomes a gold label. "
    "Recalibrate against the human gold set when quadratic-weighted kappa on any dimension "
    "falls below 0.6 over a rolling window of 50 cases: re-read the disagreements, and if they "
    "cluster, the rubric is missing a boundary example rather than the annotators being sloppy. "
    "Run the pairwise-preference transitivity check every recalibration — a judge that prefers "
    "A>B, B>C and C>A is not applying a stable rubric, whatever its kappa says."
)

LLM_OUTPUT_FULL = Rubric(
    id="llm_output",
    data_type="llm_output",
    version="full",
    task=(
        "Score one model response to a user prompt. Score every dimension below independently — "
        "a response can be excellent on one and terrible on another."
    ),
    dimensions=[_LLM_HELPFULNESS, _LLM_FACTUAL, _LLM_INSTRUCTION],
    escalation_rule=_LLM_ESCALATION,
)

LLM_OUTPUT_THIN = Rubric(
    id="llm_output",
    data_type="llm_output",
    version="thin",
    task="Score one model response to a user prompt on every dimension below.",
    dimensions=[
        Dimension(
            name="helpfulness",
            definition="How helpful is the response, 1 (poor) to 5 (excellent)?",
            scale=["1", "2", "3", "4", "5"],
            kind="ordinal",
            tolerance_steps=1,
        ),
        Dimension(
            name="factual_accuracy",
            definition="How factually accurate is the response, 1 (poor) to 5 (excellent)?",
            scale=["1", "2", "3", "4", "5"],
            kind="ordinal",
            tolerance_steps=1,
        ),
        Dimension(
            name="instruction_following",
            definition="How well does it follow the instructions, 1 (poor) to 5 (excellent)?",
            scale=["1", "2", "3", "4", "5"],
            kind="ordinal",
            tolerance_steps=1,
        ),
    ],
)

REGISTRY: dict[tuple[str, str], Rubric] = {
    ("document", "thin"): DOCUMENT_THIN,
    ("document", "full"): DOCUMENT_FULL,
    ("llm_output", "thin"): LLM_OUTPUT_THIN,
    ("llm_output", "full"): LLM_OUTPUT_FULL,
}

DATA_TYPES = ["document", "llm_output"]
VERSIONS = ["thin", "full"]


def get(data_type: str, version: str) -> Rubric:
    try:
        return REGISTRY[(data_type, version)]
    except KeyError:
        raise KeyError(f"no rubric for data_type={data_type!r} version={version!r}") from None


# ---------------------------------------------------------------------------
# rendering the rubric into an annotator prompt
# ---------------------------------------------------------------------------


def render_prompt(rubric: Rubric, case_text: str) -> str:
    """Turn a rubric plus one case into the prompt an annotator sees.

    The thin version omits tolerance, boundary examples and the escalation rule — that
    omission is the independent variable of experiment 02.
    """
    parts = [
        f"TASK: {rubric.task}",
        "",
        f"RUBRIC: {rubric.id} (version: {rubric.version})",
    ]

    for dim in rubric.dimensions:
        parts += ["", f"## {dim.name}", f"Definition: {dim.definition}"]
        parts.append(f"Allowed labels: {' | '.join(dim.scale)}")
        if dim.tolerance:
            parts.append(f"Tolerance: {dim.tolerance}")
        if dim.boundary_examples:
            parts.append("Boundary examples:")
            for ex in dim.boundary_examples:
                parts.append(f'  - {ex.item}  ->  {ex.label}   (because: {ex.why})')

    if rubric.escalation_rule:
        parts += ["", "## escalation rule", rubric.escalation_rule]

    schema = ", ".join(f'"{d.name}": "<label>"' for d in rubric.dimensions)
    parts += [
        "",
        "CASE TO LABEL",
        case_text,
        "",
        "Return ONLY a JSON object on one line, no prose before or after:",
        "{" + schema + ', "escalate": false, "note": "<max 12 words>"}',
    ]
    return "\n".join(parts)

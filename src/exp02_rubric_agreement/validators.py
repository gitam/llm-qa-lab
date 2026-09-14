"""Regex-only checks (format, taxonomy, grounding) that run before any annotator sees a case."""

import re
import unicodedata

from src.utils import normalise

TAXONOMY = {"invoice", "receipt", "purchase_order", "credit_note", "delivery_note"}

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
AMOUNT = re.compile(r"^-?\d+(\.\d{1,2})?$")
VAT = re.compile(r"^[A-Z]{2}[A-Z0-9]{8,12}$")

# Field name -> (validator, human-readable expectation)
FIELD_RULES = {
    "issued_on": (lambda v: bool(ISO_DATE.match(v)), "ISO date YYYY-MM-DD"),
    "total_amount": (lambda v: bool(AMOUNT.match(v)), "decimal with at most 2 places"),
    "vat_number": (lambda v: bool(VAT.match(v)), "2-letter country code + 8-12 alphanumerics"),
    "doc_type": (lambda v: canonical_type(v) in TAXONOMY, f"one of {sorted(TAXONOMY)}"),
}


def canonical_type(value: str) -> str:
    """Apply the taxonomy tolerance rule: case-insensitive, separators interchangeable."""
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def fold(text: str) -> str:
    """Normalise for grounding comparison: NFKC (fullwidth OCR forms), case, whitespace."""
    return normalise(unicodedata.normalize("NFKC", text))


def schema_errors(extracted: dict[str, str]) -> list[dict]:
    """Format violations — these are bugs, not labelling judgements."""
    errors = []
    for field, value in extracted.items():
        rule = FIELD_RULES.get(field)
        if rule is None or value in ("", None):
            continue
        check, expectation = rule
        if not check(value):
            errors.append({"field": field, "value": value, "expected": expectation})
    return errors


def ungrounded_fields(source: str, extracted: dict[str, str]) -> list[str]:
    """Fields whose value doesn't appear in the source: a hallucination shortlist, not a verdict."""
    folded = fold(source)
    return [
        field
        for field, value in extracted.items()
        if value not in ("", None) and fold(str(value)) not in folded
    ]


def missing_fields(extracted: dict[str, str], required: list[str]) -> list[str]:
    return [f for f in required if not extracted.get(f)]


def prescreen(case: dict, required: list[str] | None = None) -> dict:
    """Run every deterministic check over one document case."""
    extracted = case.get("extracted", {})
    return {
        "case_id": case["id"],
        "schema_errors": schema_errors(extracted),
        "ungrounded_fields": ungrounded_fields(case.get("source", ""), extracted),
        "missing_fields": missing_fields(extracted, required or []),
    }


def findings(result: dict) -> dict:
    """The checks that fired in a prescreen result (case id dropped); empty dict means clean."""
    return {check: hits for check, hits in result.items() if check != "case_id" and hits}

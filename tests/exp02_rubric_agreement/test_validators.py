from src.exp02_rubric_agreement.validators import (
    canonical_type,
    findings,
    fold,
    missing_fields,
    prescreen,
    schema_errors,
    ungrounded_fields,
)


def test_canonical_type_applies_the_taxonomy_tolerance_rule():
    assert canonical_type("Purchase Order") == "purchase_order"
    assert canonical_type("  CREDIT-NOTE ") == "credit_note"


def test_schema_accepts_well_formed_fields():
    assert schema_errors({"issued_on": "2025-03-04", "total_amount": "890.00"}) == []


def test_schema_flags_non_iso_dates():
    errors = schema_errors({"issued_on": "03/04/2025"})
    assert [e["field"] for e in errors] == ["issued_on"]


def test_schema_flags_a_synonym_outside_the_taxonomy():
    assert [e["field"] for e in schema_errors({"doc_type": "Bill"})] == ["doc_type"]
    assert schema_errors({"doc_type": "Purchase Order"}) == []


def test_schema_flags_too_many_decimal_places():
    assert [e["field"] for e in schema_errors({"total_amount": "1234.567"})] == ["total_amount"]


def test_schema_ignores_empty_and_unknown_fields():
    assert schema_errors({"issued_on": "", "signatory": "anything at all"}) == []


def test_ungrounded_fields_catches_a_value_absent_from_the_source():
    source = "PO 8812 dated 2025-01-09, supplier Kestrel Tooling Inc."
    extracted = {"supplier": "Kestrel Tooling Inc", "vat_number": "DE123456789"}
    assert ungrounded_fields(source, extracted) == ["vat_number"]


def test_grounding_normalises_fullwidth_ocr_characters():
    source = "Supplier: Ｎｏｒｄｗｉｎｄ Ｌｏｇｉｓｔｉｋ ＧｍｂＨ"
    assert ungrounded_fields(source, {"supplier": "Nordwind Logistik GmbH"}) == []


def test_fold_collapses_case_and_whitespace():
    assert fold("  ACME   Corp.  ") == "acme corp."


def test_missing_fields_treats_empty_string_as_missing():
    extracted = {"doc_type": "invoice", "issued_on": ""}
    assert missing_fields(extracted, ["doc_type", "issued_on", "supplier"]) == [
        "issued_on",
        "supplier",
    ]


def test_findings_keeps_only_checks_that_fired():
    result = {
        "case_id": "doc-x",
        "schema_errors": [{"field": "doc_type"}],
        "ungrounded_fields": [],
        "missing_fields": ["supplier"],
    }
    assert findings(result) == {
        "schema_errors": [{"field": "doc_type"}],
        "missing_fields": ["supplier"],
    }


def test_findings_is_empty_for_a_clean_case():
    clean = {"case_id": "doc-y", "schema_errors": [], "ungrounded_fields": [], "missing_fields": []}
    assert findings(clean) == {}


def test_prescreen_bundles_every_deterministic_check():
    case = {
        "id": "doc-x",
        "source": "Bill dated 03/04/2025 from Bright Leaf Ltd.",
        "extracted": {"doc_type": "Bill", "issued_on": "03/04/2025", "vat_number": "DE123456789"},
    }
    result = prescreen(case, required=["supplier"])
    assert result["case_id"] == "doc-x"
    assert {e["field"] for e in result["schema_errors"]} == {"doc_type", "issued_on"}
    assert result["ungrounded_fields"] == ["vat_number"]
    assert result["missing_fields"] == ["supplier"]

"""Structural checks on the rubrics themselves.

Experiment 02 compares thin vs full. That comparison is only valid if the two versions
differ in *guidance* and nothing else — same dimensions, same label space, same tolerance
steps. These tests are what stops a rubric edit from silently invalidating the result.
"""

import pytest

from src.exp02_rubric_agreement import rubrics


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_thin_and_full_share_the_same_dimensions(data_type):
    thin = rubrics.get(data_type, "thin")
    full = rubrics.get(data_type, "full")
    assert thin.dimension_names() == full.dimension_names()


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_thin_and_full_share_the_same_label_space(data_type):
    thin = rubrics.get(data_type, "thin")
    full = rubrics.get(data_type, "full")
    for name in thin.dimension_names():
        assert thin.dimension(name).scale == full.dimension(name).scale
        assert thin.dimension(name).kind == full.dimension(name).kind
        assert thin.dimension(name).tolerance_steps == full.dimension(name).tolerance_steps


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_full_rubrics_carry_all_four_rubric_parts(data_type):
    full = rubrics.get(data_type, "full")
    assert full.escalation_rule, "a full rubric must say what to do when it does not resolve a case"
    for dim in full.dimensions:
        assert dim.definition
        assert dim.tolerance, f"{dim.name} has no tolerance threshold"
        assert dim.boundary_examples, f"{dim.name} has no boundary examples"


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_thin_rubrics_omit_the_guidance_under_test(data_type):
    thin = rubrics.get(data_type, "thin")
    assert not thin.escalation_rule
    assert all(not d.boundary_examples for d in thin.dimensions)


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_boundary_example_labels_are_inside_the_scale(data_type):
    for dim in rubrics.get(data_type, "full").dimensions:
        for ex in dim.boundary_examples:
            assert ex.label in dim.scale, f"{dim.name}: {ex.label!r} is not a valid label"


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_boundary_examples_explain_themselves(data_type):
    for dim in rubrics.get(data_type, "full").dimensions:
        for ex in dim.boundary_examples:
            assert ex.why, f"{dim.name}: boundary example {ex.item!r} has no reason"


@pytest.mark.parametrize("data_type", rubrics.DATA_TYPES)
def test_ordinal_dimensions_allow_adjacent_scores_and_categorical_do_not(data_type):
    for dim in rubrics.get(data_type, "full").dimensions:
        if dim.kind == "ordinal":
            assert dim.tolerance_steps >= 1
        else:
            assert dim.tolerance_steps == 0


def test_unknown_rubric_raises():
    with pytest.raises(KeyError):
        rubrics.get("document", "medium")


def test_full_prompt_carries_the_guidance_and_thin_does_not():
    case = "SOURCE TEXT:\nx\n\nEXTRACTED FIELDS:\n  doc_type = \"Bill\""
    full = rubrics.render_prompt(rubrics.get("document", "full"), case)
    thin = rubrics.render_prompt(rubrics.get("document", "thin"), case)

    assert "Tolerance:" in full and "Boundary examples:" in full and "escalation rule" in full
    assert "Tolerance:" not in thin and "Boundary examples:" not in thin
    for prompt in (full, thin):
        assert case in prompt
        assert '"field_extraction_accuracy": "<label>"' in prompt
        assert "CORRECT | PARTIAL | INCORRECT" in prompt

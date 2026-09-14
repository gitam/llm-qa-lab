import pytest

from src.exp02_rubric_agreement.agreement import (
    accuracy_vs_gold,
    cohens_kappa,
    disagreements,
    escalation_rate,
    exact_agreement,
    is_degenerate,
    tolerant_agreement,
    transitivity_violations,
)

CAT = ["CORRECT", "PARTIAL", "INCORRECT"]
ORD = ["1", "2", "3", "4", "5"]


def test_exact_agreement_counts_identical_labels():
    a = ["CORRECT", "PARTIAL", "INCORRECT", "CORRECT"]
    b = ["CORRECT", "PARTIAL", "CORRECT", "INCORRECT"]
    assert exact_agreement(a, b) == 0.5


def test_exact_agreement_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        exact_agreement(["CORRECT"], ["CORRECT", "PARTIAL"])


def test_tolerant_agreement_accepts_adjacent_ordinal_scores():
    a = ["4", "3", "5"]
    b = ["5", "3", "2"]  # off by 1, exact, off by 3
    assert tolerant_agreement(a, b, ORD, steps=1) == pytest.approx(2 / 3)
    assert tolerant_agreement(a, b, ORD, steps=0) == pytest.approx(1 / 3)


def test_kappa_is_one_for_perfect_agreement():
    a = ["CORRECT", "PARTIAL", "INCORRECT"]
    assert cohens_kappa(a, a, CAT) == pytest.approx(1.0)


def test_kappa_is_zero_when_agreement_is_chance_level():
    # po = 0.5, and each annotator uses each label half the time -> pe = 0.5
    a = ["CORRECT", "CORRECT", "PARTIAL", "PARTIAL"]
    b = ["CORRECT", "PARTIAL", "CORRECT", "PARTIAL"]
    assert cohens_kappa(a, b, CAT) == pytest.approx(0.0)


def test_kappa_exposes_high_raw_agreement_on_a_skewed_label():
    # 90% raw agreement, but both annotators just default to CORRECT, so most of that
    # agreement is chance. po=0.90, pe=0.81 -> kappa=0.47: "substantial" by raw count,
    # only "moderate" once chance is removed.
    a = ["CORRECT"] * 9 + ["PARTIAL"]
    b = ["CORRECT"] * 9 + ["INCORRECT"]
    assert exact_agreement(a, b) == pytest.approx(0.9)
    assert cohens_kappa(a, b, CAT) == pytest.approx(0.09 / 0.19)
    assert cohens_kappa(a, b, CAT) < exact_agreement(a, b) - 0.4


def test_kappa_returns_one_when_both_annotators_use_a_single_shared_label():
    a = b = ["CORRECT"] * 5
    assert cohens_kappa(a, b, CAT) == pytest.approx(1.0)


def test_degeneracy_flags_the_case_kappa_cannot_see():
    # Both wave everything through: perfect agreement, perfect kappa, zero information.
    a = b = ["ACCEPT"] * 8
    assert exact_agreement(a, b) == pytest.approx(1.0)
    assert cohens_kappa(a, b, ["ACCEPT", "REJECT"]) == pytest.approx(1.0)
    assert is_degenerate(a, b) is True


def test_degeneracy_flags_a_single_collapsed_margin():
    a = ["ACCEPT", "REJECT", "ACCEPT"]
    b = ["ACCEPT"] * 3
    assert is_degenerate(a, b) is True


def test_discriminating_annotators_are_not_degenerate():
    # Both use more than one label, even though they disagree on two of the three cases.
    assert is_degenerate(["ACCEPT", "REJECT", "REJECT"], ["ACCEPT", "ACCEPT", "REJECT"]) is False


def test_quadratic_weighting_punishes_distant_ordinal_disagreement_more():
    near_a, near_b = ["3", "3", "4"], ["4", "3", "3"]
    far_a, far_b = ["1", "3", "5"], ["5", "3", "1"]
    assert cohens_kappa(near_a, near_b, ORD, weights="quadratic") > cohens_kappa(
        far_a, far_b, ORD, weights="quadratic"
    )


def test_unknown_weighting_scheme_is_rejected():
    with pytest.raises(ValueError):
        cohens_kappa(["1"], ["1"], ORD, weights="cubic")


def test_disagreements_reports_only_cases_outside_tolerance():
    ids = ["c1", "c2", "c3"]
    a, b = ["5", "4", "1"], ["4", "4", "5"]
    out = disagreements(ids, a, b, ORD, steps=1)
    assert [d["case_id"] for d in out] == ["c3"]
    assert out[0]["distance"] == 4


def test_escalation_rate_counts_either_annotator():
    assert escalation_rate([True, False, False], [False, True, False]) == pytest.approx(2 / 3)


def test_accuracy_vs_gold_skips_unlabelled_cases():
    labels = ["CORRECT", "PARTIAL", "INCORRECT"]
    gold = ["CORRECT", None, "CORRECT"]
    assert accuracy_vs_gold(labels, gold) == pytest.approx(0.5)


def test_accuracy_vs_gold_is_none_without_any_gold_labels():
    assert accuracy_vs_gold(["CORRECT"], [None]) is None


def test_transitivity_accepts_a_strict_ordering():
    prefs = {("A", "B"): "A", ("B", "C"): "B", ("A", "C"): "A"}
    assert transitivity_violations(prefs) == []


def test_transitivity_detects_a_preference_cycle():
    prefs = {("A", "B"): "A", ("B", "C"): "B", ("A", "C"): "C"}
    assert transitivity_violations(prefs) != []


def test_transitivity_ignores_ties():
    prefs = {("A", "B"): "TIE", ("B", "C"): "B", ("A", "C"): "C"}
    assert transitivity_violations(prefs) == []

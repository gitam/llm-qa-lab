"""Inter-annotator agreement metrics: how often two annotators agree, and how much beyond chance."""

from collections import Counter


def _positions(labels: list[str], scale: list[str]) -> list[int]:
    return [scale.index(x) for x in labels]


def exact_agreement(a: list[str], b: list[str]) -> float:
    """Fraction of cases where both annotators chose the identical label."""
    if not a:
        return 0.0
    if len(a) != len(b):
        raise ValueError("annotator label lists must be the same length")
    return sum(x == y for x, y in zip(a, b)) / len(a)


def tolerant_agreement(a: list[str], b: list[str], scale: list[str], steps: int) -> float:
    """Fraction of cases within `steps` scale positions of each other (steps=0 is exact)."""
    if not a:
        return 0.0
    if len(a) != len(b):
        raise ValueError("annotator label lists must be the same length")
    pa, pb = _positions(a, scale), _positions(b, scale)
    return sum(abs(x - y) <= steps for x, y in zip(pa, pb)) / len(pa)


def cohens_kappa(a: list[str], b: list[str], scale: list[str], weights: str = "unweighted") -> float:
    """Cohen's kappa: "unweighted" for categorical scales, "linear"/"quadratic" for ordinal ones."""
    if not a:
        return 0.0
    if len(a) != len(b):
        raise ValueError("annotator label lists must be the same length")

    k = len(scale)
    if k < 2:
        return 1.0 if all(x == y for x, y in zip(a, b)) else 0.0

    pa, pb = _positions(a, scale), _positions(b, scale)
    n = len(pa)

    if weights == "unweighted":
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    elif weights == "linear":
        w = [[abs(i - j) / (k - 1) for j in range(k)] for i in range(k)]
    elif weights == "quadratic":
        w = [[((i - j) / (k - 1)) ** 2 for j in range(k)] for i in range(k)]
    else:
        raise ValueError(f"unknown weights {weights!r}")

    observed = [[0.0] * k for _ in range(k)]
    for i, j in zip(pa, pb):
        observed[i][j] += 1 / n

    count_a, count_b = Counter(pa), Counter(pb)
    expected = [[(count_a[i] / n) * (count_b[j] / n) for j in range(k)] for i in range(k)]

    num = sum(w[i][j] * observed[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * expected[i][j] for i in range(k) for j in range(k))

    if den == 0:
        # Both used one identical label: kappa is undefined, 1.0 by convention (see is_degenerate)
        return 1.0 if num == 0 else 0.0
    return 1 - num / den


def is_degenerate(a: list[str], b: list[str]) -> bool:
    """True if either annotator used one label for every case: agreement scores mean nothing."""
    return len(set(a)) <= 1 or len(set(b)) <= 1


def disagreements(
    case_ids: list[str], a: list[str], b: list[str], scale: list[str], steps: int
) -> list[dict]:
    """Cases outside tolerance — the ones the escalation rule has to catch."""
    pa, pb = _positions(a, scale), _positions(b, scale)
    return [
        {"case_id": cid, "a": a[i], "b": b[i], "distance": abs(pa[i] - pb[i])}
        for i, cid in enumerate(case_ids)
        if abs(pa[i] - pb[i]) > steps
    ]


def escalation_rate(flags_a: list[bool], flags_b: list[bool]) -> float:
    """Fraction of cases where at least one annotator asked for escalation."""
    if not flags_a:
        return 0.0
    return sum(x or y for x, y in zip(flags_a, flags_b)) / len(flags_a)


def accuracy_vs_gold(labels: list[str], gold: list[str | None]) -> float | None:
    """Accuracy against hand-written gold labels; None if no case has a gold label yet."""
    pairs = [(x, g) for x, g in zip(labels, gold) if g is not None]
    if not pairs:
        return None
    return sum(x == g for x, g in pairs) / len(pairs)


# Consistency check: pairwise-preference transitivity


def transitivity_violations(preferences: dict[tuple[str, str], str]) -> list[tuple[str, str, str]]:
    """Find preference cycles (A>B, B>C, C>A) in a {(x, y): winner} map; ties are skipped."""
    beats: dict[str, set[str]] = {}
    items: set[str] = set()
    for (x, y), winner in preferences.items():
        items.update((x, y))
        if winner == "TIE" or winner not in (x, y):
            continue
        loser = y if winner == x else x
        beats.setdefault(winner, set()).add(loser)

    ordered = sorted(items)
    cycles = []
    for i, x in enumerate(ordered):
        for y in ordered[i + 1 :]:
            for z in ordered:
                if z in (x, y):
                    continue
                if y in beats.get(x, set()) and z in beats.get(y, set()) and x in beats.get(z, set()):
                    cycles.append((x, y, z))
    return cycles

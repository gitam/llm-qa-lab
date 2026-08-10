def normalise(text: str) -> str:
    """Lowercase, strip whitespace at edges, collapse internal whitespace."""
    return " ".join(text.lower().split())
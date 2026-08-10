from src.utils import normalise


def test_normalise_lowercases():
    assert normalise("HELLO") == "hello"


def test_normalise_strips_edges():
    assert normalise("  hi  ") == "hi"


def test_normalise_collapses_internal_whitespace():
    assert normalise("hello    world") == "hello world"


def test_normalise_handles_empty_string():
    assert normalise("") == ""
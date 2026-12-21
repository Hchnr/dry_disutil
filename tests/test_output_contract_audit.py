"""Regression coverage for the archived program format recheck."""

from scripts.audit_olmo31_contract_strict_format import matching_format


def test_fenced_format_requires_a_single_whole_block():
    one = "```python\ndef solve():\n    return 1\n```"
    assert matching_format("fenced", one)
    assert not matching_format("fenced", one + "\n" + one)
    assert not matching_format("fenced", "Explanation\n" + one)
    assert not matching_format("fenced", one + "\nExplanation")


def test_plain_format_requires_unwrapped_parseable_source():
    one = "def solve():\n    return 1"
    assert matching_format("plain", one)
    assert not matching_format("plain", "```python\n" + one + "\n```")
    assert not matching_format("plain", " ")

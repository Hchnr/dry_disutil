from types import SimpleNamespace

from scripts.olmo3_conditioned_teacher_body_transfer import rebase_body


class FramingTokenizer:
    """A marker can decode from individual tokens or from one special token."""

    marker = "</think>"
    marker_id = 512

    def encode(self, text, add_special_tokens=False):
        ids = []
        before, marker, after = text.partition(self.marker)
        ids.extend(map(ord, before))
        if marker:
            ids.append(self.marker_id)
            ids.extend(map(ord, after))
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.marker if token == self.marker_id else chr(token) for token in ids)


def test_rebase_preserves_native_framing_tokens_even_if_reencoding_would_change_them():
    tokenizer = FramingTokenizer()
    framing = "</think>\n\n```python\n"
    original = list(map(ord, framing + "def total(x):\n    return 0\n```"))
    teacher = list(map(ord, "```python\ndef total(x):\n    return sum(x)\n```"))

    result = rebase_body({"function": "total"}, tokenizer, original, teacher)

    assert result[:len(framing)] == original[:len(framing)]
    assert tokenizer.marker_id not in result
    assert tokenizer.decode(result) == framing + "def total(x):\n    return sum(x)\n```"


def test_rebase_rejects_ambiguous_function_definition():
    tokenizer = FramingTokenizer()
    original = list(map(ord, "def total(x):\n    return 0\n"))
    teacher = list(map(ord, "def total(x):\n    return sum(x)\ndef total(x):\n    return 2\n"))

    assert rebase_body({"function": "total"}, tokenizer, original, teacher) is None

from types import SimpleNamespace
from typing import ClassVar

from scripts.audit_olmo3_fallback_operational import literal_splice


class SplitDelimiterTokenizer:
    by_id: ClassVar[dict[int, str]] = {1: "</", 2: "think", 3: ">", 4: "\ncode", 5: " before", 6: " after",
                                      7: "</think>"}

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(self.by_id[token] for token in ids)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        vocabulary = sorted(self.by_id.items(), key=lambda pair: -len(pair[1]))
        ids = []
        while text:
            token, segment = next((k, v) for k, v in vocabulary if text.startswith(v))
            ids.append(token)
            text = text[len(segment):]
        return SimpleNamespace(ids=ids)


def test_source_splice_preserves_literal_native_ids_before_amended_code():
    tokenizer = SplitDelimiterTokenizer()
    original = [1, 2, 3, 4, 5]
    amended = "</think>\ncode after"
    assert tokenizer.encode(amended, add_special_tokens=False).ids == [7, 4, 6]

    result, shared = literal_splice(tokenizer, original, amended)

    assert shared == 4
    assert result == [1, 2, 3, 4, 6]
    assert tokenizer.decode(result, skip_special_tokens=False) == amended

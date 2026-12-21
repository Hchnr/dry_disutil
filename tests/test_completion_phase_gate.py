"""Check the body predicate and which native closure targets may be changed."""

from scripts.eval_olmo31_completion_phase import FENCE, ConditionalDecoder, has_function_body


class PieceTokenizer:
    pieces = ("", FENCE, "python\n", "def f(x):\n    pass\n",
              "def f(x):\n    return x\n", "    return x\n", "plain text\n")

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids)


def test_body_requires_executable_code():
    assert not has_function_body("def f(x):\n    'stub'\n    pass\n")
    assert not has_function_body("def f(x):\n    raise NotImplementedError()\n")
    assert not has_function_body("def f(x):\n    if x:\n")
    assert has_function_body("def f(x):\n    return x\n")
    assert has_function_body("def f(x):\n    raise ValueError(x)\n")


def test_gate_only_checks_next_closing_fence_in_first_python_block():
    decoder = object.__new__(ConditionalDecoder)
    decoder.tok = PieceTokenizer()
    decoder.target = 1
    decoder.fence_lookup = {1}
    assert decoder.closes_incomplete_block([1, 2, 3], 1)
    assert not decoder.closes_incomplete_block([1, 2, 3], 5)
    assert not decoder.closes_incomplete_block([1, 2, 4], 1)
    assert not decoder.closes_incomplete_block([1, 2, 3, 1], 1)
    assert not decoder.closes_incomplete_block([6], 1)
    assert not decoder.closes_incomplete_block([], 1)

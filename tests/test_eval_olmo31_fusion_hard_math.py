from fractions import Fraction

import pytest

from scripts.eval_olmo31_fusion_hard_math import final_rational, gold, rational


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"Reasoning \boxed{2}. The final answer is \(\boxed{-\frac{3}{4}}\).", Fraction(-3, 4)),
        (r"The answer is $\frac1{2}$.", Fraction(1, 2)),
        ("Conclusion follows.\n**Answer:** 1,000.50", Fraction(2001, 2)),
        (r"Reasoning \boxed{3}+5", None),
        (r"Work: \boxed{2}. Later \boxed{3", None),
        (r"The final answer is 5. The final answer is 1/0", None),
        ("The numerator is 3, and the denominator is 4.", None),
    ],
)
def test_final_rational_requires_last_explicit_value(text, expected):
    assert final_rational(text) == expected


def test_gold_only_extracts_last_box_and_rejects_non_rational_syntax():
    assert gold(r"First \boxed{2}. Thus \boxed{\dfrac{2}{-3}}, as above.") == Fraction(-2, 3)
    assert gold(r"The value is \boxed{\sqrt{2}}.") is None
    assert gold(r"The values are \boxed{1} and \boxed{2, 3}.") is None
    assert rational(r"\frac{1}{2} and \frac13") is None
    assert rational("1 2") is None

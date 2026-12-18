from drydistill.generation import number, score, early_stop


def test_number():
    assert number("First, 32.\nAnswer: $1,275\nAgain 42") == "1275"
    assert number("No answer.") is None
    assert number("minus -2.4") == "-2.4"


def test_correct():
    row = {"task": "gsm8k", "answer": "453"}
    assert score(row, "combining 99\nAnswer: 453.0\n")["correct"] == 1
    assert score(row, "452")["correct"] == 0
    assert not early_stop(row, "Answer: 45")
    assert early_stop(row, "Answer: 453\n\n")

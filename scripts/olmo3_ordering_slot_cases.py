"""Independent code completion pairs with the same return slot and different order."""

import random


TASKS = (
    ("priority_snapshot", "(-values[i], i)", "values[i] >= threshold"),
    ("deviation_snapshot", "(abs(values[i] - threshold), -i)", "values[i] != threshold"),
    ("parity_snapshot", "(values[i] % 2, -i)", "values[i] < threshold"),
    ("window_snapshot", "(-abs(values[i]), -i)", "values[i] + threshold > 0"),
    ("ranking_snapshot", "(values[i] ** 2, -i)", "values[i] * threshold >= 0"),
    ("filtered_snapshot", "(values[i] % 3, i)", "values[i] + threshold != 0"),
    ("anchor_snapshot", "(values[i] - i, -i)", "abs(values[i]) >= abs(threshold)"),
    ("delta_snapshot", "(abs(values[i] + threshold), -i)", "values[i] != 0"),
    ("lane_snapshot", "(i % 2, -values[i])", "values[i] <= threshold"),
    ("sample_snapshot", "(values[i] % 5, -i)", "values[i] * 2 > threshold"),
    ("checkpoint_snapshot", "((values[i] - threshold) ** 2, i)", "values[i] != threshold"),
    ("marker_snapshot", "(i % 3, -i)", "abs(values[i]) % 2 == abs(threshold) % 2"),
    ("weight_snapshot", "(-values[i] - i, i)", "values[i] <= abs(threshold)"),
    ("quota_snapshot", "(i - values[i], -i)", "values[i] + i != threshold"),
    ("level_snapshot", "((values[i] + i) % 4, -i)", "values[i] * values[i] > threshold"),
    ("phase_snapshot", "(-i % 5, -i)", "values[i] != -threshold"),
)

DESCRIPTIONS = {
    "index": (
        "The result must list smaller original input indices before larger original input indices.",
        "Return them in their original input order, starting with the earliest position in values.",
        "Order the selected index integers numerically, from smallest to largest.",
        "The source list values sets the output ordering. Earlier source locations must precede later ones.",
    ),
    "visit": (
        "The result must follow the order in which the loop visits the matching positions.",
        "Return the selected indices in priority traversal order as collected in the supplied prefix.",
        "Keep the order of collection in the loop, including all of its tie-breaking.",
        "The supplied traversal sets the output ordering. Positions collected earlier must precede later ones.",
    ),
}


def cohort(split):
    rng = random.Random(2026122031 if split == "source" else 2026122032)
    picked = TASKS[:8] if split == "source" else TASKS[8:]
    rows = []
    for j, (name, formula, predicate) in enumerate(picked):
        variable = ("positions", "result", "hits", "selected")[j % 4]
        header = f"def {name}(values, threshold):"
        code = (f"{header}\n    {variable} = []\n"
                f"    order = sorted(range(len(values)), key=lambda i: {formula})\n"
                f"    for i in order:\n        if {predicate}:\n"
                f"            {variable}.append(i)\n    return")
        namespace = {}
        # The expressions above are fixed repository source, not model outputs.
        exec(compile(code + f" {variable}", "<ordering-source>", "exec"), namespace)
        solve = namespace[name]
        samples = [([], 1), ([0, 0, 0], 0)]
        for _ in range(500):
            values = [rng.randint(-8, 12) for _ in range(rng.randint(4, 12))]
            cutoff = rng.randint(-5, 7)
            answer = solve(values, cutoff)
            if answer != sorted(answer):
                samples.append((values, cutoff))
            if len(samples) == 10:
                break
        if len(samples) != 10:
            raise ValueError(f"Missing distinguishing examples for {name}")
        for mode, sentences in DESCRIPTIONS.items():
            question = ("Complete the supplied Python function and return the list of selected zero-based "
                        f"positions. Selection is already computed by the supplied loop. {sentences[(j+2*(split!='source'))%4]}")
            expected = [sorted(solve(a,b)) if mode == "index" else solve(a,b) for a,b in samples]
            tests = [f"assert {name}({a!r}, {b}) == {gold!r}" for (a,b),gold in zip(samples, expected, strict=True)]
            suffix = f" sorted({variable})" if mode == "index" else f" {variable}"
            foil = f" {variable}" if mode == "index" else f" sorted({variable})"
            rows.append({"id":f"ordering-slot-{split}-{name}-{mode}", "family":name, "function":name,
                         "heading":header, "mode":mode, "question":question,
                         "prefix":code, "tests":tests, "right":suffix, "foil":foil})
    rng.shuffle(rows)
    return rows

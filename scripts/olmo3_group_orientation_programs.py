"""Fresh pure-algorithm prompts pairing one-way group pairs with directed controls."""

import random


TASKS = (
    ("bucket_residue_count",
     "Return the total number of position pairs for which a + b - marker is divisible by period.",
     "return sum((a + b - marker) % period == 0 for u, v in selected for a in groups[u] for b in groups[v])",
     0),
    ("product_gap_total",
     "For each position pair whose product a * b is congruent to marker modulo period, add "
     "1 + abs(a - b). Return the total.",
     "return sum(1 + abs(a - b) for u, v in selected for a in groups[u] for b in groups[v]"
     " if (a * b - marker) % period == 0)",
     0),
    ("bucket_difference_histogram",
     "Return a list of period integers. For a position pair add one to entry "
     "(b - a - marker) % period.",
     "counts = [0] * period\n"
     "for u, v in selected:\n"
     "    for a in groups[u]:\n"
     "        for b in groups[v]:\n"
     "            counts[(b - a - marker) % period] += 1\n"
     "return counts",
     [0, 0, 0]),
    ("oriented_bucket_checksum",
     "For each position pair with (a - 2 * b - marker) divisible by period, add a - 2 * b. "
     "Return the signed total.",
     "return sum(a - 2 * b for u, v in selected for a in groups[u] for b in groups[v]"
     " if (a - 2 * b - marker) % period == 0)",
     0),
    ("offset_position_mass",
     "Number positions within each group from zero. Write i for a's position and j for b's position. "
     "If (a + b - marker) is divisible by period, add (i + 1) * (j + 1). Return the sum.",
     "return sum((i + 1) * (j + 1) for u, v in selected for i, a in enumerate(groups[u])"
     " for j, b in enumerate(groups[v]) if (a + b - marker) % period == 0)",
     0),
    ("bucket_outgoing_counts",
     "Return one count per input group in their original order. Only the first group of a position pair "
     "receives a count, and only when a < b and b - a - marker is divisible by period.",
     "counts = [0] * len(groups)\n"
     "for u, v in selected:\n"
     "    counts[u] += sum(a < b and (b - a - marker) % period == 0 for a in groups[u] for b in groups[v])\n"
     "return counts",
     [0]),
    ("cross_bucket_square_score",
     "For each position pair with (a + marker) % period equal to b % period, add (a - b) ** 2. "
     "Return the total.",
     "return sum((a - b) ** 2 for u, v in selected for a in groups[u] for b in groups[v]"
     " if (a + marker) % period == b % period)",
     0),
    ("nonempty_bucket_links",
     "For each selected pair of groups add a single point if it contains at least one position pair "
     "with ((a - marker) * (b + marker)) divisible by period. Return the number of points.",
     "return sum(any(((a - marker) * (b + marker)) % period == 0"
     " for a in groups[u] for b in groups[v]) for u, v in selected)",
     0),
)


def oracle_for(name, body, ordered):
    heading = f"def {name}(groups, period, marker):"
    relation = "u != v" if ordered else "u < v"
    source = f"{heading}\n    selected = tuple((u, v) for u in range(len(groups)) for v in range(len(groups)) if {relation})"
    return heading, source + "\n" + "\n".join(f"    {line}" for line in body.splitlines())


def group_pairs():
    randomizer = random.Random(202612200731)
    common = [([[]], 3, -1), ([[], [], []], 1, 0), ([[0], [0]], 2, 0)]
    pool = [([[randomizer.randrange(-9, 10) for _ in range(randomizer.randrange(1, 5))]
              for _ in range(randomizer.randrange(2, 5))], randomizer.randrange(1, 6), randomizer.randrange(-7, 8))
            for _ in range(300)]
    result = []
    for name, ask, body, known in TASKS:
        sources = [oracle_for(name, body, ordered) for ordered in (False, True)]
        implementations = []
        for _, definition in sources:
            scope = {}
            exec(definition, scope)
            implementations.append(scope[name])
        fixed = ([[]], 3, -1)
        if any(fn(*fixed) != known for fn in implementations):
            raise ValueError(f"Empty-input result disagrees with the hand-checked value for {name}")
        distinguishing = [args for args in pool if implementations[0](*args) != implementations[1](*args)][:5]
        if len(distinguishing) != 5:
            raise ValueError("Each matched task pair needs five distinguishing tests")
        pair = []
        for i, ((heading, definition), implementation) in enumerate(zip(sources, implementations, strict=True)):
            key = "ordered" if i else "forward"
            rule = ("For distinct group indices consider both orders of the two groups as separate choices."
                    if i else "For distinct group indices count a group pair once, always taking the lower group index first.")
            question = ("The inputs are a list of integer lists groups, a positive integer period and an integer marker. "
                        f"{rule} Within a group pair select a position in the first group with value a and one "
                        f"in the second group with value b. Positions count individually even if values repeat. {ask}")
            tests = [f"{name}({', '.join(map(repr, args))}) == {implementation(*args)!r}" for args in [*common, *distinguishing]]
            pair.append({"id": f"comparison-transfer-{name}-{key}", "function": name, "heading": heading,
                         "question": question, "tests": tests, "oracle": definition, "stratum": key, "pair": name})
        result.append(pair)
    return result


def controls():
    fixtures = (
        ("count_queue_panics", "Return the number of indices whose value is strictly below both immediate "
         "neighbors. Endpoints have one or no neighbors and are never counted.",
         "def count_queue_panics(values):\n    return sum(a > b < c for a, b, c in zip(values, values[1:], values[2:]))",
         (([], 0), ([2, 1, 2], 1), ([3, 2, 1], 0), ([5, 0, 3, -1, 8], 2), ([3, 3, 3], 0))),
        ("collect_transient_parities", "Return all values with odd occurrence count in order of their first "
         "appearance. Preserve signed integers exactly.",
         "def collect_transient_parities(values):\n    return [x for x in dict.fromkeys(values) if values.count(x) % 2]",
         (([], []), ([2, 2], []), ([7, 2, 7, -1, 2, 2], [2, -1]), ([0, 9, 0], [9]), ([9, 3, 9, 9], [9, 3]))),
        ("remove_earliest_adjacent_repeat", "If there is an adjacent pair of equal integers, delete only the "
         "first occurrence in the earliest such pair and return the resulting list. Otherwise return the same values.",
         "def remove_earliest_adjacent_repeat(values):\n"
         "    for i in range(len(values) - 1):\n"
         "        if values[i] == values[i + 1]:\n"
         "            return values[:i] + values[i + 1:]\n"
         "    return values[:]",
         (([], []), ([3, 2, 2, 2], [3, 2, 2]), ([1, 2, 1], [1, 2, 1]),
          ([5, 5, 6, 6], [5, 6, 6]), ([-1, -1, 2], [-1, 2]))),
        ("record_prefix_minima", "Return the zero-based indices of each new strict prefix minimum. The first "
         "index is included if the list is nonempty. Ties do not count.",
         "def record_prefix_minima(values):\n"
         "    return [i for i, v in enumerate(values) if all(v < a for a in values[:i])]",
         (([], []), ([2, 2, 1, 1], [0, 2]), ([7, 6, 5], [0, 1, 2]),
          ([1, 2, 3], [0]), ([0, -2, -1, -3, -3], [0, 1, 3]))),
    )
    return [{"id": f"comparison-transfer-control-{name}", "function": name, "question": ask,
             "heading": definition.splitlines()[0], "tests": [f"{name}({x!r}) == {y!r}" for x, y in entries],
             "oracle": definition, "stratum": "control", "pair": None}
            for name, ask, definition, entries in fixtures]


def inventory():
    pairs = group_pairs()
    unrelated = controls()
    results = [case for i in range(0, 6, 2) for case in
               (pairs[i][0], pairs[i + 1][1], pairs[i][1], pairs[i + 1][0])]
    results.extend((pairs[6][0], pairs[7][1], unrelated[0], unrelated[1],
                    pairs[7][0], pairs[6][1], unrelated[2], unrelated[3]))
    return results

"""Distinct prospective program pairs testing when direction changes the computation."""

from itertools import combinations, permutations
from random import Random


def values(groups, directed):
    choose = permutations if directed else combinations
    return [(i, j, p, q, a, b) for i, j in choose(range(len(groups)), 2)
            for p, a in enumerate(groups[i]) for q, b in enumerate(groups[j])]


TASKS = (
    ("directional_label_product",
     "For each position selection with (2*x+y) modulo period equal to marker modulo period, "
     "add x*y. Return the signed sum.",
     "total += x*y if (2*x+y-marker) % period == 0 else 0", "total = 0", "total",
     lambda rows, m, k: sum(a * b for _, _, _, _, a, b in rows if (2*a+b-k) % m == 0)),
    ("even_bridge_coordinates",
     "For each position selection, count one if the first value is smaller than the second and the "
     "second index within its group minus the first index has remainder marker modulo period. "
     "All within-group indices start from zero. Return the count.",
     "total += x < y and (q-p-marker) % period == 0", "total = 0", "total",
     lambda rows, m, k: sum(a < b and (q-p-k) % m == 0 for _, _, p, q, a, b in rows)),
    ("group_shift_minimum",
     "For every position selection with (first value minus marker) modulo period equal to the second "
     "value modulo period, form second value minus first value. Return the minimum of those "
     "differences, or None if no selection qualifies.",
     "if (x-y-marker) % period == 0:\n    qualifying.append(y-x)",
     "qualifying = []", "min(qualifying, default=None)",
     lambda rows, m, k: min((b-a for _, _, _, _, a, b in rows if (a-b-k) % m == 0), default=None)),
    ("forward_prefix_histogram",
     "Return a list of period counts. Each position selection adds one to slot "
     "(first value + 2*second value + marker) % period.",
     "counts[(x+2*y+marker) % period] += 1", "counts = [0] * period", "counts",
     lambda rows, m, k: [sum((a+2*b+k) % m == i for _, _, _, _, a, b in rows) for i in range(m)]),
    ("pair_score_multiplicity",
     "Each selection with (first value + second value) % period equal to marker % period produces "
     "the score 3*first value - second value. Return the number of distinct scores.",
     "if (x+y-marker) % period == 0:\n    scores.add(3*x-y)", "scores = set()", "len(scores)",
     lambda rows, m, k: len({3*a-b for _, _, _, _, a, b in rows if (a+b-k) % m == 0})),
    ("incoming_matching_weight",
     "Return one integer per input group, initially zero. If (first value - second value - marker) "
     "is divisible by period, add 1+abs(first value) to the second group’s total.",
     "if (x-y-marker) % period == 0:\n    totals[j] += 1+abs(x)", "totals = [0] * len(groups)", "totals",
     lambda rows, m, k, n: [sum(1+abs(a) for _, j, _, _, a, b in rows if j==g and (a-b-k) % m==0)
                            for g in range(n)]),
    ("distinct_group_witness_links",
     "Return the number of group-pair choices having at least one selection with first value "
     "strictly greater than second value and (first value + marker - second value) divisible by period. "
     "Multiple qualifying selections contribute only one for that group-pair choice.",
     "if x > y and (x+marker-y) % period == 0:\n    links.add((i,j))", "links = set()", "len(links)",
     lambda rows, m, k: len({(i,j) for i,j,_,_,a,b in rows if a>b and (a+k-b) % m==0})),
    ("residue_weighted_pairs",
     "For each selection with (first value * second value + marker) % period equal to zero, add "
     "the square of the first value plus the absolute value of the second value. Return the total.",
     "if (x*y+marker) % period == 0:\n    total += x*x+abs(y)", "total = 0", "total",
     lambda rows, m, k: sum(a*a+abs(b) for _,_,_,_,a,b in rows if (a*b+k) % m==0)),
    ("largest_group_residue_span",
     "When (first value + marker) % period equals second value % period, form "
     "second value minus twice first value. Return the maximum score, or zero if none qualifies. "
     "A negative maximum is allowed when selections do qualify.",
     "if (x+marker-y) % period == 0:\n    scores.append(y-2*x)", "scores = []",
     "max(scores, default=0)",
     lambda rows, m, k: max((b-2*a for _,_,_,_,a,b in rows if (a+k-b) % m==0), default=0)),
    ("stable_pair_mask_counts",
     "Return a pair of integers [low, high]. Consider only selections with "
     "(first value + second value + marker) % period equal to zero. Count selections whose "
     "first value is at most the second in low, and the rest in high.",
     "if (x+y+marker) % period == 0:\n    counts[int(x>y)] += 1", "counts = [0, 0]", "counts",
     lambda rows, m, k: [sum((a+b+k)%m==0 and (a>b)==flag for _,_,_,_,a,b in rows) for flag in (False,True)]),
)


RULES = (
    ("Select the first and second groups from different input positions. For each unordered pair "
     "of input positions, take the earlier one as the first group exactly once.",
     "Select the first and second groups from different input positions. Each possible assignment "
     "of first and second group is counted separately, including both orientations of a group pair."),
    ("Enumerate every pair of distinct group positions once, using the group with the lower index as first.",
     "Enumerate every ordered pair of distinct group positions. Reversing the order is a separate choice."),
    ("Respect the input order: the first group must occur before the second group in the list.",
     "Either order is allowed: first and second distinguish the two roles, so count both orders separately."),
)


def make_reference(heading, directed, start, action, result):
    condition = "i != j" if directed else "i < j"
    code = [heading, "    " + start, "    for i, first in enumerate(groups):",
            "        for j, second in enumerate(groups):", "            if " + condition + ":",
            "                for p, x in enumerate(first):", "                    for q, y in enumerate(second):"]
    code.extend("                        " + line for line in action.splitlines())
    code.append("    return " + result)
    return "\n".join(code)


def cases():
    rng = Random(202612200834)
    samples = [([], 1, 0), ([[], [], []], 2, -1), ([[0, 0], [0, 0, 0]], 3, 0)]
    pool = [([[rng.randrange(-8, 9) for _ in range(rng.randrange(0, 5))]
             for _ in range(rng.randrange(2, 6))], rng.randrange(1, 7), rng.randrange(-8, 9)) for _ in range(240)]
    paired = []
    for index, (name, action_text, body, start, final, reducer) in enumerate(TASKS):
        heading = f"def {name}(groups, period, marker):"

        def answer(g, m, k, ordered, reduce=reducer, per_group=name == "incoming_matching_weight"):
            args = values(g, ordered), m, k
            return reduce(*args, len(g)) if per_group else reduce(*args)

        distinguish = [record for record in pool if answer(*record, False) != answer(*record, True)][:6]
        if len(distinguish) != 6:
            raise ValueError(f"Too few semantic distinguishing examples for {name}")
        family = []
        for oriented, tag in enumerate(("forward", "ordered")):
            rule = RULES[index % len(RULES)][oriented]
            question = ("Given groups, a list of lists of integers, a positive period, and a signed marker, "
                        f"process pairs of groups as follows. {rule} In each group pair, examine all combinations "
                        "of one position from the first group and one from the second. Repeated values in a "
                        f"group remain separate positions. Denote the values by x and y. {action_text}")
            tests = [f"assert {name}({g!r}, {m!r}, {k!r}) == {answer(g,m,k,bool(oriented))!r}"
                     for g, m, k in [*samples, *distinguish]]
            family.append({"id": f"prospective-orientation-{name}-{tag}", "function": name, "heading": heading,
                           "question": question, "tests": tests, "stratum": tag, "pair": name,
                           "reference": make_reference(heading, bool(oriented), start, body, final)})
        paired.append(family)
    return paired


def controls():
    fixtures = (
        ("positive_run_medians",
         "List the lower median of each maximal consecutive run of strictly positive integers. "
         "Return the medians in run order; disregard all nonpositive values.",
         "def positive_run_medians(values):\n"
         "    results, run = [], []\n"
         "    for x in values + [0]:\n"
         "        if x > 0:\n"
         "            run.append(x)\n"
         "        elif run:\n"
         "            results.append(sorted(run)[(len(run)-1)//2])\n"
         "            run = []\n"
         "    return results",
         (([], []), ([0, -2], []), ([3, 1, 0, 9], [1, 9]), ([8, 1, 2, 0, 4, 5], [2, 4]),
          ([0, 9, 0, 0, 2], [9, 2]))),
        ("sweep_balance_peaks",
         "Given integer changes in order, start the balance at zero. Return a list of zero-based "
         "indices at which the balance strictly exceeds every earlier balance, including the initial zero.",
         "def sweep_balance_peaks(changes):\n"
         "    record, best, total = [], 0, 0\n"
         "    for i, change in enumerate(changes):\n"
         "        total += change\n"
         "        if total > best:\n"
         "            best = total\n"
         "            record.append(i)\n"
         "    return record",
         (([], []), ([-3, 1], []), ([1, -1, 1, 1], [0, 3]), ([0, 2, 0, 3], [1, 3]), ([4, -2, 2, 1], [0, 3]))),
        ("first_unique_cart_total",
         "Return the first value in the input list that occurs exactly once, or None if every value "
         "is repeated.",
         "def first_unique_cart_total(values):\n"
         "    for x in values:\n"
         "        if values.count(x) == 1:\n"
         "            return x\n"
         "    return None",
         (([], None), ([3, 3, 2, 4], 2), ([3, 1, 3, 1], None), ([0, -2, 4, 0], -2), ([7], 7))),
        ("clipped_gauge_indices",
         "Return the list of zero-based indices of integers that are strictly greater than both "
         "immediate neighbors. An endpoint has no pair of neighbors and is never counted.",
         "def clipped_gauge_indices(values):\n"
         "    return [i for i in range(1, len(values)-1) if values[i-1] < values[i] > values[i+1]]",
         (([], []), ([1, 6, 1], [1]), ([2, 2, 1], []), ([6, 1], []), ([1, 9, 0, 8, 2], [1, 3]))),
    )
    return [{"id": f"prospective-orientation-control-{name}", "function": name, "question": q,
             "heading": reference.splitlines()[0], "tests": [f"assert {name}({x!r}) == {y!r}" for x, y in examples],
             "reference": reference, "stratum": "control", "pair": None}
            for name, q, reference, examples in fixtures]


def inventory():
    # Alternate the two modes in each genuine four-row batch.
    distinct = cases()
    cohorts = [item for a, b in zip(distinct[::2], distinct[1::2], strict=True)
               for item in (a[0], b[1], a[1], b[0])]
    return [*cohorts, *controls()]

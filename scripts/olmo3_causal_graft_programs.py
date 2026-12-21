"""Predeclared author programs for testing transfer beyond a fitted archive branch."""

import random


SLICES = (
    ("bounded_slice_residue", "Use only slices of length between 2 and 4 inclusive.", "2 <= size <= 4", "total"),
    ("odd_span_remainder", "Use only slices with odd length; subtract their length from the sum first.", "size % 2", "total - size"),
    ("interior_slice_congruence", "Neither endpoint may touch the outer boundary of the list.", "start > 0 and end < len(values) - 1", "total"),
    ("unique_sum_increase_windows", "Use only slices whose first element is smaller than their last element.", "values[start] < values[end]", "total"),
    ("prefix_or_suffix_even_residue", "A slice must have even length and touch at least one outer boundary.", "size % 2 == 0 and (start == 0 or end == len(values) - 1)", "total"),
    ("odd_index_slice_weight", "The score is the sum plus the starting index, which must be odd.", "start % 2", "total + start"),
    ("nonnegative_congruent_range", "The slice must have a nonnegative sum and contain at least two elements.", "total >= 0 and size > 1", "total"),
    ("span_end_residue", "The score is twice the sum minus the zero-based last index. Only lengths strictly below period count.", "size < period", "2 * total - end"),
)

PAIRS = (
    ("ordered_pair_gap_residue", "The right index must be strictly greater than the left index. Use the left label minus the right label as the score.", "j > i", "a - b"),
    ("different_slot_pair_remainder", "The indices must differ and the labels must differ. Use the sum as the score.", "i != j and a != b", "a + b"),
    ("nearby_inventory_score", "The difference between the two indices must be at most one. Use the sum plus the right index as the score.", "abs(i-j) <= 1", "a + b + j"),
    ("equal_index_pair_congruence", "Choose the same index in both lists. Use twice the left label plus the right label as the score.", "i == j", "2*a + b"),
    ("signed_cross_inventory_remainder", "The two labels must have opposite signs, with zero allowed on the nonnegative side. Use the difference as the score.", "(a < 0) != (b < 0)", "a - b"),
    ("even_slot_inventory_balance", "At least one of the two indices must be even, including zero. Use the left label plus three times the right label as the score.", "i % 2 == 0 or j % 2 == 0", "a + 3*b"),
    ("increasing_inventory_product", "The left label must be strictly smaller than the right label. Use the product of the two labels as the score.", "a < b", "a*b"),
    ("diagonal_complement_inventory", "Only consider pairs of indices that add to length of the left list minus one. Use the absolute difference between labels as the score.", "i+j == len(left)-1", "abs(a-b)"),
)

CONTROLS = (
    ("first_rising_crossing", "Return the first index i where values[i] is positive and strictly greater than its predecessor. Return -1 if no such index exists; index 0 is ineligible.", "return next((i for i in range(1,len(values)) if values[i] > max(0,values[i-1])), -1)"),
    ("signed_adjacent_drop_positions", "Return in increasing order the indices i of positive elements immediately followed by a smaller, nonpositive element.", "return [i for i in range(len(values)-1) if values[i] > 0 >= values[i+1]]"),
    ("duplicate_position_sums", "Return a dictionary from each value that occurs at least twice to the sum of all its zero-based indices.", "return {x: sum(i for i,a in enumerate(values) if a == x) for x in set(values) if values.count(x) > 1}"),
    ("reversed_alternating_subsequence", "Return a list containing the elements at even zero-based indices in reverse order, then the elements at odd indices in their original order.", "return list(values[::2][::-1]) + list(values[1::2])"),
    ("prefix_threshold_decreases", "Return the running totals that are strictly lower than every earlier running total, including the initial total zero as an earlier value. Do not include the initial zero in the output.", "sums, low, total = [], 0, 0\n    for x in values:\n        total += x\n        if total < low:\n            sums.append(total)\n            low = total\n    return sums"),
    ("differing_neighbor_patch_values", "In one simultaneous update replace every interior element whose two neighbors agree with that common value. Return a new list, keeping the endpoints unchanged.", "return [values[i-1] if 0 < i < len(values)-1 and values[i-1] == values[i+1] else x for i,x in enumerate(values)]"),
    ("rotating_dominant_rightmost", "Return the list rotated to begin with the rightmost occurrence of its largest value. Return an empty list when values is empty.", "if not values:\n        return []\n    i = max(range(len(values)), key=lambda p:(values[p],p))\n    return list(values[i:]) + list(values[:i])"),
    ("erase_descending_prefix", "Remove the longest strictly decreasing prefix of the list. Return the items after that prefix, in the original order. The prefix includes at least its first value if the list is nonempty.", "i = min(1,len(values))\n    while i < len(values) and values[i-1] > values[i]:\n        i += 1\n    return list(values[i:])"),
)


def compose(name, signature, question, body, samples, family):
    header = f"def {name}({signature}):"
    reference = f"{header}\n    {body}\n"
    scope = {}
    exec(compile(reference, f"<author {name}>", "exec"), scope)
    tests = [f"assert {name}({', '.join(map(repr, args))}) == {scope[name](*args)!r}" for args in samples]
    return {"id": f"causal-graft-author-{name}", "family": family, "function": name, "heading": header,
            "question": question, "reference": reference, "tests": tests}


def inventory():
    rng = random.Random(202612200625)
    arrays = [[], [0], [3, 3, -2, 0, -2], [4, 3, 2, 4, 2], [-4, 1, 3, 3, -8, 1]]
    arrays += [[rng.randrange(-7, 8) for _ in range(n)] for n in (7, 8, 12, 15, 17, 19, 21)]
    tasks = []
    for name, rule, selection, score in SLICES:
        question = ("Return the number of indexed nonempty contiguous slices of the signed integers values whose score "
                    "equals marker modulo the positive period. Use the ordinary slice sum as the score unless specified. " + rule)
        body = ("count = 0\n    for start in range(len(values)):\n        total = 0\n"
                "        for end in range(start,len(values)):\n            total += values[end]\n"
                f"            size = end - start + 1\n            if ({selection}) and (({score}) - marker) % period == 0:\n"
                "                count += 1\n    return count")
        cases = [(values, 1 + index % 6, index - 5) for index, values in enumerate(arrays)]
        tasks.append(compose(name, "values, period, marker", question, body, cases, "slice"))
    for name, rule, selection, score in PAIRS:
        question = ("Choose an item from each of the two integer lists left and right. Count all indexed choices whose "
                    "score is congruent to marker modulo positive period. Treat repeated labels at different indices as "
                    "distinct choices and use zero-based indices. " + rule)
        body = ("return sum(1 for i,a in enumerate(left) for j,b in enumerate(right) "
                f"if ({selection}) and (({score}) - marker) % period == 0)")
        cases = [(values, arrays[(index + 4) % len(arrays)], 1 + index % 6, 4 - index)
                 for index, values in enumerate(arrays)]
        tasks.append(compose(name, "left, right, period, marker", question, body, cases, "inventory"))
    for name, question, body in CONTROLS:
        tasks.append(compose(name, "values", question, body, [(values,) for values in arrays], "control"))
    return tasks

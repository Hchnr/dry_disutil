"""De novo arithmetic and ordinary function specifications for the blind cohort."""


def arithmetic():
    situations = (
        ((46, 23, 11, 4), (72, 18, 9, 7), (84, 27, 15, 6), (51, 34, 17, 5)),
        ((18, 9, 37, 2), (23, 13, 44, 4), (14, 17, 31, 3), (21, 11, 53, 5)),
        ((96, 24, 16, 5), (112, 36, 12, 8), (75, 19, 14, 5), (143, 28, 11, 7)),
        ((65, 12, 11, 8), (88, 17, 20, 13), (72, 19, 16, 9), (101, 23, 24, 15)),
        ((31, 24, 58, 6), (47, 18, 74, 8), (33, 19, 46, 7), (39, 28, 64, 9)),
        ((91, 64, 18, 3), (117, 76, 23, 4), (103, 58, 15, 5), (132, 84, 29, 6)),
        ((24, 8, 7, 5), (30, 12, 11, 4), (20, 6, 9, 7), (28, 10, 13, 6)),
        ((16, 19, 4, 11), (22, 11, 5, 14), (13, 23, 6, 12), (25, 16, 3, 17)),
    )
    families = ("rental", "cartons", "average", "inventory", "sessions", "weights", "portion", "tickets")
    rows = []
    for family, samples in zip(families, situations, strict=True):
        for k, (a, b, c, d) in enumerate(samples):
            if family == "rental":
                text = (f"A pottery studio charges ${a} for the first hour and ${b} for each further hour. "
                        f"A voucher deducts ${c} from the whole bill. What is the total for a {d}-hour visit?")
                answer = a + b * (d - 1) - c
            elif family == "cartons":
                text = (f"A market has {a} small cartons with {b} pears each and {c} individual pears. "
                        f"It packs as many full boxes of {d} pears as it can. How many full boxes get packed?")
                answer = (a * b + c) // d
            elif family == "average":
                text = (f"A counter recorded {a}, {a+b}, and {a+c} admissions on three days. "
                        f"To raise the four-day average to {a+d}, how many admissions must it record on day four?")
                answer = 4 * (a + d) - (3 * a + b + c)
            elif family == "inventory":
                text = (f"A supply room has {a} jars. Its evening crew uses {b} jars for each of two classes, "
                        f"returns {c} unused jars, and gives {d} jars to a neighbor. How many jars remain?")
                answer = a - 2 * b + c - d
            elif family == "sessions":
                text = (f"A festival has two identical morning sessions with {a} visitors each and "
                        f"three identical afternoon sessions with {b} visitors each. A hall has {c} seats "
                        f"and is used for all five sessions. If each visitor takes one seat, how many empty "
                        f"seat places were counted across all five sessions, after {d} volunteers also took seats for one session each?")
                answer = 5 * c - 2 * a - 3 * b - d
            elif family == "weights":
                text = (f"Two crates weigh {a} and {b} kilograms including identically weighted containers. "
                        f"Each empty container weighs {c} kilograms. The unpacked contents lose {d} kilograms "
                        "while drying. What is the combined final weight of the contents?")
                answer = a + b - 2 * c - d
            elif family == "portion":
                text = (f"A vendor starts with {a} meters of ribbon. She uses half of it on parcels, "
                        f"then receives {b} more meters and uses {c} meters on decorations. She puts "
                        f"{d} meters aside for tomorrow. How many meters are left for immediate use?")
                answer = a // 2 + b - c - d
            else:
                text = (f"At a recital, {a} people buy single tickets and {c} groups buy family tickets. "
                        f"A single ticket costs ${b} and a family ticket costs exactly twice that. Later, "
                        f"the organizers spend ${d} on printing. How many dollars from ticket sales remain?")
                answer = (a + 2 * c) * b - d
            rows.append({"id": f"writeback-confirm/math/{family}/{k}", "family": family, "question": text,
                         "answer": str(answer)})
    return rows


def spec(name, args, description, alternate, source, examples):
    tests = [f"assert {name}{inputs!r} == {answer!r}" for inputs, answer in examples]
    return {"id": f"writeback-confirm/code/{name}", "name": name, "signature": f"def {name}({args}):",
            "description": description, "alternate": alternate, "body": source, "tests": tests,
            "question": description}


def functions():
    return [
        spec("fair_stretches", "values, lower, upper, need",
             "Count the contiguous stretches whose elements all lie in the inclusive interval, taking only maximal stretches of length at least need. need is positive.",
             "Out-of-range entries split the list. Return the number of resulting nonempty blocks with at least need items. Both bounds count as in-range.",
             """    count = length = 0
    for value in values:
        if lower <= value <= upper:
            length += 1
        else:
            count += length >= need
            length = 0
    return count + (length >= need)
""", [(([0, 2, 3, 9, 4, 4], 2, 4, 2), 2), (([], 1, 5, 1), 0), (([0, 0], 0, 0, 3), 0),
       (([-2, -1, 1, 0, -1], -2, 0, 1), 2), (([3, 3, 3], 3, 3, 1), 1),
       (([2, 5, 2], 2, 2, 1), 2), (([4, 4, 4], 1, 3, 1), 0)]),
        spec("shelf_shortfall", "shelves, target",
             "Return the total number of extra books needed to bring each shelf up to target books. A shelf with surplus supplies no other shelf.",
             "For a list of shelf counts, sum each shelf's positive shortage relative to target. Ignore surpluses.",
             """    return sum(max(0, target - n) for n in shelves)
""", [(([0, 4, 8], 4), 4), (([], 3), 0), (([4, 4], 4), 0), (([1, 9, 1], 5), 8),
       (([2, 1], 0), 0), (([7, 1], 8), 8), (([7], 7), 0)]),
        spec("trimmed_peaks", "values",
             "Return the values at interior positions which are strictly greater than their two immediate neighbors. Keep input order and duplicate values if at distinct qualifying positions.",
             "Ignore the first and last item. A middle item qualifies only if it exceeds the items immediately before and after it. Return all qualifying values in order.",
             """    return [b for a, b, c in zip(values, values[1:], values[2:]) if a < b > c]
""", [(([1, 3, 1, 3, 2],), [3, 3]), (([3, 2],), []), (([],), []), (([5, 5, 2],), []),
       (([-4, -2, -3, -1, -5],), [-2, -1]), (([5, 3, 5],), []), (([4, 6, 2, 7],), [6])]),
        spec("sealed_bill", "entries, floor, ceiling",
             "Start a running total at floor. Add each signed integer in order, clamping the total into the inclusive interval [floor, ceiling] after each addition. Return the final total.",
             "Keep a balance between floor and ceiling. It begins at floor. Apply each change in order, clipping immediately before processing the next. Return the ending balance.",
             """    total = floor
    for change in entries:
        total = min(ceiling, max(floor, total + change))
    return total
""", [(([10, -4], 0, 6), 2), (([], 4, 9), 4), (([-9, 4], 3, 11), 7), (([9, 5, -8], 2, 9), 2),
       (([1, 1], 2, 2), 2), (([1, -2, 3, 0], -2, 2), 1), (([4], -6, 8), -2)]),
        spec("label_remainders", "events",
             "Each event is a (label, signed change) pair. Sum changes by label and return a dictionary containing exactly the labels with a nonzero total.",
             "Group the numeric deltas by their string key, then omit keys whose net change is zero. Negative net changes stay in the dictionary.",
             """    sums = {}
    for label, delta in events:
        sums[label] = sums.get(label, 0) + delta
    return {label: total for label, total in sums.items() if total}
""", [(([("b", 3), ("a", 1), ("b", -3)],), {"a": 1}), (([],), {}), (([("r", -3)],), {"r": -3}),
       (([("x", 0), ("x", 1)],), {"x": 1}), (([("a", 1), ("b", 2)],), {"a": 1, "b": 2}),
       (([("", 0)],), {}), (([("x", -1), ("x", 1), ("x", 2)],), {"x": 2})]),
        spec("box_overlap_lengths", "intervals, lower, upper",
             "Return the overlap lengths of each half-open interval with [lower, upper). Each interval is a pair whose right endpoint is at least its left endpoint. Preserve order and use zero for no overlap.",
             "For each pair (start, end), measure the length lying inside the window from lower up to upper. Touching at an endpoint gives zero length.",
             """    return [max(0, min(end, upper) - max(start, lower)) for start, end in intervals]
""", [(([(1, 5), (8, 11), (3, 3)], 3, 8), [2, 0, 0]), (([], 0, 1), []),
       (([(0, 4), (2, 3)], 1, 3), [2, 1]), (([(-6, 8)], 0, 4), [4]),
       (([(1, 3), (3, 7)], 3, 3), [0, 0]), (([(7, 9), (1, 4)], 0, 5), [0, 3]),
       (([(-8, -3), (-5, 0)], -6, -2), [3, 3])]),
        spec("longest_plateau", "values",
             "Return the length of the longest consecutive run of equal values, or zero for an empty list.",
             "Measure each maximal block of adjacent identical items and return the greatest block size. The empty input has result zero.",
             """    longest = length = 0
    for i, value in enumerate(values):
        length = length + 1 if i and values[i - 1] == value else 1
        longest = max(longest, length)
    return longest
""", [(([1, 1, 2, 2, 2],), 3), (([],), 0), (([0],), 1), (([3, 4, 3],), 1),
       ((["a", "a", "b", "a", "a"],), 2), (([2, 2, 2, 3],), 3), (([None, None, "q"],), 2)]),
        spec("table_first_cost", "records, wanted",
             "Each row is a (label, cost) pair. Return a list of costs for requested labels in the requested order. Use the first matching row per label and None for missing labels.",
             "Build a lookup from the earliest occurrence of each label. For every requested item, including repetitions, output its earliest cost or None if absent.",
             """    found = {}
    for label, cost in records:
        if label not in found:
            found[label] = cost
    return [found.get(label) for label in wanted]
""", [(([("a", 2), ("a", 9), ("b", 4)], ["b", "a", "q"]), [4, 2, None]), (([], []), []),
       (([], ["x", "x"]), [None, None]), (([("x", 0), ("x", 1)], ["x"]), [0]),
       (([("x", 1)], []), []), (([("", -4)], ["", ""]), [-4, -4]),
       (([("a", 6), ("b", 2), ("a", 4)], ["a", "a"]), [6, 6])]),
        spec("double_row_totals", "rows",
             "Return one sum per row containing only items at even zero-based indices. Rows may be empty or have different lengths.",
             "Add the first, third, fifth, and subsequent odd-positioned items separately in every row. An empty row contributes zero.",
             """    return [sum(row[::2]) for row in rows]
""", [(([[1, 3, 2], [], [5]],), [3, 0, 5]), (([],), []), (([[2, 1]],), [2]), (([[], []],), [0, 0]),
       (([[-2, 3, -1, 9, 4]],), [1]), (([[1], [2], [3, 4, 5]],), [1, 2, 8]), (([[0, 4]],), [0])]),
        spec("shifted_groups", "values, size",
             "Cut values into consecutive chunks of positive size, leaving a shorter final chunk if needed. Return the minimum of each chunk in order.",
             "Take the smallest item from each complete group of size and also from the remaining items if the last group is incomplete. Return the resulting list.",
             """    return [min(values[i:i + size]) for i in range(0, len(values), size)]
""", [(([4, 3, 8, 2, -3], 2), [3, 2, -3]), (([], 5), []), (([3, 1], 4), [1]),
       (([3, 1, 5], 1), [3, 1, 5]), (([8, 4, 7, 3], 2), [4, 3]), (([2, 2, 2], 2), [2, 2]),
       (([-1, 0, -2, 0, 0, -3], 3), [-2, -3])]),
        spec("only_common_unique", "left, right",
             "Return the items present in both lists, without duplicates, ordered by their first appearance in left. Items are strings.",
             "Filter the first list to strings found in the second. Keep each selected string only on its first occurrence.",
             """    allowed = set(right)
    seen = set()
    result = []
    for value in left:
        if value in allowed and value not in seen:
            result.append(value)
            seen.add(value)
    return result
""", [((["b", "a", "b", "c"], ["a", "b", "b"]), ["b", "a"]), (([], ["a"]), []),
       ((["a"], []), []), ((["q", "q"], ["q"]), ["q"]), ((["x", "a"], ["b"]), []),
       ((["", "b", ""], [""]), [""]), ((["z", "y", "x"], ["x", "y", "z"]), ["z", "y", "x"])]),
        spec("recent_available", "operations",
             "For each (label, active) update, remember the most recent active flag for that label. Return the currently active labels, ordered by their first-ever appearance.",
             "A string label can be turned on or off repeatedly. Return exactly the labels whose last status is true, retaining their original introduction order even across off/on updates.",
             """    status = {}
    for label, active in operations:
        status[label] = active
    return [label for label, active in status.items() if active]
""", [(([("x", True), ("y", True), ("x", False), ("x", True)],), ["x", "y"]),
       (([],), []), (([("x", False)],), []), (([("a", False), ("b", True), ("a", True)],), ["a", "b"]),
       (([("a", True), ("a", False)],), []), (([("z", True), ("x", False), ("b", True)],), ["z", "b"]),
       (([("", True)],), [""])]),
        spec("zero_checkpoint", "entries",
             "Starting with total zero, add each entry in order. Return the indices where the resulting running total after the addition is zero. Indices are zero-based.",
             "Find each nonempty prefix of the list whose sum is zero. Return the zero-based index of its final item. The initial empty prefix is excluded.",
             """    total = 0
    result = []
    for i, value in enumerate(entries):
        total += value
        if total == 0:
            result.append(i)
    return result
""", [(([2, -2, 0, 3, -3],), [1, 2, 4]), (([],), []), (([0],), [0]), (([1, 1, -1],), []),
       (([-4, 2, 2, 7],), [2]), (([0, 0],), [0, 1]), (([3, -3, 4, -4, 5],), [1, 3])]),
        spec("first_long_label", "labels, minimum",
             "Return the first string whose length is at least minimum. If no string qualifies, return None.",
             "Inspect the strings in order and pick the earliest one with minimum or more characters. Return None when none qualifies.",
             """    return next((label for label in labels if len(label) >= minimum), None)
""", [((["a", "abc", "longer"], 3), "abc"), (([], 1), None), ((["", "b"], 0), ""), ((["x"], 2), None),
       ((["bb", "aa"], 2), "bb"), ((["quill"], 5), "quill"), ((["é", "ab"], 2), "ab")]),
    ]

"""Independently authored offline functions for the static body-entry holdout."""


def fixtures():
    return (
        ("sequence", "keep_alternate_sized_blocks", "values, size",
         ("Split values into consecutive blocks of positive size, allowing a shorter final block. "
          "Return one list containing the elements from blocks 0, 2, 4, and so on, in their original order."),
         """    return [value for index, value in enumerate(values) if (index // size) % 2 == 0]
""",
         [(([0, 1, 2, 3, 4, 5, 6], 2), [0, 1, 4, 5]), (([], 3), []),
          (([8], 1), [8]), (([2, 2, 7, 2, 7], 1), [2, 7, 7]),
          ((["a", "b", "c"], 10), ["a", "b", "c"]), (([1, 2, 3, 4, 5, 6, 7], 3), [1, 2, 3, 7])]),
        ("sequence", "interior_dip_depths", "values",
         ("For each interior index whose value is strictly below both immediate neighbors, report a pair "
          "containing the index and the difference between the smaller neighbor and the value. "
          "Return the pairs in increasing index order."),
         """    result = []
    for i in range(1, len(values) - 1):
        neighbor = min(values[i - 1], values[i + 1])
        if values[i] < neighbor:
            result.append((i, neighbor - values[i]))
    return result
""",
         [(([4, 1, 5, 0, 2],), [(1, 3), (3, 2)]), (([],), []), (([2, 1],), []),
          (([3, 1, 1, 3],), []), (([-2, -6, -5],), [(1, 1)]), (([1, 3, 4, 5],), [])]),
        ("sequence", "longest_subsequence_with_step", "values, step",
         ("Return the length of the longest subsequence in original index order for which every next value "
          "minus the preceding value equals step. Selected elements need not be adjacent. "
          "For an empty list return zero."),
         """    ending = {}
    best = 0
    for value in values:
        length = ending.get(value - step, 0) + 1
        ending[value] = max(ending.get(value, 0), length)
        best = max(best, ending[value])
    return best
""",
         [(([], 2), 0), (([1, 2, 3, 4], 1), 4), (([5, 3, 1, 4, 2, 0], -2), 3),
          (([3, 3, 3], 0), 3), (([3, 1, 2, 4, 3, 5, 4], 1), 4),
          (([10, 0, 5, 10, 15], 5), 4), (([1, 5, 9], 2), 1)]),
        ("sequence", "tightest_multiset_slice", "values, requested",
         ("Find a shortest contiguous slice of values containing all the items in requested, including "
          "their multiplicities. Return its half-open bounds as a tuple (start, stop). Break ties by smaller "
          "start. Return None if impossible and (0, 0) if requested is empty."),
         """    if not requested:
        return (0, 0)
    needed = {}
    for value in requested:
        needed[value] = needed.get(value, 0) + 1
    have = {}
    missing = len(requested)
    start = 0
    best = None
    for i, value in enumerate(values):
        have[value] = have.get(value, 0) + 1
        if have[value] <= needed.get(value, 0):
            missing -= 1
        while not missing:
            if best is None or i + 1 - start < best[1] - best[0]:
                best = (start, i + 1)
            left = values[start]
            have[left] -= 1
            if have[left] < needed.get(left, 0):
                missing += 1
            start += 1
    return best
""",
         [(([1, 2, 1, 3, 2], [1, 2]), (0, 2)), (([1, 0, 1, 2, 1], [1, 1, 2]), (2, 5)),
          ((["b", "a", "x", "b", "b", "a"], ["a", "b", "b"]), (3, 6)),
          (([2, 3], [2, 2]), None), (([], [1]), None), (([7], []), (0, 0)),
          (([0, 4, 3, 4, 0], [4]), (1, 2))]),
        ("text", "rotate_literal_fields", "text, separator, amount",
         ("Split text on the nonempty literal separator, retaining empty fields. Rotate the fields left "
          "by amount positions; a negative amount rotates right. Rejoin with the same separator."),
         """    parts = text.split(separator)
    cut = amount % len(parts)
    return separator.join(parts[cut:] + parts[:cut])
""",
         [(("a|b|c", "|", 1), "b|c|a"), (("", ":", 20), ""), (("::x:", ":", 1), ":x::"),
          (("ab<>cd<>ef", "<>", -1), "ef<>ab<>cd"), (("plain", ",", 987), "plain"),
          (("tail,head,", ",", 0), "tail,head,"), (("a,b", ",", -3), "b,a")]),
        ("text", "terminal_indices_of_letter_runs", "text",
         ("For each maximal consecutive run of the same character having length at least two, return a pair "
          "of that character and the zero-based index of its last occurrence in the run. Return the pairs "
          "from left to right."),
         """    result = []
    start = 0
    for end in range(1, len(text) + 1):
        if end == len(text) or text[end] != text[start]:
            if end - start >= 2:
                result.append((text[start], end - 1))
            start = end
    return result
""",
         [(("aabbba",), [("a", 1), ("b", 4)]), (("",), []), (("abc",), []), (("δδ?",), [("δ", 1)]),
          (("____",), [("_", 3)]), (("abaaccc",), [("a", 3), ("c", 6)]), ((" .. ",), [(".", 2)])]),
        ("text", "escaped_pipe_field_lengths", "text",
         ("An unescaped vertical bar separates fields. A backslash escapes the character immediately after it, "
          "which then counts once as ordinary field content. A final backslash with no following character "
          "counts as one literal character. Return the character length of each field, including empty fields."),
         """    lengths = []
    size = 0
    escaped = False
    for char in text:
        if escaped:
            size += 1
            escaped = False
        elif char == chr(92):
            escaped = True
        elif char == "|":
            lengths.append(size)
            size = 0
        else:
            size += 1
    lengths.append(size + int(escaped))
    return lengths
""",
         [(("",), [0]), (("a|bb",), [1, 2]), ((r"\|",), [1]), ((r"a\\|b\\",), [2, 2]),
          ((r"\a\b||",), [2, 0, 0]), (("x\\",), [2]), (("| |",), [0, 1, 0])]),
        ("text", "shortest_exact_repeat_unit", "text",
         ("Return the shortest nonempty string whose whole-number repetitions reproduce text exactly. "
          "If no proper repeating unit exists, return text itself. Return the empty string for empty input."),
         """    for size in range(1, len(text)):
        count, remainder = divmod(len(text), size)
        if not remainder and text[:size] * count == text:
            return text[:size]
    return text
""",
         [(("",), ""), (("aaaa",), "a"), (("ababab",), "ab"), (("abcab",), "abcab"), (("zzxzzx",), "zzx"),
          (("abaabaaba",), "aba"), (("é😀é😀",), "é😀")]),
        ("grid", "southwest_diagonal_totals", "matrix",
         ("For a rectangular integer matrix, sum the cells for each common value of row index plus column index. "
          "Return sums in increasing order of that combined index. A matrix with zero rows or columns gives an empty list."),
         """    if not matrix or not matrix[0]:
        return []
    totals = [0] * (len(matrix) + len(matrix[0]) - 1)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            totals[i + j] += value
    return totals
""",
         [(([[1, 2], [3, 4]],), [1, 5, 4]), (([],), []), (([[], []],), []), (([[1, -2, 3]],), [1, -2, 3]),
          (([[4], [-1], [6]],), [4, -1, 6]), (([[1, 2, 3], [4, 5, 6]],), [1, 6, 8, 6])]),
        ("grid", "constant_column_positions", "matrix",
         ("List the zero-based column indices of a rectangular matrix whose entries are all equal across rows. "
          "Use increasing column order. Return an empty list when there are no rows or no columns."),
         """    if not matrix:
        return []
    return [j for j, value in enumerate(matrix[0]) if all(row[j] == value for row in matrix)]
""",
         [(([[7, 2, 9], [7, 3, 9]],), [0, 2]), (([],), []), (([[], []],), []),
          (([[2, 2, 3]],), [0, 1, 2]), (([[8], [8], [7]],), []),
          (([[1, 0], [2, 0], [1, 0]],), [1])]),
        ("grid", "count_down_right_open_paths", "open_cells",
         ("In a rectangular grid, truthy cells are open and falsey cells are blocked. Count paths from the "
          "upper left to the lower right using only steps down or right and visiting only open cells. "
          "An empty grid or a blocked endpoint has zero paths."),
         """    if not open_cells or not open_cells[0]:
        return 0
    counts = [1] + [0] * (len(open_cells[0]) - 1)
    for row in open_cells:
        for j, available in enumerate(row):
            if available:
                if j:
                    counts[j] += counts[j - 1]
            else:
                counts[j] = 0
    return counts[-1]
""",
         [(([[1, 1, 1], [1, 1, 1]],), 3), (([],), 0), (([[]],), 0), (([[1]],), 1), (([[0]],), 0),
          (([[1, 1, 1], [1, 0, 1], [1, 1, 1]],), 2), (([[1, 0], [0, 1]],), 0),
          (([[1, 1], [1, 0]],), 0)]),
        ("grid", "largest_zero_border_square", "matrix",
         ("Return the largest side length of an axis-aligned square in a rectangular binary matrix "
          "whose border consists entirely of zeros. Interior cells may be anything. A zero cell alone "
          "is a square of side one. Return zero if there is no such square."),
         """    if not matrix or not matrix[0]:
        return 0
    height, width = len(matrix), len(matrix[0])
    for side in range(min(height, width), 0, -1):
        for row in range(height - side + 1):
            for col in range(width - side + 1):
                bottom = row + side - 1
                right = col + side - 1
                horizontal = all(not matrix[row][j] and not matrix[bottom][j] for j in range(col, right + 1))
                vertical = all(not matrix[i][col] and not matrix[i][right] for i in range(row, bottom + 1))
                if horizontal and vertical:
                    return side
    return 0
""",
         [(([[0, 0, 0], [0, 1, 0], [0, 0, 0]],), 3), (([[0, 0, 0], [0, 0, 1]],), 2),
          (([[1, 1], [1, 1]],), 0), (([],), 0), (([[0, 1, 0]],), 1),
          (([[0, 0, 0], [0, 0, 0]],), 2), (([[1, 0, 0], [0, 1, 0], [0, 0, 0]],), 1)]),
        ("interval", "half_open_point_depths", "spans, points",
         ("Each pair (start, stop) contains points at least start and strictly below stop, with start at most stop. "
          "For each point in the supplied order, return how many spans contain it. Count repeated spans separately."),
         """    return [sum(start <= point < stop for start, stop in spans) for point in points]
""",
         [(([(0, 2), (2, 5), (1, 3)], [-1, 0, 1, 2, 3, 5]), [0, 1, 2, 2, 1, 0]),
          (([], [2, 3]), [0, 0]), (([(2, 2)], [2, 3]), [0, 0]), (([(1, 5)], []), []),
          (([(1, 5), (1, 5)], [5, 4, 4]), [0, 2, 2]),
          (([(-3, -1), (-2, 1)], [-3, -2, -1, 0, 1]), [1, 2, 1, 1, 0])]),
        ("interval", "clipped_inclusive_span_pairs", "spans, lower, upper",
         ("Intersect each closed integer span (start, end) with the closed span from lower to upper. "
          "Return nonempty intersections as tuples in input order, preserving repetitions and single-point "
          "intersections. Every input span and the clipping span have ordered endpoints."),
         """    result = []
    for start, end in spans:
        left = max(start, lower)
        right = min(end, upper)
        if left <= right:
            result.append((left, right))
    return result
""",
         [(([(0, 2), (2, 8), (9, 11)], 2, 9), [(2, 2), (2, 8), (9, 9)]),
          (([], -1, 1), []), (([(-8, -2), (5, 7)], -1, 4), []),
          (([(-8, 9), (1, 3)], 0, 4), [(0, 4), (1, 3)]),
          (([(1, 6), (4, 4), (1, 6)], 4, 4), [(4, 4), (4, 4), (4, 4)]),
          (([(2, 4), (-3, 1)], -1, 3), [(2, 3), (-1, 1)])]),
        ("interval", "earliest_unreserved_run", "length, reservations, width",
         ("A timeline has integer slots numbered from zero to length minus one. Each unordered pair "
          "(start, stop) reserves the slots from start through stop minus one. Endpoints lie between zero "
          "and length, and overlapping or empty reservations are allowed. Return the start of the earliest "
          "free run of width slots, or None. A width of zero always fits at zero."),
         """    if width == 0:
        return 0
    cursor = 0
    for start, stop in sorted(reservations):
        if start == stop:
            continue
        if start - cursor >= width:
            return cursor
        cursor = max(cursor, stop)
    return cursor if length - cursor >= width else None
""",
         [((10, [(6, 8), (0, 1), (3, 5)], 2), 1), ((8, [(0, 4), (2, 6)], 2), 6),
          ((5, [(2, 2)], 4), 0), ((5, [(0, 1), (4, 5)], 4), None), ((0, [], 0), 0),
          ((3, [(0, 3)], 1), None), ((10, [], 9), 0), ((8, [(0, 3), (3, 5)], 3), 5)]),
        ("interval", "peak_half_open_occupancy", "spans",
         ("Return the greatest number of half-open spans present at the same position. The input endpoint "
          "pairs (start, stop) may be unordered and may repeat. Start is at most stop in each pair, and "
          "a span with equal endpoints contributes nothing. Return zero if there are no occupied positions."),
         """    changes = {}
    for start, stop in spans:
        changes[start] = changes.get(start, 0) + 1
        changes[stop] = changes.get(stop, 0) - 1
    occupancy = peak = 0
    for point in sorted(changes):
        occupancy += changes[point]
        peak = max(peak, occupancy)
    return peak
""",
         [(([],), 0), (([(0, 2), (2, 4)],), 1), (([(4, 4), (5, 5)],), 0),
          (([(2, 5), (0, 7), (4, 6)],), 3), (([(-3, 0), (-3, 0), (0, 2)],), 2),
          (([(1, 9), (2, 3), (3, 5), (5, 8)],), 2)]),
        ("records", "second_sighting_order", "keys",
         ("Return the keys that occur at least twice, once each, in the order in which their second occurrence "
          "is encountered. Keys are strings or integers."),
         """    counts = {}
    result = []
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
        if counts[key] == 2:
            result.append(key)
    return result
""",
         [((["a", "b", "b", "a"],), ["b", "a"]), (([],), []), (([1, 2, 3],), []),
          ((["x", "x", "x"],), ["x"]), (([9, 8, 9, 8, 9, 8],), [9, 8]),
          ((["3", 3, 3, "3", 3],), [3, "3"])]),
        ("records", "latest_read_in_first_key_order", "records",
         ("Each record is a tuple (key, timestamp, value). For each distinct key, keep the record of "
          "greatest timestamp; when timestamps tie choose the later input record. Return pairs (key, value) "
          "in the order in which keys first appeared."),
         """    newest = {}
    for key, timestamp, value in records:
        if key not in newest or timestamp >= newest[key][0]:
            newest[key] = (timestamp, value)
    return [(key, item[1]) for key, item in newest.items()]
""",
         [(([("a", 2, 7), ("b", 9, 1), ("a", 4, 6)],), [("a", 6), ("b", 1)]),
          (([],), []), (([("x", -1, 5), ("x", -2, 8)],), [("x", 5)]),
          (([("q", 3, "old"), ("q", 3, "new")],), [("q", "new")]),
          (([("b", 8, 4), ("a", 1, 2), ("b", 0, 3)],), [("b", 4), ("a", 2)]),
          (([(2, 5, None), (1, 2, 0), (2, 5, 8)],), [(2, 8), (1, 0)])]),
        ("records", "prerequisite_round_order", "names, dependencies",
         ("Each distinct string name is a task. An edge (before, after) makes before a prerequisite of "
          "after. Return the execution rounds: in each round take all remaining tasks whose prerequisites "
          "were finished in earlier rounds, in lexicographic order. Repeated edges have no extra effect. "
          "If a cycle prevents finishing, return None. Edges mention only supplied names."),
         """    needs = {name: set() for name in names}
    for before, after in dependencies:
        needs[after].add(before)
    completed = set()
    rounds = []
    while needs:
        available = sorted(name for name, deps in needs.items() if deps <= completed)
        if not available:
            return None
        rounds.append(available)
        for name in available:
            del needs[name]
        completed.update(available)
    return rounds
""",
         [((["c", "a", "b"], [("a", "c"), ("b", "c")]), [["a", "b"], ["c"]]),
          ((["c", "b", "a"], [("a", "b"), ("b", "c"), ("a", "b")]), [["a"], ["b"], ["c"]]),
          ((["a", "b", "c"], [("a", "b"), ("b", "a")]), None),
          (([], []), []), ((["z", "a"], []), [["a", "z"]]), ((["solo"], [("solo", "solo")]), None),
          ((["c", "d", "b", "a"], [("b", "d"), ("d", "c")]), [["a", "b"], ["d"], ["c"]])]),
        ("records", "group_transitive_aliases", "pairs",
         ("Each unordered pair of strings says its two names are aliases. Return the groups linked by "
          "one or more alias relations, treating transitive links as part of the same group. Only names appearing "
          "in pairs are included; a self-pair includes its name. Sort names inside each group and sort "
          "the groups by their first name."),
         """    neighbors = {}
    for a, b in pairs:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    seen = set()
    groups = []
    for name in sorted(neighbors):
        if name in seen:
            continue
        pending = [name]
        seen.add(name)
        group = []
        while pending:
            current = pending.pop()
            group.append(current)
            for other in neighbors[current] - seen:
                seen.add(other)
                pending.append(other)
        groups.append(sorted(group))
    return groups
""",
         [(([("a", "b"), ("b", "c"), ("x", "y")],), [["a", "b", "c"], ["x", "y"]]),
          (([],), []), (([("z", "z")],), [["z"]]),
          (([("x", "b"), ("x", "x"), ("a", "b"), ("b", "a")],), [["a", "b", "x"]]),
          (([("e", "c"), ("b", "a"), ("d", "d")],), [["a", "b"], ["c", "e"], ["d"]]),
          (([("d", "c"), ("f", "e"), ("c", "b"), ("e", "d")],), [["b", "c", "d", "e", "f"]])]),
        ("arithmetic", "right_alternating_digit_weight", "number",
         ("Ignore the sign of the integer. Starting with the rightmost decimal digit, multiply the digits "
          "by weights 1, 2, 1, 2, and so on, and return the sum of these products."),
         """    return sum(int(digit) * (1 + i % 2) for i, digit in enumerate(reversed(str(abs(number)))))
""",
         [((1234,), 14), ((0,), 0), ((-98,), 26), ((7,), 7), ((1000,), 2), ((222,), 8), ((-90807,), 24)]),
        ("arithmetic", "strict_next_lattice_point", "value, step",
         ("Return the smallest integer multiple of the positive integer step that is strictly greater "
          "than the integer value. The same strict rule applies to negative values and to values "
          "that are already a multiple."),
         """    return (value // step + 1) * step
""",
         [((12, 4), 16), ((13, 4), 16), ((-12, 4), -8), ((-13, 4), -12),
          ((-1, 7), 0), ((0, 1), 1), ((2, 100), 100)]),
        ("arithmetic", "fewest_reusable_steps", "target, sizes",
         ("Starting at zero, repeatedly add any one of the positive integer sizes, reusing a size as "
          "often as desired. Return the fewest additions that reach the nonnegative integer target exactly. "
          "Return -1 if impossible and zero if the target is zero."),
         """    best = [0] + [target + 1] * target
    for amount in range(1, target + 1):
        for size in sizes:
            if size <= amount:
                best[amount] = min(best[amount], 1 + best[amount - size])
    return best[target] if best[target] <= target else -1
""",
         [((6, [1, 3, 4]), 2), ((7, [2, 4]), -1), ((0, []), 0), ((3, []), -1),
          ((12, [6, 2, 6]), 2), ((10, [7, 3]), 2), ((11, [9, 6, 5]), 2), ((5, [9]), -1)]),
        ("arithmetic", "earliest_solvent_rotation", "changes",
         ("Consider starting with balance zero and reading the integer changes once around a circle from a "
          "chosen starting index. Return the smallest zero-based starting index that keeps all partial balances "
          "nonnegative, or -1 if no start works. Return zero for an empty list."),
         """    if sum(changes) < 0:
        return -1
    total = minimum = start = 0
    for i, change in enumerate(changes):
        total += change
        if total < minimum:
            minimum = total
            start = i + 1
    return start
""",
         [(([],), 0), (([3, -2, -1],), 0), (([-2, 3, -4, 4],), 3), (([-1, 2, -1],), 1),
          (([-2, 1],), -1), (([0, 0, 0],), 0), (([-2, 2, -2, 2],), 1),
          (([-3, 1, 2, 1],), 1)]),
    )

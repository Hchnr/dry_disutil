"""An independent pure-function panel for the decode phase study."""


def fixtures():
    return (
        ("histogram", "prefix_count_first_decrease", "values",
         ("Treat values as nonnegative counts. Return the earliest index after which the running average decreases "
         "compared with the previous prefix. Return -1 if it never decreases."),
         """    total = 0
    for i, v in enumerate(values):
        if i and v * i < total:
            return i
        total += v
    return -1
""",
         [(([4, 1, 8],), 1), (([],), -1), (([2],), -1), (([1, 1, 0],), 2),
          (([0, 3, 3, 1],), 3), (([0, 1, 1, 2],), -1)]),
        ("interval", "stitch_touching_spans", "spans",
         ("The pairs (lo, hi) are sorted by lo, and each lo is at most hi. Combine pairs whose closed ranges "
         "overlap or touch into their union. Return the disjoint spans as a list of tuples."),
         """    result = []
    for lo, hi in spans:
        if result and lo <= result[-1][1]:
            old_lo, old_hi = result[-1]
            result[-1] = (old_lo, max(old_hi, hi))
        else:
            result.append((lo, hi))
    return result
""",
         [(([(0, 2), (2, 3), (4, 9)],), [(0, 3), (4, 9)]), (([],), []),
          (([(1, 9), (3, 6)],), [(1, 9)]), (([(0, 0), (0, 0)],), [(0, 0)]),
          (([(-9, -2), (-1, 8)],), [(-9, -2), (-1, 8)]),
          (([(0, 2), (1, 4), (3, 6)],), [(0, 6)])]),
        ("records", "first_balance_return", "entries",
         ("Each entry is (identifier, change). Return the first index at which the identifier's running total becomes "
         "zero after a previously nonzero total. If this never occurs, return None."),
         """    balances = {}
    for i, (key, change) in enumerate(entries):
        before = balances.get(key, 0)
        balances[key] = before + change
        if before and balances[key] == 0:
            return i
    return None
""",
         [(([("a", 3), ("b", -3), ("a", -3)],), 2), (([],), None), (([("x", 0)],), None),
          (([("a", -1), ("a", 0), ("a", 1)],), 2), (([("a", 3), ("b", -3)],), None),
          (([("a", 1), ("b", -1), ("b", 1), ("a", -1)],), 2)]),
        ("sequence", "preceding_distance_to_smaller", "values",
         ("For each element find the nearest strictly smaller value to its left. Return the distance to its index "
         "or zero if no such earlier value exists."),
         """    result = []
    stack = []
    for i, value in enumerate(values):
        while stack and values[stack[-1]] >= value:
            stack.pop()
        result.append(i - stack[-1] if stack else 0)
        stack.append(i)
    return result
""",
         [(([2, 4, 4, 5, 1],), [0, 1, 2, 1, 0]), (([],), []), (([2],), [0]),
          (([-1, -2, -3],), [0, 0, 0]), (([4, 2, 3, 2, 4],), [0, 0, 1, 0, 1]),
          (([1, 4, 3, 2],), [0, 1, 2, 3])]),
        ("text", "covered_literal_indices", "text, fragment",
         ("Return the sorted indices of all characters covered by at least one literal occurrence of fragment in text. "
         "Occurrences may overlap. Empty fragments cover no characters."),
         """    if not fragment:
        return []
    indices = set()
    for i in range(len(text)):
        if text.startswith(fragment, i):
            indices.update(range(i, i + len(fragment)))
    return sorted(indices)
""",
         [(("aaa", "aa"), [0, 1, 2]), (("hello", ""), []), (("", "a"), []),
          (("x+x+x", "+"), [1, 3]), (("abcabc", "ac"), []), (("zzaxyzax", "ax"), [2, 3, 6, 7])]),
        ("scan", "first_three_equal_sums", "values",
         ("Decide whether the list can be split at two positions into three consecutive nonempty parts with equal "
         "sums. The values can be negative. Return a boolean."),
         """    total = sum(values)
    prefix = 0
    seen = False
    for v in values[:-1]:
        prefix += v
        if seen and prefix * 3 == total * 2:
            return True
        seen = seen or prefix * 3 == total
    return False
""",
         [(([1, 2, 1, 2, 3],), True), (([0, 0, 0],), True), (([0, 0],), False),
          (([5, -5, 3, -3, 0],), True), (([1, -1, 0, 2],), False), (([],), False)]),
        ("grid", "island_perimeter_rows", "grid",
         ("Given a rectangular grid of zeroes and ones, return the number of sides of 1-cells that touch either a "
         "0-cell or the exterior. Edge adjacency is horizontal or vertical."),
         """    if not grid:
        return 0
    n, m = len(grid), len(grid[0])
    return sum(not (0 <= i + di < n and 0 <= j + dj < m and grid[i+di][j+dj])
               for i in range(n) for j in range(m) if grid[i][j]
               for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)))
""",
         [(([[1, 1], [1, 0]],), 8), (([],), 0), (([[], []],), 0),
          (([[1, 0, 1]],), 8), (([[1, 1], [1, 1]],), 8), (([[0, 0], [0, 0]],), 0)]),
        ("group", "items_in_disjoint_bins", "items, limits",
         ("Discard items below the first limit. Count the rest in bins with lower boundaries given by the strictly "
         "increasing limits. A value equal to a boundary enters the bin starting there. Return a list of bin counts."),
         """    counts = [0] * len(limits)
    for v in items:
        for i in range(len(limits) - 1, -1, -1):
            if v >= limits[i]:
                counts[i] += 1
                break
    return counts
""",
         [(([-1, 0, 2, 4, 6, 6], [0, 2, 5]), [1, 2, 2]), (([], [1, 2]), [0, 0]),
          (([1, 2], []), []), (([0, 0], [1]), [0]), (([1, 4], [1]), [2]),
          (([-3, -2, -1], [-4, -2]), [1, 2])]),
        ("ordering", "rank_unique_values_by_last", "values",
         "Return each distinct value once, ordered by the position of its last occurrence from left to right.",
         """    last = {v: i for i, v in enumerate(values)}
    return sorted(last, key=lambda v: last[v])
""",
         [(([1, 2, 1, 3, 2],), [1, 3, 2]), (([],), []), (([4, 4],), [4]),
          (([1, 2, 3],), [1, 2, 3]), ((['x', 'y', 'x', 'y'],), ['x', 'y']),
          (([4, 1, 2, 1, 2, 4],), [1, 2, 4])]),
        ("number", "between_square_bounds", "n",
         ("For a nonnegative integer n, return the pair (a, b), where a and b are the floor and ceiling of sqrt(n). "
         "Use integer results, including when n is a perfect square."),
         """    lo, hi = 0, n + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid * mid <= n:
            lo = mid
        else:
            hi = mid
    return (lo, lo if lo * lo == n else hi)
""",
         [((0,), (0, 0)), ((1,), (1, 1)), ((15,), (3, 4)), ((16,), (4, 4)),
          ((17,), (4, 5)), ((10**36 - 1,), (10**18 - 1, 10**18))]),
        ("table", "first_dense_row", "rows, n",
         ("Return the index of the first row containing at least n distinct integers, or -1 if no such row exists. "
         "Rows can be empty, and n can be zero."),
         """    for i, row in enumerate(rows):
        if len(set(row)) >= n:
            return i
    return -1
""",
         [(([[7, 7], [7, 8], [1, 2, 3]], 2), 1), (([], 0), -1), (([[], [1]], 0), 0),
          (([[1, 1]], 2), -1), (([[0, 1], []], 2), 0), (([[], [1], [0, 1]], 1), 1)]),
        ("tokens", "isolated_marker_starts", "words, token",
         "Return the starting indices of maximal runs of token whose length is odd and at least three.",
         """    result = []
    i = 0
    while i < len(words):
        j = i + 1
        while j < len(words) and words[j] == words[i]:
            j += 1
        if words[i] == token and j - i >= 3 and (j - i) % 2:
            result.append(i)
        i = j
    return result
""",
         [((['m', 'm', 'm', 'q', 'm', 'm', 'm', 'm'], 'm'), [0]), (([], 'm'), []),
          (([1, 1, 1, 3, 1, 1, 1], 1), [0, 4]), (([1, 2, 1], 1), []),
          (([2, 2, 2, 2, 2], 2), [0]), (([2, 2, 2, 2, 2], 1), [])]),
        ("iteration", "rotate_residual_queue", "values, count",
         ("Repeatedly remove the element at the front, then move the new front element to the end if one remains. "
         "Stop after count removals or when empty. Return the remaining list in queue order."),
         """    queue = list(values)
    for _ in range(min(count, len(queue))):
        queue.pop(0)
        if queue:
            queue.append(queue.pop(0))
    return queue
""",
         [(([1, 2, 3, 4, 5], 2), [5, 2, 4]), (([], 4), []), (([1], 1), []),
          (([1, 2], 0), [1, 2]), (([1, 2], 10), []), (([1, 2, 3], 1), [3, 2])]),
        ("mapping", "symmetric_difference_counts", "first, second",
         ("The arguments are dictionaries of nonnegative counts keyed by labels. Return each label's absolute count "
         "difference, treating missing labels as zero and omitting all labels with difference zero."),
         """    result = {}
    for key in first.keys() | second.keys():
        diff = abs(first.get(key, 0) - second.get(key, 0))
        if diff:
            result[key] = diff
    return result
""",
         [(({'a': 2}, {'a': 1, 'b': 3}), {'a': 1, 'b': 3}), (({}, {}), {}),
          (({'a': 0}, {}), {}), (({'x': 7}, {'x': 7}), {}),
          (({'a': 2, 'b': 1}, {'a': 5, 'b': 1}), {'a': 3}),
          (({'a': 2}, {'b': 3}), {'a': 2, 'b': 3})]),
        ("string", "collapse_printed_whitespace", "text",
         ("Replace every maximal run of spaces or tabs by one space. Preserve any other characters, including "
         "line breaks. Leading and trailing runs are collapsed too."),
         """    out = []
    in_run = False
    for char in text:
        if char in (' ', '\\t'):
            if not in_run:
                out.append(' ')
            in_run = True
        else:
            out.append(char)
            in_run = False
    return ''.join(out)
""",
         [(("  one\t  two\t",), " one two "), (("",), ""), (("one\n  two",), "one\n two"),
          (("\t \t",), " "), (("a\rb",), "a\rb"), (("a\t\n\tb",), "a \n b")]),
        ("series", "consecutive_differences_tally", "values, step",
         "Count the pairs of immediately consecutive elements for which right minus left equals step.",
         """    return sum(b - a == step for a, b in zip(values, values[1:]))
""",
         [(([1, 4, 7, 1], 3), 2), (([], 1), 0), (([7], 0), 0), (([-1, -1, -1], 0), 2),
          (([3, 2, 1, 3], -1), 2), (([1, 3, 1, 3], -2), 1)]),
    )

"""Out-of-family program tasks for the frozen code-framing follow-up."""

from inspect import getsource, signature


def exactly_reachable_vertices(vertices, arcs, start, hops):
    outgoing = [[] for _ in range(vertices)]
    for u, v in arcs:
        outgoing[u].append(v)
    present = {start}
    for _ in range(hops):
        present = {v for u in present for v in outgoing[u]}
    return sorted(present)


def disjoint_weighted_bookings(bookings):
    times = sorted(bookings, key=lambda r: (r[1], r[0]))
    best = [0]
    for i, (begin, _, value) in enumerate(times):
        j = max((j + 1 for j in range(i) if times[j][1] <= begin), default=0)
        best.append(max(best[-1], best[j] + value))
    return best[-1]


def subsequence_match_length(first, second):
    prev = [0] * (len(second) + 1)
    for x in first:
        next_row = [0]
        for col, y in enumerate(second, start=1):
            next_row.append(prev[col - 1] + 1 if x == y else max(prev[col], next_row[-1]))
        prev = next_row
    return prev[-1]


def drain_enclosed_land(board):
    if not board or not board[0]:
        return 0
    h, w = len(board), len(board[0])
    exterior = {(i, j) for i in range(h) for j in range(w)
                if board[i][j] and (i in (0, h - 1) or j in (0, w - 1))}
    stack = list(exterior)
    while stack:
        i, j = stack.pop()
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < h and 0 <= b < w and board[a][b] and (a, b) not in exterior:
                exterior.add((a, b))
                stack.append((a, b))
    return sum(sum(row) for row in board) - len(exterior)


def polynomial_prefix_product(a, b, count):
    result = [0] * count
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if i + j < count:
                result[i + j] += x * y
    return result


def expandable_tracks(encoded):
    out = []
    i = 0
    while i < len(encoded):
        letter = encoded[i]
        i += 1
        start = i
        while i < len(encoded) and encoded[i].isdigit():
            i += 1
        out.append(letter * (int(encoded[start:i]) if i > start else 1))
    return ''.join(out)


def signed_walk_expression(expression):
    def unit(offset):
        total = 0
        sign = 1
        while offset < len(expression) and expression[offset] != ')':
            char = expression[offset]
            if char == '+':
                sign = 1
                offset += 1
            elif char == '-':
                sign = -1
                offset += 1
            elif char == '(':
                inside, offset = unit(offset + 1)
                total += sign * inside
                offset += 1
            else:
                start = offset
                while offset < len(expression) and expression[offset].isdigit():
                    offset += 1
                total += sign * int(expression[start:offset])
        return total, offset

    return unit(0)[0]


def signed_polygon_area_twice(points):
    if len(points) < 3:
        return 0
    shifted = points[1:] + points[:1]
    return sum(x * v - u * y for (x, y), (u, v) in zip(points, shifted))


def exact_tile_pavings(length, preferred):
    blocked = set(preferred)
    ways = [0] * (length + 1)
    ways[0] = 1
    for i in range(length):
        if i in blocked:
            ways[i + 1] += ways[i]
        else:
            ways[i + 1] += ways[i]
            if i + 1 < length and i + 1 not in blocked:
                ways[i + 2] += ways[i]
    return ways[length]


def minimum_peak_drill(daily, days):
    total = sum(daily)
    if not daily:
        return 0
    low, high = max(daily), total
    while low < high:
        limit = (low + high) // 2
        used, load = 1, 0
        for weight in daily:
            if load + weight > limit:
                used += 1
                load = 0
            load += weight
        if used > days:
            low = limit + 1
        else:
            high = limit
    return low


def sorted_chain_median(left, right):
    total = sorted(left + right)
    if not total:
        return None
    k = len(total) // 2
    if len(total) % 2:
        return total[k]
    return (total[k - 1] + total[k]) / 2


def bounded_coin_configurations(denominations, stocks, target):
    ways = [0] * (target + 1)
    ways[0] = 1
    for value, stock in zip(denominations, stocks):
        updated = [0] * (target + 1)
        for total, count in enumerate(ways):
            for used in range(min(stock, (target - total) // value) + 1):
                updated[total + used * value] += count
        ways = updated
    return ways[target]


def map_itinerary_priority(stations, routes):
    adjacency = [[] for _ in range(stations)]
    count = [0] * stations
    for u, v in routes:
        adjacency[u].append(v)
        count[v] += 1
    available = {v for v in range(stations) if count[v] == 0}
    order = []
    while available:
        head = min(available)
        available.remove(head)
        order.append(head)
        for v in adjacency[head]:
            count[v] -= 1
            if count[v] == 0:
                available.add(v)
    return order if len(order) == stations else []


def two_field_roman_weights(text):
    weights = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    values = [weights[x] for x in text]
    return sum(-v if i + 1 < len(values) and values[i + 1] > v else v for i, v in enumerate(values))


def shortest_label_substring(sequence, requirements):
    from collections import Counter

    target = Counter(requirements)
    if not target:
        return 0
    answer = len(sequence) + 1
    for left in range(len(sequence)):
        seen = Counter()
        for right in range(left, len(sequence)):
            seen[sequence[right]] += 1
            if all(seen[k] >= n for k, n in target.items()):
                answer = min(answer, right - left + 1)
                break
    return -1 if answer > len(sequence) else answer


def determinant_three_by_three(matrix):
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def pulse_median_over_radius(values, radius):
    answer = []
    for i in range(len(values)):
        window = sorted(values[max(0, i - radius):i + radius + 1])
        j = len(window) // 2
        answer.append(window[j] if len(window) % 2 else (window[j - 1] + window[j]) / 2)
    return answer


def triply_bracket_mismatches(text):
    pairs = {')': '(', ']': '[', '}': '{'}
    pending = []
    skipped = 0
    for letter in text:
        if letter in pairs.values():
            pending.append(letter)
        elif pending and pending[-1] == pairs[letter]:
            pending.pop()
        else:
            skipped += 1
    return skipped + len(pending)


def cyclic_day_selection(costs):
    def score(x):
        previous, best = 0, 0
        for cost in x:
            previous, best = best, max(best, previous + cost)
        return best

    if len(costs) == 1:
        return max(0, costs[0])
    return max(score(costs[1:]), score(costs[:-1]))


def product_index_by_separation(values, minimum):
    return max((values[i] * values[j] for i in range(len(values))
                for j in range(i + minimum, len(values))), default=None)


def ordered_text_segment_omission(value, deletions):
    removed = set()
    for a, b in deletions:
        removed.update(range(max(0, a), min(len(value), b)))
    return ''.join(x for i, x in enumerate(value) if i not in removed)


def midpoint_group_vertex_counts(vertices, links):
    friend = [[] for _ in range(vertices)]
    for u, v in links:
        friend[u].append(v)
        friend[v].append(u)
    pending = set(range(vertices))
    sizes = []
    while pending:
        first = pending.pop()
        stack = [first]
        size = 1
        while stack:
            for v in friend[stack.pop()]:
                if v in pending:
                    pending.remove(v)
                    size += 1
                    stack.append(v)
        sizes.append(size)
    return sorted(sizes)


def symmetric_cursor_visits(presses, width):
    occupied = set()
    for i in presses:
        if 0 <= i < width:
            if i in occupied:
                occupied.remove(i)
            else:
                occupied.add(i)
    return all((width - 1 - i) in occupied for i in occupied)


def masked_subsquare_totals(matrix, size, threshold):
    h, w = len(matrix), len(matrix[0]) if matrix else 0
    return sum(sum(sum(row[j:j + size]) for row in matrix[i:i + size]) > threshold
               for i in range(h - size + 1) for j in range(w - size + 1))


def directed_route_flip(tags):
    simulated = []
    for letter in 'NEWS':
        simulated.append(tags.count(letter))
    return min(simulated[0], simulated[3]) + min(simulated[1], simulated[2])


def rectangular_axis_prominence(board):
    rows = list(map(sum, board))
    cols = list(map(sum, zip(*board)))
    return max(rows, default=0), max(cols, default=0)


CASES = (
    ("graphs", exactly_reachable_vertices, "In a directed graph with integer vertices 0 through vertices−1 and arcs given as ordered pairs, return the sorted list of vertices reachable from start using exactly hops directed edges. Paths may revisit vertices. In zero hops only start is reached.",
     [(4, [(0, 1), (0, 2), (1, 3), (2, 1), (3, 2)], 0, 2), (3, [(0, 0), (0, 2)], 0, 3), (2, [], 1, 0), (3, [], 0, 1), (3, [(1, 2), (2, 1)], 1, 2), (4, [(1, 1), (1, 3)], 2, 4)]),
    ("optimization", disjoint_weighted_bookings, "A booking is a triple (begin, end, value) with begin strictly before end. Choose any non-overlapping set of bookings, allowing one to begin at the time another ends. Return the highest possible total value, with the empty choice allowed.",
     [([(0, 3, 7), (3, 4, 3), (1, 4, 11), (4, 5, 2)],), ([],), ([(0, 1, -1), (1, 2, -2)],), ([(0, 2, 4), (1, 3, 10), (3, 4, 4)],), ([(1, 2, 4), (1, 2, 3)],), ([(1, 3, 8), (0, 1, 2), (3, 5, 9)],)]),
    ("sequences", subsequence_match_length, "Return the longest length of a common subsequence of the two integer lists. A subsequence keeps the original order and may skip positions. The same list position cannot be used twice.",
     [([1, 2, 3, 2], [2, 1, 2, 3]), ([], [1]), ([1, 1, 1], [1, 1]), ([4, 2, 3], [7, 8, 9]), ([2, 3], [3, 2]), ([-1, 0, 4], [-1, 0, 4])]),
    ("grids", drain_enclosed_land, "A rectangular binary board contains land at the 1 cells. Remove every land cell connected to some border land cell by up, down, left or right steps. Return how many land cells remain. Diagonal adjacency does not connect cells.",
     [([[0, 0, 0], [0, 1, 0], [0, 0, 0]],), ([[1, 0, 0], [0, 1, 0], [0, 0, 1]],), ([[1, 1], [1, 1]],), ([],), ([[0, 1, 0], [0, 1, 0], [0, 0, 0]],), ([[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]],)]),
    ("algebra", polynomial_prefix_product, "The lists a and b contain polynomial coefficients from constant to higher degree. Multiply the polynomials and return exactly count coefficients in the same order, dropping higher degree terms and padding with trailing zero coefficients when needed.",
     [([1, 2], [3, 4], 3), ([2, -1], [-2, 1], 5), ([], [4], 2), ([1, 2], [3], 0), ([0, 1], [0, 1], 2), ([1, 3], [4, 5], 1)]),
    ("parsing", expandable_tracks, "The input consists of lowercase ASCII letters, each optionally followed by a nonnegative decimal repetition count. Expand a letter to that many copies; no count means one copy. A zero count emits nothing, and counts may contain multiple digits.",
     [("a2bc0d3",), ("",), ("g001h0",), ("x10",), ("b0a",), ("f4f2p",)]),
    ("parsing", signed_walk_expression, "Evaluate a nonempty well-formed arithmetic expression containing nonnegative decimal integers, binary plus and minus, and parentheses. There are no spaces, unary operators, or multiplication. Apply parentheses and otherwise evaluate plus and minus from left to right.",
     [("23-(4-9)+1",), ("0",), ("1-2-3",), ("10-(2+(3-4))",), ("(8-7)-(6-5)",), ("(1+(2))",)]),
    ("algebra", signed_polygon_area_twice, "Return twice the signed area of a simple polygon whose integer coordinate pairs occur in traversal order. Use the convention that traversal (0,0),(1,0),(0,1) has positive area. Inputs with fewer than three points have answer zero.",
     [([(0, 0), (4, 0), (0, 1)],), ([(0, 1), (4, 0), (0, 0)],), ([],), ([(0, 0), (1, 1)],), ([(0, 0), (2, 0), (2, 2), (0, 2)],), ([(1, 1), (3, 1), (3, 3), (2, 2), (1, 3)],)]),
    ("optimization", exact_tile_pavings, "Tiles of length one or two must cover all usable cells of a line with length positions. The blocked positions in preferred stay uncovered and no tile can span any blocked cell. Count the distinct tilings, including the unique empty tiling if there are no usable cells.",
     [(4, []), (0, []), (3, [0, 1, 2]), (5, [2]), (6, [0, 5]), (5, [1, 1, 4])]),
    ("optimization", minimum_peak_drill, "Divide the nonnegative job sizes in given order into at most days nonempty contiguous blocks. A block's load is its sum. Return the smallest achievable maximum load; an empty job list has load zero. days is positive.",
     [([7, 2, 5, 10, 8], 2), ([], 3), ([9, 1, 1], 9), ([0, 0], 1), ([3, 1, 4], 1), ([4, 4, 4, 4], 3)]),
    ("sequences", sorted_chain_median, "Given two sorted integer lists, return the median of their combined multiset. When the size is even average the two middle values. If both lists are empty return None. Retain all duplicate values.",
     [([1, 5], [2, 3]), ([], []), ([], [5]), ([-4, -2], [0, 2]), ([3, 3, 3], [3, 3]), ([8, 10], [1])]),
    ("optimization", bounded_coin_configurations, "Compute the number of ways to choose coin quantities with values given by the distinct positive denominations and upper quantity limits given by stocks, in matching order. The total selected value must equal target. Ordering of chosen coins is irrelevant.",
     [([1, 2, 5], [3, 2, 1], 5), ([], [], 0), ([2], [2], 6), ([2, 3], [3, 2], 6), ([1, 2], [0, 0], 1), ([1, 2], [9, 9], 0)]),
    ("graphs", map_itinerary_priority, "Produce the lexicographically smallest order of stations numbered from zero in which every ordered route (u,v) places u before v. Use every station exactly once. Return an empty list when the route constraints form an impossible cycle.",
     [(4, [(0, 2), (1, 2), (2, 3)]), (0, []), (4, [(3, 1)]), (3, [(0, 1), (1, 0)]), (2, []), (2, [(1, 1)])]),
    ("parsing", two_field_roman_weights, "Read a string of Roman numeral letters. Each letter contributes its usual value, except when the immediately following letter has a higher value, in which case that current letter contributes negatively. Return the sum; assume only the seven standard letters occur.",
     [("MCMXCIV",), ("",), ("IV",), ("VIII",), ("XLIX",), ("IM",)]),
    ("sequences", shortest_label_substring, "Find the shortest contiguous substring of sequence containing each character as many times as it occurs in requirements. Order inside the substring does not matter. Return its length, zero for empty requirements, and −1 if no substring qualifies.",
     [("bbaaac", "aab"), ("abc", "z"), ("abc", ""), ("", "a"), ("aaabbaa", "bbb"), ("abbaac", "abca")]),
    ("algebra", determinant_three_by_three, "Return the exact signed determinant of a three by three integer matrix. The matrix is supplied as three list rows. No floating-point rounding is needed.",
     [([[1, 0, 0], [0, 1, 0], [0, 0, 1]],), ([[0, 1, 0], [1, 0, 0], [0, 0, 1]],), ([[1, 2, 3], [2, 4, 6], [3, 5, 7]],), ([[3, 1, 2], [1, 4, 0], [2, 5, 1]],), ([[2, -1, 0], [0, 2, -1], [-1, 0, 2]],)]),
    ("sequences", pulse_median_over_radius, "At each list position take the median of the current value and all in-range neighbors within the nonnegative radius. Average the middle pair for an even-sized window. Return the medians in position order.",
     [([1, 7, 3, 9], 1), ([], 5), ([6], 2), ([9, -1, 4], 0), ([4, 1, 0, 1], 8), ([9, 9, 0, 0, 2], 2)]),
    ("parsing", triply_bracket_mismatches, "Read a string containing only brackets ()[]{}. Push opening brackets. A closing bracket pops only a matching current top; otherwise skip that closing bracket without changing the stack. Return the number of skipped closings plus the number of openings left at the end.",
     [("([)]",), ("",), ("{[()]}",), ("}}[",), ("([]",), ("[()])(",)]),
    ("optimization", cyclic_day_selection, "Each circularly arranged position has a signed benefit. Choose positions to maximize the sum without choosing any adjacent pair, including the first and last when there are at least two. Choosing no positions is allowed.",
     [([2, 3, 2],), ([],), ([-3],), ([5],), ([4, 1, 1, 4],), ([-2, 2, -3, 2, 1],)]),
    ("algebra", product_index_by_separation, "Among pairs of original indices i < j with j−i at least the positive minimum, return the maximum product values[i]*values[j]. Negative integers may occur. Return None if no pair satisfies the separation.",
     [([-4, 6, -5, 1], 2), ([4, 8], 4), ([2, 3], 1), ([], 1), ([-1, -2, -3], 1), ([0, 3, -1, 6], 3)]),
    ("parsing", ordered_text_segment_omission, "Remove characters of value at the original zero-based indices in any supplied half-open interval [a,b). Union overlaps and ignore positions outside the string. Other characters retain their original order.",
     [("abcdef", [(1, 3), (2, 5)]), ("", [(0, 2)]), ("abcd", [(-2, 1), (3, 10)]), ("abc", []), ("abc", [(2, 2)]), ("racecar", [(0, 2), (5, 7)])]),
    ("graphs", midpoint_group_vertex_counts, "In an undirected graph on vertices numbered from zero, return the sorted sizes of its connected components. Isolated vertices count as components of size one. Multiple edges and loops do not change connectedness.",
     [(6, [(0, 1), (1, 2), (3, 4)]), (0, []), (3, []), (4, [(0, 1), (1, 2), (2, 3)]), (3, [(0, 0), (1, 2), (2, 1)]), (5, [(0, 4), (2, 3)])]),
    ("grids", symmetric_cursor_visits, "Start with width unmarked positions. Toggle a mark for each listed zero-based valid press, skipping presses outside the range. Return whether the final mark pattern equals its left-to-right reversal.",
     [([0, 4], 5), ([1], 4), ([], 0), ([8, 0, 0], 3), ([1, 3, 3, 3], 5), ([2], 5)]),
    ("grids", masked_subsquare_totals, "Count every size-by-size subsquare in a rectangular integer matrix whose total cell sum is strictly greater than threshold. Count overlapping subsquares and return zero if no subsquare fits. size is positive.",
     [([[4, 1, 5], [1, 0, 3], [2, 4, 8]], 2, 8), ([], 2, 0), ([[1, 2]], 2, 0), ([[-2, 3], [1, 1]], 1, 1), ([[0, 0], [0, 0]], 2, 0), ([[2, 1], [1, 1]], 2, 4)]),
    ("grids", directed_route_flip, "A path contains unit steps tagged N, E, W, or S. Return the number of cancelling pairs of steps: each pair consists of one north and one south step or one east and one west step. Count the most pairs possible, and do not reuse any step.",
     [("NNEWSS",), ("E",), ("",), ("NEWS",), ("SSSNEEWW",), ("WWNNN",)]),
    ("grids", rectangular_axis_prominence, "Return a pair containing the greatest complete row sum and the greatest complete column sum of a rectangular integer matrix. If the matrix is empty, use zero for both. Negative maxima from nonempty axes must be retained.",
     [([[2, -4], [3, 5]],), ([],), ([[-3, -1], [-2, -5]],), ([[7]],), ([[1, 2, 3]],), ([[2, 3], [2, 3]],)]),
)


def cases():
    for family, reference, question, inputs in CASES:
        name = reference.__name__
        tests = [f"assert {name}({', '.join(map(repr, args))}) == {reference(*args)!r}" for args in inputs]
        yield {"id": "framing-held-" + name, "question": question, "family": family, "function": name,
               "heading": f"def {name}{signature(reference)}:", "reference": getsource(reference), "tests": tests}

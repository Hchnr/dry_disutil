"""Ordinary algorithm cases held apart from attention calibration and monitoring."""

import random
from ast import literal_eval
from inspect import getsource, signature


def market_window_minimums(values, width):
    return sum(min(values[i:i + width]) for i in range(len(values) - width + 1))


def shelf_labels_out_of_order(labels):
    return sum(x > y for i, x in enumerate(labels) for y in labels[i + 1:])


def diagonal_sale_difference(board):
    n = len(board)
    return sum(board[i][i] - board[i][n - 1 - i] for i in range(n))


def theatre_interval_union(ranges):
    ordered = sorted(ranges)
    merged = []
    for left, right in ordered:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def one_skipped_parade(values):
    for omit in range(-1, len(values)):
        rest = [x for i, x in enumerate(values) if i != omit]
        if all(rest[i - 1] < rest[i] for i in range(1, len(rest))):
            return True
    return False


def volunteer_group_imbalance(values):
    possible = {0}
    for v in values:
        possible |= {p + v for p in possible}
    full = sum(values)
    return min(abs(full - 2 * p) for p in possible)


def holiday_token_triples(text):
    return sum(len(set(text[i:i + 3])) == 3 for i in range(len(text) - 2))


def fewer_exact_vouchers(vouchers, target):
    cost = {0: 0}
    for v in vouchers:
        for spent, n in list(cost.items()):
            if spent + v <= target:
                cost[spent + v] = min(cost.get(spent + v, len(vouchers) + 1), n + 1)
    return cost.get(target, -1)


def path_widest_walk(n, links, start, finish):
    quality = [0] * n
    quality[start] = max((w for _, _, w in links), default=0)
    for _ in range(n - 1):
        changed = quality[:]
        for a, b, w in links:
            changed[b] = max(changed[b], min(quality[a], w))
        quality = changed
    return quality[finish]


def book_lane_cover(ranges, length):
    count, reached = 0, 0
    while reached < length:
        nxt = max((b for a, b in ranges if a <= reached), default=reached)
        if nxt <= reached:
            return -1
        reached = nxt
        count += 1
    return count


def count_zero_row_blocks(board):
    return sum(board[i][j] == board[i + 1][j] == board[i][j + 1] == board[i + 1][j + 1] == 0
               for i in range(len(board) - 1) for j in range(len(board[0]) - 1))


def reverse_even_library_groups(values, size):
    out = []
    for i in range(0, len(values), size):
        block = values[i:i + size]
        out.extend(block[::-1] if i // size % 2 == 0 else block)
    return out


def vote_stream_suffix_mode(values):
    result, freq = [], {}
    best = None
    for item in reversed(values):
        count = freq.get(item, 0) + 1
        freq[item] = count
        if best is None or count > freq[best] or count == freq[best] and item < best:
            best = item
        result.append(best)
    return result[::-1]


def market_carry_after_trades(weights, capacity):
    outputs, carry = [], 0
    for weight in weights:
        carry = max(0, min(capacity, carry + weight))
        outputs.append(carry)
    return outputs


def distance_to_refill_days(flags):
    days = [i for i, v in enumerate(flags) if v]
    return [min((abs(i - j) for j in days), default=-1) for i in range(len(flags))]


def tree_dropped_descendants(parents, target):
    found = {target}
    for i in range(target + 1, len(parents)):
        if parents[i] in found:
            found.add(i)
    return len(found) - 1


def longest_growing_hillside(heights):
    w = len(heights[0])
    h = len(heights)
    cells = sorted((heights[i][j], i, j) for i in range(h) for j in range(w))
    best = [[1] * w for _ in range(h)]
    for value, i, j in cells:
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < h and 0 <= b < w and heights[a][b] > value:
                best[a][b] = max(best[a][b], best[i][j] + 1)
    return max(max(row) for row in best)


def harvest_full_floor_boxes(values, width):
    return [sum(values[i:i + width]) // width for i in range(0, len(values) - width + 1, width)]


def fabric_pattern_compatible(pattern, words):
    return [w for w in words if len(w) == len(pattern)
            and all(a == '?' or a == b for a, b in zip(pattern, w, strict=True))]


def quiet_days_peak_run(values, threshold):
    best, current = 0, 0
    for v in values:
        current = current + 1 if v <= threshold else 0
        best = max(best, current)
    return best


def cart_center_first_position(values):
    total = sum(values)
    ran = 0
    for i, value in enumerate(values):
        ran += value
        if 2 * ran >= total:
            return i
    return -1


def courtyard_shifted_columns(rows, shifted):
    cols = list(zip(*rows))
    new_cols = []
    for i, col in enumerate(cols):
        n = len(col)
        delta = shifted[i] % n
        new_cols.append(col[-delta:] + col[:-delta] if delta else col)
    return [list(x) for x in zip(*new_cols)]


def boardgame_finish_counts(steps, goal):
    ways = [1] + [0] * goal
    for i in range(1, goal + 1):
        ways[i] = sum(ways[i - k] for k in steps if k <= i)
    return ways[-1]


def trellis_row_wrap_length(rows):
    if not rows:
        return 0
    return len(rows[0]) + sum(max(0, len(rows[i]) - len(rows[i - 1])) for i in range(1, len(rows)))


SPEC = (
    (market_window_minimums, "Sum the minimum value of each consecutive window of exactly width values. Use every starting position for which a full window exists. Return zero if there are none."),
    (shelf_labels_out_of_order, "Count pairs of list positions i < j such that the shelf label at i is strictly larger than the one at j. Repeated labels can form pairs with other positions but are equal to one another."),
    (diagonal_sale_difference, "For a nonempty square board, return the main diagonal sum minus the opposite diagonal sum. The center of an odd-size board contributes to each sum."),
    (theatre_interval_union, "Combine theater booking ranges into sorted non-overlapping ranges. Each input is [start, end] with start < end. Two ranges whose endpoints meet must be combined. Output the combined [start, end] pairs."),
    (one_skipped_parade, "Return True if dropping zero or one element from values can leave a strictly increasing sequence without changing the order of other elements. An empty sequence is strictly increasing for this purpose."),
    (volunteer_group_imbalance, "Split all nonnegative volunteer hour estimates into two groups, possibly empty. Return the smallest achievable absolute difference between the groups' total hours."),
    (holiday_token_triples, "Return the number of consecutive three-character slices of text containing three different characters. Overlapping slices are counted separately."),
    (fewer_exact_vouchers, "Select the fewest vouchers whose values total exactly target. Each list position is one voucher and can be used at most once. Return -1 if impossible. If target is zero, choosing nothing is allowed."),
    (path_widest_walk, "The vertices are 0 through n-1, and each directed garden walkway [a, b, width] leads from a to b. Return the greatest possible minimum width along any path from start to finish, or 0 if unreachable. The endpoints are distinct."),
    (book_lane_cover, "Each range [a,b] covers all points between a and b. Return the fewest given ranges whose union covers the entire segment from 0 to length with no gaps. Endpoints that touch count as continuous. When impossible return -1."),
    (count_zero_row_blocks, "Count all two-by-two contiguous subrectangles of the rectangular board whose four entries are zero. Distinct starting positions are counted independently. The board is nonempty."),
    (reverse_even_library_groups, "Break values into consecutive groups of size, with a possibly shorter final group. Reverse the elements of the first, third, fifth, and following odd-numbered groups, leave the even-numbered groups alone, then concatenate."),
    (vote_stream_suffix_mode, "For each index in values return the most frequent value from that index through the end. If several values tie, choose the smallest. Return the results in the original index order."),
    (market_carry_after_trades, "Start with carry zero. In order add each signed weight to carry, then immediately limit carry to the inclusive interval [0, capacity]. Return the resulting carry value after every trade."),
    (distance_to_refill_days, "For each position of the binary list flags, return its absolute index distance to the closest position containing 1. If no refill day exists, give -1 at every position."),
    (tree_dropped_descendants, "A rooted tree is encoded by parents with parents[0]=-1 and parents[i]<i for i>0. Return the number of descendants of target, excluding target itself, that would disappear if its whole subtree were removed."),
    (longest_growing_hillside, "Return the length in cells of the longest path of strictly increasing heights on a nonempty rectangular board. Moves are up, down, left, or right between adjacent cells. Start and end anywhere."),
    (harvest_full_floor_boxes, "Split values into consecutive disjoint full blocks of width, discarding any shorter tail. Return each block's average rounded toward negative infinity, in block order."),
    (fabric_pattern_compatible, "Keep input words of the same length as pattern that match its fixed characters. Each question mark in pattern matches exactly one arbitrary character. Preserve the input order and any repeated words."),
    (quiet_days_peak_run, "Find the length of the longest consecutive run of values each at most threshold. An empty input or no qualifying day has length zero."),
    (cart_center_first_position, "For nonnegative values, return the first zero-based index whose inclusive prefix sum is at least half the total sum. Return -1 if values is empty."),
    (courtyard_shifted_columns, "Given a nonempty rectangular matrix, rotate column j downward by shifted[j] steps, wrapping its bottom to the top; negative steps rotate upward. Return the resulting matrix."),
    (boardgame_finish_counts, "Count ordered paths from zero to nonnegative goal by repeatedly moving forward a distance from the list steps of distinct positive integers. Different orders count separately. Return one path for goal zero."),
    (trellis_row_wrap_length, "A sequence of rows begins at the same left edge and each row is described by its items. Count the total exposed upper edges: all cells of the first row, and in later rows only the cells beyond the right edge of the immediately preceding row."),
)


def fixtures():
    rng = random.Random(202612207910)

    def vals(lo=-4, hi=8, start=0):
        return [rng.randint(lo, hi) for _ in range(rng.randint(start, 8))]

    def matrix(lo=0, hi=6, square=False):
        w = rng.randint(1, 5)
        h = w if square else rng.randint(1, 5)
        return [[rng.randint(lo, hi) for _ in range(w)] for _ in range(h)]

    def ranges():
        return [sorted(rng.sample(range(-4, 9), 2)) for _ in range(rng.randint(0, 9))]

    def walk():
        size = rng.randint(2, 6)
        return size, [[a, b, rng.randint(1, 9)] for a in range(size) for b in range(size)
                      if a != b and rng.randrange(3) == 0], 0, size - 1

    def tree():
        n = rng.randint(1, 9)
        return [-1] + [rng.randrange(i) for i in range(1, n)], rng.randrange(n)

    def letters(options, max_n):
        return ''.join(rng.choice(options) for _ in range(rng.randint(0, max_n)))

    def columns():
        board = matrix()
        return board, [rng.randint(-7, 7) for _ in board[0]]

    generators = (
        lambda: (vals(), rng.randint(1, 6)), lambda: (vals(0, 5),), lambda: (matrix(-3, 5, True),),
        lambda: (ranges(),), lambda: (vals(),), lambda: (vals(0, 8),), lambda: (letters('abcde', 15),),
        lambda: (vals(1, 8), rng.randint(0, 30)), walk, lambda: (ranges(), rng.randint(0, 8)),
        lambda: (matrix(0, 1),), lambda: (vals(), rng.randint(1, 6)), lambda: (vals(0, 5),),
        lambda: (vals(), rng.randint(0, 12)), lambda: (vals(0, 1),), tree, lambda: (matrix(),),
        lambda: (vals(), rng.randint(1, 6)), lambda: (letters('ab?', 4), [letters('ab', 4) for _ in range(8)]),
        lambda: (vals(), rng.randint(-3, 7)), lambda: (vals(0, 8),), columns,
        lambda: (rng.sample(range(1, 7), rng.randint(1, 5)), rng.randint(0, 12)),
        lambda: ([vals() for _ in range(rng.randint(0, 6))],),
    )
    rows = []
    for (fn, question), generator in zip(SPEC, generators, strict=True):
        args = list(dict.fromkeys(repr(generator()) for _ in range(40)))[:10]
        name = fn.__name__
        tests = [f"assert {name}{spec} == {fn(*literal_eval(spec))!r}" for spec in args]
        rows.append({"id": f"masked-qk-held-{name}", "function": name, "heading": f"def {name}{signature(fn)}:",
                     "question": question, "tests": tests, "reference": getsource(fn)})
    return rows

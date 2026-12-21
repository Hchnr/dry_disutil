"""New ordinary closed-function test problems for the late-body holdout."""

import random
from ast import literal_eval
from inspect import getsource, signature


def day_second_distinct(values):
    result = []
    for i in range(len(values)):
        chosen = sorted(set(values[:i + 1]), reverse=True)
        result.append(chosen[1] if len(chosen) > 1 else None)
    return result


def friendly_dictionary_report(names):
    frequency = {s: names.count(s) for s in names}
    return sorted(frequency, key=lambda s: (-frequency[s], -len(s), s))


def volunteer_rotating_leads(values, starts):
    result = []
    for p in starts:
        seq = values[p:] + values[:p]
        result.append(next((x for i, x in enumerate(seq) if i and x > seq[i - 1]), None))
    return result


def atelier_adjacent_savings(values, limit):
    savings = 0
    for index in range(1, len(values)):
        savings += max(0, values[index] + values[index - 1] - limit)
    return savings


def courtyard_clock_downhill(board):
    result = []
    for i, row in enumerate(board):
        c = []
        for j, value in enumerate(row):
            adjacent = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
            c.append(sum(0 <= r < len(board) and 0 <= s < len(row) and board[r][s] < value
                         for r, s in adjacent))
        result.append(c)
    return result


def gallery_distinct_window(values, first, second):
    best = len(values) + 1
    for i in range(len(values)):
        found = set()
        for j in range(i, len(values)):
            found.add(values[j])
            if first in found and second in found:
                best = min(best, j + 1 - i)
                break
    return best if best <= len(values) else -1


def paint_time_last_max(intervals):
    if not intervals:
        return None
    low = min(a for a, _ in intervals)
    high = max(b for _, b in intervals)
    return max(range(low, high), key=lambda t: (sum(a <= t < b for a, b in intervals), t))


def orange_row_density(board):
    return [i for i, row in enumerate(board)
            if i and sum(row) * len(board[i - 1]) > sum(board[i - 1]) * len(row)]


def picnic_repeat_batches(items, width):
    return [sum(items[i:].count(x) == 1 for x in set(items[i:i + width]))
            for i in range(0, len(items), width)]


def middle_garden_jump(commands, goal):
    at = 0
    for i, step in enumerate(commands):
        at += step
        if at >= goal:
            return i
    return -1


def craft_shared_runs(colors, count):
    if not colors:
        return 0
    run = 1
    result = 0
    for i in range(1, len(colors)):
        if colors[i] == colors[i - 1]:
            run += 1
        else:
            result += run >= count
            run = 1
    return result + (run >= count)


def opening_books_overlap(a, b):
    return [r for r in sorted(set(a) | set(b))
            for _ in range(abs(a.count(r) - b.count(r)))]


def tram_paint_pairs(values):
    n = len(values)
    return sum(values[i] + values[n - 1 - i] for i in range(n // 2) if values[i] <= values[n - 1 - i])


def showcase_first_ladder_sum(values):
    best = 0
    score = 0
    for v in values:
        score = max(0, score + v)
        best = max(best, score)
    return best


def calm_gate_ordinals(groups):
    result = []
    for index, group in enumerate(groups):
        prior = {x for r in groups[:index] for x in r}
        result.append(len(set(group) - prior))
    return result


def theatre_side_matching(left, right):
    marks = [[(x == y) for y in right] for x in left]
    return [sum(row) for row in marks]


def stack_on_orchard_rows(board, steps):
    return [row[n % len(row):] + row[:n % len(row)] for row, n in zip(board, steps, strict=True)]


def parcel_pair_gap_histogram(values):
    gaps = {}
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            g = abs(a - b)
            gaps[g] = gaps.get(g, 0) + 1
    return [[key, gaps[key]] for key in sorted(gaps)]


def choir_harmony_subsequence(notes, melody):
    j = 0
    for note in notes:
        if j < len(melody) and note == melody[j]:
            j += 1
    return j


def market_weights_convolution(first, second):
    if not first or not second:
        return []
    out = [0] * (len(first) + len(second) - 1)
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            out[i + j] += a * b
    return out


SPEC = (
    (day_second_distinct, "For each prefix ending at the current position, report its second-largest distinct value, or None if fewer than two distinct values have appeared. Keep the original stream order."),
    (friendly_dictionary_report, "Return the distinct names ordered first by descending occurrence count, then descending length, and finally alphabetical order when both earlier criteria tie."),
    (volunteer_rotating_leads, "For each valid start index, rotate values left by that many positions. Report the right member of the first strictly increasing adjacent pair in the resulting list, or None if there is none. There is no additional wrap pair."),
    (atelier_adjacent_savings, "Every adjacent pair in values incurs the positive amount by which its sum exceeds limit, or zero when it does not. Return the sum of these charges. A single entry incurs no charge."),
    (courtyard_clock_downhill, "For each cell in a rectangular board, count its immediate horizontal and vertical neighbors with a strictly smaller value. Do not include diagonal neighbors. Return the grid of counts."),
    (gallery_distinct_window, "Find the minimum length of a contiguous slice containing both distinct required values first and second. Return -1 if no such slice exists."),
    (paint_time_last_max, "An interval [a, b) covers the integer moments from a up to but excluding b. Return the latest moment with the maximum number of coverings. The intervals are nonempty; if the list is empty, return None."),
    (orange_row_density, "For each row after the first, compare its average value to the average in the immediately previous row. Return the zero-based indices with a strictly greater average. Each row is nonempty; lengths can differ."),
    (picnic_repeat_batches, "Break items into consecutive blocks of width including a possibly shorter final block. In each block beginning at position i, count its distinct values that occur exactly once in the entire suffix starting at i. Return these counts in block order."),
    (middle_garden_jump, "Start at position zero and add each signed step in commands. Return the first zero-based command index after which the position reaches or exceeds the positive goal. Return -1 if it never does."),
    (craft_shared_runs, "Count maximal runs of consecutive equal colors whose length is at least the positive count. Runs separated by a different color remain distinct."),
    (opening_books_overlap, "Pair occurrences of the same value across a and b one-to-one until no further pairs are possible. Return all remaining unpaired values from both lists in sorted order, with their multiplicities."),
    (tram_paint_pairs, "Pair the first value with the last, the second with the next-to-last, and so on. Ignore an odd middle element. Sum both values of each pair whose left value is at most its right value."),
    (showcase_first_ladder_sum, "Return the largest sum of any consecutive slice of the signed input values. The empty slice is allowed and has sum zero."),
    (calm_gate_ordinals, "Visit a sequence of groups. For each group report how many distinct values in that group have not appeared in any earlier group. Ignore duplicates within a group."),
    (theatre_side_matching, "For every entry in the first sequence report the number of equal entries in the second sequence. Keep repeated entries in the first sequence as separate output positions."),
    (stack_on_orchard_rows, "Each nonempty row in board has a corresponding nonnegative rotation count in steps. Move the first entry to the end that many times independently for each row. Return the resulting rows."),
    (parcel_pair_gap_histogram, "For each unordered pair of distinct positions compute the absolute difference between their values. Return sorted [difference, frequency] pairs for every difference that occurs."),
    (choir_harmony_subsequence, "Return the length of the longest prefix of melody that occurs as a subsequence of notes in order. A subsequence can omit arbitrary elements of notes."),
    (market_weights_convolution, "For positions i and j in the two lists, add first[i] times second[j] to output position i+j. Return all positions from zero through the largest possible i+j, including even zero totals. If either list is empty return []."),
)


def cases():
    rng = random.Random(202612208317)

    def ints(lo=-4, hi=6, least=0):
        return [rng.randint(lo, hi) for _ in range(rng.randint(least, 8))]

    def strings():
        alphabet = ("a", "aa", "blue", "box", "e", "fern")
        return [rng.choice(alphabet) for _ in range(rng.randint(0, 10))]

    def rotate():
        array = ints(1, 6, 1)
        return array, [rng.randrange(len(array)) for _ in range(rng.randint(1, 4))]

    def matrix():
        w = rng.randint(1, 5)
        return [[rng.randint(-3, 5) for _ in range(w)] for _ in range(rng.randint(1, 5))]

    def ranges():
        return [sorted(rng.sample(range(-3, 9), 2)) for _ in range(rng.randint(0, 8))]

    def reshape():
        rows = [ints(0, 5, 1) for _ in range(rng.randint(0, 5))]
        return rows, [rng.randint(0, 10) for _ in rows]

    test_inputs = (
        lambda: (ints(),), lambda: (strings(),), rotate, lambda: (ints(), rng.randint(-4, 9)), lambda: (matrix(),),
        lambda: (ints(0, 5), *rng.sample(range(6), 2)), lambda: (ranges(),),
        lambda: ([ints(0, 9, 1) for _ in range(rng.randint(1, 5))],),
        lambda: (ints(0, 5), rng.randint(1, 6)), lambda: (ints(), rng.randint(1, 12)),
        lambda: (ints(0, 2), rng.randint(1, 4)), lambda: (ints(-2, 3), ints(-2, 3)),
        lambda: (ints(),), lambda: (ints(),), lambda: ([ints(0, 6) for _ in range(rng.randint(0, 6))],),
        lambda: (ints(0, 5), ints(0, 5)), reshape, lambda: (ints(),), lambda: (strings(), strings()),
        lambda: (ints(), ints()),
    )
    rows = []
    for (fn, question), make in zip(SPEC, test_inputs, strict=True):
        args = list(dict.fromkeys(repr(make()) for _ in range(40)))[:10]
        name = fn.__name__
        rows.append({"id": f"late-causal-held-{name}", "function": name,
                     "heading": f"def {name}{signature(fn)}:", "question": question, "reference": getsource(fn),
                     "tests": [f"assert {name}{x} == {fn(*literal_eval(x))!r}" for x in args]})
    return rows

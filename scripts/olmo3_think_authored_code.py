"""Authored executable cases for the pinned Think teacher comparison."""

from inspect import signature, getsource


def ledger_saturation(changes, spread):
    current = low = high = 0
    for i, value in enumerate(changes, start=1):
        current += value
        low, high = min(low, current), max(high, current)
        if high - low >= spread:
            return i
    return -1


def trim_repeated_sections(values):
    groups = []
    for value in values:
        if not groups or groups[-1][-1] != value:
            groups.append([])
        groups[-1].append(value)
    return [value for group in groups for value in group[1:-1]]


def nonempty_diagonal_totals(board):
    if not board:
        return (0, 0)
    m = len(board)
    first = sum(board[i][i] for i in range(m))
    other = sum(board[i][m - i - 1] for i in range(m) if i != m - i - 1)
    return first, other


def right_multiples_higher(items, divisor):
    return [next((j for j in range(i + 1, len(items)) if items[j] > v and items[j] % divisor == 0), -1)
            for i, v in enumerate(items)]


def outer_balance_profile(moves):
    height = 0
    replies = []
    for next_move in moves:
        height += int(next_move == 'U') - int(next_move == 'D')
        if height < 0:
            return None
        if next_move == '?':
            replies.append(height)
    return replies


def circular_dispatch(piles, total):
    available = list(piles)
    output = []
    while len(output) < total and any(pile > 0 for pile in available):
        for i, count in enumerate(available):
            if count > 0 and len(output) < total:
                output.append(i)
                available[i] -= 1
    return output


def first_reverse_crossing(a, b):
    return next((i for i in range(1, len(a)) if a[i - 1] <= b[i - 1] and a[i] > b[i]), -1)


def successive_target_partitions(values, targets):
    index = 0
    for target in targets:
        running = 0
        while index < len(values):
            running += values[index]
            index += 1
            if running == target:
                break
        else:
            return False
    return index == len(values)


def consecutive_xor_crossings(values, target):
    counts = 0
    for i in range(len(values)):
        running = 0
        for j in range(i, len(values)):
            running ^= values[j]
            counts += running == target
    return counts


def repeat_cooldown(values, distance):
    last = {}
    reply = []
    for i, value in enumerate(values):
        if value not in last or i - last[value] > distance:
            reply.append(value)
            last[value] = i
    return reply


def scarcity_sums(rows):
    totals = {}
    for name, amount in rows:
        totals[name] = totals.get(name, 0) + amount
    return sorted(totals, key=lambda name: (totals[name], -len(name), name))


def shift_one_boundary(values, marks):
    result = values[:]
    for boundary in marks:
        result[boundary - 1], result[boundary] = result[boundary], result[boundary - 1]
    return result


def tiled_ballot_margins(tallies):
    result = []
    for i in range(0, len(tallies) - 1, 2):
        a, b = tallies[i:i + 2]
        result += [i] * max(0, a - b) + [i + 1] * max(0, b - a)
    return result


def mark_pairwise_palettes(words):
    marker = set()
    result = []
    for i, word in enumerate(words):
        palette = frozenset(word)
        if palette in marker:
            result.append(i)
        marker.add(palette)
    return result


def overlap_with_residue_bound(left, right, modulus):
    best = 0
    for length in range(1, min(len(left), len(right)) + 1):
        if all((x - y) % modulus == 0 for x, y in zip(left[-length:], right[:length])):
            best = length
    return best


def last_valid_window_ending(weights, size, limit):
    return next((j for j in range(len(weights) - 1, size - 2, -1)
                 if sum(weights[j + 1 - size:j + 1]) <= limit), -1)


def count_redundant_spans(spans):
    return sum(any(a <= x <= y <= b for j, (a, b) in enumerate(spans) if i != j)
               for i, (x, y) in enumerate(spans))


def alternate_zone_counts(points):
    count = 0
    zone = None
    for value in points:
        if value and (value > 0) != zone:
            zone = value > 0
            count += 1
    return count


CASES = (
    (ledger_saturation, "A ledger begins with balance zero. Apply the integer changes in order. Return the number of entries processed when the difference of largest and smallest balance seen so far first reaches or exceeds the positive spread. Include the starting balance among those seen; return -1 if this never happens.",
     [([2, -5, 4], 5), ([1, 1, 1], 4), ([], 1), ([-7], 6), ([4, -3, 2], 4), ([0, 0, 2], 2)]),
    (trim_repeated_sections, "Partition a list into maximal consecutive sections of identical integers. Discard one copy from each end of each section, discarding the whole section when it has fewer than three positions. Join the remaining elements without sorting.",
     [([1, 1, 1, 4, 4, 1, 1, 1, 1],), ([],), ([0, 1, 2],), ([0, 0, 0],), ([-1, -1, -1, -1],), ([1, 1, 4, 4, 4, 1],)]),
    (nonempty_diagonal_totals, "Return a two-element tuple for a square integer board. Sum the northwest to southeast diagonal first. Sum the northeast to southwest diagonal second, omitting the central cell when the two diagonals share it. If the board is empty return (0,0).",
     [([],), ([[9]],), ([[1, 2], [4, 8]],), ([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), ([[2, -2], [-2, 2]],)]),
    (right_multiples_higher, "For each integer in the input list, locate the first index strictly to its right whose value is both strictly larger than that integer and divisible by the positive divisor. Return a list of such zero-based indexes, using -1 for missing values.",
     [([1, 4, 8, 2], 2), ([-2, -4, 0, 5], 2), ([3, 3, 3], 3), ([], 1), ([20, 13, 12, 2], 6), ([1, 8, 6, 9], 3)]),
    (outer_balance_profile, "Start from height zero and read a string of operations consisting only of U, D, and ?. U adds one to height and D subtracts one. Record the current height for each question mark. The entire output is None if any operation makes height negative; otherwise return the recorded list.",
     [("?UD?U?",), ("D?",), ("",), ("UUDD?",), ("UU???D?",), ("?UDD",)]),
    (circular_dispatch, "There are piles with nonnegative counts. Make passes from first pile to last, taking one unit from each nonempty pile per pass. Stop after taking total units or exhausting every pile. Return the zero-based pile indices of the units in the order taken.",
     [([2, 0, 1], 5), ([4, 4, 4], 1), ([0, 0], 9), ([1, 3], 3), ([1], 0), ([], 6)]),
    (first_reverse_crossing, "Two equal-length integer measurements a and b are recorded at successive times. Find the earliest index i greater than zero for which a was lower than or equal to b at i-1 but is strictly above b at i. Return -1 when no such crossing occurs.",
     [([0, 5], [0, 2]), ([2, 1], [0, 0]), ([], []), ([6, 1, 8], [3, 1, 4]), ([0], [0]), ([1, 1, 1], [2, 1, 1])]),
    (successive_target_partitions, "Process a list using a sequence of target sums. For each target, remove the shortest nonempty prefix of the remainder having that sum. Stop with False if a target has no such prefix. Return True exactly when all targets were reached and no input values are left. Integers can be negative.",
     [([1, 1, 3], [2, 3]), ([1, -1, 0], [0, 0]), ([3, -1, 0], [2]), ([], []), ([], [0]), ([3, 3], [6, 0])]),
    (consecutive_xor_crossings, "For the list of nonnegative integers, count all nonempty consecutive sections whose bitwise exclusive-or equals the supplied target. Sections are distinguished by their start and end positions.",
     [([2, 3, 1], 0), ([0, 0, 0], 0), ([], 0), ([1, 1, 1, 1], 1), ([9, 2, 11], 11), ([1], 8)]),
    (repeat_cooldown, "Visit each element in order. Keep it if that value has never been kept, or if the current input position is more than distance positions after the most recent previously kept copy of that value. Return the kept values in encounter order.",
     [([2, 2, 2, 2], 1), ([1, 2, 1, 2, 1], 2), ([], 0), ([4, 4, 4], 0), ([9, 8, 9], 4), ([0, 0, -1, 0], 2)]),
    (scarcity_sums, "The rows pair labels with signed integer amounts. Return all distinct labels in order of increasing summed amount. For equal amounts list longer labels before shorter ones; resolve remaining ties alphabetically.",
     [([('a', 1), ('long', 1), ('x', 1)],), ([],), ([('z', -3), ('z', 4), ('aa', -1)],), ([('b', 0), ('a', 0)],), ([('ab', 9), ('a', 9), ('ab', -9)],)]),
    (shift_one_boundary, "Return a copy of values after walking through a supplied sequence of internal boundaries. For each boundary b, swap the elements currently at indices b-1 and b. Earlier swaps affect later swaps, and a boundary can occur again.",
     [([5, 1, 8], [1, 2]), ([1, 2, 3], [2, 1]), ([4, 5], [1, 1]), ([], []), ([3, 2, 1], []), ([9, 8, 7, 5], [3, 2, 1])]),
    (tiled_ballot_margins, "Group the counts list into adjacent pairs starting at index zero, ignoring a lone final count. For each pair, append the original index of the larger count as many times as its winning margin. A tied pair appends nothing.",
     [([1, 3, 7, 5, 8],), ([2, 2, 3, 3],), ([],), ([6],), ([2, 0, 0, 2],), ([1, 0, 1, 0],)]),
    (mark_pairwise_palettes, "Return the index of each word whose set of distinct characters was also the full set of distinct characters of some earlier word. Character order and multiplicity do not matter for comparing sets. The matching earlier word need not be adjacent.",
     [(['aba', 'xyz', 'ba'],), (['', 'x', ''],), ([],), (['Aa', 'aa', 'aA'],), (['abc', 'acb', 'abb', 'ba'],), (['x', 'x', 'xy'],)]),
    (overlap_with_residue_bound, "Find the greatest positive length with the following property. In the final segment of left and initial segment of right, both of that length, each corresponding pair of integers has the same remainder modulo modulus. Return zero if no positive length works.",
     [([18, 1, 4, 7], [11, 14, 17, 2], 5), ([3, 4], [9, 10], 3), ([], [9], 1), ([0, 1], [2, 2], 2), ([-3], [2], 5), ([10, 2, 1], [5, 7], 4)]),
    (last_valid_window_ending, "Consider every consecutive window of the given positive size in a list of signed integer weights. Return the greatest zero-based final index of any window whose sum is at most the limit, or -1 if no window qualifies.",
     [([5, 1, 4, 0], 2, 4), ([2, 2], 2, 4), ([], 4, 0), ([-4, 9, -3], 1, -1), ([1, 2, 3], 4, 9), ([9, 8, 4], 2, 5)]),
    (count_redundant_spans, "The input is a list of closed intervals, each represented by low and high with low at most high. Count the input indices whose interval is entirely contained by an interval at some other index. Equal intervals at different indices both count.",
     [([(0, 4), (1, 2), (4, 5)],), ([(3, 6), (3, 6)],), ([],), ([(1, 1)],), ([(0, 1), (1, 3), (2, 2)],), ([(0, 8), (0, 8), (9, 10)],)]),
    (alternate_zone_counts, "Read signed integers while walking through a sequence of zones. Ignore all zero values. Return how many runs of a fixed sign are visited in the resulting sequence. A run starts at the first nonzero value or whenever the sign switches.",
     [([1, 0, 2, -3, 0, -4, 6],), ([],), ([0, 0],), ([-2, -1, -3],), ([2, -1, 2, -1],), ([0, 4, 0],)]),
)


def cases():
    for function, question, arguments in CASES:
        name = function.__name__
        definition = f"def {name}{signature(function)}:"
        tests = [f"assert {name}({', '.join(repr(x) for x in args)}) == {function(*args)!r}" for args in arguments]
        yield {"id": f"think-author-code-{name}", "question": question, "heading": definition,
               "tests": tests, "reference": getsource(function), "function": name}

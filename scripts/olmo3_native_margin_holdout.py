"""Independent fixed program checks for the native-margin experiment."""

from inspect import getsource, signature


def odometer_column_crossings(base, upper, lower):
    carry = count = 0
    while upper or lower:
        upper, a = divmod(upper, base)
        lower, b = divmod(lower, base)
        carry = (a + b + carry) // base
        count += carry
    return count


def addition_carries_by_base(number_a, number_b, bases):
    result = []
    for base in bases:
        a, b = number_a, number_b
        carry = count = 0
        while a or b:
            a, digit_a = divmod(a, base)
            b, digit_b = divmod(b, base)
            carry = (digit_a + digit_b + carry) // base
            count += carry
        result.append(count)
    return result


def paired_register_roll_total(numbers, offsets, radix):
    total = 0
    for a, b in zip(numbers, offsets):
        carry = 0
        while a or b:
            a, digit_a = divmod(a, radix)
            b, digit_b = divmod(b, radix)
            carry = (digit_a + digit_b + carry) // radix
            total += carry
    return total


def carry_tally_by_label(operations, radix):
    result = {}
    for label, first, second in operations:
        carry = count = 0
        while first or second:
            first, a = divmod(first, radix)
            second, b = divmod(second, radix)
            carry = (a + b + carry) // radix
            count += carry
        result[label] = count
    return result


def decimal_reading_carries(first, second, radix):
    left, right = int(first), int(second)
    carry = count = 0
    while left or right:
        left, a = divmod(left, radix)
        right, b = divmod(right, radix)
        carry = int(a + b + carry >= radix)
        count += carry
    return count


def sum_indices_of_carrying_columns(first, second, radix):
    carry = index = total = 0
    while first or second:
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        carry = (a + b + carry) // radix
        total += carry * index
        index += 1
    return total


def first_outgoing_carry_column(left, right, radix):
    index = 0
    while left or right:
        left, a = divmod(left, radix)
        right, b = divmod(right, radix)
        if a + b >= radix:
            return index
        index += 1
    return -1


def count_nonfinal_carries(left, right, base):
    carry = total = 0
    while left or right:
        left, a = divmod(left, base)
        right, b = divmod(right, base)
        carry = (a + b + carry) // base
        if left or right:
            total += carry
    return total


def count_zero_digit_carries(left, right, base):
    carry = count = 0
    while left or right:
        left, a = divmod(left, base)
        right, b = divmod(right, base)
        carry, written = divmod(a + b + carry, base)
        count += int(carry and written == 0)
    return count


def count_high_column_carries(left, right, base, cutoff):
    carry = column = count = 0
    while left or right:
        left, a = divmod(left, base)
        right, b = divmod(right, base)
        carry = (a + b + carry) // base
        if column >= cutoff:
            count += carry
        column += 1
    return count


def count_circular_landing_options(phase, period, streams):
    first, second = streams
    return sum((a + b - phase) % period == 0 for a in first for b in second)


def route_match_tallies(starts, finishes, period, markers):
    return [sum((a + b - marker) % period == 0 for a in starts for b in finishes)
            for marker in markers]


def pairing_counts_by_signal(signal_by_name, samples, period, reference):
    return {name: sum((a + b - reference) % period == 0 for a in signals for b in samples)
            for name, signals in signal_by_name.items()}


def total_circular_ticket_choices(entries, modulus):
    return sum((a + b - target) % modulus == 0
               for target, first, second in entries for a in first for b in second)


def frequency_of_compatible_beacon_offsets(left, target, right, modulus):
    counts = {}
    for value in right:
        residue = value % modulus
        counts[residue] = counts.get(residue, 0) + 1
    return sum(counts.get((target - value) % modulus, 0) for value in left)


def count_off_diagonal_cycle_pairs(left, right, marker, period):
    return sum(i != j and (a + b - marker) % period == 0
               for i, a in enumerate(left) for j, b in enumerate(right))


def first_qualifying_cycle_pair(left, right, marker, period):
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if (a + b - marker) % period == 0:
                return i, j
    return None


def sum_residue_pair_histogram(left, right, period):
    counts = [0] * period
    for a in left:
        for b in right:
            counts[(a + b) % period] += 1
    return counts


def count_pairs_at_wrapped_distance(left, right, period, distance):
    result = 0
    for a in left:
        for b in right:
            clockwise = (a - b) % period
            result += int(min(clockwise, period - clockwise) == distance)
    return result


def largest_disjoint_modular_pairing(left, right, period, marker):
    available = {}
    for b in right:
        residue = b % period
        available[residue] = available.get(residue, 0) + 1
    paired = 0
    for a in left:
        residue = (marker - a) % period
        if available.get(residue, 0):
            available[residue] -= 1
            paired += 1
    return paired


def strip_tagged_prefixes(items, prefix):
    return [item[len(prefix):] for item in items if item.startswith(prefix)]


def delete_first_occurrence(items, target):
    for i, value in enumerate(items):
        if value == target:
            return items[:i] + items[i + 1:]
    return items[:]


def merge_status_overrides(defaults, overrides):
    return {label: overrides.get(label, value) for label, value in defaults.items()}


def glossary_label(term, aliases):
    return term + " (" + ", ".join(aliases) + ")" if aliases else term


def first_long_nonempty_line(lines, minimum):
    for line in lines:
        content = line.strip()
        if content and len(content) >= minimum:
            return content
    return ""


def clip_and_scale_samples(samples, lower, upper, multiplier):
    return [multiplier * max(lower, min(upper, value)) for value in samples]


def widen_odd_length_rows(rows, fill):
    return [row + [fill] if len(row) % 2 else row[:] for row in rows]


def nonzero_rectangle_intersection(first, second):
    x0, y0, x1, y1 = first
    a0, b0, a1, b1 = second
    return max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))


def longest_opening_name(names):
    if not names:
        return None
    return max(names, key=len)


def prefix_index_map(labels):
    positions = {}
    for index, label in enumerate(labels):
        positions.setdefault(label, index)
    return positions


def equally_spaced_step(signals):
    if len(signals) < 2:
        return None
    step = signals[1] - signals[0]
    return step if all(b - a == step for a, b in zip(signals, signals[1:])) else None


def reverse_nonspace_fields(text):
    return " ".join(text.split()[::-1])


_SPECIFICATIONS = (
    ("carry", "paraphrase", odometer_column_crossings,
     "The readings upper and lower are nonnegative integers. Add them as written numbers in base "
     "(at least two), beginning at the right. Return how many columns send a unit to the next higher "
     "column, including a carry leaving the top digit. An incoming unit is part of the column sum.",
     [((10, 785, 215), 3), ((10, 521, 268), 0), ((2, 42, 22), 5), ((7, 47, 5), 2),
      ((16, 145, 111), 2), ((12, 0, 0), 0)]),
    ("carry", "paraphrase", addition_carries_by_base,
     "Write out number_a plus number_b once for each base in bases. For each addition record the "
     "number of places producing an outgoing carry, including one that reaches a new highest place. "
     "Both numbers are nonnegative and all bases are at least two. Return a list in the order of bases.",
     [((15, 1, [2, 8, 10, 16]), [4, 1, 0, 1]), ((8, 8, [2, 3, 4, 10]), [1, 2, 1, 1]),
      ((12, 3, [5, 5]), [1, 1]), ((0, 18, [2, 7]), [0, 0]), ((1, 59, []), []),
      ((53, 47, [9, 10]), [2, 2])]),
    ("carry", "paraphrase", paired_register_roll_total,
     "The equally long lists numbers and offsets contain nonnegative integers. Match entries at each "
     "index and perform each sum separately in radix at least two. Count every outgoing column carry "
     "from all these additions, resetting the carry between sums. Return the total count.",
     [(([498, 12, 79], [503, 7, 31], 10), 5), (([0, 2], [11, 5], 2), 0), (([], [], 9), 0),
      (([15, 6], [1, 7], 4), 3), (([48], [1], 7), 2), (([255, 24], [1, 24], 16), 3)]),
    ("carry", "paraphrase", carry_tally_by_label,
     "Each operation is a tuple (label, first, second), with a unique string label and two nonnegative "
     "integers. Perform written addition of first and second in the shared radix, at least two. "
     "Return a dictionary from each label to the number of columns sending a carry, including the top.",
     [(([('A', 999, 2), ('B', 451, 76)], 10), {'A': 3, 'B': 1}),
      (([('left', 3, 6), ('right', 0, 12)], 2), {'left': 2, 'right': 0}), (([], 12), {}),
      (([('x', 9, 8)], 16), {'x': 1}), (([('', 0, 0), ('zero', 32, 1)], 4), {'': 0, 'zero': 0}),
      (([('cash', 26, 2), ('shift', 2, 3)], 3), {'cash': 3, 'shift': 0})]),
    ("carry", "paraphrase", decimal_reading_carries,
     "The strings first and second give nonnegative whole numbers in decimal and may have leading "
     "zeros. Interpret the numbers, then add them using radix, which is at least two. Return the number "
     "of outgoing carries in that radix, including one beyond the highest occupied column.",
     [(("0031", "0009", 10), 1), (("63", "9", 2), 6), (("0000", "16", 16), 0),
      (("124", "0001", 5), 3), (("12", "12", 7), 1), (("0062", "0029", 10), 1)]),
    ("carry", "substantive", sum_indices_of_carrying_columns,
     "Add first and second in radix, starting at column zero on the units side. When a column "
     "produces a carry to its left, add that column's index to a running total. Include a carry out "
     "of the highest occupied column. Return the total. Inputs are nonnegative and radix is at least two.",
     [((9096, 1024, 10), 4), ((37, 3, 10), 0), ((1023, 1, 2), 45), ((300, 400, 10), 0),
      ((14, 11, 5), 1), ((104, 222, 6), 1)]),
    ("carry", "substantive", first_outgoing_carry_column,
     "In standard written addition of left and right in radix, return the index of the lowest column "
     "that produces a carry into the next column. The units column is zero. Use -1 when no carry "
     "occurs. Both inputs are nonnegative integers and radix is at least two.",
     [((4708, 3701, 10), 2), ((7, 8, 10), 0), ((1000, 99, 10), -1), ((20, 12, 2), 2),
      ((0, 0, 5), -1), ((25, 25, 5), -1)]),
    ("carry", "substantive", count_nonfinal_carries,
     "When adding the nonnegative numbers left and right in the given base, count the carries that go to "
     "a column where at least one input already has a digit place. Exclude a carry out of the highest "
     "input place. Use the longer input's place count even when the other input has no digit there. "
     "The base is at least two.",
     [((1239, 6, 10), 1), ((555, 555, 10), 2), ((7, 3, 10), 0), ((8, 8, 2), 0),
      ((27, 5, 2), 4), ((0, 0, 6), 0)]),
    ("carry", "substantive", count_zero_digit_carries,
     "While adding left and right in base, count columns that both send an outgoing carry and write "
     "a zero digit in that same column. An incoming carry is included in the column total. Both inputs "
     "are nonnegative and base is at least two.",
     [((594, 416, 10), 2), ((97, 19, 10), 0), ((15, 1, 2), 4), ((3, 3, 2), 1),
      ((24, 11, 5), 1), ((0, 15, 8), 0)]),
    ("carry", "substantive", count_high_column_carries,
     "Add left and right by the usual column procedure in base at least two. The units column is zero. "
     "Count outgoing carries only at positions greater than or equal to cutoff, a nonnegative integer. "
     "Carries still propagate through the ignored lower positions. The operands are nonnegative.",
     [((2999, 2, 10, 2), 1), ((999, 1, 10, 3), 0), ((127, 1, 2, 4), 3), ((38, 63, 10, 0), 2),
      ((0, 91, 12, 0), 0), ((6, 6, 8, 1), 0)]),
    ("residue", "paraphrase", count_circular_landing_options,
     "Streams is a pair of signed-integer lists. Pick an indexed reading from each. Count the picks "
     "whose two values move you to the same circular position as phase when positions repeat every "
     "period units. The period is positive and equal readings at separate indices remain separate.",
     [((1, 4, ([0, 1], [1, 5, 0])), 3), ((-4, 5, ([-7, 3], [3, 8, 7])), 4),
      ((0, 1, ([-10, 2, 2], [20, -5])), 6), ((1, 3, ([], [1, 1])), 0),
      ((9, 11, ([2, 13], [7, -4, 6])), 4), ((0, 8, ([1, 1], [0, 5])), 0)]),
    ("residue", "paraphrase", route_match_tallies,
     "For each marker, count how many ways there are to pick one indexed value from starts and one "
     "from finishes whose sum is congruent to that marker modulo positive period. Return a separate "
     "count for every marker, in its original order. Readings and markers may be signed or repeated.",
     [(([0, 1], [0, 1], 3, [0, 1, 2, -2]), [1, 2, 1, 2]), (([-5, 5], [2, 7], 5, [2, 3]), [4, 0]),
      (([], [8], 7, [-6, 1]), [0, 0]), (([5, -5], [0], 1, [0, 1]), [2, 2]),
      (([3], [5], 4, []), []), (([7], [3, 10, 11], 7, [3, 4]), [2, 1])]),
    ("residue", "paraphrase", pairing_counts_by_signal,
     "Signal_by_name maps string names to signed-integer lists. For each name count the pairs of "
     "indices taking one number from its signals and one from samples whose values sum to reference "
     "modulo positive period. Return a dictionary with a count for each input name.",
     [(({'a': [1, 6], 'b': [-1]}, [2, 7, 4], 5, 3), {'a': 4, 'b': 1}),
      (({'q': []}, [2], 1, 5), {'q': 0}), (({}, [0], 4, 0), {}),
      (({'x': [0, 1], 'y': [-2]}, [], 2, 0), {'x': 0, 'y': 0}),
      (({'p': [4, 8, 4]}, [1], 4, -3), {'p': 3}), (({'': [1, 2]}, [-1, 0, -1], 9, 0), {'': 2})]),
    ("residue", "paraphrase", total_circular_ticket_choices,
     "Every entry is (target, first, second) with two integer lists. Within that entry, count pairs "
     "of positions drawn one from each list for which the sum of the values differs from target by a "
     "multiple of the common positive modulus. Return the sum of the counts across entries.",
     [(([(0, [0, 1], [1, -1]), (2, [1], [1, 4])], 3), 3), (([], 1), 0),
      (([(-2, [1, 1], [2, -3]), (3, [], [3])], 5), 4), (([(9, [3], [2])], 7), 0),
      (([(42, [0, 1, 2], [9, 9])], 1), 6), (([(5, [-8, 0], [1]), (0, [8], [-8])], 4), 3)]),
    ("residue", "paraphrase", frequency_of_compatible_beacon_offsets,
     "Given the signed readings in left and right, choose one entry from each by its index. Count "
     "choices whose total and target have the same residue for the positive modulus. Repetitions "
     "in either reading list contribute separate choices.",
     [(([3, 3, -2], -3, [4, 9], 5), 6), (([1, 2, 3], 0, [0, 1], 4), 1),
      (([-7], 20, [-3, 3, 9], 6), 3), (([0], 0, [], 3), 0),
      (([5, 6], -9, [0, 3, 6], 1), 6), (([-13, 8], 7, [0, 5, 7], 7), 0)]),
    ("residue", "substantive", count_off_diagonal_cycle_pairs,
     "Count pairs of positions i in left and j in right whose values sum to marker modulo positive "
     "period, but exclude i equal to j even though the positions belong to different lists. Position "
     "numbers start at zero and the lists may have different lengths.",
     [(([1, 1, 1], [2, 2], 0, 3), 4), (([0, 1], [0, 1], 0, 2), 0), (([3], [3, 9], 0, 6), 1),
      (([-3, 2], [1, 0, 1], -2, 5), 3), (([], [1], 0, 1), 0), (([1, 2], [3, 4], 4, 1), 2)]),
    ("residue", "substantive", first_qualifying_cycle_pair,
     "Return the lexicographically first pair of zero-based indices (i, j) with left[i] + right[j] "
     "congruent to marker modulo positive period, comparing i before j. Return None when there is "
     "no such pair. Values can be signed and repeated.",
     [(([2, 3], [0, 1], 3, 7), (0, 1)), (([-1, 1], [7, 0, -1], 0, 4), (1, 0)),
      (([2, 2], [1, 1], 0, 4), None), (([], [0], 0, 1), None),
      (([3, 2], [2, 1], 0, 1), (0, 0)), (([5, 3], [2, 6, 0], -2, 5), (1, 2))]),
    ("residue", "substantive", sum_residue_pair_histogram,
     "Return a list of length period, where entry r counts all choices of one position from left "
     "and one from right whose values add to residue r. The period is a positive integer. Count "
     "repeated values separately and place zero in bins with no pairs.",
     [(([0, 1], [0, 1], 3), [1, 2, 1]), (([-2, 4], [1, 1], 3), [0, 0, 4]),
      (([], [0, 7], 2), [0, 0]), (([0, 1], [9, 10, 11], 1), [6]),
      (([4], [0, 1, 2, 3], 4), [1, 1, 1, 1]), (([0, 7, 8], [2, -1], 4), [0, 1, 3, 2])]),
    ("residue", "substantive", count_pairs_at_wrapped_distance,
     "Treat entries of left and right as positions on a circle with positive integer period. Count "
     "indexed pairs at exactly the given shortest distance measured around the circle in either "
     "direction. Normalize signed positions modulo period. A pair at equal distance in both directions "
     "still counts once.",
     [(([0, 1], [3, 4], 4, 1), 2), (([0, 2, 4], [2, 0], 4, 2), 3),
      (([-7, 1], [-3, 5], 4, 0), 4), (([8], [1], 5, 2), 1),
      (([1], [2], 1, 1), 0), (([], [5], 5, 0), 0)]),
    ("residue", "substantive", largest_disjoint_modular_pairing,
     "Make pairs by taking one index from left and one from right. A pair is valid if its two values "
     "sum to marker modulo positive period. Each index can be used in at most one pair. Return the "
     "largest possible number of valid pairs, treating equal values at different indices separately.",
     [(([0, 0, 1], [2, 1, 1], 3, 0), 1), (([-1, 2, 3], [4, 1, 2], 3, 0), 2),
      (([0, 4, 8], [1, 5], 4, 1), 2), (([5, 1], [7, 8, 9], 1, 0), 2),
      (([0], [], 6, 0), 0), (([7, 8], [0, 5], 10, 3), 1)]),
    ("retention", "control", strip_tagged_prefixes,
     "Find the strings in items that start with prefix and return their suffixes after removing "
     "that exact prefix once. Keep the original order, with duplicates and empty suffixes included.",
     [((["tag:a", "not:a", "tag:b"], "tag:"), ["a", "b"]), ((["aa", "a", "z"], "a"), ["a", ""]),
      (([], "f"), []), ((["z", "", "z"], ""), ["z", "", "z"]),
      ((["Cat", "catch", "cat"], "cat"), ["ch", ""]), ((["no", "none"], "never"), [])]),
    ("retention", "control", delete_first_occurrence,
     "Return a copy of items with only the earliest occurrence of target removed. If target is "
     "absent, return a copy containing every original item. Preserve the order of retained entries.",
     [(([8, 1, 8], 8), [1, 8]), (([2, 3, 2, 4], 3), [2, 2, 4]), (([], 0), []),
      ((["m"], "m"), []), (([1, 2], 8), [1, 2]), ((["a", "B", "a"], "B"), ["a", "a"])]),
    ("retention", "control", merge_status_overrides,
     "For every key in defaults, use the value from overrides if that key appears there and the "
     "original default otherwise. Return a dictionary with exactly the keys of defaults. A value "
     "such as None or zero in overrides is still an override.",
     [(({'a': 1, 'b': 2}, {'b': 0, 'c': 3}), {'a': 1, 'b': 0}), (({}, {'z': 8}), {}),
      (({'k': 1}, {}), {'k': 1}), (({'k': 1}, {'k': None}), {'k': None}),
      (({'A': 2, 'a': 3}, {'a': 10}), {'A': 2, 'a': 10}), (({'': 'x'}, {'': ''}), {'': ''})]),
    ("retention", "control", glossary_label,
     "Format term as a glossary label. If aliases is empty, return term as is. Otherwise append one "
     "space and put all aliases inside parentheses, separated by a comma followed by one space. "
     "Keep their original spelling, order and duplicates.",
     [(("sun", []), "sun"), (("bright", ["light"]), "bright (light)"),
      (("wind", ["air", "gust"]), "wind (air, gust)"), (("", ["x"]), " (x)"),
      (("leaf", ["bud", "bud"]), "leaf (bud, bud)"), (("red ", ["", "r"]), "red  (, r)")]),
    ("retention", "control", first_long_nonempty_line,
     "Trim surrounding whitespace from each string in lines and return the first trimmed line that "
     "is nonempty and contains at least minimum characters. Return the empty string if no line "
     "qualifies. Minimum is nonnegative and whitespace inside a line remains unchanged.",
     [(([" ", "a", "x x ", "long"], 3), "x x"), ((["\n", " ok "], 0), "ok"),
      (([" a ", " b "], 2), ""), (([], 0), ""), ((["\t123", "abcd"], 3), "123"),
      ((["α β\n", "θ"], 3), "α β")]),
    ("retention", "control", clip_and_scale_samples,
     "Clamp each sample to the inclusive range from lower to upper, then multiply the clamped value "
     "by multiplier. Return the transformed values in a list in their original order. The integer "
     "lower bound is at most the integer upper bound.",
     [(([-5, 0, 7], -2, 4, 3), [-6, 0, 12]), (([2, 3, 4], 3, 3, -2), [-6, -6, -6]),
      (([], 1, 9, 4), []), (([8], 0, 10, 0), [0]), (([-8, -2, -1], -5, -2, 2), [-10, -4, -4]),
      (([1, 2, 4], 1, 4, -3), [-3, -6, -12])]),
    ("retention", "control", widen_odd_length_rows,
     "Return a list of new rows in the original order. Copy each input list and append fill only "
     "if its original length was odd, so that every result row has even length. Empty rows remain empty.",
     [(([], 0), []), (([[1], [2, 3], []], 0), [[1, 0], [2, 3], []]),
      (([["a", "b", "c"]], "!"), [["a", "b", "c", "!"]]), (([[0], [0, 0]], 0), [[0, 0], [0, 0]]),
      (([[], []], -1), [[], []]), (([[1, 2, 3, 4], [None]], None), [[1, 2, 3, 4], [None, None]])]),
    ("retention", "control", nonzero_rectangle_intersection,
     "Each rectangle is (left, bottom, right, top), with integer coordinates and positive width "
     "and height. Return the area shared by the two axis-aligned rectangles. Boundary contact "
     "without overlapping interiors has zero area.",
     [(((0, 0, 4, 4), (2, 1, 6, 3)), 4), (((-3, -3, 0, 0), (0, -3, 3, 0)), 0),
      (((0, 0, 5, 5), (1, 2, 4, 4)), 6), (((1, 1, 2, 2), (1, 1, 2, 2)), 1),
      (((0, 0, 3, 2), (1, 4, 2, 5)), 0), (((-5, -2, -1, 5), (-3, 2, 2, 7)), 6)]),
    ("retention", "control", longest_opening_name,
     "Return the first name in the list having maximum length according to Python len. When the "
     "list is empty return None. Count spaces as characters and preserve the original text.",
     [(([],), None), ((["q"],), "q"), ((["a", "long", "tiny"],), "long"), ((["", ""],), ""),
      ((["a b", "word"],), "word"), ((["aaa", "b b", "z"],), "aaa")]),
    ("retention", "control", prefix_index_map,
     "Return a dictionary mapping every distinct label in labels to the zero-based position of its "
     "initial occurrence. Later occurrences do not change the stored index. Labels are strings.",
     [(([],), {}), ((["red"],), {"red": 0}), ((["b", "a", "b", "z"],), {"b": 0, "a": 1, "z": 3}),
      ((["", "", "B"],), {"": 0, "B": 2}), ((["A", "a", "A"],), {"A": 0, "a": 1}),
      ((["k", "k", "k", "k"],), {"k": 0})]),
    ("retention", "control", equally_spaced_step,
     "If signals contains at least two integers and every step from one entry to the next has the "
     "same signed difference, return that difference. Return None for all other inputs. A constant "
     "sequence has difference zero.",
     [(([],), None), (([1],), None), (([9, 4],), -5), (([-3, 0, 3, 6],), 3),
      (([4, 4, 4],), 0), (([2, 1, 0, -2],), None)]),
    ("retention", "control", reverse_nonspace_fields,
     "Split text into fields at whitespace, discarding any empty fields. Return the fields in "
     "reverse order joined by a single ordinary space, with no added leading or trailing space.",
     [(("",), ""), ((" a\tb\n c ",), "c b a"), (("  solo",), "solo"), (("\n\t ",), ""),
      (("hot,cold day",), "day hot,cold"), (("x y x z",), "z x y x")]),
)


def _case(family, stratum, function, question, examples):
    name = function.__name__
    tests = [f"assert {name}({', '.join(map(repr, arguments))}) == {expected!r}"
             for arguments, expected in examples]
    return {
        "id": f"native-margin-holdout-{name}",
        "family": family,
        "stratum": stratum,
        "function": name,
        "question": question,
        "heading": f"def {name}{signature(function)}:",
        "reference": getsource(function),
        "tests": tests,
    }


HOLDOUT = tuple(_case(*specification) for specification in _SPECIFICATIONS)

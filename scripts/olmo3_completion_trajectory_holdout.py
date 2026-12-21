"""Frozen unseen programs for the OLMo 3 completion and termination audit."""

from inspect import getsource, signature


def dial_addition_rolls(value_a, radix, value_b):
    carried = rolls = 0
    while value_a or value_b:
        value_a, a = divmod(value_a, radix)
        value_b, b = divmod(value_b, radix)
        carried = (a + b + carried) // radix
        rolls += carried
    return rolls


def count_written_handoffs(operands, base):
    left, right = operands
    handoff = count = 0
    while left or right:
        handoff = (left % base + right % base + handoff) // base
        count += handoff
        left //= base
        right //= base
    return count


def parallel_sum_rolls(left, right, base):
    counts = []
    for a, b in zip(left, right):
        carry = count = 0
        while a or b:
            a, digit_a = divmod(a, base)
            b, digit_b = divmod(b, base)
            carry = int(digit_a + digit_b + carry >= base)
            count += carry
        counts.append(count)
    return counts


def highest_handoff_job(worksheets):
    maximum = 0
    for base, a, b in worksheets:
        carry = count = 0
        while a or b:
            a, digit_a = divmod(a, base)
            b, digit_b = divmod(b, base)
            carry = (digit_a + digit_b + carry) // base
            count += carry
        maximum = max(maximum, count)
    return maximum


def encode_outgoing_carries(left, right, base):
    answer = carry = 0
    bit = 1
    while left or right:
        left, a = divmod(left, base)
        right, b = divmod(right, base)
        carry = (a + b + carry) // base
        answer += bit * carry
        bit *= 2
    return answer


def count_carry_bursts(first, second, base):
    carry = bursts = 0
    while first or second:
        first, a = divmod(first, base)
        second, b = divmod(second, base)
        outgoing = (a + b + carry) // base
        bursts += int(outgoing and not carry)
        carry = outgoing
    return bursts


def overlapping_addition_carries(a, b, c, d, base):
    first_carry = second_carry = shared = 0
    while a or b or c or d:
        a, x = divmod(a, base)
        b, y = divmod(b, base)
        c, z = divmod(c, base)
        d, w = divmod(d, base)
        first_carry = (x + y + first_carry) // base
        second_carry = (z + w + second_carry) // base
        shared += first_carry * second_carry
    return shared


def longest_carry_burst(first, second, base):
    carry = run = longest = 0
    while first or second:
        first, a = divmod(first, base)
        second, b = divmod(second, base)
        carry = (a + b + carry) // base
        run = run + 1 if carry else 0
        longest = max(longest, run)
    return longest


def count_rotor_selections(target, readings_a, modulus, readings_b):
    return sum((a + b - target) % modulus == 0 for a in readings_a for b in readings_b)


def rendezvous_pairings(banks, modulus, destination):
    left, right = banks
    return sum((a + b) % modulus == destination % modulus for a in left for b in right)


def aligned_cycle_batch_counts(first_batches, second_batches, cycle, target):
    return [sum((a + b - target) % cycle == 0 for a in first for b in second)
            for first, second in zip(first_batches, second_batches)]


def peak_cycle_pairings(runs):
    peak = 0
    for marker, modulus, left, right in runs:
        count = sum((a + b - marker) % modulus == 0 for a in left for b in right)
        peak = max(peak, count)
    return peak


def count_same_parity_cycle_pairs(left, right, cycle, marker):
    return sum((i - j) % 2 == 0 and (a + b - marker) % cycle == 0
               for i, a in enumerate(left) for j, b in enumerate(right))


def count_cycle_pairs_above_floor(left, right, period, target, floor):
    return sum(a + b >= floor and (a + b - target) % period == 0
               for a in left for b in right)


def entries_with_exact_cycle_partners(west, east, period, marker, quota):
    return sum(sum((a + b - marker) % period == 0 for b in east) == quota for a in west)


def cycle_match_index_distance(left, right, period, target):
    return sum(abs(i - j) for i, a in enumerate(left) for j, b in enumerate(right)
               if (a + b - target) % period == 0)


def trim_outer_empty_lines(lines):
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def first_unique_character_offset(text):
    counts = {}
    for character in text:
        counts[character] = counts.get(character, 0) + 1
    for index, character in enumerate(text):
        if counts[character] == 1:
            return index
    return -1


def strict_dip_positions(temperatures):
    return [i for i in range(1, len(temperatures) - 1)
            if temperatures[i] < temperatures[i - 1] and temperatures[i] < temperatures[i + 1]]


def words_in_every_folder(folders):
    common = set(folders[0]) if folders else set()
    for folder in folders[1:]:
        common.intersection_update(folder)
    return sorted(common)


def encode_neighboring_labels(labels):
    runs = []
    for label in labels:
        if runs and runs[-1][0] == label:
            runs[-1] = (label, runs[-1][1] + 1)
        else:
            runs.append((label, 1))
    return runs


def receive_highest_priority_name(entries):
    if not entries:
        return None
    return min(entries, key=lambda entry: entry[1])[0]


def pair_opposite_ends(values):
    return [(values[i], values[-1 - i]) for i in range(len(values) // 2)]


def lengths_of_idle_gaps(windows):
    return [start - previous_end for (_, previous_end), (start, _) in zip(windows, windows[1:])
            if start > previous_end]


_SPECIFICATIONS = (
    ("carry", "paraphrase", dial_addition_rolls,
     "Add the two nonnegative readings value_a and value_b as numbers written in radix, with radix at least two. "
     "Start at the units column. Each column whose sum reaches radix sends one unit to its left neighbor. "
     "Return the number of units sent, including one beyond the highest original digit.",
     [((1998, 10, 7), 3), ((403, 10, 806), 1), ((63, 2, 1), 6), ((14, 5, 11), 2),
      ((64, 8, 0), 0), ((241, 16, 31), 2)]),
    ("carry", "paraphrase", count_written_handoffs,
     "Unpack the two nonnegative numbers from operands. Add them in the given base. Count the places that "
     "pass a carry to the next place, starting at the least significant place with no carry. Propagated "
     "carries and a carry into a new highest place each count. The base is an integer at least two.",
     [(((9700, 299), 10), 0), (((697, 304), 10), 3), (((128, 128), 2), 1),
      (((15, 13), 4), 2), (((0, 0), 17), 0), (((44, 5), 7), 2)]),
    ("carry", "paraphrase", parallel_sum_rolls,
     "The two lists have equal length and contain nonnegative integers. For each index, add the numbers "
     "from the two lists on paper in the given base of at least two. Record the number of columns with "
     "an outgoing carry, including the last column when it carries. Return the counts in a list.",
     [(([991, 0, 28], [19, 365, 73], 10), [3, 0, 2]), (([9, 14, 0], [7, 5, 0], 2), [4, 2, 0]),
      (([], [], 3), []), (([8, 10], [2, 26], 3), [2, 3]), (([5], [3], 8), [1]),
      (([2, 127], [3, 15], 16), [0, 1])]),
    ("carry", "paraphrase", highest_handoff_job,
     "Every worksheet is (base, a, b), with a and b nonnegative and base at least two. Count the "
     "outgoing carries produced by each worksheet's ordinary column addition, including an outgoing "
     "carry in the highest occupied column. Return the largest of the counts, or zero for no worksheets.",
     [(([(10, 8, 8), (2, 511, 1), (3, 5, 4)],), 9), (([(10, 120, 230), (4, 64, 0)],), 0),
      (([],), 0), (([(7, 342, 1), (10, 1, 90), (2, 9, 7)],), 4),
      (([(16, 254, 1), (16, 255, 2)],), 2), (([(5, 24, 24), (5, 23, 2)],), 2)]),
    ("carry", "substantive", encode_outgoing_carries,
     "Perform written base addition of nonnegative integers left and right with base at least two. "
     "Return an integer bit mask: bit i is one exactly when column i sends a carry left, where the "
     "units column has index zero. Include the outgoing carry of the highest occupied column.",
     [((8808, 2304, 10), 13), ((289, 121, 10), 3), ((0, 255, 16), 0), ((85, 5, 2), 5),
      ((81, 27, 3), 0), ((130, 75, 5), 0)]),
    ("carry", "substantive", count_carry_bursts,
     "Count how many separate bursts of outgoing carries occur when adding first and second in base. "
     "A burst starts at a column that sends a carry but receives none. The inputs are nonnegative, "
     "the base is at least two, and the units column receives no incoming carry.",
     [((909, 202, 10), 2), ((9998, 9, 10), 1), ((1818, 2828, 10), 2), ((21, 2, 2), 0),
      ((728, 1, 9), 1), ((0, 0, 2), 0)]),
    ("carry", "substantive", overlapping_addition_carries,
     "Compute the column additions a + b and c + d independently, in the same base of at least two. "
     "The four inputs are nonnegative. Return the number of digit positions at which both computations "
     "send an outgoing carry. Align the units places and use zeros for missing digits.",
     [((99, 1, 90, 10, 10), 1), ((47, 58, 390, 612, 10), 1), ((7, 1, 14, 2, 2), 2),
      ((111, 333, 39, 772, 10), 0), ((0, 0, 55, 77, 8), 0), ((80, 1, 26, 1, 3), 3)]),
    ("carry", "substantive", longest_carry_burst,
     "While adding nonnegative integers first and second in base at least two, consider each consecutive "
     "run of columns that all send a carry to the left. Return the longest run length, or zero if none. "
     "Consecutive refers to digit positions and includes an outgoing carry from the largest place.",
     [((98989, 20202, 10), 1), ((9609, 6501, 10), 2), ((31, 1, 2), 5), ((36, 10, 7), 0),
      ((9, 1, 10), 1), ((0, 12, 3), 0)]),
    ("residue", "paraphrase", count_rotor_selections,
     "Select one occurrence from readings_a and one from readings_b. Count the selections whose sum "
     "and target name the same point on a rotor with positive modulus positions. Each input reading "
     "and the target can be negative. Identical readings at separate indices count separately.",
     [((-3, [-6, 0, 6], 6, [3, 9, -3]), 9), ((14, [7, 8, 8], 5, [2, 6]), 3),
      ((99, [-1, 0], 1, [2, 2, 3]), 6), ((4, [], 7, [4, 11]), 0),
      ((0, [2, -2], 9, [2, 7, 1]), 2), ((-8, [0, 10], 10, [4, 5]), 0)]),
    ("residue", "paraphrase", rendezvous_pairings,
     "Banks contains a pair of lists of signed positions. Choose one position from each list and add "
     "them. Count the indexed choices for which the sum minus destination is divisible by the positive "
     "modulus. Repeated positions are separate choices.",
     [((([3, 3, 8], [2, 7]), 5, 10), 6), ((([-9, 4], [-8, 5, 2]), 7, 2), 1),
      ((([0, 1], [0, 1, 1]), 2, -1), 3), ((([44], [-11]), 11, 0), 1),
      ((([0], []), 1, 0), 0), ((([-2, -6], [-3, 2]), 4, -7), 0)]),
    ("residue", "paraphrase", aligned_cycle_batch_counts,
     "The two outer lists contain equally many batches. For each corresponding pair of batches, "
     "count the ways to choose one indexed integer from each batch so their sum is congruent to target "
     "modulo the positive cycle. Return these counts in a list. Individual batches can be empty.",
     [(([[1, 6], [-5, 5]], [[2, 7], [3]], 5, -2), [4, 2]), (([[-2], []], [[0], [2]], 3, 1), [1, 0]),
      (([], [], 4, 2), []), (([[1], [2, 2]], [[], [0, 3, 4]], 1, 7), [0, 6]),
      (([[0], [2, 5]], [[2, 6], [2, 3]], 4, 2), [2, 0]), (([[1, 3]], [[9, 11]], 5, 0), [1])]),
    ("residue", "paraphrase", peak_cycle_pairings,
     "Each run is (marker, modulus, left, right), with a positive modulus and two lists of signed "
     "integers. Count pairs of indices, one from each list of that run, whose values sum to marker "
     "modulo modulus. Return the largest count among all runs, or zero when there are no runs.",
     [(([],), 0), (([(-1, 4, [2, 6], [1, 5]), (1, 3, [1], [0, 1])],), 4),
      (([(2, 5, [-4, 6, 1], [1, -4]), (99, 1, [4, 8], [0])],), 6),
      (([(0, 2, [], [1]), (0, 5, [3], [4])],), 0),
      (([(0, 7, [0], [0]), (0, 4, [-4, 0], [4, 8])],), 4), (([(0, 2, [1, 0, 9], [7, 4])],), 3)]),
    ("residue", "substantive", count_same_parity_cycle_pairs,
     "Choose a zero-based index i from left and j from right. Count selections with i and j both "
     "even or both odd, and with left[i] plus right[j] congruent to marker modulo positive cycle. "
     "Values may be negative or repeat in either list.",
     [(([1, 1, 1], [4, 4, 4], 5, 0), 5), (([0, 1, 2], [4, 5], 3, 0), 2),
      (([-9, -9], [1, 3, 5], 2, 0), 3), (([2, 3], [1, 0], 4, -1), 2),
      (([], [1, 2], 1, 8), 0), (([2], [1, 0], 3, 2), 0)]),
    ("residue", "substantive", count_cycle_pairs_above_floor,
     "Choose one indexed number from left and one from right. Count choices for which the ordinary "
     "integer sum is at least floor and is congruent to target modulo positive period. Apply the floor "
     "to the full signed sum before any reduction. Count each occurrence of a repeated value.",
     [(([1, 6, 6], [1, 6], 5, 2, 7), 5), (([-9, -4, 1], [1, 6], 5, 2, -3), 5),
      (([-2, 3], [0, 1], 1, 77, 3), 2), (([], [0], 2, 0, 0), 0),
      (([9, 10], [9, 10], 3, 0, 19), 0), (([-1, -5], [-4, -1], 4, -2, -6), 2)]),
    ("residue", "substantive", entries_with_exact_cycle_partners,
     "For each indexed entry a in west, count indices of east whose value b satisfies that a + b is "
     "congruent to marker modulo positive period. Return how many west indices have exactly quota such "
     "partners. The lists may have duplicates, and quota can be zero.",
     [(([1, 1, 2, 3], [4, 9, 3], 5, 0, 2), 2), (([1, 2, 5], [4, 4], 3, 2, 0), 2),
      (([0, -3], [], 7, -1, 0), 2), (([], [1, 3], 2, 1, 0), 0),
      (([9, 5], [-3, 0, 2], 1, -6, 3), 2), (([6, 7, 8], [-5, 0, 1], 3, 1, 1), 1)]),
    ("residue", "substantive", cycle_match_index_distance,
     "For every pair (i, j) selecting an index from left and an index from right, check whether the "
     "two values have sum congruent to target modulo positive period. For each matching pair add "
     "the distance abs(i - j). Return the total distance, using zero-based indices.",
     [(([1, 1, 1], [2, 2], 3, 0), 5), (([-1, 0, 1], [2, -1, 1], 4, -2), 2),
      (([8, 9], [1, 2, 3], 1, 45), 5), (([4], [0, 1, 2, 3], 3, 1), 3),
      (([], [1], 2, 0), 0), (([7, 7, 8], [-2, -1, 3], 5, 1), 3)]),
    ("retention", "control", trim_outer_empty_lines,
     "Given a list of strings, remove the consecutive lines at each outer end that are blank or "
     "contain only whitespace. Return a new list with the remaining strings in order, including any "
     "blank lines in the middle. Keep the contents of retained lines unchanged.",
     [(([],), []), ((["", "\t", "  "],), []), (([" open ", "", " close\t"],), [" open ", "", " close\t"]),
      (([" ", "start", "\t", "end", "", " "],), ["start", "\t", "end"]),
      ((["\n", "0"],), ["0"]), ((["   x", ""],), ["   x"])]),
    ("retention", "control", first_unique_character_offset,
     "Return the zero-based index of the first character in text that occurs exactly once in the full "
     "string, or -1 if there is none. Compare characters exactly, including spaces and case.",
     [(("",), -1), (("babaab",), -1), (("tartar!",), 6), (("AaA",), 1),
      (("  u v",), 2), (("xqvqxx",), 2)]),
    ("retention", "control", strict_dip_positions,
     "Return the zero-based positions in temperatures whose value is strictly below both immediate "
     "neighbors, ordered from left to right. An endpoint has only one neighbor and cannot qualify.",
     [(([],), []), (([0, -1],), []), (([8, 2, 4, 1, 6],), [1, 3]), (([8, 2, 2, 9],), []),
      (([-7, -9, -7],), [1]), (([2, 1, 3, 2, 2, 5, 1],), [1])]),
    ("retention", "control", words_in_every_folder,
     "Each folder is a list of strings. Return the sorted list of distinct strings that occur in every "
     "folder using ordinary Python string ordering. Return an empty list if there are no folders.",
     [(([],), []), (([["b", "a", "a"]],), ["a", "b"]), (([["b", "a"], [], ["b"]],), []),
      (([["b", "c", "a"], ["c", "a", "d"], ["c", "a", "a"]],), ["a", "c"]),
      (([["x", "X"], ["X", "x"]],), ["X", "x"]), (([["aa"], ["ab"]],), [])]),
    ("retention", "control", encode_neighboring_labels,
     "Replace each maximal run of consecutive equal strings in labels with a tuple containing the label "
     "and the length of that run. Return a list of tuples in the same order as the runs.",
     [(([],), []), ((["z"],), [("z", 1)]), ((["a", "a", "b", "a"],), [("a", 2), ("b", 1), ("a", 1)]),
      ((["", "", ""],), [("", 3)]), ((["A", "a"],), [("A", 1), ("a", 1)]),
      ((["a", "b", "b", "c", "c", "c"],), [("a", 1), ("b", 2), ("c", 3)])]),
    ("retention", "control", receive_highest_priority_name,
     "Each entry is a (name, priority) tuple, with integer priority. Return the name from the entry "
     "with the smallest priority value. If values tie, choose the entry appearing first. Return None "
     "for empty entries.",
     [(([],), None), (([("b", 1)],), "b"), (([("z", 2), ("a", 2)],), "z"),
      (([("red", 3), ("green", -4), ("blue", -3)],), "green"),
      (([("", 0), ("c", 1)],), ""), (([("first", 17), ("last", 2)],), "last")]),
    ("retention", "control", pair_opposite_ends,
     "Pair the first item with the last, then the second with the second last, and keep moving inward. "
     "Return a list of (left item, right item) tuples in that order. A single unpaired middle item is omitted.",
     [(([],), []), (([5],), []), (([1, 2],), [(1, 2)]), (([1, 2, 3, 4, 5],), [(1, 5), (2, 4)]),
      ((["a", "b", "b", "a"],), [("a", "a"), ("b", "b")]),
      (([-3, 0, 8, 4, 6, 2],), [(-3, 2), (0, 6), (8, 4)])]),
    ("retention", "control", lengths_of_idle_gaps,
     "Windows are (start, end) integer pairs sorted by time, with no overlaps. Adjacent windows can "
     "touch. For every pair of neighboring windows, return the duration from the earlier end to the "
     "later start if positive. Return the durations in time order, skipping zero-duration gaps.",
     [(([],), []), (([(0, 3)],), []), (([(0, 2), (2, 10)],), []),
      (([(-9, -6), (-4, 0), (0, 1), (6, 8)],), [2, 5]),
      (([(1, 1), (3, 3), (4, 8)],), [2, 1]), (([(1, 4), (8, 9), (14, 15)],), [4, 5])]),
)


def _case(family, stratum, function, question, examples):
    name = function.__name__
    tests = [f"assert {name}({', '.join(map(repr, arguments))}) == {expected!r}"
             for arguments, expected in examples]
    return {
        "id": f"completion-holdout-{name}",
        "family": family,
        "stratum": stratum,
        "function": name,
        "question": question,
        "heading": f"def {name}{signature(function)}:",
        "reference": getsource(function),
        "tests": tests,
    }


HOLDOUT = tuple(_case(*specification) for specification in _SPECIFICATIONS)

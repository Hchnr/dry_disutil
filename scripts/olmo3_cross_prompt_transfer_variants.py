"""Frozen program variants for carry and cross-collection modular transfers."""

from inspect import getsource, signature


def _cases(split, specifications):
    cases = []
    for family, stratum, function, question, examples in specifications:
        name = function.__name__
        cases.append({
            "id": f"cross-prompt-{split}-{name}",
            "family": family,
            "stratum": stratum,
            "exposure": split,
            "domain": "arithmetic",
            "question": question,
            "function": name,
            "heading": f"def {name}{signature(function)}:",
            "reference": getsource(function),
            "tests": [f"assert {name}({', '.join(map(repr, args))}) == {expected!r}"
                      for args, expected in examples],
        })
    return tuple(cases)


def register_overflows(first, second, radix):
    carry = total = 0
    while first or second:
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        carry = (a + b + carry) // radix
        total += carry
    return total


def carry_flags_for_entries(entries):
    result = []
    for radix, first, second in entries:
        carry = count = 0
        while first or second:
            first, a = divmod(first, radix)
            second, b = divmod(second, radix)
            carry = int(a + b + carry >= radix)
            count += carry
        result.append(count)
    return result


def carry_trigger_columns(first, second, radix):
    carry = position = 0
    triggered = []
    while first or second:
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        carry = int(a + b + carry >= radix)
        if carry:
            triggered.append(position)
        position += 1
    return triggered


def tally_carries_with_increment(first, second, radix, incoming):
    carry = incoming
    count = 0
    while first or second:
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        carry = int(a + b + carry >= radix)
        count += carry
    return count


def tally_column_transfers(radix, primary, secondary):
    count = transfer = 0
    while primary or secondary:
        transfer = (primary % radix + secondary % radix + transfer) // radix
        count += transfer
        primary //= radix
        secondary //= radix
    return count


def ledger_addition_promotions(pair, scale):
    first, second = pair
    passed = count = 0
    while first or second:
        first, a = divmod(first, scale)
        second, b = divmod(second, scale)
        passed = int(a + b + passed >= scale)
        count += passed
    return count


def carry_counts_for_radix_pairs(radix, pairs):
    answer = []
    for a, b in pairs:
        carry = count = 0
        while a or b:
            carry = int(a % radix + b % radix + carry >= radix)
            count += carry
            a //= radix
            b //= radix
        answer.append(count)
    return tuple(answer)


def total_carries_in_jobs(jobs):
    total = 0
    for first, second, radix in jobs:
        carry = 0
        while first or second:
            first, a = divmod(first, radix)
            second, b = divmod(second, radix)
            carry = int(a + b + carry >= radix)
            total += carry
    return total


def carry_histogram_for_additions(radix, additions):
    frequencies = {}
    for first, second in additions:
        carry = count = 0
        while first or second:
            first, a = divmod(first, radix)
            second, b = divmod(second, radix)
            carry = (a + b + carry) // radix
            count += carry
        frequencies[count] = frequencies.get(count, 0) + 1
    return frequencies


def stack_digit_carry_total(first_digits, second_digits, radix):
    carry = count = 0
    for index in range(max(len(first_digits), len(second_digits))):
        first = first_digits[index] if index < len(first_digits) else 0
        second = second_digits[index] if index < len(second_digits) else 0
        carry = (first + second + carry) // radix
        count += carry
    return count


def carry_run_lengths(first, second, radix):
    result = []
    carry = streak = 0
    while first or second:
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        carry = int(a + b + carry >= radix)
        if carry:
            streak += 1
        elif streak:
            result.append(streak)
            streak = 0
    if streak:
        result.append(streak)
    return result


def carry_leaving_low_columns(first, second, radix, width):
    carry = 0
    for _ in range(width):
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        carry = int(a + b + carry >= radix)
    return carry


def sum_forwarded_units(addends, radix):
    pending = list(addends)
    forwarded = total = 0
    while any(pending) or forwarded:
        columns = [divmod(value, radix) for value in pending]
        forwarded = (sum(digit for _, digit in columns) + forwarded) // radix
        total += forwarded
        pending = [quotient for quotient, _ in columns]
    return total


def borrow_source_columns(positive, deducted, radix):
    borrow = column = 0
    positions = []
    while positive or deducted:
        positive, a = divmod(positive, radix)
        deducted, b = divmod(deducted, radix)
        borrow = int(a < b + borrow)
        if borrow:
            positions.append(column)
        column += 1
    return positions


def mixed_radix_column_overflows(first_digits, second_digits, radices):
    carry = count = 0
    for first, second, radix in zip(first_digits, second_digits, radices):
        carry = (first + second + carry) // radix
        count += carry
    return count


def direct_carry_columns(first, second, radix):
    count = 0
    while first or second:
        first, a = divmod(first, radix)
        second, b = divmod(second, radix)
        count += int(a + b >= radix)
    return count


def compatible_schedule_pair_count(period, marker, left, right):
    right_counts = {}
    for entry in right:
        bucket = entry % period
        right_counts[bucket] = right_counts.get(bucket, 0) + 1
    return sum(right_counts.get((marker - entry) % period, 0) for entry in left)


def cross_inventory_class_matches(groups, marker, period):
    left, right = groups
    return sum((first + second - marker) % period == 0 for first in left for second in right)


def modular_transition_count(starts, ends, period, shift):
    by_end = {}
    for end in ends:
        key = end % period
        by_end[key] = by_end.get(key, 0) + 1
    return sum(by_end.get((start + shift) % period, 0) for start in starts)


def count_distinct_index_residue_pairs(values, period, marker):
    previous = {}
    answer = 0
    for value in values:
        residue = value % period
        answer += previous.get((marker - residue) % period, 0)
        previous[residue] = previous.get(residue, 0) + 1
    return answer


def opposite_collections_congruence_total(west, east, period, phase):
    required = {}
    for left in west:
        key = (phase - left) % period
        required[key] = required.get(key, 0) + 1
    return sum(required.get(right % period, 0) for right in east)


def count_label_arrangements(period, marker, signal_groups):
    keys = [value % period for value in signal_groups[1]]
    return sum(keys.count((marker - value) % period) for value in signal_groups[0])


def matching_phase_pairs_for_runs(runs):
    output = []
    for first, second, period, marker in runs:
        count = sum((a + b) % period == marker % period for a in first for b in second)
        output.append(count)
    return output


def total_hits_for_modular_batches(batches):
    total = 0
    for period, marker, first, second in batches:
        frequencies = {}
        for value in second:
            key = value % period
            frequencies[key] = frequencies.get(key, 0) + 1
        total += sum(frequencies.get((marker - value) % period, 0) for value in first)
    return total


def count_modular_stamp_matches(first, second, window):
    period, marker = window
    return sum((a + b - marker) % period == 0 for a in first for b in second)


def matching_slot_counts_per_lane(lanes, shared, marker, period):
    frequencies = {}
    for entry in shared:
        key = entry % period
        frequencies[key] = frequencies.get(key, 0) + 1
    return [sum(frequencies.get((marker - entry) % period, 0) for entry in lane) for lane in lanes]


def weighted_cross_residue_total(first, second, period, marker):
    frequencies = {}
    for value, quantity in second:
        key = value % period
        frequencies[key] = frequencies.get(key, 0) + quantity
    return sum(quantity * frequencies.get((marker - value) % period, 0) for value, quantity in first)


def modular_slice_match_count(values, period, marker):
    seen = {0: 1}
    count = remainder = 0
    for value in values:
        remainder = (remainder + value) % period
        count += seen.get((remainder - marker) % period, 0)
        seen[remainder] = seen.get(remainder, 0) + 1
    return count


def first_modular_partner_indices(first, second, period, marker):
    smallest = {}
    for index, value in enumerate(second):
        smallest.setdefault(value % period, index)
    return [smallest.get((marker - value) % period, -1) for value in first]


def count_accepted_modular_cross_matches(first, second, period, markers):
    acceptable = {value % period for value in markers}
    return sum((a + b) % period in acceptable for a in first for b in second)


def three_list_residue_total(first, second, third, period, marker):
    frequencies = {}
    for value in third:
        key = value % period
        frequencies[key] = frequencies.get(key, 0) + 1
    return sum(frequencies.get((marker - a - b) % period, 0) for a in first for b in second)


def distinct_value_modular_pair_count(first, second, period, marker):
    return sum((a + b) % period == marker % period for a in set(first) for b in set(second))


_SUPPORT = (
    ("carry", "paraphrase", register_overflows,
     'A register displays a nonnegative value in radix. Imagine doing ordinary written addition of first and second starting at the rightmost digit. Count how many columns send a unit into the next column, including an overflow beyond both input values. The radix is at least two.',
     [((89, 11, 10), 2), ((56, 56, 10), 2), ((15, 2, 16), 1), ((3, 5, 2), 3), ((124, 31, 5), 3), ((0, 0, 11), 0)]),
    ("carry", "paraphrase", carry_flags_for_entries,
     'Each entry is (radix, first, second), where the numbers are nonnegative integers and radix is at least two. For each entry, count the outgoing carries during ordinary addition in its radix, including propagated carries and a carry beyond the highest input digit. Return the counts as a list in entry order.',
     [(([],), []), (([(10, 49, 51), (10, 202, 100)],), [2, 0]), (([(2, 14, 3), (4, 63, 2)],), [3, 3]),
      (([(16, 127, 130)],), [2]), (([(3, 80, 1), (8, 64, 8), (2, 0, 1)],), [4, 0, 0]),
      (([(7, 2, 5), (7, 2, 4), (7, 0, 0)],), [1, 0, 0])]),
    ("carry", "substantive", carry_trigger_columns,
     'Add first and second in the given radix. Both values are nonnegative, and radix is at least two. Return the zero-based positions of every column generating an outgoing carry, from units position zero toward the left. Count a carry out of the last occupied column if present.',
     [((51, 59, 10), [0, 1]), ((194, 108, 10), [0, 1]), ((7, 3, 2), [0, 1, 2]), ((342, 2, 7), [0, 1, 2]),
      ((0, 23, 8), []), ((50, 50, 10), [1])]),
    ("carry", "substantive", tally_carries_with_increment,
     'Add two nonnegative integers column by column in radix, with an initial incoming bit of zero or one at the units column. Count outgoing carries, excluding the injected bit itself. Process through the highest digit of either input; if both inputs are zero, the answer is zero. Radix is at least two.',
     [((98, 1, 10, 1), 2), ((98, 1, 10, 0), 0), ((0, 31, 2, 1), 5), ((3, 4, 8, 1), 1), ((6, 6, 12, 0), 1),
      ((0, 0, 2, 1), 0)]),
    ("residue", "paraphrase", compatible_schedule_pair_count,
     'Left and right are two lists of signed offsets on a repeating clock of positive period. Pick one entry from each list. A pair is compatible if its combined offset reaches the same clock position as marker. Return the number of compatible index pairs, counting repeated entries separately.',
     [((5, -6, [-8, 2, 12], [2, 7, -3]), 9), ((7, 3, [1, 2, 3], [0, 1, 2]), 3), ((1, 90, [2, -2], [-1, 8, 3]), 6),
      ((4, 21, [], [8, 2]), 0), ((10, -13, [1, 2, 2], [5, 6, 15]), 5), ((6, 8, [-3, 4], [0, 12]), 0)]),
    ("residue", "paraphrase", cross_inventory_class_matches,
     'The tuple groups contains two lists of integer labels. Choose one indexed item from each list. A choice counts when the sum of the two labels and marker differ by an integer multiple of positive period. Return the number of choices. Equal labels from different positions remain distinct.',
     [((([-5, 0, 7], [2, 3, 8]), -3, 5), 2), ((([3, 3, 4], [2, 2]), 31, 6), 0), ((([9, 1], []), 0, 4), 0),
      ((([-1, 1], [1, -1, 1]), -2, 2), 6), ((([0, 5, 10], [1, 5]), 16, 5), 3), ((([7], [5, 17]), 5, 6), 0)]),
    ("residue", "substantive", modular_transition_count,
     'Starts and ends are lists of signed positions on a clock of positive period. Count the ordered choices of one start index and one end index for which end minus start agrees with shift modulo period. Count repeated list entries separately.',
     [(([-4, 2, 2], [3, 9, 2], 6, 19), 6), (([5, 11], [0, 4, 6], 8, -5), 2), (([1, 2], [1, 2], 9, 0), 2),
      (([-9, 0], [7], 1, 5), 2), (([4], [3, 8, 13], 5, -1), 3), (([1, 7], [], 6, 1), 0)]),
    ("residue", "substantive", count_distinct_index_residue_pairs,
     'Count pairs of positions i < j in one list such that values[i] plus values[j] is congruent to marker modulo positive period. Equal values can still make a pair when they occur at different positions. Inputs and marker can be signed.',
     [(([1, 1, 2, 3], 4, 2), 1), (([-5, 2, 2, 9], 7, 18), 6), (([10], 3, 2), 0), (([7, 7, 8, 8], 1, -9), 6),
      (([0, 3, 6, 1], 3, 0), 3), (([-2, -1, 4, 5], 6, 3), 4)]),
)


_HOLDOUT = (
    ("carry", "paraphrase", tally_column_transfers,
     'How many digit additions transfer a unit to the column on their left when adding primary and secondary in radix? Begin with no incoming unit, and use a transferred unit in the next addition. Count the last transfer as well. The two values are nonnegative and radix is at least two.',
     [((10, 79, 31), 2), ((3, 26, 2), 3), ((16, 240, 16), 1), ((5, 10, 6), 0), ((8, 127, 1), 2), ((7, 0, 99), 0)]),
    ("carry", "paraphrase", ledger_addition_promotions,
     'The tuple pair gives two nonnegative ledger amounts. The ledger has place values 1, scale, scale squared, and so on, with scale at least two. Adding the amounts can send one unit from a place to its next higher place. Count each such transfer, including consecutive transfers and the one into a previously empty highest place.',
     [(((459, 54), 10), 2), (((31, 3), 2), 5), (((20, 77), 5), 0), (((5, 2), 7), 1), (((255, 16), 16), 1),
      (((0, 81), 3), 0)]),
    ("carry", "paraphrase", carry_counts_for_radix_pairs,
     'Return a tuple with one result for each (first, second) in pairs. A result is the number of carries in written addition of the two nonnegative integers in the common radix. Count a carry out of the top column. Radix is at least two.',
     [((10, [(993, 8), (20, 15)]), (3, 0)), ((2, [(2, 3), (4, 4), (2, 5)]), (1, 1, 0)),
      ((3, [(8, 2), (2, 2), (27, 1)]), (2, 1, 0)), ((16, [(31, 1)]), (1,)),
      ((8, [(7, 9), (56, 10), (0, 27)]), (1, 1, 0)), ((10, []), ())]),
    ("carry", "paraphrase", total_carries_in_jobs,
     'Every job is (first, second, radix) for adding two nonnegative integers in radix at least two. Count each outgoing carry at each place, using the carry in the next place. Reset all state between jobs. Return the total number of carries for all jobs.',
     [(([(16, 16, 10), (9, 18, 10)],), 2), (([(3, 1, 2), (12, 3, 4), (30, 30, 7)],), 3),
      (([(255, 2, 16), (0, 15, 16)],), 2), (([(307, 198, 10)],), 2), (([(3, 3, 7), (4, 3, 7), (5, 5, 7)],), 2),
      (([],), 0)]),
    ("carry", "paraphrase", carry_histogram_for_additions,
     'For every pair of nonnegative integers in additions, find how many columns pass a carry in standard addition in the common radix, including the carry out of the largest place. Return a dictionary mapping each observed carry count to its number of occurrences. Radix is at least two.',
     [((10, [(190, 911), (21, 22), (1, 199), (89, 11)]), {0: 1, 2: 3}),
      ((2, [(3, 2), (8, 8), (1, 6), (3, 2)]), {0: 1, 1: 3}), ((3, [(22, 5), (2, 2), (0, 8)]), {0: 1, 1: 1, 3: 1}),
      ((10, []), {}), ((16, [(4095, 16), (31, 3), (15, 5)]), {1: 2, 2: 1}),
      ((8, [(9, 19), (63, 9), (6, 1)]), {0: 2, 2: 1})]),
    ("carry", "paraphrase", stack_digit_carry_total,
     'Each list stores one nonnegative number as base-radix digits from least to most significant, using only digits from zero to radix minus one. Add the two numbers, padding shorter lists with zero on the most significant side. Return the number of columns that pass a carry onward. Radix is at least two; an empty list represents zero.',
     [(([8, 7, 9], [4, 2], 10), 3), (([1, 1, 0, 1], [1, 1], 2), 2), (([6, 6], [2, 0, 1], 7), 2),
      (([0, 2], [0, 4], 5), 1), (([], [1, 3, 0], 4), 0), (([15, 14, 1], [1, 1, 15], 16), 3)]),
    ("carry", "substantive", carry_run_lengths,
     'In ordinary base-radix addition of first and second, mark a column if it sends a carry onward. Return the lengths of all maximal consecutive runs of marked columns, ordered from the units side toward the most significant side. Unmarked columns split runs. Inputs are nonnegative and radix is at least two.',
     [((15909, 941, 10), [1, 1]), ((9999, 9, 10), [4]), ((80808, 30303, 10), [1, 1, 1]), ((5, 16, 2), []),
      ((1, 16, 4), []), ((242, 1, 3), [5])]),
    ("carry", "substantive", carry_leaving_low_columns,
     'Add two nonnegative integers in radix at least two, considering exactly width lowest columns and filling absent digits with zeros. Return the carry leaving that block as integer zero or one. Width can be zero, in which case return zero.',
     [((95, 8, 10, 2), 1), ((95, 8, 10, 3), 0), ((5, 5, 10, 1), 1), ((7, 2, 2, 0), 0), ((25, 2, 3, 3), 1),
      ((1009, 41, 10, 2), 0)]),
    ("carry", "substantive", sum_forwarded_units,
     'Add all the nonnegative integers in addends together in one standard column addition in radix at least two. A column forwards the integer quotient of its total by radix, which can exceed one. Return the sum of these forwarded amounts over all columns, including columns receiving only a carry after the original digits end.',
     [(([9, 9, 9], 10), 2), (([99, 99, 99], 10), 4), (([1, 1, 1, 1, 1, 1, 1], 2), 4), (([7, 7, 8, 8], 8), 1),
      (([0, 0], 3), 0), (([1, 8, 26, 9], 3), 3)]),
    ("carry", "substantive", borrow_source_columns,
     'Subtract deducted from positive using ordinary written subtraction in radix. The inputs satisfy positive >= deducted >= 0 and radix >= 2. Return the list of columns that must request one unit from the column on their left, in increasing position from units position zero. A borrow already owed reduces the current available digit.',
     [((1000, 1, 10), [0, 1, 2]), ((1020, 99, 10), [0, 1, 2]), ((30102, 1919, 10), [0, 1, 2, 3]),
      ((16, 7, 2), [0, 1, 2, 3]), ((62, 17, 5), [1]), ((0, 0, 10), [])]),
    ("carry", "substantive", mixed_radix_column_overflows,
     'Add the two lists of digits from low column to high column. All three lists have the same length. Column i uses radix radices[i], at least two, and both digits there are valid for that radix. An overflow sends one unit into the next column. Return the number of overflows, counting an overflow from the final supplied column.',
     [(([1, 2, 4], [1, 0, 0], [2, 3, 5]), 3), (([0, 1], [1, 2], [3, 4]), 0),
      (([1, 0, 1, 0], [1, 0, 1, 1], [2, 2, 2, 2]), 3), (([9, 5], [0, 5], [10, 6]), 1),
      (([4, 0, 2], [2, 2, 1], [5, 3, 3]), 3), (([], [], []), 0)]),
    ("carry", "substantive", direct_carry_columns,
     'Compare the digits of two nonnegative integers at matching positions in radix at least two. Count the positions whose two raw digits alone sum to at least radix. In this diagnostic, every position is tested without a carry from its neighbor. Missing digits are zero.',
     [((97, 3, 10), 1), ((666, 555, 10), 3), ((199, 11, 10), 2), ((15, 1, 2), 1), ((28, 17, 5), 1),
      ((0, 100, 10), 0)]),
    ("residue", "paraphrase", opposite_collections_congruence_total,
     'Select one west entry and one east entry by position. A valid selection has a total whose clock position is phase on a clockwise scale with positive period. Count valid selections. Values and phase may be negative or larger than the period.',
     [(([-8, -1, 6], [5, 12, 2], 7, -10), 6), (([2, 3, 4], [4, 5, 5], 6, 9), 2), (([11], [-8, 2, 3], 5, 1), 0),
      (([-2, -1], [2, 2, 2], 1, 0), 6), (([0, 8], [4, 12], 8, -4), 4), (([], [1, 2], 3, 1), 0)]),
    ("residue", "paraphrase", count_label_arrangements,
     'Signal groups is a pair of lists of signed integers. Pick one occurrence from each. Count the selections for which removing marker from the total leaves a multiple of positive period. Identical labels in separate positions count as different choices.',
     [((9, -11, ([-8, 1, 10], [-3, 6, 0])), 6), ((4, 0, ([1, 1, 2], [2, 3, 3])), 5),
      ((1, -20, ([1, 2], [-3, -4])), 4), ((5, 21, ([4, 9], [])), 0), ((7, 3, ([11, 12], [5, 12])), 2),
      ((6, -1, ([-7, -1], [0, 6, 12])), 6)]),
    ("residue", "paraphrase", matching_phase_pairs_for_runs,
     'A run is (first, second, period, marker). For each run, count pairs of indices from its two signed integer lists whose sum has the same residue as marker for its positive period. Return a list with one answer per run, in the original order.',
     [(([],), []), (([([2, 4], [3, 5], 4, -1), ([-4, -4], [0, 5, 5], 5, 6)],), [2, 6]),
      (([([-2, -1], [1, 2, 3], 1, -20)],), [6]), (([([3, 9], [], 6, 1), ([], [2], 3, 2)],), [0, 0]),
      (([([3], [3, 3, 9], 6, 12), ([1, 2], [4, 6, 8], 5, 6)],), [3, 1]),
      (([([7], [8], 3, -1), ([7], [8], 3, -3)],), [0, 1])]),
    ("residue", "paraphrase", total_hits_for_modular_batches,
     'Each batch is (positive period, signed marker, first list, second list). A hit consists of one index from either list whose two values add to marker modulo period, with one index in each list. Count hits only within the same batch and return the grand total.',
     [(([(6, 11, [2, 8], [3, 9]), (5, 0, [0], [5, 10])],), 6), (([(1, 99, [-1, -1], [2, 4, 6])],), 6),
      (([(7, -2, [], [4]), (4, -9, [3, 8], [-4, 1])],), 1), (([(10, 5, [12, 2, 2], [3, 13, 7])],), 6),
      (([(2, 1, [0, 2], [0, 2]), (2, 2, [1, 1], [1, 1])],), 4), (([],), 0)]),
    ("residue", "paraphrase", count_modular_stamp_matches,
     'The tuple window gives (positive period, signed reference value). Pick a stamp from each list by its index. An arrangement qualifies if subtracting the reference from the sum of the stamps gives a multiple of the period. Return the number of qualifying arrangements. Stamp values may be signed.',
     [(([2, 2, -4], [1, 1, 7], (6, -3)), 9), (([-10, 4], [1, 2, 3], (7, 11)), 0), (([1, 3], [2, 4], (1, -4)), 4),
      (([8], [], (5, 3)), 0), (([30, 40, 50], [7, 9], (10, -1)), 3), (([1, -1, 0], [4, 4], (5, 3)), 2)]),
    ("residue", "paraphrase", matching_slot_counts_per_lane,
     'For each lane in lanes, choose one indexed integer from that lane and one from the shared list. Count choices for which the two entries sum to marker modulo positive period. Return one count per lane. Lists can contain signed values and duplicates.',
     [(([[2, 7], [], [-2, 3]], [1, 6, 6], 3, 5), [6, 0, 0]), (([[-3], [3, 3]], [4, -2], -5, 6), [2, 4]),
      (([[1, 2, 3], [4]], [9, 9], 18, 1), [6, 2]), (([], [-1, 5], 3, 2), []), (([[4, 8], []], [], 0, 4), [0, 0]),
      (([[5, 10], [1, 1], [0]], [-1, 4, 1], -1, 5), [4, 0, 2])]),
    ("residue", "substantive", weighted_cross_residue_total,
     'Both inputs are lists of (signed value, quantity) records. A record denotes quantity distinct copies of its value, where quantity is a nonnegative integer. Choose one copy from each input, and count choices whose values add to marker modulo positive period. Include overlapping records as additional copies.',
     [(([(2, 3), (7, 1)], [(1, 2), (6, 4)], 5, 3), 24), (([(0, 0), (4, 2)], [(-5, 7), (0, 3)], 4, -1), 14),
      (([(1, 2), (1, 4)], [(2, 2), (2, 1)], 3, 0), 18), (([(4, 9)], [], 2, 1), 0),
      (([(4, 2), (-3, 1)], [(8, 2), (3, 1)], 7, -3), 0), (([(-2, 2), (9, 4)], [(0, 3), (99, 9)], 1, 42), 72)]),
    ("residue", "substantive", modular_slice_match_count,
     'Count nonempty contiguous slices of values whose sum is congruent to marker modulo positive period. Slices with different endpoints count separately even if their contents match. Values and marker can be signed.',
     [(([1, 2, 3], 3, 0), 3), (([-1, 2, -1, 4], 4, -4), 3), (([0, 0, 0], 5, 0), 6), (([8, -1, 8], 7, -6), 3),
      (([], 3, -4), 0), (([2, 5, 8], 1, 17), 6)]),
    ("residue", "substantive", first_modular_partner_indices,
     "For each entry in first, return the lowest zero-based position in second whose value added to the entry is congruent to marker modulo positive period. Return -1 for an entry with no partner. The result follows first's order and includes repeated entries.",
     [(([2, 2, 3, 8], [5, 1, 6], 5, 3), [1, 1, 0, 0]), (([-3, 3, 2], [2, 8, -4, 1], 6, -1), [0, 0, -1]),
      (([2, 12, -2], [6, 3], 1, 8), [0, 0, 0]), (([], [2, 3], 4, 1), []), (([0, 1], [], 3, 4), [-1, -1]),
      (([0, 4, 6], [-7, 1, 7, 1], 4, 3), [2, 2, 0])]),
    ("residue", "substantive", count_accepted_modular_cross_matches,
     'Choose one indexed value from first and one from second. Count a choice once if its sum is congruent to at least one value in markers modulo the positive period. Markers may contain duplicates or distinct integers representing the same residue. Input values can be signed.',
     [(([2, 3], [0, 1, 1], 4, [2, 6, -2]), 1), (([-3, 2], [0, 1, 2], 5, [1, 3]), 2), (([1, 2], [3, 4], 1, []), 0),
      (([], [1], 3, [0, 1, 2]), 0), (([0, 2, 4], [1, 3], 2, [1, 3, 5]), 6), (([1, 1, 4], [-8, 5], 3, [-1, 0]), 6)]),
    ("residue", "substantive", three_list_residue_total,
     'Choose one index from each of the three lists. Count triples whose three values sum to marker modulo positive period. Inputs and marker can be signed. Repeated values at different positions are different choices.',
     [(([1, 1], [3, 4], [1, 5], 4, 1), 4), (([-4, 7], [-2], [2, -3, 4], 5, -4), 2), (([1], [2], [], 1, 0), 0),
      (([5, 5], [-3, 5], [0, 2], 1, -99), 8), (([1, 3], [2, 4], [3, 5], 2, 0), 8),
      (([8, 10], [2, 12], [1, 3], 6, 5), 3)]),
    ("residue", "substantive", distinct_value_modular_pair_count,
     'Choose one distinct integer value from each input. Duplicated copies of the same value within one list count as one choice, but two different values with the same residue remain distinct. Return the number of value pairs whose sum is congruent to marker modulo positive period.',
     [(([1, 1, 5], [3, 3, 7], 4, 0), 4), (([-8, -8, 1], [-3, 2, -3], 5, -1), 2),
      (([1, 1, 2], [9, 9, 8], 1, 77), 4), (([], [2, 1], 4, -1), 0), (([0, 6, 0], [-1, 0, 5], 6, 5), 4),
      (([2, 2, 7], [4, 4, 9], 5, 0), 0)]),
)


SUPPORT = _cases("support", _SUPPORT)
HOLDOUT = _cases("holdout", _HOLDOUT)
ADAPT = SUPPORT
CHECK = HOLDOUT

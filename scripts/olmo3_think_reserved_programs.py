"""Independent authored function tasks reserved for closed-code teacher comparison."""

from inspect import getsource, signature


def interleaved_ranks(players):
    order = sorted(range(len(players)), key=lambda i: (-players[i], i))
    ranks = [0] * len(players)
    for j, index in enumerate(order, start=1):
        if j == 1 or players[index] != players[order[j - 2]]:
            current = j
        ranks[index] = current
    return ranks


def move_eligible_blocks(tape, cut):
    prefix, suffix = [], []
    for marker in tape:
        if marker < cut:
            prefix.append(marker)
        else:
            suffix.append(marker)
    return suffix + prefix


def filtered_grid_exits(grid, column):
    answer = []
    for i, row in enumerate(grid):
        if len(row) > column:
            answer.append(row[column])
        elif row:
            answer.append(row[0])
    return answer


def sidecar_balances(deposits, fees, lower):
    balance = 0
    skipped = 0
    for deposit, fee in zip(deposits, fees):
        balance += deposit
        if balance - fee >= lower:
            balance -= fee
        else:
            skipped += 1
    return balance, skipped


def matching_message_intervals(starts, ends, cut):
    active = sum(start <= cut < end for start, end in zip(starts, ends))
    future = sum(start > cut for start in starts)
    return active, future


def corner_tile_frequencies(matrix):
    seen = {}
    for row in matrix:
        if not row:
            continue
        selected = row[:1] if len(row) == 1 else [row[0], row[-1]]
        for cell in selected:
            seen[cell] = seen.get(cell, 0) + 1
    return max(seen.values(), default=0)


def bounded_container_stacks(loads, capacities):
    total = [0] * len(capacities)
    skipped = 0
    for load in loads:
        slot = next((i for i, size in enumerate(capacities) if total[i] + load <= size), None)
        if slot is None:
            skipped += 1
        else:
            total[slot] += load
    return total, skipped


def sales_fixture_intersects(left, right):
    values = set(right)
    answer = []
    for value in left:
        if value in values:
            answer.append(value)
            values.remove(value)
    return answer


def remove_tail_duties(days, removed):
    remaining = list(days)
    for request in removed:
        for i in range(len(remaining) - 1, -1, -1):
            if remaining[i] == request:
                remaining.pop(i)
                break
    return remaining


def neighboring_measurements(cells_):
    return [(left + right) / 2 for left, right in zip(cells_, cells_[1:])]


def reversed_station_segments(stations, markers):
    begin = 0
    answer = []
    for end in markers:
        answer.extend(reversed(stations[begin:end]))
        begin = end
    return answer + stations[begin:]


def tally_unfinished_cycles(jobs, interval):
    complete = 0
    for value in jobs:
        complete += value // interval
    return complete, sum(value % interval != 0 for value in jobs)


def earliest_minor_consensus(labels, minimum):
    votes = {}
    for label in labels:
        votes[label] = votes.get(label, 0) + 1
        if votes[label] >= minimum:
            return label
    return None


def distinct_columns_weight(ragged):
    columns = max((len(r) for r in ragged), default=0)
    return sum(len({row[i] for row in ragged if len(row) > i}) for i in range(columns))


def retain_in_range_starts(heights, low, high):
    in_range = False
    total = []
    for i, item in enumerate(heights):
        selected = low <= item <= high
        if selected and not in_range:
            total.append(i)
        in_range = selected
    return total


def lowest_final_running_bin(values, counts):
    bins = [0] * counts
    for i, value in enumerate(values):
        bins[i % counts] += value
    return min(range(counts), key=lambda i: (bins[i], i))


def trim_display_units(words, width):
    kept = []
    for word in words:
        if len(word) > width:
            kept.append(word[:width])
        else:
            kept.append('_' * (width - len(word)) + word)
    return kept


def fold_panel_edges(rows, right_first):
    answer = []
    for row in rows:
        if not row:
            answer.append([])
            continue
        indexes = (list(range(len(row) - 1, -1, -1)) if right_first else list(range(len(row))))
        answer.append([row[indexes[0]]] if len(row) == 1 else [row[indexes[0]], row[indexes[-1]]])
        right_first = not right_first
    return answer


def monotone_affine_turns(values):
    old = None
    changes = 0
    for a, b in zip(values, values[1:]):
        if a == b:
            continue
        direction = a < b
        if old is not None and old != direction:
            changes += 1
        old = direction
    return changes


def sum_blinking_panels(values, offsets):
    hit = set()
    for i in offsets:
        if 0 <= i < len(values):
            if i in hit:
                hit.remove(i)
            else:
                hit.add(i)
    return sum(values[i] for i in hit)


def minimal_equal_group_budget(weights):
    running = 0
    total = sum(weights)
    for i, value in enumerate(weights, start=1):
        running += value
        if i < len(weights) and running * 2 == total:
            return i
    return -1


def edit_branch_budgets(edges, caps):
    spent = {}
    answer = []
    for key, units in edges:
        current = spent.get(key, 0)
        if current + units <= caps.get(key, 0):
            spent[key] = current + units
            answer.append(True)
        else:
            answer.append(False)
    return answer


def suffix_winner_letters(words):
    seen = set()
    result = []
    for word in reversed(words):
        last = word[-1:]
        if last and last not in seen:
            result.append(word)
            seen.add(last)
    return result[::-1]


def maximum_lower_window_tie(weights, width):
    if len(weights) < width:
        return -1
    return max(range(len(weights) - width + 1), key=lambda i: (sum(weights[i:i + width]), -i))


def longest_intrusive_gap(valued, reserved):
    lookup = set(reserved)
    group = largest = 0
    for k in valued:
        group = 0 if k in lookup else group + 1
        largest = max(largest, group)
    return largest


def count_coincident_digits(left, right):
    digits_a = set(str(abs(left)))
    digits_b = set(str(abs(right)))
    return len(digits_a & digits_b)


def clip_minimal_symmetric_span(blocks):
    best = 0
    for i, value in enumerate(blocks):
        for j in range(i + 1, len(blocks)):
            if value == blocks[j]:
                best = max(best, j - i + 1)
    return best


def boundary_trail_visits(increments, lo, hi):
    current = 0
    visits = []
    for offset, step in enumerate(increments, start=1):
        current += step
        if current == lo or current == hi:
            visits.append(offset)
    return visits


def clear_overfull_rows(rows, limit):
    return [row[:limit] if len(row) > limit else row[:] for row in rows]


def isolated_gap_bridges(ticket, window):
    ans = []
    for coordinate in ticket:
        if coordinate >= window[0] and coordinate <= window[1]:
            ans.append(coordinate)
    return ans[::-1]


def cluster_overlap_weights(pairs, names):
    selection = set(names)
    return sum(amount for label, amount in pairs if label in selection)


def unfilled_north_cells(stacks, quota):
    return sum(quota - len(row) for row in stacks if len(row) < quota)


BANK = (
    (interleaved_ranks, "Assign each score its competition rank in descending score order. Rank is one plus how many entries are strictly higher, so equal scores tie and can leave gaps in the rank numbers. Report ranks in the original input order.",
     [([9, 5, 9, 7],), ([],), ([2, 2, 2],), ([-1, -9],), ([0, 4, 0, 6, 6],), ([3],)]),
    (move_eligible_blocks, "Stably partition a series of markers at a cutoff. All markers at or above the cutoff go first, and all lower markers follow. Keep original relative order within each side, even when a number repeats.",
     [([5, 1, 3, 2, 5], 3), ([], 0), ([-1, 0, 2, -1], 0), ([1], 1), ([3, 2, 1], 9), ([3, 2, 1], -2)]),
    (filtered_grid_exits, "Read one measurement from each nonempty row of a ragged grid. Use the zero-based column when the row reaches it, or the row's first value otherwise. Completely empty rows contribute no output. Return the measurements in row order.",
     [([[1, 2], [], [3], [4, 5, 6]], 1), ([], 0), ([[], []], 3), ([[5], [6, 7]], 9), ([[1, 2], [3, 4]], 0), ([[0, -1], [9]], 1)]),
    (sidecar_balances, "Pairs of nonnegative deposits and fees arrive in the given order. Start with balance zero, add each deposit, and deduct that fee only if the resulting balance would be at least lower. Return the final balance and the number of fees skipped as a tuple.",
     [([5, 3], [4, 4], 2), ([], [], 0), ([0, 0], [0, 1], 0), ([10], [5], 5), ([1, 1], [0, 0], 5), ([3, 3, 3], [2, 9, 2], 1)]),
    (matching_message_intervals, "Each paired start and end describes a message active from its start through just before its end. Given a time cut, return a tuple containing the number of active messages and the number that have not yet started. Empty intervals may occur.",
     [([1, 4, 6], [4, 6, 9], 4), ([], [], 0), ([3, 3], [3, 7], 3), ([-3, 10], [2, 20], 7), ([1], [2], 0), ([1, 2], [4, 5], 8)]),
    (corner_tile_frequencies, "Take the first and last cell of every nonempty row, taking the single cell only once when the row has length one. Return the largest repetition count among the collected values, or zero if nothing was collected.",
     [([[1, 7, 2], [2], [], [9, 2]],), ([],), ([[5], [5]],), ([[1, 2, 1]],), ([[1, 2], [3, 4]],), ([[], []],)]),
    (bounded_container_stacks, "Place each load into the first container with enough capacity left, skipping loads that fit nowhere. Do not move earlier loads. Return a tuple of used capacities in input order and the number of skipped loads.",
     [([4, 2, 1, 7], [5, 3]), ([], [4, 8]), ([1, 2], []), ([5, 4], [4, 5]), ([0, 0], [0]), ([1, 1, 1], [1, 1])]),
    (sales_fixture_intersects, "Return the labels that appear in both input lists. Each label may be returned only once, and the order comes from first appearance in the left list. Inputs may repeat labels.",
     [([1, 2, 1, 3], [3, 1, 1]), ([], [1]), (['a', 'b'], ['b', 'a']), ([-1, 0], [5]), ([0, 0, 0], [0]), ([3, 2], [])]),
    (remove_tail_duties, "Copy the scheduled duties list. For each requested cancellation in its given order, remove only the last remaining occurrence of that duty. Ignore requests for duties not currently in the list. Return the list remaining.",
     [([1, 2, 1, 2], [1, 2]), ([], [0]), (['a', 'b', 'a'], ['a', 'a']), ([6, 6], [5]), ([9], [9, 9]), ([2, 1, 2, 1], [2])]),
    (neighboring_measurements, "Produce the arithmetic average of every adjacent pair of measurements, including pairs that share a measurement. Return the averages in order as numbers. A list with fewer than two entries produces an empty list.",
     [([1, 2, 4],), ([],), ([8],), ([-3, -2, 2],), ([0, 0],), ([99, 100, 99],)]),
    (reversed_station_segments, "Read a list of identifiers and a nondecreasing list of cut positions between zero and its length. Reverse each segment ending at a listed cut, where the first segment starts at zero and each later one starts at the previous cut. Keep the suffix after the last cut unchanged.",
     [([1, 2, 3, 4, 5], [2, 4]), ([], []), ([4, 3, 2], [0, 3, 3]), ([2, 0], []), (['a', 'b', 'c'], [1]), ([9, 8, 7, 6], [0, 2, 4])]),
    (tally_unfinished_cycles, "A series of independent jobs have nonnegative durations. Return the sum of the numbers of entire intervals encountered separately in each job, and the number of jobs which leave a nonzero remainder. Do not pool time left over across jobs.",
     [([10, 2, 5], 4), ([], 3), ([4, 4, 8], 4), ([0, 2, 0], 7), ([10], 1), ([2, 2, 2], 4)]),
    (earliest_minor_consensus, "Read labels in arrival order and return the first label to reach the specified positive occurrence count. Return None if no label reaches the count. Contributions from distinct labels are never pooled.",
     [(['b', 'a', 'a', 'b'], 2), ([], 2), ([1, 3, 3], 1), ([1, 1, 2, 2], 3), ([0, 0, 0], 3), (['x', 'y', 'x'], 2)]),
    (distinct_columns_weight, "For every column that appears in at least one row of a ragged integer table, count its distinct values. Missing cells do not count. Return the sum of the distinct counts for columns considered independently.",
     [([[4, 2], [4], [5, 2, 1]],), ([[], []],), ([],), ([[1], [2], [3]],), ([[0, 0], [0, 0]],), ([[1, 1], [], [1, 2, 3]],)]),
    (retain_in_range_starts, "Mark each measurement whose value is between low and high inclusive. Return the zero-based positions where a maximal consecutive stretch of marked measurements starts. The input may start or end inside a stretch.",
     [([2, 4, 6, 2, 2], 2, 4), ([], 0, 3), ([-2, -2, -1, -2], -2, -2), ([2], 0, 1), ([0, 1, 1], 0, 1), ([4, 4, 0, 4], 4, 4)]),
    (lowest_final_running_bin, "Begin with the positive number counts of bins holding zero. Distribute values in input order among bins cyclically starting at index zero. Return the smallest index among bins whose final sum is minimal, including bins that never receive a value.",
     [([2, 1, -4, 5], 2), ([], 4), ([1], 3), ([-1, -2], 3), ([8, 0, -8], 2), ([5, 5, 5], 1)]),
    (trim_display_units, "Convert each string to the desired nonnegative width. If it is too long keep its leading width characters. If it is too short prepend underscores until it has that width. Return the transformed strings in input order.",
     [(['ab', '', 'abcd'], 3), ([], 5), (['xyz'], 0), (['xx'], 2), (['_', 'a'], 2), (['long', 'z'], 1)]),
    (fold_panel_edges, "Reduce each row to its two edge values. Choose the right edge first if right_first is true, otherwise left first, and toggle that order after every nonempty row. A singleton contributes its value once and an empty row contributes an empty list without toggling.",
     [([[1, 2, 3], [], [4, 5]], True), ([], False), ([[9], [1, 3]], True), ([[], [1, 2]], False), ([[1, 2], [3, 4], [5, 6]], False), ([[0]], True)]),
    (monotone_affine_turns, "Follow differences between neighboring values, dropping differences of zero. Return how often the sign of the resulting difference sequence changes. A flat run does not reset the previous sign.",
     [([1, 2, 2, 1, 1, 3],), ([],), ([2, 2, 2],), ([9, 8, 7, 6],), ([3, 1, 2, 1],), ([0, 1],)]),
    (sum_blinking_panels, "All panels start unlit. Toggle the state of the zero-based panel position on each listed request. Ignore positions outside the input list. Return the sum of the values on panels that remain lit after all requests.",
     [([4, 5, 6], [1, 0, 1]), ([], [0]), ([3], [-1, 2]), ([-2, 3, -1], [0, 2]), ([1, 2], [1, 1, 1]), ([9], [])]),
    (minimal_equal_group_budget, "Find the shortest nonempty proper prefix whose sum equals the sum of the remaining values. Signed weights are allowed. Return its length or -1 if the list cannot be split at any interior position.",
     [([1, 2, 3],), ([],), ([0],), ([0, 0, 0],), ([-3, 5, 2],), ([4, 2, 1],)]),
    (edit_branch_budgets, "Process spending requests in order. Each request has a named account and a nonnegative cost. Apply it only if that account's accumulated accepted spending would not exceed its cap. Accounts absent from caps have cap zero. Return the acceptance Boolean for each request.",
     [([('a', 3), ('a', 3), ('b', 0)], {'a': 5}), ([], {}), ([('x', 1)], {}), ([('x', 0)], {}), ([('b', 3), ('a', 4), ('b', 2)], {'a': 4, 'b': 4}), ([('x', 2), ('x', 2)], {'x': 4})]),
    (suffix_winner_letters, "For each possible final character, keep only the last input word that ends in that character. Ignore empty words entirely. Return the retained words in their original relative order.",
     [(['cat', 'fat', 'dog', 'rat'],), ([],), (['', ''],), (['X', 'x'],), (['an', 'am', 'pm', 'in'],), (['a', '', 'ba', 'b'],)]),
    (maximum_lower_window_tie, "Among all consecutive windows of positive length width, return the smallest zero-based start index of a window with maximal sum. Return -1 if the list is shorter than width. Weights can be negative.",
     [([3, 1, 3], 2), ([], 1), ([-5, -2, -4], 1), ([2, 2, 2], 2), ([4, 1], 4), ([1, 4, 4, 1], 2)]),
    (longest_intrusive_gap, "Treat the reserved values as separators in the valued sequence. What is the length of the longest consecutive segment with no reserved value? The answer is zero if the input is empty or every value is reserved.",
     [([1, 2, 9, 1, 4, 5], [9]), ([], [1]), ([2, 2], [2]), ([1, 2, 3], []), ([9, 1, 9, 1], [9, 8]), ([-1, 0, -1], [0])]),
    (count_coincident_digits, "Ignore the signs of two integers and identify which decimal digits appear anywhere in each. Return how many different digits occur in both, counting each digit once. The number zero contributes its zero digit.",
     [(1120, -20), (0, 0), (13, 24), (-777, 7), (9087, 7089), (1, 0)]),
    (clip_minimal_symmetric_span, "Return the maximum length of a consecutive span with equal first and last values at distinct positions. Count both endpoints in its length. If there are no equal values at different indices, return zero.",
     [([2, 1, 2, 1, 2],), ([],), ([0],), ([7, 7],), ([5, 6, 7],), ([-1, -1, 2, 2],)]),
    (boundary_trail_visits, "Begin at position zero and apply the signed increments in order. List the one-based times after applying an increment when the position is exactly either named boundary. Do not include the starting time, and include repeated visits.",
     [([2, -2, 2, 2], 0, 2), ([], 0, 0), ([-1, -1, 4], -2, 2), ([0, 0], 0, 0), ([8], 7, 9), ([2, 2, -2], 2, 2)]),
    (clear_overfull_rows, "Take the first limit entries of every row in the ragged array. A row shorter than limit retains every entry, and the output retains all the original rows and their order. The limit is nonnegative.",
     [([[1, 2, 3], [4], []], 2), ([], 5), ([[9], []], 0), ([[3, 4]], 3), ([[0]], 1), ([[], [1, 2]], 1)]),
    (isolated_gap_bridges, "Keep only the coordinate values that fall inside the closed two-endpoint window. Return the kept entries in the reverse of their input order. An identical coordinate may be kept more than once.",
     [([3, 1, 4, 2, 3], [2, 3]), ([], [0, 2]), ([7, 6, 5], [7, 7]), ([-3, -2, -1, 0], [-2, 0]), ([5], [1, 2]), ([1, 1, 2], [1, 1])]),
    (cluster_overlap_weights, "From a stream of label and signed amount pairs, sum the amounts only at positions whose label belongs to a provided list of accepted names. Repetitions in the accepted list do not multiply a position's contribution.",
     [([('a', 4), ('b', 9), ('a', -1)], ['a', 'a']), ([], ['x']), ([('a', 2)], []), ([(0, 4), (1, 5)], [0, 1]), ([('q', -4)], ['q']), ([('a', 9)], ['b'])]),
    (unfilled_north_cells, "Every stack is represented by a list of the items it already holds. Sum the number of additional pieces each stack would require to reach quota items. Stacks already at or over quota require zero pieces, and no pieces are transferred between stacks.",
     [([[1], [2, 3, 4], []], 2), ([], 3), ([[], []], 0), ([[1, 2]], 1), ([[], [0]], 3), ([[1], [2, 3]], 2)]),
)


def cases():
    for reference, question, arguments in BANK:
        name = reference.__name__
        yield {"id": "reserved-closed-author-" + name, "question": question,
               "heading": f"def {name}{signature(reference)}:", "function": name, "reference": getsource(reference),
               "tests": [f"assert {name}({', '.join(map(repr, args))}) == {reference(*args)!r}" for args in arguments]}

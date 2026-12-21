"""Closed Python program fixtures for reciprocal teacher-to-student transfer."""

from inspect import getsource, signature


def _cases(split, domain, specs):
    cases = []
    for function, question, examples in specs:
        name = function.__name__
        tests = [
            f"assert {name}({', '.join(map(repr, args))}) == {expected!r}"
            for args, expected in examples
        ]
        cases.append({
            "id": f"reciprocal-{split}-{name}",
            "domain": domain,
            "question": question,
            "function": name,
            "heading": f"def {name}{signature(function)}:",
            "reference": getsource(function),
            "tests": tests,
        })
    return tuple(cases)


def centered_meter_reading(ticks, period):
    quotient, remainder = divmod(ticks, period)
    if 2 * remainder >= period:
        return quotient + 1, remainder - period
    return quotient, remainder


def reinterpret_scale_digits(value, source_base, target_base):
    answer = 0
    place = 1
    while value:
        value, digit = divmod(value, source_base)
        if digit >= target_base:
            return None
        answer += digit * place
        place *= target_base
    return answer


def first_calendar_alignment(start_a, step_a, start_b, step_b, last):
    for date in range(max(start_a, start_b), last + 1):
        if (date - start_a) % step_a == 0 and (date - start_b) % step_b == 0:
            return date
    return None


def format_truncated_quotient(numerator, denominator, places):
    scaled = abs(numerator) * 10**places // abs(denominator)
    sign = '-' if scaled and (numerator < 0) != (denominator < 0) else ''
    if places == 0:
        return sign + str(scaled)
    digits = str(scaled).zfill(places + 1)
    return sign + digits[:-places] + '.' + digits[-places:]


def consecutive_ratio_breaks(fractions):
    return [i for i in range(1, len(fractions))
            if fractions[i - 1][0] * fractions[i][1] != fractions[i][0] * fractions[i - 1][1]]


def latest_ticket_revision(revisions):
    current = {}
    for ticket, minute, label in revisions:
        if ticket not in current or minute >= current[ticket][0]:
            current[ticket] = minute, label
    return sorted((ticket, label) for ticket, (_, label) in current.items() if label is not None)


def record_repeated_discounts(start, claims):
    used = set()
    applied = []
    for code, cost in claims:
        if code not in used and cost <= start:
            used.add(code)
            start -= cost
            applied.append(code)
    return start, applied


def audit_slot_bookmarks(commands, limit):
    slots = []
    evictions = []
    for page in commands:
        if page in slots or not limit:
            continue
        if len(slots) == limit:
            evictions.append(slots.pop(0))
        slots.append(page)
    return evictions, slots


def ordered_audit_response_pairs(events):
    from collections import defaultdict, deque

    pending = defaultdict(deque)
    matches = []
    for index, (kind, key) in enumerate(events):
        if kind == 'open':
            pending[key].append(index)
        elif pending[key]:
            matches.append((pending[key].popleft(), index))
    return matches


def apply_revision_register(initial, events):
    committed = dict(initial)
    pending = {}
    for event, key, value in events:
        if event == 'stage':
            pending[key] = value
        elif event == 'commit' and key in pending:
            committed[key] = pending.pop(key)
        elif event == 'cancel':
            pending.pop(key, None)
    return sorted(committed.items())


_ARITHMETIC_FIRST = (
    (centered_meter_reading,
     "Return (q, r) for signed ticks and positive period such that ticks equals q times period plus r and -period/2 <= r < period/2. Both results are integers. In a halfway tie the remainder is negative.",
     [((8, 5), (2, -2)), ((-8, 5), (-2, 2)), ((6, 4), (2, -2)), ((-6, 4), (-1, -2)),
      ((12, 1), (12, 0)), ((0, 7), (0, 0))]),
    (reinterpret_scale_digits,
     "Write the nonnegative integer value in source_base, then interpret the same digits in target_base and return the resulting integer. Both bases are at least two. Return None if a digit is too large for the target base. Treat zero as one zero digit.",
     [((13, 2, 3), 37), ((0, 3, 2), 0), ((18, 10, 8), None),
      ((23, 6, 10), 35), ((14, 3, 2), None), ((9, 10, 12), 9)]),
    (first_calendar_alignment,
     "Two calendars mark dates starting at start_a and start_b respectively, including their starts, and then every positive step_a or step_b dates. Return their first shared date at or before last, or None. Dates may be negative.",
     [((1, 4, 5, 6, 18), 5), ((1, 4, 2, 6, 99), None), ((-10, 6, -7, 3, 0), -4),
      ((15, 4, 3, 4, 12), None), ((2, 4, 4, 6, 10), 10), ((2, 4, 4, 6, 9), None)]),
    (format_truncated_quotient,
     "Render numerator / denominator as a decimal string with exactly places digits after the decimal point. Truncate toward zero without rounding and without using float arithmetic. With zero places omit the decimal point. Never write a minus sign when the truncated value is zero. The denominator is nonzero and places is nonnegative.",
     [((1, 3, 4), '0.3333'), ((-2, 3, 0), '0'), ((1, -20, 1), '0.0'),
      ((-7, -2, 3), '3.500'), ((10**19 + 1, 3, 2), '3333333333333333333.66'),
      ((0, -1, 2), '0.00')]),
    (consecutive_ratio_breaks,
     "Each pair in fractions is (integer numerator, nonzero integer denominator). Return the increasing list of zero-based indices i > 0 where the exact mathematical value at i differs from the value at i-1. Denominators may be negative.",
     [(([],), []), (([(2, 4)],), []), (([(1, 2), (-2, -4), (3, 5), (6, 10)],), [2]),
      (([(0, -2), (0, 4), (1, -5), (-4, 20)],), [2]),
      (([(2**54, 1), (2**54 + 1, 1)],), [1]), (([(1, 2), (1, -2), (1, 3)],), [1, 2])]),
)


_RECORDS_FIRST = (
    (latest_ticket_revision,
     "For each (ticket, minute, label) revision, the largest minute for a ticket wins. On an equal minute, use the revision later in the input. A winning label of None deletes the ticket. Return the sorted list of (ticket, label) for the tickets that remain; ticket and non-None label are strings.",
     [(([],), []), (([('x', 5, 'a'), ('x', 4, 'b')],), [('x', 'a')]),
      (([('x', 2, 'a'), ('x', 2, None), ('x', 1, 'b')],), []),
      (([('z', 3, None), ('a', 0, 'v'), ('z', 4, 'u')],), [('a', 'v'), ('z', 'u')]),
      (([('q', -2, 'v'), ('q', -2, '')],), [('q', '')]),
      (([('q', 2, None), ('q', 1, 'v'), ('a', -2, 'r')],), [('a', 'r')])]),
    (record_repeated_discounts,
     "Process (code, cost) claims with an initial nonnegative balance start. Apply a claim if the code has never been applied and the nonnegative cost is no more than the remaining balance. A rejected claim does not consume its code. Return (remaining balance, applied codes in order).",
     [((8, [('a', 9), ('a', 5), ('b', 3), ('a', 0)]), (0, ['a', 'b'])),
      ((0, [('z', 0), ('z', 0), ('y', 1)]), (0, ['z'])),
      ((3, [('a', 5), ('b', 4)]), (3, [])), ((7, []), (7, [])),
      ((4, [('a', 1), ('b', 2), ('a', 1), ('c', 1)]), (0, ['a', 'b', 'c'])),
      ((3, [('a', 5), ('a', 3), ('b', 0)]), (0, ['a', 'b']))]),
    (audit_slot_bookmarks,
     "Start with an empty bookmark holder of capacity limit. Visit the page names in commands. A page already stored leaves the holder unchanged, including its insertion order. Otherwise insert it if capacity is positive, evicting the oldest stored page if full. Return (evicted pages in order, pages still held from oldest to newest).",
     [(([], 2), ([], [])), ((['a', 'b', 'a', 'c'], 2), (['a'], ['b', 'c'])),
      ((['a', 'b', 'a'], 1), (['a', 'b'], ['a'])), ((['a'], 0), ([], [])),
      ((['a', 'a', 'b'], 3), ([], ['a', 'b'])), ((['a', 'b', 'c', 'a'], 2), (['a', 'b'], ['c', 'a']))]),
    (ordered_audit_response_pairs,
     "Events are (kind, key), with kind equal to 'open' or 'close'. A close for a key matches the oldest unmatched open for that same key, if any. Each open is used once. Return the (open index, close index) pairs in close-event order, using zero-based indices.",
     [(([],), []), (([('close', 'a'), ('open', 'a'), ('close', 'a')],), [(1, 2)]),
      (([('open', 'a'), ('open', 'a'), ('close', 'a'), ('close', 'a')],), [(0, 2), (1, 3)]),
      (([('open', 'a'), ('open', 'b'), ('close', 'b'), ('close', 'a')],), [(1, 2), (0, 3)]),
      (([('open', 'a'), ('close', 'b')],), []),
      (([('open', 'a'), ('close', 'a'), ('close', 'a'), ('open', 'a'), ('close', 'a')],), [(0, 1), (3, 4)])]),
    (apply_revision_register,
     "Start with a copy of the dictionary initial. Each (event, key, value) is a stage, commit, or cancel. Stage stores a pending value for its key, replacing any prior pending value. Commit applies and removes a pending value if there is one. Cancel removes only a pending value. Values carried by commit and cancel are ignored. Return the committed (key, value) pairs sorted by string key.",
     [(({'b': 2, 'a': 1}, []), [('a', 1), ('b', 2)]),
      (({}, [('stage', 'b', 0), ('commit', 'b', 7)]), [('b', 0)]),
      (({'a': 1}, [('stage', 'a', 4), ('cancel', 'a', 0), ('commit', 'a', 0)]), [('a', 1)]),
      (({}, [('stage', 'a', 2), ('stage', 'a', 3), ('commit', 'a', 0)]), [('a', 3)]),
      (({}, [('stage', 'z', 7), ('commit', 'a', 0), ('cancel', 'z', 0)]), []),
      (({}, [('stage', 'z', 7), ('commit', 'z', 0), ('cancel', 'z', 0), ('stage', 'z', 8)]), [('z', 7)])]),
)


def signed_decimal_place_tally(values, place):
    scale = 10**place
    return sum((-1 if value < 0 else 1) * (abs(value) // scale % 10) for value in values)


def repeated_carry_count(left, right, base):
    carries = carry = 0
    while left or right:
        left, a = divmod(left, base)
        right, b = divmod(right, base)
        carry = int(a + b + carry >= base)
        carries += carry
    return carries


def reserve_equal_share(total, groups, reserve):
    available = max(0, total - reserve)
    share = available // groups
    return share, total - share * groups


def primitive_hill_directions(origin, targets):
    from math import gcd

    result = []
    for x, y in targets:
        dx, dy = x - origin[0], y - origin[1]
        unit = gcd(dx, dy)
        result.append((dx // unit, dy // unit) if unit else None)
    return result


def count_cross_residue_pairs(left, right, modulus, target):
    counts = {}
    for value in right:
        key = value % modulus
        counts[key] = counts.get(key, 0) + 1
    return sum(counts.get((target - value) % modulus, 0) for value in left)


def unfinished_manifest_stages(events):
    started = set()
    for manifest, stage, action in events:
        pair = manifest, stage
        if action == 'start':
            started.add(pair)
        else:
            started.discard(pair)
    return sorted(started)


def redirect_color_labels(events):
    palette = {}
    emitted = []
    for kind, name, value in events:
        if kind == 'map':
            palette[name] = value
        elif kind == 'unmap':
            palette.pop(name, None)
        else:
            emitted.append(palette.get(name, name))
    return emitted


def drain_label_buffers(events):
    buffers = {}
    drained = []
    for kind, label, value in events:
        if kind == 'add':
            buffers.setdefault(label, []).append(value)
        else:
            drained.append(tuple(buffers.pop(label, [])))
    return drained


def compare_and_patch_cells(cells, patches):
    current = cells[:]
    accepted = []
    for index, (cell, expected, proposed) in enumerate(patches):
        if current[cell] == expected:
            current[cell] = proposed
            accepted.append(index)
    return current, accepted


def latest_odd_reviewer(names):
    parity = {}
    for i, reviewer in enumerate(names):
        parity[reviewer] = (1 - parity.get(reviewer, (0, 0))[0], i)
    return max((i for active, i in parity.values() if active), default=None)


_ARITHMETIC_SECOND = (
    (signed_decimal_place_tally,
     "For each signed integer in values, take the decimal digit of its absolute value at zero-based place, where place zero is the units digit. Missing digits are zero. Add the digit for nonnegative values and subtract it for negative values. Return the signed total.",
     [(([124, -519, 7], 0), 2), (([124, -519, 7], 2), -4), (([100, -5, 81], 1), 8),
      (([], 0), 0), (([0], 12), 0), (([-91, -9], 0), -10)]),
    (repeated_carry_count,
     "Add the nonnegative integers left and right in the given integer base, at least two. Return the number of digit columns producing a carry to the next column. Include carries propagated from an earlier column, including a carry into a new most significant column.",
     [((99, 1, 10), 2), ((105, 202, 10), 0), ((7, 1, 2), 3),
      ((0, 0, 8), 0), ((63, 17, 8), 2), ((19, 12, 10), 1)]),
    (reserve_equal_share,
     "Distribute the same largest possible integer share from total items to each of groups groups after setting aside reserve items. If there are fewer than reserve items, distribute none. Return (share per group, total items not distributed), counting the reserve in the second value. All inputs are nonnegative integers and groups is positive.",
     [((17, 4, 3), (3, 5)), ((4, 2, 8), (0, 4)), ((16, 4, 0), (4, 0)),
      ((7, 9, 6), (0, 7)), ((6, 1, 6), (0, 6)), ((8, 1, 1), (7, 1))]),
    (primitive_hill_directions,
     "For each target point (x, y), return the shortest primitive signed integer direction from origin to that target. Divide the two signed coordinate differences by their positive greatest common divisor. For a coincident point return None. Preserve target order and return a list.",
     [(((1, 1), []), []), (((1, 1), [(5, -1), (1, 1), (1, -6)]), [(2, -1), None, (0, -1)]),
      (((0, 0), [(-9, 0), (-9, -9), (-2, 3)]), [(-1, 0), (-1, -1), (-2, 3)]),
      (((-3, -7), [(-3, 2)]), [(0, 1)]), (((7, 3), [(3, 5), (15, -1)]), [(-2, 1), (2, -1)]),
      (((2, 1), [(4, 1), (2, 2)]), [(1, 0), (0, 1)])]),
    (count_cross_residue_pairs,
     "Count the pairs of indices (i, j) from left and right for which left[i] + right[j] is congruent to target modulo positive modulus. The lists and target can contain signed integers. Repeated values at different indices count separately.",
     [(([-1, 2, 2], [4, 1, 0], 3, 0), 6), (([], [7], 4, 2), 0),
      (([5], [2, 2], 4, -1), 2), (([-3, 9], [-4, 7], 1, 20), 4),
      (([0, 4], [2, 6], 4, 0), 0), (([1, -1], [1, 2], 5, 0), 1)]),
)


_RECORDS_SECOND = (
    (unfinished_manifest_stages,
     "Events are (manifest, stage, action) with string fields and action 'start' or 'finish'. Track each manifest-stage pair independently. Start marks that pair active even if already active. Finish makes it inactive even if already inactive. Return the sorted list of active (manifest, stage) pairs.",
     [(([],), []), (([('m', 'init', 'finish')],), []),
      (([('m', 'init', 'start'), ('m', 'init', 'start'), ('m', 'init', 'finish')],), []),
      (([('z', 'p', 'start'), ('a', 'q', 'start'), ('a', 'p', 'start')],),
       [('a', 'p'), ('a', 'q'), ('z', 'p')]),
      (([('m', 'init', 'start'), ('k', 'init', 'finish'), ('m', 'end', 'start')],),
       [('m', 'end'), ('m', 'init')]),
      (([('m', 'p', 'start'), ('m', 'p', 'finish'), ('m', 'p', 'start')],), [('m', 'p')])]),
    (redirect_color_labels,
     "For each (kind, name, value) in events, 'map' makes name point to the color value, and 'unmap' removes any mapping for name. 'emit' appends the current color for name, or name itself if unmapped. Each emit applies at most one mapping, even if the resulting color is also a mapped name. Ignore value on unmap and emit. Return the emitted list.",
     [(([],), []),
      (([('map', 'a', 'b'), ('map', 'b', 'c'), ('emit', 'a', None), ('emit', 'b', None)],), ['b', 'c']),
      (([('emit', 'a', None), ('map', 'a', 'red'), ('emit', 'a', None)],), ['a', 'red']),
      (([('map', 'z', ''), ('emit', 'z', None)],), ['']),
      (([('unmap', 'a', None), ('emit', 'a', None)],), ['a']),
      (([('map', 'a', 'red'), ('unmap', 'a', None), ('emit', 'a', None)],), ['a'])]),
    (drain_label_buffers,
     "Events are (kind, label, value). For 'add', append value to the list held for label. For 'drain', output a tuple of all the values held for that label in insertion order, then clear only that label. Draining an empty or absent label outputs an empty tuple. Ignore value on drain. Return the list of output tuples.",
     [(([],), []), (([('drain', 'a', 1)],), [()]),
      (([('add', 'a', 3), ('add', 'b', 2), ('add', 'a', 5), ('drain', 'a', 9),
         ('drain', 'a', 0), ('drain', 'b', 0)],), [(3, 5), (), (2,)]),
      (([('add', 'a', None), ('drain', 'a', 0), ('add', 'a', 9), ('drain', 'a', 0)],), [(None,), (9,)]),
      (([('add', 'a', 3)],), []),
      (([('add', '', 0), ('drain', 'a', 0), ('drain', '', 0)],), [(), (0,)])]),
    (compare_and_patch_cells,
     "Treat cells as immutable input. For each (cell, expected, proposed) patch, replace the current value at the valid zero-based index cell only if it equals expected. Return (final list, accepted patch indices). A successful patch counts even if proposed and current values are equal.",
     [(([], []), ([], [])), (([1, 2], [(0, 7, 5)]), ([1, 2], [])),
      (([1, 2], [(0, 1, 3), (1, 2, 0), (0, 1, 8), (0, 3, 3)]), ([3, 0], [0, 1, 3])),
      ((['x'], [(0, 'x', None), (0, None, 'y')]), (['y'], [0, 1])),
      (([0], [(0, 0, 0)]), ([0], [0])), (([9, 9], [(1, 9, 8)]), ([9, 8], [0]))]),
    (latest_odd_reviewer,
     "Return the largest zero-based index occupied by any reviewer whose name occurs an odd number of times in the full list. Return None if every name occurs an even number of times.",
     [(([],), None), ((['a'],), 0), ((['a', 'b', 'b'],), 0),
      ((['a', 'b', 'c', 'b', 'a', 'd', 'd'],), 2),
      ((['a', 'a', 'a', 'b', 'a'],), 3), ((['', 'x', 'x', ''],), None)]),
)


def count_diagonal_band_cells(rows, columns, low, high):
    return sum(max(0, min(columns - 1, high - row) - max(0, low - row) + 1)
               for row in range(rows))


def signed_counter_increments(values, size):
    total = 0
    changes = []
    for value in values:
        prior_count = total // size
        total += value
        changes.append(total // size - prior_count)
    return changes


def narrow_factor_rectangles(area, max_gap):
    from math import isqrt

    return [(width, area // width) for width in range(1, isqrt(area) + 1)
            if area % width == 0 and area // width - width <= max_gap]


def first_square_progress_over(total, step):
    rounds = 0
    while rounds * (rounds + step) <= total:
        rounds += 1
    return rounds


def count_exclusive_calendar_days(last, a, b):
    from math import lcm

    return last // a + last // b - 2 * (last // lcm(a, b))


def distinct_integer_midpoints(pairs):
    return sorted({(left + right) // 2 for left, right in pairs if (left + right) % 2 == 0})


def capture_increment_snapshots(events):
    totals = {}
    snapshots = []
    for kind, label, change in events:
        if kind == 'add':
            totals[label] = totals.get(label, 0) + change
        elif kind == 'drop':
            totals.pop(label, None)
        else:
            snapshots.append(sorted(totals.items()))
    return snapshots


def notice_gate_receipts(events):
    live = False
    accepted = []
    for kind, value in events:
        if kind == 'on':
            live = True
        elif kind == 'off':
            live = False
        elif live:
            accepted.append(value)
    return accepted


def earliest_tray_load_indices(sizes, requests):
    remaining = sizes[:]
    assignment = []
    for request in requests:
        target = next((i for i, capacity in enumerate(remaining) if capacity >= request), None)
        if target is not None:
            remaining[target] -= request
        assignment.append(target)
    return assignment


def circular_desk_arrivals(size, preferred):
    occupied = set()
    assignments = []
    for start in preferred:
        for offset in range(size):
            desk = (start + offset) % size
            if desk not in occupied:
                occupied.add(desk)
                assignments.append(desk)
                break
        else:
            assignments.append(None)
    return assignments


def directed_folder_membership(events):
    folders = {}
    output = []
    for verb, folder, document in events:
        if verb == 'put':
            folders.setdefault(folder, set()).add(document)
        elif verb == 'remove':
            folders.get(folder, set()).discard(document)
        else:
            output.append(sorted(folders.get(folder, ())))
    return output


def replay_batch_label_moves(initial, events):
    rows = list(initial)
    for verb, first, second in events:
        if verb == 'rename':
            rows = [second if label == first else label for label in rows]
        elif verb == 'delete':
            rows = [label for label in rows if label != first]
        else:
            rows.append(first)
    return rows


_ARITHMETIC_CHECK = (
    (count_diagonal_band_cells,
     "In a grid of rows by columns, number both coordinates from zero. Return the number of cells (r, c) for which low <= r + c <= high. The grid dimensions are nonnegative and low and high are ordered signed integers.",
     [((3, 3, 2, 2), 3), ((2, 4, 1, 3), 6), ((0, 7, -2, 17), 0),
      ((1, 5, -2, 0), 1), ((1, 4, 4, 8), 0), ((3, 1, -3, 6), 3)]),
    (signed_counter_increments,
     "Start a running total at zero and apply each signed integer increment in values. After each increment, record the change in the floor of running total divided by positive integer size. Return those signed changes in order.",
     [(([], 4), []), (([3, 3, -7, 1], 5), [0, 1, -2, 1]), (([-1, 1], 6), [-1, 1]),
      (([14, -4], 4), [3, -1]), (([0, -2, 2, 1], 1), [0, -2, 2, 1]),
      (([4, 0, -4], 4), [1, 0, -1])]),
    (narrow_factor_rectangles,
     "List every pair (width, height) of positive integers such that width * height equals positive area, width is no larger than height, and height - width <= max_gap. Return pairs in increasing order of width.",
     [((36, 5), [(4, 9), (6, 6)]), ((9, 0), [(3, 3)]), ((12, 1), [(3, 4)]),
      ((7, 3), []), ((8, 7), [(1, 8), (2, 4)]), ((1, 0), [(1, 1)])]),
    (first_square_progress_over,
     "At nonnegative integer round n, a display reads n * (n + step). Given signed integer total and nonnegative integer step, return the first round whose reading is strictly greater than total. Round zero is allowed.",
     [((0, 0), 1), ((16, 0), 5), ((11, 2), 3), ((15, 2), 4),
      ((-3, 0), 0), ((100, 10), 7)]),
    (count_exclusive_calendar_days,
     "Days are the integers 1 through last inclusive. Return how many days are divisible by exactly one of positive integers a and b. last is a nonnegative integer.",
     [((10, 2, 3), 6), ((20, 4, 4), 0), ((12, 2, 4), 3),
      ((0, 3, 7), 0), ((7, 9, 10), 0), ((6, 1, 3), 4)]),
    (distinct_integer_midpoints,
     "Given integer endpoint pairs, return the sorted list of distinct mathematical midpoints that are integers. Omit half-integer midpoints, including negative half-integers. Each pair is used independently and its endpoints need not be ordered.",
     [(([],), []), (([(5, 3), (0, 8), (0, -2), (-4, -3)],), [-1, 4]),
      (([(1, 2), (-2, -1)],), []), (([(2, 2), (3, 1), (7, 3)],), [2, 5]),
      (([(-10, -8), (-2, -2), (4, 2)],), [-9, -2, 3]),
      (([(10**19 + 1, 10**19 + 1)],), [10**19 + 1])]),
)


_RECORDS_CHECK = (
    (capture_increment_snapshots,
     "Start with no labels. For (kind, label, change), 'add' adds the signed integer change to the label total, using zero when absent. Keep labels even when their totals are zero. 'drop' removes the label if present. 'snapshot' collects an independent list of (label, total) pairs sorted by label. Ignore unused fields. Return all snapshots in order.",
     [(([],), []), (([('snapshot', '', 0)],), [[]]),
      (([('add', 'z', 2), ('add', 'a', 0), ('snapshot', '', 0), ('add', 'z', -2), ('snapshot', '', 0)],),
       [[('a', 0), ('z', 2)], [('a', 0), ('z', 0)]]),
      (([('add', 'm', 9), ('drop', 'm', 0), ('add', 'm', 3), ('snapshot', '', 0)],), [[('m', 3)]]),
      (([('drop', 'x', 0), ('snapshot', '', 0)],), [[]]),
      (([('add', 'a', 4), ('snapshot', '', 0), ('drop', 'a', 0), ('snapshot', '', 0)],),
       [[('a', 4)], []])]),
    (notice_gate_receipts,
     "A gate starts off. Each event is (kind, value). 'on' sets the gate on and 'off' sets it off, ignoring their values. Append the value of a 'notice' only if the gate is on at that event. Return the collected list in input order.",
     [(([],), []), (([('notice', 9), ('on', None), ('notice', 2), ('off', None), ('notice', 3)],), [2]),
      (([('on', 1), ('on', 1), ('notice', 7)],), [7]),
      (([('off', 3), ('off', 4), ('notice', 6)],), []),
      (([('on', 0), ('notice', ''), ('notice', None)],), ['', None]),
      (([('on', 1), ('notice', 'a'), ('off', 4), ('on', 7), ('notice', 'b')],), ['a', 'b'])]),
    (earliest_tray_load_indices,
     "Trays begin with nonnegative remaining capacities given by sizes. For each nonnegative request, assign it to the smallest-index tray with sufficient remaining capacity and subtract the request there. Requests cannot be split. Return the assigned zero-based tray index or None for every request. Keep the input sizes unchanged.",
     [(([], [0, 1]), [None, None]), (([5, 5], [3, 3, 2, 2, 1]), [0, 1, 0, 1, None]),
      (([0, 2], [0, 2, 0, 1]), [0, 1, 0, None]), (([10, 3], [11, 10, 2, 2]), [None, 0, 1, None]),
      (([7, 3], []), []), (([1, 5, 5], [4, 2, 1]), [1, 2, 0])]),
    (circular_desk_arrivals,
     "A room has size desks numbered 0 through size-1, initially unoccupied. Each arrival tries its preferred desk, then successive increasing desk indices wrapping to zero until it finds an empty desk, which it occupies permanently. Return the assigned desk index or None for each arrival. For size zero every arrival has no assignment.",
     [((0, [0, 0]), [None, None]), ((4, [3, 3, 0, 3, 1]), [3, 0, 1, 2, None]),
      ((3, [1, 1, 1]), [1, 2, 0]), ((2, [1, 0, 1]), [1, 0, None]),
      ((5, []), []), ((3, [0, 2, 2, 0]), [0, 2, 1, None])]),
    (directed_folder_membership,
     "Track memberships independently for each folder. Events are (verb, folder, document) with 'put' adding a document, 'remove' discarding it if present, and 'list' returning a sorted list of the folder's current distinct documents. A document may belong to multiple folders. Ignore document on 'list'. Return the list of results for 'list' events.",
     [(([],), []), (([('list', 'f', None)],), [[]]),
      (([('put', 'f', 'b'), ('put', 'f', 'b'), ('put', 'f', 'a'), ('list', 'f', None)],), [['a', 'b']]),
      (([('put', 'i', 'a'), ('put', 'j', 'a'), ('remove', 'i', 'a'),
         ('list', 'i', None), ('list', 'j', None)],), [[], ['a']]),
      (([('remove', 'f', 'a'), ('put', 'f', 'a'), ('list', 'f', None)],), [['a']]),
      (([('put', 'f', 'a'), ('list', 'f', None), ('remove', 'f', 'a'), ('list', 'f', None)],), [['a'], []])]),
    (replay_batch_label_moves,
     "Start with a copy of the initial list of labels. For (verb, first, second), 'rename' replaces every occurrence of first with second, 'delete' removes every occurrence of first, and 'append' adds first at the end. Ignore second for delete and append. Preserve order and duplicates unless removed. Return the final list.",
     [(([], []), []), ((['a', 'b', 'a'], [('rename', 'a', 'b')]), ['b', 'b', 'b']),
      ((['z', 'a'], [('append', 'z', None), ('delete', 'z', None)]), ['a']),
      ((['a'], [('rename', 'a', 'b'), ('rename', 'b', 'c'), ('append', 'a', None)]), ['c', 'a']),
      ((['a', 'b', 'a'], [('delete', 'b', None), ('rename', 'a', ''), ('delete', 'c', None)]), ['', '']),
      ((['x'], [('delete', 'x', None), ('append', 'x', None), ('rename', 'y', 'z')]), ['x'])]),
)


ADAPT = (_cases("adapt", "arithmetic", _ARITHMETIC_FIRST + _ARITHMETIC_SECOND)
         + _cases("adapt", "records", _RECORDS_FIRST + _RECORDS_SECOND))
CHECK = (_cases("check", "arithmetic", _ARITHMETIC_CHECK)
         + _cases("check", "records", _RECORDS_CHECK))

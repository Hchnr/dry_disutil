"""Independent authored Python execution tasks for adaptation and evaluation."""

from inspect import getsource, signature


def leased_machine_owners(events):
    leases = {}
    accepted = []
    for time, machine, worker, duration in events:
        active_worker, end = leases.get(machine, (None, time))
        if duration:
            allowed = time >= end or worker == active_worker
            if allowed:
                leases[machine] = worker, time + duration
        else:
            allowed = time < end and worker == active_worker
            if allowed:
                del leases[machine]
        accepted.append(allowed)
    return accepted


def aligned_build_manifest(entries):
    offset = 0
    starts = []
    for size, alignment in entries:
        start = (offset + alignment - 1) // alignment * alignment
        starts.append(start)
        offset = start + size
    return starts, offset


def deterministic_expense_settlement(bills):
    balances = {}
    for payer, beneficiary, amount in bills:
        balances[payer] = balances.get(payer, 0) + amount
        balances[beneficiary] = balances.get(beneficiary, 0) - amount
    debtors = [[name, -balance] for name, balance in sorted(balances.items()) if balance < 0]
    creditors = [[name, balance] for name, balance in sorted(balances.items()) if balance > 0]
    debit = credit = 0
    payments = []
    while debit < len(debtors):
        debtor = debtors[debit]
        creditor = creditors[credit]
        amount = min(debtor[1], creditor[1])
        payments.append((debtor[0], creditor[0], amount))
        debtor[1] -= amount
        creditor[1] -= amount
        debit += debtor[1] == 0
        credit += creditor[1] == 0
    return payments


def filter_sensor_patch(board, kernel):
    width = len(board[0]) if board else 0
    columns = width - len(kernel[0]) + 1
    if columns < 1:
        return []
    return [[sum(board[row + a][col + b] * weight
                 for a, weights in enumerate(kernel) for b, weight in enumerate(weights))
             for col in range(columns)]
            for row in range(len(board) - len(kernel) + 1)]


def count_bend_limited_paths(board, bends):
    if not board or not board[0] or board[0][0] == '#':
        return 0
    height, width = len(board), len(board[0])
    routes = {(0, 0, None, 0): 1}
    for row in range(height):
        for col in range(width):
            for prior in (None, 'E', 'S'):
                for count in range(bends + 1):
                    ways = routes.get((row, col, prior, count), 0)
                    if not ways:
                        continue
                    for a, b, step in ((row, col + 1, 'E'), (row + 1, col, 'S')):
                        next_count = count + (prior is not None and prior != step)
                        if a < height and b < width and board[a][b] == '.' and next_count <= bends:
                            key = a, b, step, next_count
                            routes[key] = routes.get(key, 0) + ways
    return sum(routes.get((height - 1, width - 1, step, bends), 0) for step in (None, 'E', 'S'))


def resolve_catalog_aliases(entries):
    mapping = dict(entries)
    answers = []
    for name, _ in entries:
        value = name
        visited = set()
        while value in mapping and value not in visited:
            visited.add(value)
            target = mapping[value]
            if not target.startswith('@'):
                answers.append(target)
                break
            value = target[1:]
        else:
            answers.append(None)
    return answers


def ranked_ballot_finalist(candidates, ballots):
    remaining = set(candidates)
    while len(remaining) > 1:
        totals = dict.fromkeys(remaining, 0)
        for ballot in ballots:
            choice = next((name for name in ballot if name in remaining), None)
            if choice is not None:
                totals[choice] += 1
        smallest = min(totals.values())
        drop = max(name for name, count in totals.items() if count == smallest)
        remaining.remove(drop)
    return next(iter(remaining), None)


def divide_monic_linear(coefficients, root):
    quotient = []
    carry = 0
    for coefficient in coefficients[:-1]:
        carry = coefficient + root * carry
        quotient.append(carry)
    return quotient, coefficients[-1] + root * carry


def apply_atomic_stock_moves(stock, moves):
    current = stock[:]
    accepted = []
    for index, (source, destination, amount) in enumerate(moves):
        if current[source] >= amount:
            current[source] -= amount
            current[destination] += amount
            accepted.append(index)
    return current, accepted


def nth_distinct_tile_arrangement(tiles, rank):
    from itertools import permutations

    orders = sorted(set(permutations(tiles)))
    return ''.join(orders[rank]) if rank < len(orders) else None


def normalize_dimension_factors(factors):
    powers = {}
    for expression, multiplier in factors:
        for unit, power in expression:
            powers[unit] = powers.get(unit, 0) + multiplier * power
    return [(unit, power) for unit, power in sorted(powers.items()) if power]


def count_record_shuffles(left, right, merged):
    if len(left) + len(right) != len(merged):
        return 0
    counts = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    counts[0][0] = 1
    for i in range(len(left) + 1):
        for j in range(len(right) + 1):
            consumed = i + j
            if i and left[i - 1] == merged[consumed - 1]:
                counts[i][j] += counts[i - 1][j]
            if j and right[j - 1] == merged[consumed - 1]:
                counts[i][j] += counts[i][j - 1]
    return counts[-1][-1]


def thermostat_activation_indices(readings, low, high):
    active = False
    starts = []
    for index, value in enumerate(readings):
        if active:
            if value <= low:
                active = False
        elif value >= high:
            starts.append(index)
            active = True
    return starts


def shortest_repeating_header(labels):
    for width in range(1, len(labels) + 1):
        if all(label == labels[i % width] for i, label in enumerate(labels)):
            return labels[:width]
    return []


def fifo_inventory_sales(deliveries_and_orders):
    from collections import deque

    lots = deque()
    in_stock = 0
    charges = []
    for kind, quantity, price in deliveries_and_orders:
        if kind == 'add':
            if quantity:
                lots.append((quantity, price))
                in_stock += quantity
            continue
        if quantity > in_stock:
            charges.append(None)
            continue
        in_stock -= quantity
        amount = 0
        while quantity:
            size, unit_price = lots.popleft()
            consumed = min(size, quantity)
            amount += consumed * unit_price
            quantity -= consumed
            if consumed < size:
                lots.appendleft((size - consumed, unit_price))
        charges.append(amount)
    return charges


def first_sensor_intersection(left, right):
    from math import gcd

    previous = 0
    for index, (a, b) in enumerate(zip(left, right)):
        gap = a - b
        if index and gap * previous < 0:
            denominator = abs(previous) + abs(gap)
            numerator = (index - 1) * denominator + abs(previous)
            divisor = gcd(numerator, denominator)
            return numerator // divisor, denominator // divisor
        if gap == 0:
            return index, 1
        previous = gap
    return None


def connected_weight_at_events(weights, events):
    parents = list(range(len(weights)))
    totals = weights[:]

    def leader(index):
        while index != parents[index]:
            index = parents[index]
        return index

    output = []
    for kind, a, b in events:
        first = leader(a)
        if kind == 'ask':
            output.append(totals[first])
        else:
            second = leader(b)
            if first != second:
                parents[second] = first
                totals[first] += totals[second]
    return output


def conflicting_catalog_labels(labels):
    return [(i, j) for i, first in enumerate(labels) for j in range(i + 1, len(labels))
            if first.startswith(labels[j]) or labels[j].startswith(first)]


def visible_paint_totals(height, width, coats):
    board = [[None] * width for _ in range(height)]
    for top, left, bottom, right, label in coats:
        for row in range(top, bottom):
            for col in range(left, right):
                board[row][col] = label
    totals = {}
    for row in board:
        for label in row:
            if label is not None:
                totals[label] = totals.get(label, 0) + 1
    return sorted(totals.items())


def fewest_swaps_to_group_markers(markers):
    adjusted = [index - rank for rank, index in enumerate(i for i, value in enumerate(markers) if value)]
    if not adjusted:
        return 0
    median = adjusted[len(adjusted) // 2]
    return sum(abs(value - median) for value in adjusted)


def ordered_triple_sum_inventory(values, target):
    result = set()
    values = sorted(values)
    for i, first in enumerate(values):
        low, high = i + 1, len(values) - 1
        while low < high:
            middle, last = values[low], values[high]
            total = first + middle + last
            if total == target:
                result.add((first, middle, last))
            if total <= target:
                low += 1
            else:
                high -= 1
    return sorted(result)


def peak_service_backlog(arrivals, rate):
    backlog = largest = 0
    previous = 0
    for minute, quantity in arrivals:
        backlog = max(0, backlog - (minute - previous) * rate) + quantity
        largest = max(largest, backlog)
        previous = minute
    return largest


def dispatch_priority_packets(packets):
    from heapq import heappop, heappush

    ordered = sorted((arrival, index, priority) for index, (arrival, priority) in enumerate(packets))
    time = cursor = 0
    waiting = []
    order = []
    while cursor < len(ordered) or waiting:
        if not waiting:
            time = max(time, ordered[cursor][0])
        while cursor < len(ordered) and ordered[cursor][0] <= time:
            arrival, index, priority = ordered[cursor]
            heappush(waiting, (-priority, arrival, index))
            cursor += 1
        order.append(heappop(waiting)[2])
        time += 1
    return order


def read_grouped_whole_amount(text):
    sign = 1
    if text[:1] in ('-', '+'):
        sign = -1 if text[0] == '-' else 1
        text = text[1:]
    groups = text.split(',')
    if any(not group or not all('0' <= char <= '9' for char in group) for group in groups):
        return None
    if len(groups) > 1 and (len(groups[0]) > 3 or any(len(group) != 3 for group in groups[1:])):
        return None
    return sign * int(''.join(groups))


_ADAPT_SPECS = (
    (leased_machine_owners,
     "Events are (time, machine, worker, duration) in nondecreasing nonnegative integer time; process equal times in list order. Each machine starts unleased. A positive duration requests a lease until time + duration, when it expires. Accept if the machine is unleased at time or already leased by this worker, and replace the expiration on acceptance. Duration zero releases only the same worker's unexpired lease. Return one Boolean per event indicating acceptance.",
     [([],), ([(0, 'x', 'a', 3), (2, 'x', 'b', 1), (3, 'x', 'b', 2)],),
      ([(0, 'x', 'a', 8), (2, 'x', 'a', 1), (3, 'x', 'b', 2)],),
      ([(1, 'x', 'b', 0), (1, 'x', 'a', 2), (1, 'x', 'a', 0), (1, 'x', 'b', 2)],),
      ([(2, 'm', 'a', 5), (2, 'n', 'b', 5), (3, 'm', 'b', 0), (7, 'm', 'a', 0)],),
      ([(0, 'x', 'a', 3), (0, 'x', 'a', 3), (2, 'x', 'a', 0), (2, 'x', 'a', 0)],)]),
    (aligned_build_manifest,
     "Pack the given (size, alignment) entries in order starting at offset zero. Each size is nonnegative and each alignment is positive. Place each entry at the smallest multiple of its alignment at or after the preceding entry's end. Even a zero-size entry can advance the offset to its own aligned start. Return (list_of_starts, final_end_offset).",
     [([],), ([(3, 4), (2, 8), (5, 3)],), ([(1, 1), (0, 4), (1, 2)],),
      ([(0, 7), (0, 4)],), ([(8, 8), (2, 4)],), ([(1, 10), (9, 1), (7, 5)],)]),
    (deterministic_expense_settlement,
     "Each bill (payer, beneficiary, amount) says payer advanced a nonnegative integer amount for beneficiary. Sum all amounts paid and owed to obtain each person's net balance. A negative balance is a debt. Take the alphabetically first remaining debtor and creditor and transfer the minimum of that debt and credit, reducing both, until all are settled. Return transfers as (debtor, creditor, amount) tuples in execution order. Self-bills cancel.",
     [([],), ([('al', 'bea', 7)],), ([('b', 'a', 4), ('c', 'a', 3), ('b', 'd', 2)],),
      ([('a', 'b', 3), ('b', 'a', 3), ('c', 'c', 9)],),
      ([('c', 'b', 6), ('b', 'a', 4), ('d', 'a', 2), ('a', 'd', 1)],),
      ([('z', 'x', 0), ('z', 'y', 1), ('a', 'x', 2)],)]),
    (filter_sensor_patch,
     "Apply a nonempty rectangular integer kernel to every position where it fits entirely inside a rectangular integer board. At each position sum products of kernel entries and corresponding board entries exactly as written, with the kernel's upper-left entry mapped to that position. Return output rows and columns in top-to-bottom, left-to-right order. Return [] when the kernel cannot fit.",
     [([[1, 2, 4], [3, 7, 8]], [[2, -1]]), ([], [[1]]), ([[1], [2]], [[1, 2]]),
      ([[1, 2]], [[1], [2]]), ([[1, 2], [3, 4]], [[1, 0], [0, -1]]), ([[-1, 2], [0, 4]], [[-3]])]),
    (count_bend_limited_paths,
     "The rectangular board is a list of equal-length strings containing . for open cells and # for blocked cells. Count routes from the top-left to the bottom-right taking one-cell moves only right or down, visiting open cells only, with exactly bends changes of direction. The first move makes no bend. A route of zero moves has zero bends. Return zero for an empty board or a board with no columns.",
     [(['...', '...', '...'], 2), (['.'], 0), (['#'], 0), ([], 1),
      (['....'], 1), (['...', '.#.', '...'], 1)]),
    (resolve_catalog_aliases,
     "Each pair defines a unique name and its value. Values beginning with @ refer to the name following @, and any other value is a literal string, including the empty string. References can point forward. Resolve each definition to its ultimate literal, or None if it encounters an undefined name or cycle. Return answers in definition order.",
     [([],), ([('a', '@b'), ('b', 'blue'), ('c', '@a')],), ([('a', '@a')],),
      ([('a', '@b'), ('b', '@a'), ('c', 'ok'), ('d', '@b')],),
      ([('a', '@unknown'), ('b', ''), ('c', '@b')],), ([('a', 'b'), ('b', '@a')],)]),
    (ranked_ballot_finalist,
     "Candidates have distinct string names. Repeatedly count each ballot for its first remaining candidate, ignoring ballots with none. Each ballot is a list of candidate names in preference order. Remove one candidate with the fewest votes, breaking ties by removing the lexicographically greatest tied name, and recount until one remains. Return the remaining name, or None when there were no candidates.",
     [([], []), (['x'], []), (['a', 'b', 'c'], [['a'], ['b', 'a'], ['c', 'b'], ['b']]),
      (['ivy', 'oak', 'ash'], []), (['a', 'b', 'c'], [['c'], ['b'], ['c'], ['a', 'b']]),
      (['b', 'a'], [[], ['b'], ['b'], ['a']])]),
    (divide_monic_linear,
     "A nonempty list of integer polynomial coefficients is ordered from highest degree to constant. Divide the polynomial by x minus root using exact arithmetic. Return (quotient_coefficients, constant_remainder), with quotient in the same order. Preserve leading zeros so the quotient list is one entry shorter than the input.",
     [([1, -3, 2], 1), ([1, -3, 2], 3), ([7], 8), ([0, 0, 0], 5),
      ([2, 1, -5, 2], -2), ([4, 3, 0], 0)]),
    (apply_atomic_stock_moves,
     "Each move (source, destination, amount) uses zero-based inventory indices and a nonnegative integer amount. Process in input order. Accept a move if source currently has at least amount, then subtract and add the entire amount, even for a move with equal source and destination or zero amount. Rejected moves change nothing. Return (final_stock_list, accepted_move_indices).",
     [([], []), ([4, 0], [(0, 1, 3), (0, 1, 2), (1, 0, 2)]),
      ([1], [(0, 0, 1), (0, 0, 2), (0, 0, 0)]), ([0, 0], [(1, 0, 0), (1, 0, 1)]),
      ([0, 2, 0], [(1, 2, 2), (2, 0, 2)]), ([5], [])]),
    (nth_distinct_tile_arrangement,
     "Arrange all characters of the string tiles in every distinct possible order, sorted lexicographically by ordinary Python string order. Return the arrangement at zero-based rank or None if out of range. Tiles has at most seven characters and rank is nonnegative. The empty string has one arrangement.",
     [('aba', 1), ('aba', 2), ('zz', 1), ('', 0), ('', 1), ('baaC', 6)]),
    (normalize_dimension_factors,
     "Each factor (expression, multiplier) contains an expression list of (unit_name, signed_integer_power) pairs and a signed integer multiplier. Combining factors adds the powers of each unit after multiplying each factor's powers by its multiplier. Return all nonzero combined (unit_name, power) pairs sorted by name.",
     [([],), ([([('s', -1), ('m', 1)], 2), ([('s', 1)], 2)],),
      ([([('x', 1), ('x', 2)], -2)],), ([([('x', 999)], 0), ([], 3)],),
      ([([('kg', 1)], 1), ([('m', 2), ('s', -2)], 1)],),
      ([([('a', 1), ('z', -1)], 2), ([('a', -2), ('z', 1)], 1)],)]),
    (count_record_shuffles,
     "Count ways to construct merged by taking its next character from either the next unused character of left or that of right, requiring exact character matches. Exhaust both strings in their original orders. Choices of source are distinct even when the characters agree. All inputs are strings.",
     [('ab', 'ab', 'aabb'), ('a', 'a', 'a'), ('ab', 'ab', 'abba'),
      ('', '', ''), ('x', '', 'x'), ('aa', 'aa', 'aaaa')]),
)

_CHECK_SPECS = (
    (thermostat_activation_indices,
     "A thermostat starts inactive, with low strictly less than high. An inactive thermostat activates as soon as a reading is at least high. It stays active until a reading is at most low, at which point it becomes inactive again. Return the zero-based indices at which activation occurs.",
     [([], 0, 1), ([5, 3, 4, 5, 2, 5], 2, 5), ([4, 4, 4], 0, 4),
      ([-4, -2, -4, -2], -4, -2), ([0, 2, 4], 3, 5), ([4, 0, 4, 0], 1, 3)]),
    (shortest_repeating_header,
     "Return the shortest prefix of the list labels whose infinite repetition begins with the entire input list. An incomplete final repetition is allowed. The empty input returns [].",
     [([1, 2, 1, 2, 1],), ([],), ([1],), ([7, 7, 7],),
      ([1, 2, 3, 1, 4],), (['a', 'b', 'a', 'a', 'b'],)]),
    (fifo_inventory_sales,
     "Each event is (kind, quantity, unit_price), with nonnegative integers. Kind add supplies a new lot, and kind sell requests a sale, ignoring that event's unit_price. Sell from the oldest available lots first and charge their original unit prices. When a request exceeds total stock, reject it without depleting any lot. Return one charge per sale in event order, using None for rejected sales.",
     [([],), ([('sell', 1, 9), ('sell', 0, 9)],),
      ([('add', 2, 4), ('add', 1, 7), ('sell', 2, 0), ('sell', 1, 0)],),
      ([('add', 2, 3), ('sell', 3, 0), ('sell', 1, 0), ('sell', 1, 0)],),
      ([('add', 0, 99), ('add', 2, 0), ('sell', 2, 8)],),
      ([('add', 2, 4), ('add', 3, 6), ('sell', 4, 7), ('sell', 1, 0)],)]),
    (first_sensor_intersection,
     "Two sensors' signed integer readings are sampled at the same integer times 0, 1, and so on. Between adjacent samples, each reading varies linearly. Return the earliest time when the readings are equal as a reduced (numerator, positive_denominator) tuple, or None if no such time occurs. Lists are equally long, possibly empty, and no interpolation applies outside the sample times.",
     [([], []), ([3], [3]), ([2], [3]), ([0, 4], [2, 2]),
      ([0, 1, 6], [4, 4, 4]), ([5, 4, 3, 0], [2, 2, 3, 4])]),
    (connected_weight_at_events,
     "Vertices are numbered by index in weights and initially isolated. For an event (kind, a, b), kind link permanently inserts an undirected edge between a and b, and kind ask returns the sum of the signed weights of the vertices currently connected to a, including a. The b field of ask is ignored. Return query results in event order. An edge may repeat or connect a vertex to itself.",
     [([], []), ([3], [('ask', 0, -1)]),
      ([2, -5, 3], [('ask', 1, 0), ('link', 0, 1), ('ask', 1, 0), ('link', 1, 2), ('ask', 2, 0)]),
      ([5, 6], [('link', 1, 0), ('link', 0, 1), ('ask', 0, 2)]),
      ([0, 1], [('link', 0, 0), ('ask', 0, 0), ('ask', 1, 0)]),
      ([1, 2, 3, 4], [('link', 0, 1), ('link', 2, 3), ('link', 1, 3), ('ask', 3, 0)])]),
    (conflicting_catalog_labels,
     "Two strings conflict if either is a prefix of the other, including full equality. Return the pairs of distinct zero-based indices (i, j) with i < j whose strings conflict, sorted lexicographically by indices. The empty string is a prefix of every string.",
     [([],), (['a', 'ab', 'abc', 'b'],), (['x', 'x', 'X'],),
      (['', 'x', '', 'y'],), (['ax', 'ba', 'bc'],), (['z'],)]),
    (visible_paint_totals,
     "Start with an unpainted grid of the given nonnegative height and width. Each coat (top, left, bottom, right, label) paints its rectangular half-open region with a string label, overwriting any earlier paint. Coordinates are within the corresponding grid boundaries and ordered. Return (label, visible_cell_count) pairs sorted by label, omitting unpainted cells and labels with zero remaining cells.",
     [(0, 7, []), (2, 3, [(0, 0, 2, 2, 'a'), (1, 1, 2, 3, 'b')]),
      (1, 1, [(0, 0, 1, 1, 'x'), (0, 0, 1, 1, 'y')]), (3, 4, [(0, 0, 0, 4, 'z')]),
      (1, 3, [(0, 0, 1, 1, ''), (0, 2, 1, 3, '')]), (2, 0, [])]),
    (fewest_swaps_to_group_markers,
     "Given a list of integers 0 and 1, a move swaps elements at two neighboring indices. Return the minimum number of moves to place every 1 in a single contiguous run, allowing that run anywhere. Zero or one 1 requires zero moves.",
     [([],), ([0, 0],), ([0, 1, 0],), ([1, 0, 1, 0, 1],),
      ([1, 0, 0, 0, 1, 1],), ([0, 1, 1, 1, 0],)]),
    (ordered_triple_sum_inventory,
     "Return every distinct nondecreasing triple of values obtainable from three distinct positions in values whose sum equals target. Return the triples as tuples in lexicographic order. Values may be negative and repeated.",
     [([-1, 0, 1, 2, -1, -4], 0), ([], 0), ([2, 2, 2, 2], 6),
      ([1, 2], 3), ([0, 0, 1, 1, 2, 3], 3), ([-4, -4, -2, 0, 1, 5], -3)]),
    (peak_service_backlog,
     "Each arrival (minute, quantity) adds a nonnegative integer quantity to a queue. Minutes are nonnegative integers in nondecreasing order, starting from an empty queue at time zero. Between arrivals, remove up to rate units per elapsed minute, never below zero. Add arrivals immediately even at equal times. Return the largest backlog reached, or zero for no arrivals. rate is nonnegative.",
     [([], 1), ([(0, 3), (0, 4), (1, 2)], 3), ([(2, 1), (9, 2)], 1),
      ([(0, 4), (2, 3)], 0), ([(1, 5), (3, 2)], 2), ([(3, 0), (3, 0)], 7)]),
    (dispatch_priority_packets,
     "Each packet is (arrival_time, priority), with a nonnegative integer arrival time and signed integer priority. A packet can be dispatched at or after its arrival. Start at time zero and dispatch one available packet per integer time, skipping times with no available packet. Choose the highest priority available, with ties by earlier arrival then lower original input index. Return original packet indices in dispatch order.",
     [([],), ([(0, 0), (0, 3), (1, 6)],), ([(4, -1), (2, 0), (2, 0), (6, 1)],),
      ([(2, 3), (1, 3), (1, 5)],), ([(5, 0)],), ([(0, -1), (4, 2), (0, -2)],)]),
    (read_grouped_whole_amount,
     "Parse an integer string with an optional leading plus or minus sign. It may have only ASCII digits, or it may use commas with a first group of one to three digits followed by one or more groups of exactly three digits. Leading zeroes are allowed. Return the signed integer, or None for an invalid or empty string. Whitespace is invalid.",
     [('+1,234,567',), ('-0007',), ('1,23,456',), ('1234,567',), ('-0,000',), (' 42',)]),
)


def _cases(group, specs):
    result = []
    for reference, question, examples in specs:
        name = reference.__name__
        tests = [
            f"assert {name}({', '.join(map(repr, arguments))}) == {reference(*arguments)!r}"
            for arguments in examples
        ]
        result.append({"id": f"execution-{group}-{name}", "question": question, "function": name,
                       "heading": f"def {name}{signature(reference)}:",
                       "reference": getsource(reference), "tests": tests})
    return tuple(result)


ADAPT = _cases("adapt", _ADAPT_SPECS)
CHECK = _cases("check", _CHECK_SPECS)

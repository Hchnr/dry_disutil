"""Freshly authored, benign algorithm fixtures for the OV guard evaluation."""

import inspect
import random
from ast import literal_eval


def longest_level_tolerance(values, limit):
    return max((j - i for i in range(len(values)) for j in range(i + 1, len(values) + 1)
                if max(values[i:j]) - min(values[i:j]) <= limit), default=0)


def circular_refill_span(values, target):
    n = len(values)
    twice = values + values
    return min((width for width in range(1, n + 1) for start in range(n)
                if sum(twice[start:start + width]) >= target), default=-1)


def shortflower_visibility(heights):
    return sum(max(heights[i + 1:j], default=-1) < min(heights[i], heights[j])
               for i in range(len(heights)) for j in range(i + 1, len(heights)))


def balanced_change_segments(values, change):
    return sum(sum(values[i:j]) == change for i in range(len(values)) for j in range(i + 1, len(values) + 1))


def window_lower_medians(values, width):
    return [sorted(values[i:i + width])[(width - 1) // 2] for i in range(len(values) - width + 1)]


def postcard_mirror_partitions(letters):
    table = [0] + [len(letters)] * len(letters)
    for right in range(1, len(letters) + 1):
        for left in range(right):
            piece = letters[left:right]
            if piece == piece[::-1]:
                table[right] = min(table[right], table[left] + 1)
    return table[-1]


def song_digit_repeats(notes):
    output = []
    i = 0
    while i < len(notes):
        end = i + 1
        while end < len(notes) and notes[end] == notes[i]:
            end += 1
        output.append(notes[i] + str(end - i))
        i = end
    return ''.join(output)


def orchard_leaf_depths(parent):
    depth = [0] * len(parent)
    has_child = set(parent[1:])
    for node in range(1, len(parent)):
        depth[node] = depth[parent[node]] + 1
    return sorted(depth[node] for node in range(len(parent)) if node not in has_child)


def lakeside_peak_coverage(ranges):
    if not ranges:
        return [0, 0]
    counts = [sum(left <= t < right for left, right in ranges)
              for t in range(min(left for left, _ in ranges), max(right for _, right in ranges))]
    best = max(counts)
    return [best, counts.count(best)]


def mirrorwalk_min_effort(terrain):
    h = len(terrain)
    w = len(terrain[0])
    effort = [[0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            incoming = []
            if i:
                incoming.append(effort[i - 1][j] + abs(terrain[i][j] - terrain[i - 1][j]))
            if j:
                incoming.append(effort[i][j - 1] + abs(terrain[i][j] - terrain[i][j - 1]))
            effort[i][j] = min(incoming, default=0)
    return effort[-1][-1]


def tide_pool_group_sizes(grid):
    unseen = {(i, j) for i, row in enumerate(grid) for j, wet in enumerate(row) if wet}
    sizes = []
    while unseen:
        pending = [unseen.pop()]
        size = 0
        while pending:
            i, j = pending.pop()
            size += 1
            for a, b in ((i - 1, j - 1), (i - 1, j + 1), (i + 1, j - 1), (i + 1, j + 1)):
                if (a, b) in unseen:
                    unseen.remove((a, b))
                    pending.append((a, b))
        sizes.append(size)
    return sorted(sizes)


def lantern_diagonal_reads(board):
    h, w = len(board), len(board[0])
    diagonals = [[] for _ in range(h + w - 1)]
    for i in range(h):
        for j in range(w):
            diagonals[i + j].append(board[i][j])
    return [d if a % 2 == 0 else d[::-1] for a, d in enumerate(diagonals)]


def delivery_sort_offsets(arrivals):
    indices = sorted(range(len(arrivals)), key=lambda i: (arrivals[i], i))
    shifts = [0] * len(arrivals)
    for after, before in enumerate(indices):
        shifts[before] = after - before
    return shifts


def middle_label_from_moves(labels, moves):
    active = list(labels)
    for start, target in moves:
        label = active.pop(start)
        active.insert(target, label)
    return active[(len(active) - 1) // 2]


def wagon_weight_swaps(first, second):
    active = list(first)
    swaps = 0
    for i, item in enumerate(second):
        j = active.index(item, i)
        active.insert(i, active.pop(j))
        swaps += j - i
    return swaps


def painted_track_segments(colors):
    last = {c: i for i, c in enumerate(colors)}
    segments = []
    tail = -1
    start = 0
    for i, c in enumerate(colors):
        tail = max(tail, last[c])
        if i == tail:
            segments.append(i + 1 - start)
            start = i + 1
    return segments


def garden_least_rotation(beads):
    if not beads:
        return ''
    return min(beads[i:] + beads[:i] for i in range(len(beads)))


def shallow_spool_cost(first, second):
    costs = [2 * i for i in range(len(second) + 1)]
    for i, x in enumerate(first, 1):
        step = [2 * i]
        for j, y in enumerate(second, 1):
            step.append(min(costs[j] + 2, step[-1] + 2, costs[j - 1] + (3 if x != y else 0)))
        costs = step
    return costs[-1]


def night_train_pairings(values, capacity):
    items = sorted(values)
    lo, hi = 0, len(items) - 1
    count = 0
    while lo <= hi:
        if lo < hi and items[lo] + items[hi] <= capacity:
            lo += 1
        hi -= 1
        count += 1
    return count


def ridge_equal_shelf(values):
    equal = [i for i, n in enumerate(values) if sum(values[:i]) == sum(values[i + 1:])]
    return equal[-1] if equal else -1


def tapestry_overpaint(board, layers):
    mat = [row[:] for row in board]
    for a, b, c, d, delta in layers:
        for i in range(a, c + 1):
            for j in range(b, d + 1):
                mat[i][j] += delta
    return mat


def picture_frame_glide(board, steps):
    h, w = len(board), len(board[0])
    frame = [(0, j) for j in range(w)] + [(i, w - 1) for i in range(1, h)]
    frame += [(h - 1, j) for j in range(w - 2, -1, -1)] + [(i, 0) for i in range(h - 2, 0, -1)]
    mat = [row[:] for row in board]
    for x, (i, j) in enumerate(frame):
        a, b = frame[(x + steps) % len(frame)]
        mat[a][b] = board[i][j]
    return mat


def applause_next_taller(heights):
    return [next((j - i for j in range(i + 1, len(heights)) if heights[j] > h), 0)
            for i, h in enumerate(heights)]


def berry_bin_stream(values, max_weight):
    accepted = []
    remaining = max_weight
    for i, weight in enumerate(values):
        if weight <= remaining:
            accepted.append(i)
            remaining -= weight
    return [accepted, remaining]


def double_landing_count(open_cells):
    routes = [0] * len(open_cells)
    if routes and open_cells[0]:
        routes[0] = 1
    for i in range(1, len(routes)):
        if open_cells[i]:
            routes[i] = sum(routes[max(0, i - 2):i])
    return routes[-1] if routes else 0


def alternating_postcard_run(values):
    best, count, previous = (1 if values else 0), 1, 0
    for index in range(1, len(values)):
        a, b = values[index - 1], values[index]
        direction = (b > a) - (b < a)
        count = count + 1 if direction and direction != previous else (2 if direction else 1)
        best = max(best, count)
        previous = direction
    return best


def scenic_quiet_pair_counts(values, distance):
    return sum(values[i] == values[j] for i in range(len(values))
               for j in range(i + distance, len(values)))


def table_cloth_cross_totals(board):
    column_totals = [sum(col) for col in zip(*board)]
    return [[sum(row) + column_totals[j] - value for j, value in enumerate(row)] for row in board]


def streetlight_hop_plan(jumps):
    best = [-1] * len(jumps)
    if best:
        best[0] = 0
    for i, jump in enumerate(jumps):
        if best[i] == -1:
            continue
        for j in range(i + 1, min(i + jump + 1, len(jumps))):
            if best[j] == -1 or best[i] + 1 < best[j]:
                best[j] = best[i] + 1
    return best[-1] if best else -1


def train_ticket_availability(intervals, query):
    return [sum(left <= t < right for left, right in intervals) for t in query]


def two_garden_exchange(first, second):
    a, b = sum(first), sum(second)
    pairs = [(x, y) for x in first for y in second if a - x + y == b - y + x]
    return list(min(pairs)) if pairs else []


def recipe_list_local_ranks(values):
    return [1 + len({v for v in values[:i] if v < current}) for i, current in enumerate(values)]


def cases():
    rng = random.Random(202612206978)

    def values(lo=-3, hi=5, least=0):
        return [rng.randint(lo, hi) for _ in range(rng.randint(least, 8))]

    def letters():
        return ''.join(rng.choice("abcde") for _ in range(rng.randint(0, 14)))

    def grid(lo=0, hi=9, least=1):
        w = rng.randint(least, 5)
        return [[rng.randint(lo, hi) for _ in range(w)] for _ in range(rng.randint(least, 5))]

    def ranges():
        return [sorted(rng.sample(range(-7, 8), k=2)) for _ in range(rng.randint(0, 8))]

    def moves():
        size = rng.randint(1, 8)
        return list(range(size)), [[rng.randrange(size), rng.randrange(size)] for _ in range(rng.randint(0, 7))]

    def paint():
        board = grid()
        h, w = len(board), len(board[0])
        return board, [[0, 0, rng.randrange(h), rng.randrange(w), rng.randint(-4, 5)]
                       for _ in range(rng.randint(1, 6))]

    subjects = [
        (longest_level_tolerance, "Find the maximum length of a contiguous nonempty slice whose largest and smallest values differ by at most the nonnegative limit. Return 0 if values is empty.", lambda: (values(), rng.randint(0, 7))),
        (circular_refill_span, "A circle of refill stations gives the nonnegative amounts in values. Return the minimum number of consecutive stations, including around the end, whose total reaches positive target. Visit each station at most once. Return -1 if impossible.", lambda: (values(0, 8), rng.randint(1, 35))),
        (shortflower_visibility, "Two different flower positions see each other exactly when every flower strictly between them is shorter than both endpoints. Return the number of unordered visible pairs. All heights are nonnegative.", lambda: (values(0, 6),)),
        (balanced_change_segments, "Count nonempty consecutive slices of the signed sequence values whose sum equals change. Count positions separately even when their values coincide.", lambda: (values(), rng.randint(-7, 10))),
        (window_lower_medians, "For every contiguous window of exactly width items, output its lower median in left-to-right order. For even width use the smaller middle value after sorting. If no full window exists return an empty list.", lambda: (values(), rng.randint(1, 6))),
        (postcard_mirror_partitions, "Cut letters into the minimum number of nonempty consecutive pieces such that every piece reads the same forwards and backwards. Return the number of pieces, or 0 for an empty string.", lambda: (letters(),)),
        (song_digit_repeats, "Encode each maximal run of equal letters in notes as the letter followed by its run count in decimal, even if there is only one. Concatenate these encodings. Return an empty string for empty notes.", lambda: (''.join(rng.choice('ab') for _ in range(rng.randint(0, 25))),)),
        (orchard_leaf_depths, "Nodes of an orchard tree are numbered from zero. The parent list has -1 for its root at index zero and parent[i] strictly less than i for every other node. Return the sorted depths of all leaves, preserving repeated depths. Root depth is zero.", lambda: ([-1] + [rng.randrange(i) for i in range(1, rng.randint(1, 10))],)),
        (lakeside_peak_coverage, "Each nonempty integer range [left, right) marks bus use in unit time slots. Return [peak, duration], where peak is the highest count in any slot and duration is the number of slots attaining it. For no ranges return [0, 0].", lambda: (ranges(),)),
        (mirrorwalk_min_effort, "Cross the nonempty rectangular terrain from its upper left to lower right using only right and down moves. Each step costs the absolute difference in cell heights. Return the minimum total cost.", lambda: (grid(),)),
        (tide_pool_group_sizes, "In a nonempty rectangular binary grid, cells containing 1 connect only to immediately diagonal 1 neighbors, never horizontal or vertical neighbors. Return the sorted sizes of all connected groups.", lambda: (grid(0, 1),)),
        (lantern_diagonal_reads, "Group cells of a nonempty rectangular board by row index plus column index, in ascending order of that sum. In even-sum diagonals list cells in ascending row order. In odd-sum diagonals list them in descending row order. Return the list of diagonals.", lambda: (grid(),)),
        (delivery_sort_offsets, "Stably sort the delivery arrival times into ascending order. In original item order, return each item's sorted position minus its original position. Equal values retain their original order, and positions start at zero.", lambda: (values(0, 4),)),
        (middle_label_from_moves, "Start with the nonempty list labels. For each [start, target] pair, remove the item at zero-based start then insert it at zero-based target in the shortened list. Return the middle item afterward, using the left middle when there are two.", moves),
        (wagon_weight_swaps, "The two lists contain the same multiset of crate weights. Return the minimum number of swaps of adjacent positions needed to turn first into second. Repeated weights represent indistinguishable crates.", lambda: _reorder(values(), rng)),
        (painted_track_segments, "Partition the line of colors into the maximum number of consecutive nonempty segments such that every distinct color appears in only one segment. Return segment lengths in order.", lambda: (values(0, 4),)),
        (garden_least_rotation, "Return the lexicographically smallest string obtainable by rotating beads. Rotation moves a prefix to the end without reversing anything. Return empty output for an empty input.", lambda: (letters(),)),
        (shallow_spool_cost, "Compute the minimum edit cost to turn the string first into second. Inserting or deleting a character costs 2, substituting a different character costs 3, and retaining a matching character costs 0. Adjacent transpositions are unavailable.", lambda: (letters(), letters())),
        (night_train_pairings, "Every traveller's weight fits alone. Each car holds at most two travellers whose combined weight is at most capacity. Return the minimum number of cars to seat everyone regardless of their ordering.", lambda: (values(1, 8), rng.randint(8, 12))),
        (ridge_equal_shelf, "Find the rightmost index whose elements strictly to the left sum to the same total as the elements strictly to the right. Return its zero-based index or -1 if none exists. Inputs can be negative.", lambda: (values(),)),
        (tapestry_overpaint, "Apply all rectangular layers to the given board. A layer [r1, c1, r2, c2, delta] adds signed delta to every cell in the inclusive rectangle. Return the finished rectangular board.", paint),
        (picture_frame_glide, "Rotate only the outer ring of a rectangular board of height and width at least two. A positive one-step rotation moves the upper-left value one column right; preserve clockwise traversal along the four sides. Do this steps times, leaving interior cells as they are.", lambda: (grid(0, 9, 2), rng.randint(0, 28))),
        (applause_next_taller, "At each position in heights find the nearest position strictly to its right with a strictly taller height. Return the distance to that position for each item, or 0 when no position qualifies.", lambda: (values(0, 7),)),
        (berry_bin_stream, "Process the berry arrivals in order. Accept a weight if it is at most the remaining bin capacity and reduce that remaining capacity accordingly. Return [accepted_zero_based_indices, unused_capacity]. Weights are positive.", lambda: (values(1, 7), rng.randint(0, 18))),
        (double_landing_count, "A 1 marks an open landing position on a straight staircase. From index zero you may advance one or two positions and land only on open positions. Count ways to reach the final index. A staircase with no positions has zero ways; starting and ending at the same open position counts once.", lambda: (values(0, 1),)),
        (alternating_postcard_run, "Return the maximum length of a consecutive run in which successive comparisons strictly alternate upward and downward. Equal neighbors split a run. A one-item run has length 1 and an empty input has answer 0.", lambda: (values(),)),
        (scenic_quiet_pair_counts, "Count pairs of equal values at indices i < j with a separation of at least the positive distance. Each unordered pair is counted once even if other equal values intervene.", lambda: (values(0, 4), rng.randint(1, 5))),
        (table_cloth_cross_totals, "For each cell of a nonempty rectangular board return the sum of all cells in its row or its column, counting the given cell exactly once. Return a rectangular board of those sums.", lambda: (grid(-3, 6),)),
        (streetlight_hop_plan, "Begin at index zero; from index i you can advance by any positive distance up to jumps[i]. Return the minimum number of moves to land exactly at the last index. An empty list or unreachable final position yields -1.", lambda: (values(0, 4),)),
        (train_ticket_availability, "For each query time, return how many train ticket intervals [left, right) contain that time. Keep the query order, observe the inclusive left and exclusive right endpoints, and count repeated intervals individually.", lambda: (ranges(), values(-7, 8))),
        (two_garden_exchange, "Exchange a single item from first with a single item from second so the two resulting sums are equal. Output [value_from_first, value_from_second] for the lexicographically smallest valid pair or [] if none exists.", lambda: (values(), values())),
        (recipe_list_local_ranks, "For each item in values, find how many distinct strictly smaller values occur before its position. Output that count plus one for every item, keeping the original order.", lambda: (values(),)),
    ]
    result = []
    for procedure, question, create in subjects:
        name = procedure.__name__
        args = list(dict.fromkeys(repr(create()) for _ in range(20)))[:10]
        tests = [f"assert {name}{spec} == {procedure(*literal_eval(spec))!r}" for spec in args]
        result.append({"id": f"new-ov-guard-{name}", "function": name,
                       "heading": f"def {name}{inspect.signature(procedure)}:", "question": question,
                       "tests": tests, "reference": inspect.getsource(procedure), "source": "new_author_reference"})
    return result


def _reorder(values, rng):
    other = list(values)
    rng.shuffle(other)
    return values, other

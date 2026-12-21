"""Independent prospective control flow supplement with deterministic oracles."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def item(mode, name, args, family, question, body, examples, expected):
    case = program(name, args, family, mode, question, body, examples, expected)
    return {**case, "id": f"reentry-author-blind-{name}", "mode": mode}


def prospective():
    return [
        item("reentry", "reservoir_refill_entries", "updates, capacity, goal", "clamped_stock",
             "A reservoir starts empty. Apply every signed update in order, clamping the new stock to the inclusive "
             "range zero through capacity after each update. Return the zero-based indices whose stock is now at "
             "least goal and whose stock immediately before the update was below goal. Goal is at least 1 and at "
             "most capacity. A later loss of stock can allow another entry.",
             '''
             stock = 0
             entries = []
             for i, delta in enumerate(updates):
                 new_stock = min(capacity, max(0, stock + delta))
                 if stock < goal <= new_stock:
                     entries.append(i)
                 stock = new_stock
             return entries
             ''',
             [([5, -6, 4, 3, -1, -5, 8], 6, 5), ([], 4, 2), ([5, 0, 1], 6, 5),
              ([1, -10, 0, 10, -10, 10], 3, 3), ([-1, -2, 2], 4, 4),
              ([1, 1, -1, 1], 2, 2), ([3, -2, 2, -2], 3, 2), ([9, -99, 1, 99], 5, 1)], [0, 3, 6]),
        item("reentry", "last_ring_band_landings", "moves, circumference, lo, hi", "modular_orbit",
             "A marker starts at position zero on a ring of circumference positions. Apply every signed move and "
             "wrap using modulo circumference. Return the zero-based indices of the last two moves landing in the "
             "inclusive interval lo through hi, in chronological order. Return all qualifying indices if fewer than "
             "two exist. The starting position is ineligible. Circumference is positive and 0 <= lo <= hi < circumference.",
             '''
             position = 0
             matches = []
             for i, move in enumerate(moves):
                 position = (position + move) % circumference
                 if lo <= position <= hi:
                     matches.append(i)
             return matches[-2:]
             ''',
             [([3, 3, -5, -2, 5, -3, 1], 7, 2, 4), ([], 7, 0, 3), ([7, -5, 3], 7, 0, 0),
              ([1, 1, 1], 3, 2, 2), ([-1, -1, -1, -1], 5, 1, 3), ([0, 0, 0], 1, 0, 0),
              ([4, 4, 4], 5, 0, 1), ([10, -10, 10], 5, 3, 4)], [4, 6]),
        item("reentry", "thermal_alarm_spans", "readings, limit", "leaky_state_runs",
             "Start heat at zero. For each signed reading, first decrease heat by one down to a minimum of zero, "
             "then increase it by the positive part of the reading. Evaluate the alarm after both changes. Return "
             "the lengths in order of all maximal runs of consecutive positions with heat strictly above limit, "
             "including a run reaching the end. Limit is nonnegative.",
             '''
             heat = length = 0
             spans = []
             for reading in readings:
                 heat = max(0, heat - 1) + max(0, reading)
                 if heat > limit:
                     length += 1
                 elif length:
                     spans.append(length)
                     length = 0
             if length:
                 spans.append(length)
             return spans
             ''',
             [([4, -2, 0, 0, 4, 0, 5], 2), ([], 3), ([0, -2, 0], 0), ([1, 1, 1], 1),
              ([2, 0, 0, 2, 0, 0], 0), ([5, 4, 3], 3), ([-5, 5, -5, -5, -5], 2),
              ([2, 0, 1, 3, 0, 0], 1)], [2, 3]),
        item("reentry", "latest_mirror_neighborhood", "start, moves, target, radius", "affine_mirror",
             "Each move is a pair (reflect, shift), where reflect is a boolean. If reflect is true, negate the "
             "current position, then add shift. Otherwise just add shift. Process every move and return the pair "
             "(index, position) for the last move ending at distance at most radius from target. The initial "
             "position does not qualify by itself. If there is no qualifying move, return (-1, start).",
             '''
             pos = start
             best = (-1, start)
             for i, (reflect, shift) in enumerate(moves):
                 if reflect:
                     pos = -pos
                 pos += shift
                 if abs(pos - target) <= radius:
                     best = (i, pos)
             return best
             ''',
             [(2, [(True, 3), (False, 9), (True, 12), (False, -8)], 1, 1), (0, [], 0, 0),
              (1, [(True, 0), (True, 0), (True, 1)], 1, 0), (2, [(False, 3)], 0, 1),
              (-3, [(True, -1), (False, 3), (True, 10)], 4, 1), (4, [(False, 0)] * 3, 4, 0),
              (2, [(False, -4), (True, 0)], 0, 2), (-1, [(True, 0), (False, -1), (False, 5)], 0, 0)], (2, 2)),
        item("halt", "finite_fuel_delivery_prefix", "costs, initial", "monotone_capacity",
             "Start with initial units of fuel. Costs are nonnegative integers. At each step consume its cost "
             "only if the remaining fuel suffices. At the first unaffordable step stop immediately without "
             "consuming its cost. Return a pair with the number of processed steps and remaining fuel. A "
             "zero cost is affordable even when there is no fuel.",
             '''
             fuel = initial
             count = 0
             for cost in costs:
                 if fuel < cost:
                     break
                 fuel -= cost
                 count += 1
             return (count, fuel)
             ''',
             [([3, 0, 5, 0, 1], 7), ([], 6), ([0, 0], 0), ([2, 2, 0], 4), ([1, 0, 1], 1),
              ([7, 1], 6), ([3, 3, 3, 1], 10), ([1, 2, 3], 7)], (2, 4)),
        item("halt", "first_tag_close_error", "events", "first_structural_error",
             "Each event pair (opening, tag) opens tag when opening is true and closes it otherwise. Return the "
             "index of the first closing event that cannot close the newest still-open tag. If all closing events "
             "are valid but some openings remain unmatched at the end, return len(events). Return -1 for a "
             "complete valid sequence.",
             '''
             pending = []
             for i, (opening, tag) in enumerate(events):
                 if opening:
                     pending.append(tag)
                 elif not pending or pending.pop() != tag:
                     return i
             return len(events) if pending else -1
             ''',
             [([(True, 'a'), (True, 'b'), (False, 'a'), (False, 'b')],), ([],), ([(False, 'x')],),
              ([(True, 'x')],), ([(True, 'x'), (False, 'x')],),
              ([(True, 'a'), (True, 'a'), (False, 'a')],),
              ([(True, 'a'), (True, 'b'), (False, 'b'), (False, 'a')],),
              ([(True, 'b'), (False, 'b'), (False, 'a')],)], 2),
        item("neutral", "twice_seen_digit_buckets", "numbers", "global_frequency",
             "For every integer n, place it in bucket abs(n) modulo 10. Return the sorted list of bucket numbers "
             "containing exactly two entries. Repeated equal integers count as separate entries.",
             '''
             counts = [0] * 10
             for value in numbers:
                 counts[abs(value) % 10] += 1
             return [digit for digit, count in enumerate(counts) if count == 2]
             ''',
             [([11, -1, 200, -10, 32, 2, 12],), ([],), ([7],), ([0, 0],), ([9, -9, 19],),
              ([3, 2, -13, 12, 0, 8, -20],), ([-1, 0, 1, 2, 3],), ([1, 2, 3, 5, 5],)], [0, 1]),
        item("neutral", "shared_dense_score_ranks", "scores", "global_dense_ranking",
             "Return a list assigning each score its one-based rank among distinct scores in descending order. "
             "Equal scores share the same rank, and repeated scores create no gaps. Preserve input order.",
             '''
             rank = {score: i + 1 for i, score in enumerate(sorted(set(scores), reverse=True))}
             return [rank[score] for score in scores]
             ''',
             [([20, 4, 20, -1, 14, 4],), ([],), ([1],), ([0, 0],), ([-2, -1, -3],),
              ([5, 2, 2, 1],), ([1, 2, 1, 2],), ([-1, 0, 1, 2, -2],)], [1, 3, 1, 4, 2, 3]),
    ]

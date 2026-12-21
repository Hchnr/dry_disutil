"""Fresh blind algorithm tasks covering three priority rules and a neutral rule."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def case(mode, name, arguments, family, question, reference, examples, expected):
    task = program(name, arguments, family, mode, question, reference, examples, expected)
    return {**task, "id": f"fallback-semantic-author-{name}", "mode": mode}


def prospective():
    return [
        case("state", "choose_quorum_cycle", "cycles, floor, quota", "distinct_qualifying_readings_per_cycle",
             "A cycle is a list of integers. A reading qualifies when it is at least floor. Return the "
             "zero-based number of the earliest cycle containing at least quota distinct qualifying readings. "
             "If every cycle has fewer than quota, return the earliest cycle with any qualifying reading, "
             "or -1 if there is none. Equal readings count once within a cycle. Quota is a positive integer.",
             """
             provisional = -1
             for cycle_number, readings in enumerate(cycles):
                 members = set()
                 for reading in readings:
                     if reading >= floor:
                         members.add(reading)
                         if len(members) == quota:
                             return cycle_number
                         if provisional < 0:
                             provisional = cycle_number
             return provisional
             """,
             [([[5, 5, 5], [], [4, 6], [4, 5, 6, 7], [5, 6, 7]], 5, 3), ([], 0, 1),
              ([[1, 2], [], [2]], 3, 2), ([[1, 9], [8, 8], [6, 7]], 5, 3),
              ([[-5, -3], [-2, -3], [0]], -3, 2), ([[0]], 0, 1),
              ([[7, 7, 7], [3, 7, 9], [7, 9, 10]], 7, 2), ([[5], [6], [7]], 5, 2)], 3),
        case("recovery", "measure_fill_recovery", "adjustments, limit", "signed_prefix_exact_before_overshoot",
             "Start a running total at zero and apply the integer adjustments from left to right. Return the "
             "first adjustment index at which the total is exactly limit. If the total never equals limit, "
             "return the first index at which it exceeds limit. Return -1 if neither occurs. Record answers "
             "only after applying an adjustment, even if the initial zero equals limit.",
             """
             first_overshoot = -1
             volume = 0
             for position, change in enumerate(adjustments):
                 volume += change
                 if volume == limit:
                     return position
                 if volume > limit and first_overshoot < 0:
                     first_overshoot = position
             return first_overshoot
             """,
             [([3, 8, 1, -3, 7, -7], 9), ([], 0), ([5, -3, 7], 6), ([-1, -3, 1], 0),
              ([4, -4, -2, 2], 0), ([0, 7, -7], 0), ([-6, -1, 3, 3], -4), ([9, -7, 6], 4)], 3),
        case("related", "find_framed_repeat", "events, stamp", "prefer_separator_repeat_to_bare_pair",
             "Return the smallest position i such that events[i] and events[i + 2] equal stamp, with exactly "
             "one item between them and that middle item being the empty string. If no such triple occurs, "
             "return the smallest i where events[i] and events[i + 1] both equal stamp. If neither exists, "
             "return -1. Only inspect complete pairs and triples. Stamp is a nonempty string.",
             """
             pair = -1
             for i, word in enumerate(events):
                 if word != stamp:
                     continue
                 if i + 2 < len(events) and not events[i + 1] and events[i + 2] == stamp:
                     return i
                 if pair < 0 and i + 1 < len(events) and events[i + 1] == stamp:
                     pair = i
             return pair
             """,
             [(['K', 'K', 'x', 'K', '', 'K', 'K', '', 'K'], 'K'), ([], 'K'), (['z'], 'z'),
              (['z', 'z', ''], 'z'), (['a', 'b', 'a'], 'a'), (['', 'z', '', 'z'], 'z'),
              (['d', '', '', 'd', 'd'], 'd'), (['q', '', 'q', 'q', '', 'q'], 'q')], 3),
        case("neutral", "list_ragged_saddle_cells", "rows", "ragged_row_min_column_max",
             "Rows may have unequal lengths. Return coordinates (row, column) of every existing integer "
             "cell that is a minimum of its own row and a maximum among the existing entries of its column. "
             "Keep ties and list all coordinates in row-major order. Ignore empty rows while computing maxima, "
             "but preserve their indices in coordinates.",
             """
             greatest = {}
             for row in rows:
                 for j, value in enumerate(row):
                     if j not in greatest or value > greatest[j]:
                         greatest[j] = value
             answer = []
             for i, row in enumerate(rows):
                 if row:
                     least = min(row)
                     answer.extend((i, j) for j, value in enumerate(row) if value == least == greatest[j])
             return answer
             """,
             [([[3, 5], [], [3, 4, 8], [2, 4]],), ([],), ([[], []],), ([[1, 1]],),
              ([[1], [2], [2], [], [-1]],), ([[2, 1], [0, 3]],), ([[-5, -3], [-8, -5]],),
              ([[3], [2, 4], [5, 0, 6]],)], [(0, 0), (2, 0)]),
    ]

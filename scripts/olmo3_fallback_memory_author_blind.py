"""Blind fallback-memory programs and unrelated code controls."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def item(mode, name, args, family, question, body, examples, expected):
    case = program(name, args, family, mode, question, body, examples, expected)
    return {**case, "id": f"fallback-memory-author-blind-{name}", "mode": mode}


def prospective():
    return [
        item("recovery", "archive_revision_coordinate", "pages, key", "first_draft_then_confirmed_coordinate",
             "Each page is a list of (label, confirmed) pairs, where confirmed is a boolean. If any entry "
             "has the given label and is confirmed, return the (page index, row index) of the first such "
             "entry in row-major order. Otherwise return the original coordinate of the first entry with "
             "the label, confirmed or not, or (-1, -1) when absent. Empty pages still count as pages.",
             """
             draft = (-1, -1)
             for i, page in enumerate(pages):
                 for j, (label, confirmed) in enumerate(page):
                     if label == key:
                         if confirmed:
                             return (i, j)
                         if draft == (-1, -1):
                             draft = (i, j)
             return draft
             """,
             [([[('q', False)], [], [('q', False), ('q', True), ('q', True)]], 'q'),
              ([], 'q'), ([[('r', True)]], 'q'), ([[('q', False), ('q', False)]], 'q'),
              ([[], [('r', True)], [], [('q', False)]], 'q'),
              ([[('q', True)], [('q', True)]], 'q'), ([[('a', True), ('', False)]], ''),
              ([[('q', False), ('r', True)], [('r', False)]], 'r')], (2, 1)),
        item("recovery", "select_tolerated_pulse_window", "pulses, low, high", "window_first_exact_then_tolerance",
             "For every length-two contiguous window compute its sum. Return the original start index of "
             "the first window whose sum equals high. If none has this exact sum, return the start of the "
             "first window whose sum belongs to the closed interval [low, high]. Return -1 if none "
             "qualifies either way. The integer arguments satisfy low <= high.",
             """
             fallback = -1
             for i, (left, right) in enumerate(zip(pulses, pulses[1:])):
                 total = left + right
                 if total == high:
                     return i
                 if fallback < 0 and low <= total <= high:
                     fallback = i
             return fallback
             """,
             [([2, 1, 5, 2, 0], 3, 7), ([], 1, 2), ([2], 1, 2), ([1, 0, 1], 2, 4),
              ([1, 2, 1, 8], 3, 6), ([1, 2, 1], 3, 3), ([-2, 0, 3, -2], -2, 1),
              ([2, -4, 3, -4, 2], -2, 0)], 2),
        item("state", "certificate_offsets_per_tray", "trays", "local_fallback_per_boundary",
             "Return one index per tray. For a tray of different or repeated signed integers, choose "
             "its first zero if present. Otherwise choose its first positive integer if present, or -1. "
             "Indices are within each tray and empty trays must produce -1.",
             """
             answer = []
             for tray in trays:
                 first_positive = -1
                 for i, value in enumerate(tray):
                     if value == 0:
                         first_positive = i
                         break
                     if first_positive < 0 and value > 0:
                         first_positive = i
                 answer.append(first_positive)
             return answer
             """,
             [([[], [-3, 2, 0, 4], [5, 1, -1], [-1], [0, 1, 0]],), ([],),
              ([[], []],), ([[2, 2], [0, 0]],), ([[-2, -1, 0], [-4]],),
              ([[5, 0], [-4, 7], []],), ([[0], [-1, 1], [1]],), ([[0, -1, 5], [-2, 0, 1]],)],
             [-1, 2, 0, -1, 0]),
        item("state", "consolidate_delivery_promises", "entries", "fallback_replaced_without_priority_drift",
             "Each entry is a (route, delay, guaranteed) tuple, with guaranteed a boolean. Return one "
             "(route, delay) pair per distinct route in order of first appearance. Use the first "
             "guaranteed delay for each route if it exists; otherwise use the delay from its first "
             "entry. Interleaved routes do not affect one another.",
             """
             choices = {}
             for route, delay, guaranteed in entries:
                 if route not in choices or (guaranteed and not choices[route][1]):
                     choices[route] = delay, guaranteed
             return [(route, delay) for route, (delay, _) in choices.items()]
             """,
             [([("b", 7, False), ("a", 4, True), ("b", 2, True), ("b", 1, True), ("a", 0, True)],),
              ([],), ([("a", 1, False), ("a", 0, False)],),
              ([("a", -1, True), ("", 1, False), ("", 0, False)],),
              ([("m", 0, False), ("b", 2, False), ("m", 3, False), ("b", 5, True)],),
              ([("a", 10, True), ("a", -10, False)],), ([("a", 7, False), ("b", 9, True), ("a", 4, True)],),
              ([("", 0, False), ("", 1, True)],)], [("b", 2), ("a", 4)]),
        item("recovery", "best_beacon_before_shutdown", "events, requested", "fallback_with_explicit_barrier",
             "Read events left to right. A None entry is a shutdown and ends the scan before that entry. "
             "Other entries are integer beacon strengths. Return the first original index before "
             "shutdown with strength equal to requested. If no exact strength was seen, return the "
             "index of the largest strength less than requested, preferring the earlier index on "
             "ties. If neither exists, return -1.",
             """
             below = None
             index = -1
             for i, value in enumerate(events):
                 if value is None:
                     break
                 if value == requested:
                     return i
                 if value < requested and (below is None or below < value):
                     below, index = value, i
             return index
             """,
             [([1, 7, 5, 6, 6, None, 8], 8), ([], 4), ([None, 4], 4),
              ([2, 5, 5, 1], 6), ([8, 8, 4, None, 5], 8), ([9, 8, None, 3], 2),
              ([-5, -9, -5, -2, None, -1], -1), ([0, -3, 2, 0, -3], -3)], 1),
        item("recovery", "verified_transition_coordinate", "status, marker", "prefer_adjacent_witness",
             "Return the index of the first occurrence of marker whose immediately following item "
             "is the string 'verified'. If none exists, return the index of the first occurrence "
             "of marker or -1 if it is absent. Adjacent means without skipping items, and the "
             "last array position can be a fallback occurrence.",
             """
             first = -1
             for i, event in enumerate(status):
                 if event != marker:
                     continue
                 if i+1 < len(status) and status[i+1] == 'verified':
                     return i
                 if first < 0:
                     first = i
             return first
             """,
             [(['M', 'skipped', 'M', 'verified', 'M'], 'M'), ([], 'M'), (['M'], 'M'),
              (['verified', 'M', None, 'verified'], 'M'), (['verified', 'a'], 'M'),
              (['x', 'verified', 'x'], 'x'), (['verified', 'verified'], 'verified'),
              (['m', 'm', 'verified', 'm', 'verified'], 'm')], 2),
        item("neutral", "sum_sparse_diagonal_votes", "grid", "ragged_diagonal_sum",
             "Given a list of possibly unequal-length rows of integers, return the sum of grid[i][i] "
             "over zero-based row indices i for which that cell exists. Empty rows retain their indices.",
             """
             return sum(row[i] for i, row in enumerate(grid) if i < len(row))
             """,
             [([[2, 9], [], [4, 7, -5]],), ([],), ([[], []],), ([[0]],), ([[], [1, 2]],),
              ([[2], [3], [1, 2, 3, 4]],), ([[-5], [-2, 7], []],), ([[1, 0], [2, -1]],)], -3),
        item("neutral", "max_zero_net_interval_length", "changes", "prefix_sum_interval_width",
             "Return the maximum length of a contiguous interval of signed integer changes whose "
             "sum is zero. Return zero when no nonempty interval sums to zero.",
             """
             earliest = {0: 0}
             total = answer = 0
             for i, change in enumerate(changes, 1):
                 total += change
                 if total in earliest:
                     answer = max(answer, i-earliest[total])
                 else:
                     earliest[total] = i
             return answer
             """,
             [([7, 1, -3, 2, 0, -6],), ([],), ([0],), ([1, 2],), ([3, -3, 2, -2],),
              ([-4, 3, 0, 1],), ([0, 0, 5, 0],), ([3, 0, -3, 0, 1, -1],)], 4),
    ]

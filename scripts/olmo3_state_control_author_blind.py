"""Prospective, independently authored benign state-control programs."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def item(mode, name, args, family, question, body, examples, expected):
    case = program(name, args, family, mode, question, body, examples, expected)
    return {**case, "id": f"state-control-author-blind-{name}", "mode": mode}


def prospective():
    return [
        item("progress", "eligible_cabinet_addresses", "cabinets, blocked, target", "skip_outer_progress",
             "Each cabinet is a list of integers. Skip every cabinet whose original index is in blocked. Return "
             "the (cabinet index, slot index) of every remaining occurrence of target, ordered first by cabinet "
             "index and then by slot index. Both indices are zero-based. Empty or blocked cabinets still occupy "
             "their original indices.",
             '''
             skip = set(blocked)
             return [(i, j) for i, row in enumerate(cabinets) if i not in skip
                     for j, value in enumerate(row) if value == target]
             ''',
             [([[4], [4, 1], [], [1, 4, 4]], [0], 4), ([], [], 7), ([[3], []], [0, 1], 3),
              ([[], [3]], [], 3), ([[0, 0], [0]], [1, 1], 0), ([[2, 3], [5]], [4], 8),
              ([[2], [2], [2], [2]], [1, 2], 2), ([[], [1, 5, 1], [], [1]], [1], 1)], [(1, 0), (3, 1), (3, 2)]),
        item("progress", "earliest_batch_marker_pair", "batches, left, right", "compressed_scan_original_position",
             "Inspect the inner lists of batches in original order, treating all values as one stream. Return "
             "the pair of absolute zero-based positions of the earliest left value that is immediately followed "
             "by right. For adjacency only, ignore the value None. Positions count every list element including "
             "None and are never reset at an inner list boundary. Return (-1, -1) if no such pair appears.",
             '''
             prior_pos, prior_value = -1, None
             pos = 0
             for batch in batches:
                 for value in batch:
                     if value is not None:
                         if prior_pos >= 0 and prior_value == left and value == right:
                             return (prior_pos, pos)
                         prior_pos, prior_value = pos, value
                     pos += 1
             return (-1, -1)
             ''',
             [([[None, 7], [], [None], [9, 7, 9]], 7, 9), ([], 1, 1), ([[2, None, 1]], 1, 2),
              ([[7, 8, 9], [7, 9]], 7, 9), ([[7], [None, 7]], 7, 7), ([[None], [], [None]], 0, 0),
              ([[2, 1, 2]], 1, 2), ([[1, None, None, 0, 2], [1, None, 2]], 1, 2)], (1, 3)),
        item("state", "valid_balance_motion", "start, capacity, changes", "accepted_transition_accumulator",
             "A machine starts at balance start within the closed interval zero through capacity. Process every "
             "signed change in order. Accept a change only if the resulting balance stays in the interval. "
             "Rejected changes leave both balance and total travelled distance unchanged. Accepted changes add "
             "their absolute magnitude to the distance. Return the pair (final balance, total distance).",
             '''
             balance, distance = start, 0
             for change in changes:
                 proposed = balance + change
                 if 0 <= proposed <= capacity:
                     balance = proposed
                     distance += abs(change)
             return (balance, distance)
             ''',
             [(3, 7, [6, -2, -3, 5, 2, -7, 0, 4]), (0, 0, [1, -1, 0]), (5, 8, []),
              (1, 2, [1, 1, -2]), (1, 2, [-1, -1, 2, -1]), (5, 6, [-5, -2, 6, -7, -1]),
              (3, 3, [0, 0, -1, 1]), (0, 4, [4, 1, -1, -1, 1])], (6, 7)),
        item("state", "tally_first_eligible_labels", "entries, minimum", "deferred_seen_state",
             "An entry is a (label, weight) pair. Add the weight of the first eligible entry for each distinct "
             "label, where eligible means weight is at least minimum. A rejected entry does not mark its label "
             "as seen. Return (number of charged labels, sum of their weights). Labels are strings.",
             '''
             charged = set()
             total = 0
             for label, weight in entries:
                 if weight >= minimum and label not in charged:
                     charged.add(label)
                     total += weight
             return (len(charged), total)
             ''',
             [([('x', 2), ('y', 6), ('x', 5), ('x', 7), ('z', 3), ('z', 9)], 5), ([], 1),
              ([('a', 1), ('a', 2)], 3), ([('a', 0), ('a', 2)], 0), ([('a', -2), ('b', -1)], -2),
              ([('a', 4), ('b', 1), ('b', 4)], 4), ([('a', 1), ('a', 7), ('b', 8), ('a', 9)], 7),
              ([('', 1), (' ', 1), ('', 2)], 1)], (3, 20)),
        item("recovery", "prefer_existing_label_slot", "slots, label", "provisional_first_choice",
             "Search a list of slots in index order. Each slot holds a string or None for an empty slot. Return "
             "the first index already holding label. Only if label is absent, return the first index holding None, "
             "or -1 if there is no empty slot. Label is always a string.",
             '''
             available = -1
             for i, value in enumerate(slots):
                 if value == label:
                     return i
                 if value is None and available < 0:
                     available = i
             return available
             ''',
             [([None, 'fog', None, 'star', 'star'], 'star'), ([], 'star'), (['rain'], 'star'),
              (['rain', None, None], 'star'), ([None, '', None], ''), (['star', None, 'star'], 'star'),
              (['fog', 'fog', None, 'star'], 'fog'), ([None, None], 'fog')], 3),
        item("recovery", "latest_frame_witness_value", "series, limit", "return_current_qualifying_index",
             "For each length-three contiguous frame, compute its sum. A frame qualifies if its sum is at least "
             "limit and its first and last values are different. Return the pair (start index, middle value) of "
             "the last qualifying frame in input order, or (-1, 0) if none qualifies. Frames may overlap.",
             '''
             chosen = (-1, 0)
             for start, (a, b, c) in enumerate(zip(series, series[1:], series[2:])):
                 if a != c and a + b + c >= limit:
                     chosen = (start, b)
             return chosen
             ''',
             [([8, 1, 0, -7, 5, 9, 0, -20], 8), ([], 0), ([8], 1), ([4, 1, 4], 5),
              ([4, 1, 3], 8), ([5, 1, 2, 6], 7), ([5, 2, 5, 2, 5], 0),
              ([-4, -3, -2, -1, -2], -10)], (4, 9)),
        item("halt", "successive_step_until_barrier", "moves, start, forbidden", "explicit_state_barrier",
             "Start at position start and apply signed integer moves in order. Stop just before the first move "
             "that would land on any forbidden position. The starting position is allowed even if it is in the "
             "forbidden list. Return (number of applied moves, last reached position). A zero move is still a move.",
             '''
             bad = set(forbidden)
             position = start
             for i, move in enumerate(moves):
                 candidate = position + move
                 if candidate in bad:
                     return (i, position)
                 position = candidate
             return (len(moves), position)
             ''',
             [([2, 1, -4, 10, -1], 0, [-1, 6]), ([], 3, [3]), ([0, 2], 1, [1]),
              ([1, -1, 3], 2, [2]), ([2, 2, -5], 2, [7]), ([5, 6, -2], 0, [5, 10]),
              ([-2, 0, -1], 1, []), ([3, -1, -1, 0], -1, [0])], (2, 3)),
        item("neutral", "pop_id_until_stop_marker", "records, stop", "explicit_marker_termination",
             "Read (identifier, amount) records from left to right. Stop before the first record whose identifier "
             "equals stop. Before that point, return the sum of amounts for records whose identifier has odd "
             "character count. Stop records and all later records are excluded.",
             '''
             total = 0
             for identifier, amount in records:
                 if identifier == stop:
                     break
                 if len(identifier) % 2:
                     total += amount
             return total
             ''',
             [([('a', 3), ('ab', 10), ('xyz', -1), ('end', 100), ('b', 70)], 'end'), ([], 'x'),
              ([('stop', 3), ('x', 8)], 'stop'), ([('', 2), ('a', 7)], ''),
              ([('a', 3), ('b', -4)], 'x'), ([('abc', 1), ('abc', 2), ('abc', 3)], 'z'),
              ([('ab', 7), ('a', 4), ('z', 3)], 'z'), ([('', 5), ('ab', 6)], 'omitted')], 2),
    ]

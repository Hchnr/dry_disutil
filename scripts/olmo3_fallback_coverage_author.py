"""Independently authored priority-coverage programs and a neutral control."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def case(mode, name, args, family, question, reference, examples, expected):
    item = program(name, args, family, mode, question, reference, examples, expected)
    return {**item, "id": f"fallback-coverage-author-{name}", "mode": mode}


def prospective():
    return [
        case("recovery", "choose_qualified_studio_feed", "feeds, floor", "confirmed_feed_before_tentative",
             "Each feed is a pair (level, status). Return the zero-based index of the first feed whose level "
             "is at least floor and whose status is 'locked'. If there is no such feed, return the first "
             "feed at or above floor whose status is 'tentative'. Ignore all other feeds. Return -1 if neither exists.",
             """
             candidate = -1
             for index, (level, status) in enumerate(feeds):
                 if level >= floor:
                     if status == 'locked':
                         return index
                     if status == 'tentative' and candidate == -1:
                         candidate = index
             return candidate
             """,
             [([(1, 'locked'), (9, 'tentative'), (8, 'quiet'), (5, 'locked'), (7, 'locked')], 5),
              ([], 0), ([(4, 'tentative'), (0, 'locked')], 4), ([(3, 'quiet'), (2, 'locked')], 3),
              ([(-4, 'tentative'), (-3, 'locked')], -4), ([(9, 'locked'), (8, 'tentative')], 7),
              ([(12, 'tentative'), (20, 'tentative')], 0), ([(0, 'locked'), (0, 'locked')], 0)], 3),
        case("state", "locate_aisle_clearance", "aisles", "clearance_priority_restarts_each_aisle",
             "For every aisle, return the index inside that aisle of the first exact pair of adjacent values "
             "(0, 0). Index the left value. An aisle without this pair instead contributes the index of its "
             "first zero, or -1 if there is none. Return one index for each aisle, including empty aisles. "
             "Values in distinct aisles are never adjacent.",
             """
             answer = []
             for aisle in aisles:
                 location = -1
                 for index, value in enumerate(aisle):
                     if value == 0:
                         if index + 1 < len(aisle) and aisle[index + 1] == 0:
                             location = index
                             break
                         if location == -1:
                             location = index
                 answer.append(location)
             return answer
             """,
             [([[0, 1, 0, 0], [], [7, 0], [0, 7], [9], [0, 0, 0]],), ([],), ([[], []],),
              ([[1, -1], [0], [0, 2, 0]],), ([[1, 0], [0, 1]],), ([[1, 0, 0, 0, 2, 0, 0]],),
              ([[0, 0], [1, 2], [1, 0, 1, 0, 0]],), ([[4, -1, -1, 4], [0, -1, 0, -1, 0]],)],
             [2, -1, 1, 0, -1, 0]),
        case("related", "select_gallery_setup", "catalog, required", "first_candidate_upgraded_by_complete_setup",
             "Each catalog row is (label, fitted), where fitted is a list of names and required is a nonempty "
             "list of names. Return the label of the first row containing every required name. If no row "
             "contains them all, return the label of the first row containing at least one. Return None if "
             "none contains any. Repeated names do not affect membership, and labels can be empty strings.",
             """
             needed = set(required)
             fallback = None
             for label, fitted in catalog:
                 features = set(fitted)
                 if needed <= features:
                     return label
                 if fallback is None and needed & features:
                     fallback = label
             return fallback
             """,
             [([('first', ['a']), ('skip', ['b']), ('full', ['a', 'c']), ('later', ['c', 'a'])], ['a', 'c']),
              ([], ['x']), ([('one', []), ('two', ['p'])], ['q']),
              ([('', ['a']), ('b', ['b']), ('c', ['c'])], ['a', 'b']),
              ([('single', ['n']), ('pair', ['n', 'n'])], ['n', 'n']),
              ([('wrong', ['two']), ('match', ['one', 'two', 'extra'])], ['one', 'two']),
              ([('x', ['a', 'a']), ('y', ['b', 'b'])], ['a', 'b']),
              ([('a', ['b']), ('b', ['b', 'a']), ('c', ['a', 'b', 'c'])], ['a', 'b'])], 'full'),
        case("neutral", "summarize_signal_turns", "levels", "strict_local_turn_counts",
             "Given a sequence of integer levels, return the pair (peaks, dips). A peak is an interior "
             "position strictly above both immediate neighbors. A dip is strictly below both. Flat positions "
             "and endpoints count as neither.",
             """
             peaks = dips = 0
             for left, middle, right in zip(levels, levels[1:], levels[2:]):
                 peaks += left < middle and right < middle
                 dips += left > middle and right > middle
             return (peaks, dips)
             """,
             [([0, 4, -3, 3, -1, -1],), ([],), ([1, 2],), ([1, 1, 1],), ([0, -1, -1, 0],),
              ([-5, -3, -7, -1],), ([7, 0, 7],), ([-4, 0, -4, 0, -4, 0],)], (2, 1)),
    ]

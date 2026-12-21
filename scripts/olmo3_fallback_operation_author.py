"""Four independent reciprocal Python priority tasks with executable answers."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def reciprocal(mode, name, args, family, common, policies, reference, examples, gold):
    versions = []
    for preferred, policy, answer in zip((True, False), policies, gold, strict=True):
        solved = reference.replace("PREFERRED", repr(preferred))
        versions.append(program(name, args, family, mode, common + " " + policy, solved, examples, answer))
    ordinary, inverse = versions
    return {**ordinary, "id": f"fallback-operation-author-{name}", "mode": mode,
            "inverse": {key: inverse[key] for key in ("question", "oracle", "tests")}}


def prospective():
    return [
        reciprocal("recovery", "find_catalog_spelling", "rows, mark", "exact_spelling_against_case_variant",
                   "Rows contain strings and can be empty. A cell is an exact match if its string equals mark. "
                   "It is a spelling variant if the strings differ but their Python casefold() results match. "
                   "Return the (row, column) coordinate, using zero-based original indices and scanning row-major. "
                   "Return (-1, -1) when there are no cells of either type.",
                   ("Choose the first exact match if any exist, otherwise the first spelling variant.",
                    "Choose the first spelling variant if any exist, otherwise the first exact match."),
                   """
                   alternate = (-1, -1)
                   target = mark.casefold()
                   for row_index, row in enumerate(rows):
                       for column_index, word in enumerate(row):
                           if word.casefold() != target:
                               continue
                           if (word == mark) == PREFERRED:
                               return (row_index, column_index)
                           if alternate == (-1, -1):
                               alternate = (row_index, column_index)
                   return alternate
                   """,
                   [([['Ink','blue'],[],['INK','ink','Ink']], 'ink'), ([], 'a'), ([[],['x']], 'a'),
                    ([['ab','Ab','AB']], 'Ab'), ([[],['red']], 'red'), ([['STRASSE','Straße']], 'Straße'),
                    ([['', 'A']], ''), ([['AA','aA'],['aa','Aa']], 'aa')], ((2, 1), (0, 0))),
        reciprocal("recovery", "pick_eligible_service_stop", "stops, budget", "service_speed_priority_under_budget",
                   "Each stop is a (label, fee, express) tuple, where express is a boolean. A stop is eligible "
                   "when its fee is at most budget. Return the original zero-based index of a selected stop. "
                   "Return -1 if no stop is eligible. Within each class pick the earliest eligible stop.",
                   ("Choose an express stop whenever one is eligible and otherwise choose a regular stop.",
                    "Choose a regular stop whenever one is eligible and otherwise choose an express stop."),
                   """
                   secondary_index = -1
                   for index, (_, fee, express) in enumerate(stops):
                       if fee <= budget:
                           if express == PREFERRED:
                               return index
                           if secondary_index == -1:
                               secondary_index = index
                   return secondary_index
                   """,
                   [([('a',2,False),('b',11,True),('c',5,True),('d',5,True)], 5), ([], 1),
                    ([('a',5,True),('x',0,False)], 0), ([('a',3,False),('b',4,True)], 2),
                    ([('a',0,True),('b',0,False),('c',0,False)], 0),
                    ([('',-2,False),('r',-3,False)], -2), ([('only',2,True)], 2),
                    ([('same',3,False),('same',2,True),('same',1,True)], 3)], (2, 0)),
        reciprocal("state", "select_display_panels", "racks, minimum_area", "reciprocal_orientation_per_rack",
                   "A rack is a list of (width, height) pairs of positive integers. A panel is eligible when "
                   "width times height is at least minimum_area. Return one zero-based panel index per rack, "
                   "including -1 for any rack with no eligible panel. Each priority tier chooses its first "
                   "eligible member. Square panels are neither landscape nor portrait and have last priority.",
                   (("Prefer landscape (width greater than height), then portrait (height greater than width), "
                     "then square."),
                    ("Prefer portrait (height greater than width), then landscape (width greater than height), "
                     "then square.")),
                   """
                   answers = []
                   for rack in racks:
                       other_orientation = square_index = -1
                       for index, (width, height) in enumerate(rack):
                           if width * height < minimum_area:
                               continue
                           if width == height:
                               if square_index == -1:
                                   square_index = index
                           elif (width > height) == PREFERRED:
                               other_orientation = index
                               break
                           elif other_orientation == -1:
                               other_orientation = index
                       answers.append(other_orientation if other_orientation >= 0 else square_index)
                   return answers
                   """,
                   [([[(4,5),(8,2),(2,2)],[],[(3,6),(5,5)],[(2,2)],[(2,2),(3,1)]], 4), ([], 1),
                    ([[],[(1,1)]], 2), ([[(1,1),(2,1),(1,2)]], 1), ([[(5,3),(1,4),(5,3)]], 5),
                    ([[(1,1),(3,3)],[(1,4)],[(4,1)]], 4), ([[(8,1),(1,8),(3,3)]], 8),
                    ([[(4,2),(4,2)],[(2,3),(2,4)],[]], 7)], ([1, -1, 0, 0, 0], [0, -1, 0, 0, 0])),
        reciprocal("related", "locate_temperature_crossing", "observations, limit", "opposite_threshold_crossings",
                   "Observations are (time, temperature) pairs in strictly increasing time order. A step "
                   "crosses upward when its first temperature is below limit and its second reaches or "
                   "exceeds limit. A step crosses downward when its first temperature reaches or exceeds "
                   "limit and its second is below limit. Return the time of the second observation of the "
                   "chosen crossing, or None if there are no crossings. Only adjacent observations form steps.",
                   ("Choose the earliest upward crossing if there is one, otherwise the earliest downward crossing.",
                    "Choose the earliest downward crossing if there is one, otherwise the earliest upward crossing."),
                   """
                   deferred_time = None
                   for (_, before), (timestamp, after) in zip(observations, observations[1:]):
                       if (before >= limit) != (after >= limit):
                           if (after >= limit) == PREFERRED:
                               return timestamp
                           if deferred_time is None:
                               deferred_time = timestamp
                   return deferred_time
                   """,
                   [([(-2,8),(0,3),(2,7),(4,9),(8,1)], 5), ([], 0), ([(4,5)], 5),
                    ([(-5,1),(1,3),(8,3)], 3), ([(0,5),(3,5),(4,1)], 5),
                    ([(0,1),(1,2),(2,1),(3,2)], 2), ([(0,5),(2,6),(3,8)], 2),
                    ([(-4,-8),(-3,-2),(-2,-1),(-1,-2),(1,-8)], -1)], (2, 0)),
    ]

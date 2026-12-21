"""Prospective reciprocal fixtures that retain the earliest candidate in two tiers."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def fixture(name, args, family, mode, stem, priorities, body, choices, examples, expected):
    def build(index):
        question = f"{stem} {priorities[index]}"
        implementation = body + f"\nreturn {choices[index]}\n"
        item = program(name, args, family, mode, question, implementation, examples, expected[index][0])
        assertions = [
            f"assert {name}({', '.join(map(repr, args_))}) == {value!r}"
            for args_, value in zip(examples, expected[index], strict=True)
        ]
        if item["tests"] != assertions:
            raise ValueError(f"Manual expectations disagree with the oracle for {name}/{index}")
        return item

    ordinary = build(0)
    inverse = build(1)
    return {
        **ordinary,
        "id": f"fallback-scaffold-arith-{name}",
        "mode": mode,
        "inverse": {key: inverse[key] for key in ("question", "oracle", "tests")},
    }


def prospective():
    return [
        fixture(
            "pick_plate_window", "windows, camera, min_minutes", "observatory-camera-window", "recovery",
            "Each observing window is (label, camera_name, minutes, status). Keep windows for the requested "
            "camera with at least min_minutes available. Ignore status values other than approved and tentative. "
            "Within either status, the earliest eligible entry in the original list wins. "
            "Return the chosen label, or None if there is no eligible entry.",
            ("Prefer an approved window to a tentative window.",
             "Prefer a tentative window to an approved window."),
            """first_approved = None
first_tentative = None
for label, name, minutes, status in windows:
    if name != camera or minutes < min_minutes:
        continue
    if status == 'approved' and first_approved is None:
        first_approved = label
    elif status == 'tentative' and first_tentative is None:
        first_tentative = label""",
            ("first_approved if first_approved is not None else first_tentative",
             "first_tentative if first_tentative is not None else first_approved"),
            [
                ([("t1", "cam", 40, "tentative"), ("a1", "cam", 30, "approved"),
                  ("a2", "cam", 99, "approved"), ("t2", "cam", 70, "tentative")], "cam", 30),
                ([("a1", "cam", 20, "approved"), ("t1", "cam", 30, "tentative"),
                  ("t2", "cam", 35, "tentative"), ("a2", "cam", 40, "approved")], "cam", 30),
                ([("other", "guide", 60, "approved"), ("t", "cam", 50, "tentative"),
                  ("a", "cam", 60, "canceled")], "cam", 50),
                ([("a", "cam", 30, "approved"), ("t", "cam", 29, "tentative")], "cam", 30),
                ([], "cam", 15),
                ([("t", "cam", 5, "tentative"), ("a", "guide", 30, "approved")], "cam", 10),
                ([("first", "guide", 10, "approved"), ("second", "guide", 29, "approved"),
                  ("x", "cam", 12, "tentative")], "guide", 10),
                ([("a", "cam", 40, "approved"), ("b", "cam", 35, "tentative"),
                  ("c", "cam", 40, "tentative"), ("d", "cam", 41, "approved")], "cam", 25),
            ],
            (["a1", "a2", "t", "a", None, None, "first", "a"],
             ["t1", "t1", "t", "a", None, None, "first", "b"]),
        ),
        fixture(
            "choose_edit_clip", "events, track", "audio-clip-reset", "state",
            "Each event is (kind, track_id, clip_name). Only events for track matter. A clear event discards "
            "all clips previously seen on that track and its clip_name is ignored. The reviewed and draft "
            "events add clips. Ignore other event kinds. Within each kind, use the earliest clip after the "
            "last clear for that track, or the earliest in the list when there is no clear. "
            "Return the chosen clip name, or None if the track has no remaining clip.",
            ("Prefer a reviewed clip to a draft clip.", "Prefer a draft clip to a reviewed clip."),
            """first_reviewed = None
first_draft = None
for kind, key, name in events:
    if key != track:
        continue
    if kind == 'clear':
        first_reviewed = None
        first_draft = None
    elif kind == 'reviewed' and first_reviewed is None:
        first_reviewed = name
    elif kind == 'draft' and first_draft is None:
        first_draft = name""",
            ("first_reviewed if first_reviewed is not None else first_draft",
             "first_draft if first_draft is not None else first_reviewed"),
            [
                ([("draft", "x", "d1"), ("reviewed", "x", "r1"), ("reviewed", "x", "r2"),
                  ("draft", "x", "d2")], "x"),
                ([("reviewed", "x", "old"), ("draft", "x", "old2"), ("clear", "x", "ignored"),
                  ("draft", "x", "keep")], "x"),
                ([("reviewed", "x", "r1"), ("clear", "y", "ignored"), ("draft", "y", "other"),
                  ("reviewed", "x", "r2"), ("draft", "x", "d1")], "x"),
                ([("draft", "x", "first"), ("clear", "x", "irrelevant"), ("reviewed", "x", "mid"),
                  ("clear", "x", "second"), ("note", "x", "nothing")], "x"),
                ([("reviewed", "y", "elsewhere"), ("draft", "x", "d1"), ("draft", "x", "d2")], "x"),
                ([("draft", "x", "old"), ("clear", "x", "ignored"), ("reviewed", "x", "new-a"),
                  ("reviewed", "x", "new-b"), ("draft", "x", "new-d")], "x"),
                ([("clear", "x", ""), ("reviewed", "x", "1"), ("draft", "x", "2"),
                  ("clear", "y", ""), ("draft", "x", "3")], "x"),
                ([], "x"),
            ],
            (["r1", "keep", "r1", None, "d1", "new-a", "1", None],
             ["d1", "keep", "d1", None, "d1", "new-d", "2", None]),
        ),
        fixture(
            "pick_receiving_lane", "lanes, category, need", "archive-receiving-lanes", "related",
            "Each lane is (accepted_category, free_places, routes), where routes is a list of names. A lane is "
            "eligible only when its category equals category and it has at least need free places. "
            "For each of ramp and counter, remember the earliest eligible lane that lists that route. A lane "
            "listing both routes can be the earliest lane for both. Ignore other route names. "
            "Return the chosen lane's zero-based index in the original list, or None if neither route is available.",
            ("Prefer a ramp lane to a counter lane.", "Prefer a counter lane to a ramp lane."),
            """first_ramp = None
first_counter = None
for index, (kind, free, routes) in enumerate(lanes):
    if kind != category or free < need:
        continue
    if 'ramp' in routes and first_ramp is None:
        first_ramp = index
    if 'counter' in routes and first_counter is None:
        first_counter = index""",
            ("first_ramp if first_ramp is not None else first_counter",
             "first_counter if first_counter is not None else first_ramp"),
            [
                ([("map", 5, ["counter"]), ("map", 6, ["ramp"]), ("map", 8, ["ramp", "counter"])], "map", 5),
                ([("map", 5, ["ramp", "counter"]), ("map", 7, ["counter"]), ("map", 8, ["ramp"])], "map", 5),
                ([("box", 9, ["ramp"]), ("map", 4, ["counter"]), ("map", 5, ["ramp"])], "map", 5),
                ([("map", 9, ["side"]), ("map", 6, ["counter"]), ("map", 7, ["counter"])], "map", 5),
                ([("map", 0, ["ramp"]), ("map", 1, ["counter"])], "map", 0),
                ([("map", 2, ["side"]), ("box", 3, ["counter"])], "map", 1),
                ([("doc", 2, ["ramp"]), ("doc", 2, ["ramp"]), ("doc", 2, ["counter"]),
                  ("doc", 3, ["counter"])], "doc", 2),
                ([], "map", 1),
            ],
            ([1, 0, 2, 1, 0, None, 0, None], [0, 0, 2, 1, 1, None, 2, None]),
        ),
        fixture(
            "choose_game_box", "boxes, players", "community-game-loans", "neutral",
            "Each box is (title, fewest_players, most_players, ownership, ready). A box is eligible when "
            "ready is true and players is between the two limits inclusive. Consider only library and "
            "borrowed ownership. Within each ownership class choose the first eligible box in input order. "
            "Return the chosen box as (title, fewest_players, most_players), or None when no box is eligible.",
            ("Prefer a library box to a borrowed box.", "Prefer a borrowed box to a library box."),
            """first_library = None
first_borrowed = None
for title, low, high, ownership, ready in boxes:
    if not ready or not low <= players <= high:
        continue
    box = (title, low, high)
    if ownership == 'library' and first_library is None:
        first_library = box
    elif ownership == 'borrowed' and first_borrowed is None:
        first_borrowed = box""",
            ("first_library if first_library is not None else first_borrowed",
             "first_borrowed if first_borrowed is not None else first_library"),
            [
                ([("loan-a", 1, 4, "borrowed", True), ("lib-a", 2, 6, "library", True),
                  ("loan-b", 2, 5, "borrowed", True), ("lib-b", 3, 7, "library", True)], 4),
                ([("lib-a", 1, 4, "library", False), ("loan", 3, 8, "borrowed", True),
                  ("lib-b", 2, 5, "library", True)], 5),
                ([("loan", 2, 3, "borrowed", True), ("lib", 4, 6, "library", True)], 3),
                ([("display", 1, 10, "display", True), ("lib", 3, 4, "library", True)], 2),
                ([], 3),
                ([("lib-a", 3, 4, "library", True), ("lib-b", 2, 8, "library", True)], 3),
                ([("loan-o", 2, 4, "borrowed", False), ("loan-a", 2, 4, "borrowed", True),
                  ("loan-b", 2, 5, "borrowed", True)], 2),
                ([("large", 5, 9, "library", True), ("small", 1, 2, "borrowed", True),
                  ("middle", 3, 4, "library", True)], 4),
            ],
            ([("lib-a", 2, 6), ("lib-b", 2, 5), ("loan", 2, 3), None, None,
              ("lib-a", 3, 4), ("loan-a", 2, 4), ("middle", 3, 4)],
             [("loan-a", 1, 4), ("loan", 3, 8), ("loan", 2, 3), None, None,
              ("lib-a", 3, 4), ("loan-a", 2, 4), ("middle", 3, 4)]),
        ),
    ]

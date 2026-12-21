"""Independent two-wording arithmetic with an exact oracle for each authored answer."""

from fractions import Fraction
from itertools import product
from statistics import median


def _transform(start, *operations):
    """Replay axis reflections, a quarter-turn, swaps and translations in order."""
    x, y = start
    for name, *args in operations:
        if name == "vertical":
            x = -x
        elif name == "horizontal":
            y = -y
        elif name == "swap":
            x, y = y, x
        elif name == "clockwise":
            x, y = y, -x
        elif name == "translate":
            dx, dy = args
            x, y = x + dx, y + dy
        else:
            raise ValueError(f"Unknown coordinate operation {name}")
    return x, y


def _walk(direction, legs):
    x = y = 0
    dx, dy = direction
    for turn, distance in legs:
        if turn == "left":
            dx, dy = -dy, dx
        elif turn == "right":
            dx, dy = dy, -dx
        elif turn != "straight":
            raise ValueError(f"Unknown turn {turn}")
        x += dx * distance
        y += dy * distance
    return abs(x) + abs(y)


def _pair_sums(ab, bc, ac):
    return Fraction(ab + ac - bc, 2), Fraction(ab + bc - ac, 2), Fraction(ac + bc - ab, 2)


def _unique(solutions):
    (result,) = solutions
    return result


def fixtures():
    """Return 36 (family, id, wording_a, wording_b, answer) tuples."""
    a, b, _ = _pair_sums(44, 50, 38)
    p, _, r = _pair_sums(45, 52, 57)
    tile_a = _transform((1, 4), ("swap",), ("translate", 3, 0))
    tile_b = _transform((7, 1), ("clockwise",), ("translate", -2, 5))
    cases = (
        (
            "concurrent_rates",
            "bindery_two_runs",
            (
                "Two printers start together. One prints 9 pages per minute and the other prints 6. "
                "After four minutes, the slower printer stops. How many minutes after the start will "
                "the printers have finished 105 pages in total?"
            ),
            (
                "A 105-page print job begins with a 9-page-per-minute printer and a 6-page-per-minute printer. "
                "Both work for the first four minutes. Only the faster printer handles the rest. "
                "Find the total elapsed time in minutes."
            ),
            9,
            4 + Fraction(105 - 4 * (9 + 6), 9),
        ),
        (
            "concurrent_rates",
            "labels_second_printer_joins",
            (
                "One machine prints 8 labels per minute. After it has worked for three minutes, a second "
                "machine joins and prints 12 per minute. How many minutes from the first machine's start "
                "does it take to print 124 labels?"
            ),
            (
                "The first three minutes of a 124-label job are done by an 8-label-per-minute printer alone. "
                "A 12-label-per-minute printer then runs alongside it until the job is finished. "
                "What is the full duration in minutes?"
            ),
            8,
            3 + Fraction(124 - 3 * 8, 8 + 12),
        ),
        (
            "concurrent_rates",
            "water_display_open_drain",
            (
                "A fountain tank holds 90 liters at the start. Two inlets continuously add 14 and 10 liters "
                "per minute, while an open drain releases 4 liters per minute. How many minutes until "
                "the tank holds 210 liters?"
            ),
            (
                "While two water lines fill a fountain at rates of 10 and 14 liters a minute, an outlet "
                "removes 4 liters a minute. All three run at the same time. Find how long it takes to raise "
                "the water volume from 90 to 210 liters, in minutes."
            ),
            6,
            Fraction(210 - 90, 14 + 10 - 4),
        ),
        (
            "concurrent_rates",
            "sticker_shift_switch",
            (
                "Two people worked on the sticker table one after the other, with no overlap or break. "
                "The first made 11 stickers per minute and the second made 7. Together they made 72 in "
                "8 minutes. How many minutes did the first person work?"
            ),
            (
                "For 8 minutes exactly one of two sticker makers was at work. The faster maker produced "
                "11 per minute and the slower one 7 per minute. They produced 72 in total. "
                "How many minutes were worked at the faster rate?"
            ),
            4,
            Fraction(72 - 8 * 7, 11 - 7),
        ),
        (
            "concurrent_rates",
            "weaving_one_frame_pauses",
            (
                "Two weaving frames each make ribbon at a constant rate, one at 13 centimeters per minute "
                "and the other at 7. Both run for five minutes. The slower frame then runs alone for three "
                "more minutes. How many centimeters of ribbon do they make altogether?"
            ),
            (
                "A slow frame runs for eight minutes at 7 cm per minute. During only the first five of those "
                "minutes, a second frame also runs at 13 cm per minute. What is their combined ribbon length "
                "in centimeters?"
            ),
            121,
            5 * (13 + 7) + 3 * 7,
        ),
        (
            "concurrent_rates",
            "cards_two_finish_times",
            (
                "Two card machines begin at the same time. One produces 20 cards per minute for seven minutes "
                "and stops. The other produces 13 per minute and stops twelve minutes after the start. "
                "How many cards were produced in total?"
            ),
            (
                "A pair of card presses runs concurrently until the 20-card-per-minute press has run for "
                "seven minutes. The 13-card-per-minute press keeps running for another five minutes. "
                "Find the total output in cards."
            ),
            296,
            20 * 7 + 13 * (7 + 5),
        ),
        (
            "order_statistics",
            "new_mural_votes",
            (
                "A mural survey recorded 7, 12, 19, 21, and 28 votes at five stations. Two more stations "
                "report 13 and 17 votes. What is the median of the seven station counts?"
            ),
            (
                "Seven voting stations have counts 19, 13, 7, 28, 12, 17, and 21. Sort those seven values. "
                "What is the middle value?"
            ),
            17,
            median((7, 12, 19, 21, 28, 13, 17)),
        ),
        (
            "order_statistics",
            "trimmed_reading_median",
            (
                "The readings are 3, 5, 9, 10, 16, 18, 22, and 30. Discard the smallest and largest readings. "
                "What is the median of those that remain?"
            ),
            (
                "Compute the middle of the six remaining values after the two extreme values are removed "
                "from the list 18, 3, 10, 22, 5, 30, 16, 9. What is the median?"
            ),
            13,
            median(sorted((3, 5, 9, 10, 16, 18, 22, 30))[1:-1]),
        ),
        (
            "order_statistics",
            "update_middle_observation",
            (
                "Five different measurements have median 18. The other four measurements are 8, 12, 23, "
                "and 26. Replace 26 with a new measurement of 15. What is the new median?"
            ),
            (
                "The middle of five measurements, listed in increasing order, is 18, with 8 and 12 before "
                "it and 23 and 26 after it. Drop 26 and add 15. Which value is in the middle now?"
            ),
            15,
            median((8, 12, 18, 23, 15)),
        ),
        (
            "order_statistics",
            "scoreboard_third_after_change",
            (
                "Six scores are 24, 31, 27, 31, 16, and 25. A correction replaces one of the scores of 31 "
                "with 22. What is the third highest score after the change, counting all six entries?"
            ),
            (
                "A scoreboard shows 31 twice, plus 27, 25, 24, and 16. Change one of the tied scores "
                "from 31 to 22 and rank the new entries from high to low. What is third in that ranking?"
            ),
            25,
            sorted((24, 31, 27, 22, 16, 25), reverse=True)[2],
        ),
        (
            "order_statistics",
            "median_gap_to_runner_up",
            (
                "Seven different scores have median 19. Six known scores are 5, 13, 14, 22, 25, and 31. "
                "How much larger is the second highest of the seven scores than the missing score?"
            ),
            (
                "An omitted entry among seven distinct scores brings the median to 19. The recorded entries "
                "are 31, 14, 5, 25, 13, and 22. Find the difference between the runner-up score in the full "
                "list and the omitted entry."
            ),
            6,
            sorted((5, 13, 14, 19, 22, 25, 31))[-2] - 19,
        ),
        (
            "order_statistics",
            "calibrated_median",
            (
                "Five readings are 8, 10, 12, 15, and 20. A correction changes 20 to 9. A calibration "
                "then adds 5 to every corrected reading. What is the final median?"
            ),
            (
                "Set the faulty value of 20 in the list 8, 10, 12, 15, 20 to 9. Then shift each of the "
                "five readings upward by five units. Give the median after both operations."
            ),
            15,
            median([n + 5 for n in (8, 10, 12, 15, 9)]),
        ),
        (
            "measurement_units",
            "leftover_trim_centimeters",
            (
                "A strip of trim is 2.75 meters long. Cut off 85 centimeters, then join a separate piece "
                "that is 40 centimeters long to the remaining strip. What is the resulting length in centimeters?"
            ),
            (
                "Start with 2.75 m of trim, take away 85 cm, and add a 40 cm piece. "
                "Ignoring any overlap at the join, how many centimeters of trim are there now?"
            ),
            230,
            Fraction("2.75") * 100 - 85 + 40,
        ),
        (
            "measurement_units",
            "pitcher_after_six_glasses",
            (
                "A pitcher holds 3.2 liters of water. It fills six glasses with exactly 350 milliliters "
                "each, without spilling. How many milliliters remain in the pitcher?"
            ),
            (
                "After pouring a 350 mL serving into each of six glasses, a pitcher originally filled with "
                "3.2 L has some water left. Find the volume still in the pitcher in milliliters."
            ),
            1100,
            Fraction("3.2") * 1000 - 6 * 350,
        ),
        (
            "measurement_units",
            "clay_combined_and_divided",
            (
                "Mix 1.25 kilograms of clay with another 850 grams. Remove six portions of 75 grams each. "
                "How many grams of clay are left?"
            ),
            (
                "A batch combines an 850 g piece of clay and a 1.25 kg piece. Six 75 g balls are separated "
                "from that batch. What is the mass of the unused clay, in grams?"
            ),
            1650,
            Fraction("1.25") * 1000 + 850 - 6 * 75,
        ),
        (
            "measurement_units",
            "trail_segments_still_to_walk",
            (
                "A route is 4.2 kilometers long. A walker covers 650 meters first, then another 1.35 kilometers. "
                "How many meters of the route are still ahead?"
            ),
            (
                "Subtract the two completed stretches, 1.35 km and 650 m, from a 4.2 km route. "
                "How many meters remain to be walked?"
            ),
            2200,
            (Fraction("4.2") - Fraction("1.35")) * 1000 - 650,
        ),
        (
            "measurement_units",
            "container_room_left",
            (
                "A 2.4-liter container begins with 300 milliliters. Add six scoops of 175 milliliters each, "
                "then add 0.55 liters more. How many milliliters of unused capacity remain?"
            ),
            (
                "A vessel can hold 2.4 L. It currently contains the original 300 mL plus six 175 mL pours "
                "and one 0.55 L pour. How many more milliliters would fill it to capacity?"
            ),
            500,
            (Fraction("2.4") - Fraction("0.55")) * 1000 - 300 - 6 * 175,
        ),
        (
            "measurement_units",
            "wide_ribbon_millimeters",
            (
                "A ribbon measuring 1.8 meters is joined end to end with a 35-centimeter ribbon. From the "
                "combined length, cut seventeen pieces of 65 millimeters each. Ignore losses from cutting or "
                "joining. How many millimeters remain?"
            ),
            (
                "Start with a total ribbon length of 1.8 m plus 35 cm. Use exactly 65 mm for each of "
                "17 decorations, with no other losses. Find the unused length in millimeters."
            ),
            1045,
            Fraction("1.8") * 1000 + 35 * 10 - 17 * 65,
        ),
        (
            "ordered_transforms",
            "mirror_then_move_marker",
            (
                "A marker starts at (2, -3). Reflect it across the vertical axis, then move it 5 units "
                "east and 2 units north. How many unit grid steps away from (0, 0) is it by a shortest "
                "route that uses only horizontal and vertical steps?"
            ),
            (
                "Begin with coordinates (2, -3). Negate the first coordinate, add 5 to the first "
                "coordinate, and add 2 to the second. What is the sum of the absolute values "
                "of the resulting coordinates?"
            ),
            4,
            sum(map(abs, _transform((2, -3), ("vertical",), ("translate", 5, 2)))),
        ),
        (
            "ordered_transforms",
            "north_coordinate_after_mirror",
            (
                "Starting at (-4, 1), move a mark 7 units east and 2 north, reflect it across the horizontal "
                "axis, then move it 9 units north. What is the ending vertical coordinate?"
            ),
            (
                "A point is shifted by (7, 2) from (-4, 1). Its vertical coordinate is then replaced by its "
                "negative. Finally add 9 to that coordinate. What is the final y-value?"
            ),
            6,
            _transform((-4, 1), ("translate", 7, 2), ("horizontal",), ("translate", 0, 9))[1],
        ),
        (
            "ordered_transforms",
            "walk_relative_turns",
            (
                "A person starts facing east, walks 5 blocks forward, turns left and walks 3, turns right "
                "and walks 2, then turns right and walks 4. How many blocks long is the shortest north, "
                "south, east, or west route back to the start?"
            ),
            (
                "Begin on an open square street grid, facing east. The leg lengths are 5, 3, 2, and 4 blocks. "
                "Walk straight for the first leg, and before the next three legs turn left, right, "
                "and right respectively. How far is the endpoint from the start measured in grid blocks?"
            ),
            8,
            _walk((1, 0), (("straight", 5), ("left", 3), ("right", 2), ("right", 4))),
        ),
        (
            "ordered_transforms",
            "four_left_turn_legs",
            (
                "A walker faces north at the starting point. Before each successive leg the walker "
                "turns left once. The four distances are 5, 2, 4, and 6 blocks in order. How many "
                "blocks is the shortest horizontal-and-vertical route from the endpoint back to the start?"
            ),
            (
                "On a square grid a walker begins oriented north. Four times in succession, rotate ninety "
                "degrees to the left and then go straight, using lengths 5, 2, 4, 6 in that order. "
                "Find the sum of the horizontal and vertical distances between the start and finish."
            ),
            5,
            _walk((0, 1), (("left", 5), ("left", 2), ("left", 4), ("left", 6))),
        ),
        (
            "ordered_transforms",
            "quarter_turn_shift",
            (
                "Rotate the point (2, 5) clockwise by ninety degrees around (0, 0). Then move 1 unit "
                "west and 4 units north. What is the sum of the two final coordinates?"
            ),
            (
                "The clockwise quarter-turn rule replaces (x, y) by (y, -x). Apply it to (2, 5), then "
                "subtract 1 from the new x-coordinate and add 4 to the new y-coordinate. "
                "What do the resulting coordinates add to?"
            ),
            6,
            sum(_transform((2, 5), ("clockwise",), ("translate", -1, 4))),
        ),
        (
            "ordered_transforms",
            "two_markers_separate",
            (
                "Marker A starts at (1, 4), swaps its coordinates, then moves 3 units east. Marker B starts "
                "at (7, 1), rotates clockwise by a quarter turn around (0, 0), then moves 2 units west "
                "and 5 units north. What is their final distance measured along a shortest horizontal "
                "and vertical grid route?"
            ),
            (
                "Transform (1, 4) by swapping its two coordinates before adding (3, 0). Transform (7, 1) "
                "by changing (x, y) into (y, -x) before adding (-2, 5). In units, what is the sum of "
                "the absolute differences between the final x-coordinates and the final y-coordinates?"
            ),
            11,
            sum(abs(x - y) for x, y in zip(tile_a, tile_b, strict=True)),
        ),
        (
            "fractional_flows",
            "cards_two_color_branches",
            (
                "In a set of 120 blank cards, paint two-fifths blue. Of the cards still blank, paint "
                "one-third green. How many are left blank?"
            ),
            (
                "There are 120 cards. The blue ones are two-fifths of the whole set. Of the non-blue cards, "
                "one in three is green and all the others are left blank. Count the blank cards."
            ),
            48,
            120 * (1 - Fraction(2, 5)) * (1 - Fraction(1, 3)),
        ),
        (
            "fractional_flows",
            "decorations_by_tile_size",
            (
                "Exactly half of 96 tiles are large and the other half are small. Three-eighths of the "
                "large tiles and one-quarter of the small tiles are decorated. How many tiles are undecorated?"
            ),
            (
                "A 96-tile set is evenly split between large and small. The decorated share is 3 in 8 "
                "within the large set and 1 in 4 within the small set. How many across both sets have "
                "no decoration?"
            ),
            66,
            48 * (1 - Fraction(3, 8)) + 48 * (1 - Fraction(1, 4)),
        ),
        (
            "fractional_flows",
            "priority_by_catalog_tag",
            (
                "Half of 200 catalog entries carry a blue tag. One-fifth of the blue-tagged entries "
                "and three-tenths of the untagged entries are marked for review. How many entries in "
                "all are marked for review?"
            ),
            (
                "Of 200 catalog entries, 100 are tagged and 100 are untagged. The review list contains "
                "one in five tagged entries and three in ten untagged entries. How many entries are on that list?"
            ),
            50,
            100 * Fraction(1, 5) + 100 * Fraction(3, 10),
        ),
        (
            "fractional_flows",
            "three_pass_quality_filter",
            (
                "There are 144 labels to check. One-third are checked on the first pass. On the second "
                "pass, one-quarter of those still unchecked are checked. On the third pass, half of those "
                "still unchecked are checked. How many remain unchecked?"
            ),
            (
                "A reviewer starts with 144 uninspected labels. After each pass the inspected items "
                "are set aside. Passes one, two, and three inspect respectively a third, a quarter, "
                "and a half of the labels present at the start of that pass. How many never get inspected?"
            ),
            36,
            144 * (1 - Fraction(1, 3)) * (1 - Fraction(1, 4)) * Fraction(1, 2),
        ),
        (
            "fractional_flows",
            "frames_conditioned_by_location",
            (
                "Of 180 photographs, two-thirds were taken indoors and the rest outdoors. Discard one-fifth "
                "of the indoor photographs and one-quarter of the outdoor photographs. How many photographs "
                "are kept?"
            ),
            (
                "A collection of 180 images is split into indoor and outdoor shots. The indoor group is "
                "two-thirds of the collection and keeps four in five of its shots. The outdoor group "
                "keeps three in four of its shots. Find the combined number kept."
            ),
            141,
            180 * Fraction(2, 3) * Fraction(4, 5) + 180 * Fraction(1, 3) * Fraction(3, 4),
        ),
        (
            "fractional_flows",
            "swatches_cross_branch_selection",
            (
                "One-quarter of 160 fabric swatches are wool. Three-fifths of the wool swatches and "
                "one-third of the non-wool swatches are dark. How many swatches are either wool and "
                "not dark, or dark and not wool?"
            ),
            (
                "Separate 160 swatches into wool and other material, with wool making up one-fourth. "
                "Color three in five of the wool swatches and one in three of the other swatches dark. "
                "Add the count of non-dark wool swatches to the count of dark non-wool swatches. "
                "What is the sum?"
            ),
            56,
            160 * Fraction(1, 4) * Fraction(2, 5) + 160 * Fraction(3, 4) * Fraction(1, 3),
        ),
        (
            "pairwise_totals",
            "first_crate_from_pairs",
            (
                "Crates A and B contain 34 mugs together. B and C contain 38 together, and A and C "
                "contain 30 together. How many mugs are in crate A?"
            ),
            (
                "The combined counts of three pairs of crates are A plus C = 30, B plus C = 38, "
                "and A plus B = 34. Find the single crate count for A."
            ),
            13,
            _pair_sums(34, 38, 30)[0],
        ),
        (
            "pairwise_totals",
            "inventory_from_three_pairs",
            (
                "Three trays hold beads. Trays A and B together hold 71, B and C together hold 82, "
                "and A and C together hold 91. What is the total number of beads across the three trays?"
            ),
            (
                "The bead counts for the three tray pairs are 71 for AB, 82 for BC, and 91 for AC. "
                "Count each bead once and find the total number of beads in A, B, and C."
            ),
            122,
            sum(_pair_sums(71, 82, 91)),
        ),
        (
            "pairwise_totals",
            "shelf_count_difference",
            (
                "Shelves A and B hold 44 books together, B and C hold 50 together, and A and C hold 38 "
                "together. By how many books does B exceed A?"
            ),
            (
                "Adding the book counts of each pair of shelves gives 38 for A with C, 50 for B with C, "
                "and 44 for A with B. What is shelf B's count minus shelf A's?"
            ),
            12,
            b - a,
        ),
        (
            "pairwise_totals",
            "duplicate_third_stack",
            (
                "Stacks A and B have 45 cards together, B and C have 52 together, and A and C have 57 "
                "together. How many cards would be in one copy of stack A and two copies of stack C?"
            ),
            (
                "The pair totals of three card stacks are 45 for AB, 52 for BC, and 57 for AC. "
                "Find the number of cards in A plus twice the number in C."
            ),
            89,
            p + 2 * r,
        ),
        (
            "pairwise_totals",
            "four_baskets_missing_pair",
            (
                "Baskets A and B hold 37 items together, B and C hold 43, C and D hold 56, "
                "and B and D hold 53. How many items do A and C hold together?"
            ),
            (
                "For four baskets, the combined counts are 56 for C plus D, 53 for B plus D, "
                "37 for A plus B, and 43 for B plus C. What is the count of items in A and C combined?"
            ),
            40,
            37 + _pair_sums(43, 56, 53)[1] - _pair_sums(43, 56, 53)[0],
        ),
        (
            "pairwise_totals",
            "colored_stones_weighted_counts",
            (
                "A table has red, blue, and green stones. The red count plus twice the blue count is 47. "
                "The blue and green counts together are 31, and red plus green is 42. How many stones "
                "are there altogether?"
            ),
            (
                "Let the red, blue, and green stone counts be R, B, and G. The station reports "
                "B + G = 31, R + G = 42, and R + 2B = 47. Find the total R + B + G."
            ),
            54,
            _unique(
                x + y + z
                for x, y, z in product(range(48), repeat=3)
                if x + 2 * y == 47 and y + z == 31 and x + z == 42
            ),
        ),
    )
    for _, label, _, _, expected, oracle in cases:
        if expected != oracle:
            raise ValueError(f"Integer reference disagrees with its direct oracle: {label}")
    return [record[:-1] for record in cases]

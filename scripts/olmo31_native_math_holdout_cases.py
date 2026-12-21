"""Independently authored arithmetic holdout with exact integer answers.

Each internal record ends with a literal expected answer and a corresponding
arithmetic check. Times are converted to minutes and interval end points are
used only as stated in the questions. The two packing searches enumerate the
feasible counts so that their optimization claims are checked as well.
"""


def _least_packs(total):
    return min(
        large + (total - 10 * large) // 6 for large in range(total // 10 + 1) if (total - 10 * large) % 6 == 0
    )


def _small_stacks_with_most_large(total):
    large = max(k for k in range(3, total // 11 + 1) if (total - 11 * k) % 8 == 0)
    return (total - 11 * large) // 8


def _multiples_between(first, last, step):
    return last // step - (first - 1) // step


def fixtures():
    """Return (family, id_slug, question_text, expected_integer) for 36 questions."""
    checked = (
        (
            "stock_changes",
            "bookmarks_after_packet_table",
            (
                "A library starts with 186 loose bookmarks. It takes 12 bookmarks for each of 7 gift packets "
                "and sets those packets aside. It then receives 4 cartons with 18 loose bookmarks each and "
                "discards 5 damaged loose bookmarks. How many loose bookmarks are left?"
            ),
            169,
            186 - 7 * 12 + 4 * 18 - 5,
        ),
        (
            "stock_changes",
            "seedlings_after_tray_exchange",
            (
                "A greenhouse has 5 trays with 16 seedlings each. Seven seedlings die. The greenhouse "
                "receives 3 more trays with 14 seedlings each, then gives 9 seedlings to each of two gardens. "
                "How many living seedlings remain at the greenhouse?"
            ),
            97,
            5 * 16 - 7 + 3 * 14 - 2 * 9,
        ),
        (
            "stock_changes",
            "lentil_stock_fraction_of_restock",
            (
                "A pantry begins with 96 cans of lentils. It sends out one quarter of those cans and then "
                "receives 3 cases with 14 cans each. It sends out one third of its stock after receiving "
                "the cases. How many cans remain?"
            ),
            76,
            (96 - 96 // 4 + 3 * 14) * 2 // 3,
        ),
        (
            "stock_changes",
            "paint_tubes_returned_from_teams",
            (
                "An art room starts with 132 paint tubes. It opens 4 new packs containing 9 tubes each. For "
                "two days, it hands out 17 tubes per day to each of two teams. The teams return 4 unused tubes "
                "in total. How many tubes are now in the art room's stock?"
            ),
            104,
            132 + 4 * 9 - 2 * 2 * 17 + 4,
        ),
        (
            "stock_changes",
            "cakes_after_event_returns",
            (
                "A bakery has 9 trays with 14 cakes each. It sells 38 cakes and sends another 11 to an event. "
                "The event returns 8 of the cakes it received. The bakery then adds 6 new trays with 7 cakes "
                "each. How many cakes does the bakery now have?"
            ),
            127,
            9 * 14 - 38 - 11 + 8 + 6 * 7,
        ),
        (
            "stock_changes",
            "yarn_matched_delivery",
            (
                "A craft club starts with 142 spools of yarn. It lends out 26 spools, of which exactly half "
                "are returned. It discards 17 damaged spools from its stock. A delivery then brings the same "
                "number of spools as the club has in stock at that moment. How many spools are in stock after "
                "the delivery?"
            ),
            224,
            2 * (142 - 26 + 26 // 2 - 17),
        ),
        (
            "schedule",
            "station_walk_and_first_departure",
            (
                "Trains depart every 9 minutes starting at 08:07. Marta arrives outside the station at 09:02 "
                "and walks 4 minutes to the platform. She takes the first train at or after she reaches the "
                "platform, then rides for 23 minutes. How many minutes pass from her arrival outside the "
                "station to the end of the ride?"
            ),
            31,
            ((55 + 4 + 8) // 9) * 9 + 23 - 55,
        ),
        (
            "schedule",
            "practice_before_scheduled_pickup",
            (
                "Practice starts at 10:20 and has five drills of 18 minutes each. There is one rest between "
                "each pair of consecutive drills. The rest after the third drill is 14 minutes, and each of "
                "the other rests is 7 minutes. Pickup is at 12:45. How many minutes are there between the end "
                "of practice and pickup?"
            ),
            20,
            (12 * 60 + 45) - (10 * 60 + 20) - (5 * 18 + 3 * 7 + 14),
        ),
        (
            "schedule",
            "garden_pump_active_minutes",
            (
                "A garden pump starts running at 14:00. It runs for 12 minutes, rests for 8 minutes, and "
                "repeats that cycle. By 15:13, how many minutes has the pump spent running?"
            ),
            48,
            (73 // 20) * 12 + min(73 % 20, 12),
        ),
        (
            "schedule",
            "simultaneous_two_route_departures",
            (
                "One tram route departs every 14 minutes and another every 21 minutes. Both depart at 06:00. "
                "How many later times do both routes depart together after 06:00 and at or before 08:10?"
            ),
            3,
            130 // (2 * 3 * 7),
        ),
        (
            "schedule",
            "training_day_finish_difference",
            (
                "Yesterday a group did five runs of 13 minutes each, with a 5-minute break between consecutive "
                "runs. Today it starts 12 minutes later than yesterday and each run is 2 minutes shorter. "
                "Today's second break is 4 minutes longer than yesterday's second break, and the other breaks "
                "are unchanged. How many minutes after yesterday's finish does today's session finish?"
            ),
            6,
            12 - 5 * 2 + 4,
        ),
        (
            "schedule",
            "copier_cleanup_before_appointment",
            (
                "A copier starts its first of six jobs at 16:40. Each job takes 8 minutes except the third and "
                "sixth, which each take 5 extra minutes. The copier pauses for 12 minutes after the fourth job, "
                "and cleanup takes 6 minutes after the last job. How many minutes before an 18:00 appointment "
                "does cleanup finish?"
            ),
            4,
            80 - (6 * 8 + 2 * 5 + 12 + 6),
        ),
        (
            "packing",
            "fewest_jar_packs",
            (
                "A kitchen must ship exactly 94 jars without leaving any unpacked. A full pack holds either "
                "6 or 10 jars, and a shipment can use both sizes. What is the fewest packs needed?"
            ),
            11,
            _least_packs(94),
        ),
        (
            "packing",
            "cookie_cartons_pattern",
            (
                "A bakery has 146 cookies and reserves 13 for a tasting. It fills gift cartons in order from "
                "carton 1 onward. A normal carton holds 12 cookies. Every fourth carton holds 14 instead. "
                "Cartons must be full and cannot be skipped. How many full cartons can the bakery fill?"
            ),
            10,
            (146 - 13) // 50 * 4 + min((146 - 13) % 50 // 12, 3),
        ),
        (
            "packing",
            "black_pens_after_case_filling",
            (
                "A desk has 39 red pens and 70 black pens. The clerk reserves 7 red and 3 black pens before "
                "packing. Each full case takes 4 red and 7 black pens. After filling as many full cases as "
                "possible, how many unreserved black pens are left outside the cases?"
            ),
            11,
            (70 - 3) - 7 * min((39 - 7) // 4, (70 - 3) // 7),
        ),
        (
            "packing",
            "postcard_stacks_with_large_priority",
            (
                "A shop has exactly 196 postcards to arrange in stacks of 8 or 11, with none left over. It "
                "must make at least three stacks of 11 and wants as many stacks of 11 as possible. Under "
                "that rule, how many stacks of 8 does it make?"
            ),
            8,
            _small_stacks_with_most_large(196),
        ),
        (
            "packing",
            "beads_after_paired_wreath_shipments",
            (
                "A craft shop removes 17 beads from its original supply of 220 for display. Each wreath kit "
                "needs three groups of 8 beads and two groups of 5 beads. The shop can ship only pairs of "
                "complete kits. If it ships as many pairs as possible, how many unreserved beads remain "
                "outside the shipped kits?"
            ),
            67,
            (220 - 17) % (2 * (3 * 8 + 2 * 5)),
        ),
        (
            "packing",
            "label_numbers_meeting_two_templates",
            (
                "Labels numbered 41 through 200, inclusive, are available. A label is usable if its number "
                "is divisible by both 4 and 6 and is not divisible by 9. How many labels are usable?"
            ),
            9,
            _multiples_between(41, 200, 12) - _multiples_between(41, 200, 36),
        ),
        (
            "ratio",
            "lemonade_restoring_blue_green_ratio",
            (
                "A 56-liter mixture has blue lemonade and green lemonade in the ratio 3 to 5, in that order. "
                "Twelve liters of blue lemonade are added. How many liters of green lemonade must be added "
                "to restore the original ratio?"
            ),
            20,
            (56 * 3 // 8 + 12) * 5 // 3 - 56 * 5 // 8,
        ),
        (
            "ratio",
            "shelf_stock_new_three_to_two",
            (
                "A shelf holds 96 books with fiction and nonfiction in the ratio 7 to 5, in that order. Eight "
                "fiction books and twelve nonfiction books are borrowed. How many nonfiction books must "
                "then be added to make the ratio of fiction to nonfiction 3 to 2?"
            ),
            4,
            (96 * 7 // 12 - 8) * 2 // 3 - (96 * 5 // 12 - 12),
        ),
        (
            "ratio",
            "trail_volunteer_ratio_after_leavers",
            (
                "A trail crew of 81 consists of 5 adults for every 4 teens. Eight teens leave, and no adults "
                "leave. How many adults must join so that there are exactly twice as many adults as "
                "remaining teens?"
            ),
            11,
            2 * (81 * 4 // 9 - 8) - 81 * 5 // 9,
        ),
        (
            "ratio",
            "glaze_ratio_after_uniform_spill",
            (
                "A 54-deciliter glaze mixture has red and clear glaze in the ratio 2 to 7, in that order. "
                "Exactly 9 deciliters of the same mixture are spilled. Four deciliters of red glaze are "
                "then added. How many deciliters of clear glaze must be added to restore the original ratio?"
            ),
            14,
            ((54 - 9) * 2 // 9 + 4) * 7 // 2 - (54 - 9) * 7 // 9,
        ),
        (
            "ratio",
            "seed_groups_after_transfer_and_refill",
            (
                "Three groups receive 150 seeds in the ratio 2 to 3 to 5, in group order. The third group "
                "gives 10 seeds to the first. Then the second group receives new seeds equal in number "
                "to the first group's updated stock. How many more seeds does the second group have than "
                "the third at the end?"
            ),
            20,
            150 * 3 // 10 + (150 * 2 // 10 + 10) - (150 * 5 // 10 - 10),
        ),
        (
            "ratio",
            "short_mosaic_row_after_edits",
            (
                "A mosaic has a short tile row and a long tile row. Their original tile counts are in the "
                "ratio 4 to 7, in that order, and the long row has 18 more tiles. Thirteen tiles are added "
                "to the short row, then 4 tiles are moved from that row to the long row. How many tiles "
                "are in the short row now?"
            ),
            33,
            4 * (18 // (7 - 4)) + 13 - 4,
        ),
        (
            "quantity_reference",
            "markers_jin_after_transfer",
            (
                "Rosa and Jin together have 84 markers. Rosa has 24 more markers than Jin. Rosa then gives "
                "Jin 9 markers. How many markers does Jin have after the transfer?"
            ),
            39,
            (84 - 24) // 2 + 9,
        ),
        (
            "quantity_reference",
            "cedar_shelves_after_removal",
            (
                "A workshop has 56 shelves made of oak or cedar. The number of cedar shelves is 4 less "
                "than twice the number of oak shelves. The workshop adds 7 oak shelves and removes 4 "
                "cedar shelves. How many cedar shelves does it have now?"
            ),
            32,
            2 * ((56 + 4) // 3) - 4 - 4,
        ),
        (
            "quantity_reference",
            "bus_original_to_final_group_gap",
            (
                "Groups A and B start with 58 students altogether. Seven students move from B to A, making "
                "the groups equal. Four new students then join A. How many more students were originally "
                "in B than are in A at the end?"
            ),
            3,
            (58 // 2 + 7) - (58 // 2 + 4),
        ),
        (
            "quantity_reference",
            "original_blue_balls_after_equalizing",
            (
                "Jules originally has three times as many blue balls as Ina. Jules gives Ina 18 blue balls, "
                "after which they have equal counts. How many blue balls did Jules originally have?"
            ),
            54,
            3 * (2 * 18 // (3 - 1)),
        ),
        (
            "quantity_reference",
            "original_short_mural_length",
            (
                "Two murals differ in length by 14 centimeters. The longer mural is shortened by 8 "
                "centimeters and the shorter mural is lengthened by 6 centimeters. Their new lengths add "
                "to 64 centimeters. What was the original length of the shorter mural in centimeters?"
            ),
            26,
            (64 + 8 - 6 - 14) // 2,
        ),
        (
            "quantity_reference",
            "original_large_screw_count",
            (
                "A box starts with 65 screws, all either small or large. After adding 4 small screws "
                "and removing 6 large screws, there are twice as many large screws as small screws. "
                "How many large screws were in the box originally?"
            ),
            48,
            2 * ((65 + 4 - 6) // 3) + 6,
        ),
        (
            "reverse_accounting",
            "starting_score_after_three_entries",
            (
                "A game score falls by 27 points, rises by 43 points, and then falls by 6 points. The final "
                "score is 84 points. What was the score before the three changes?"
            ),
            74,
            84 + 6 - 43 + 27,
        ),
        (
            "reverse_accounting",
            "bead_box_before_two_transfers",
            (
                "A bead box starts with some beads. One quarter of its starting contents is taken out, "
                "then 18 beads are added from a separate box. Exactly half of the resulting beads "
                "are taken out. The box now holds 33 beads. How many beads did it start with?"
            ),
            64,
            (2 * 33 - 18) * 4 // 3,
        ),
        (
            "reverse_accounting",
            "original_tiles_per_identical_tray",
            (
                "Two trays start with equal numbers of tiles. Six tiles are added to each tray. Their "
                "contents are combined, and then 14 tiles are discarded. There are 84 tiles left. "
                "How many tiles did each tray contain at the start?"
            ),
            43,
            (84 + 14) // 2 - 6,
        ),
        (
            "reverse_accounting",
            "ticket_counter_before_refund",
            (
                "Three volunteers each spend 8 play tickets from a shared stock. A refund returns one third "
                "of the total number spent. Then 15 new tickets are added, leaving 70 tickets. How many "
                "tickets were in the stock before the volunteers spent any?"
            ),
            71,
            70 - 15 - (3 * 8) // 3 + 3 * 8,
        ),
        (
            "reverse_accounting",
            "original_barrels_before_market_round",
            (
                "A stall sells five sevenths of its starting stock of barrels. It then receives 18 "
                "barrels and sells another 7. It ends with 35 barrels. How many barrels were in its "
                "starting stock?"
            ),
            84,
            (35 + 7 - 18) * 7 // 2,
        ),
        (
            "reverse_accounting",
            "counter_before_partition",
            (
                "An exercise counter first loses 8 points. The remaining points are split equally among "
                "three accounts, and the counter keeps only one of those shares. It then gains 5 points "
                "and ends at 41. What was its starting number of points?"
            ),
            116,
            (41 - 5) * 3 + 8,
        ),
    )
    if any(answer != audit for _, _, _, answer, audit in checked):
        raise ValueError("An arithmetic fixture does not match its checked integer answer")
    return tuple(
        (family, slug, question + " State the final answer as an integer.", answer)
        for family, slug, question, answer, _ in checked
    )

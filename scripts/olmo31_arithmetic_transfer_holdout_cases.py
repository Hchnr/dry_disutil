"""Second independent arithmetic panel. Each pair shares one literal integer oracle.

The last element of every internal record independently enumerates or computes
the referenced quantity. The two phrasings share facts and the requested unit.
"""

from fractions import Fraction
from itertools import combinations, pairwise, product


def _cells(left, top, width, height):
    return {(x, y) for x in range(left, left + width) for y in range(top, top + height)}


def _regions(a, b, c, ab, ac, bc, abc):
    """Count the seven nonempty membership patterns from inclusive intersections."""
    return a - ab - ac + abc, b - ab - bc + abc, c - ac - bc + abc, ab - abc, ac - abc, bc - abc, abc


def _routes(east, north, allowed):
    total = 0
    for north_slots in combinations(range(east + north), north):
        steps = tuple(i in north_slots for i in range(east + north))
        points = [(0, 0)]
        for up in steps:
            x, y = points[-1]
            points.append((x + (not up), y + up))
        total += allowed(steps, points)
    return total


def _marks(n, first, second, rates):
    return sum(rates[sum(i >= boundary for boundary in (first, second))] for i in range(n))


def _digits(values, length, allowed):
    return sum(
        digits[0] != 0 and len(set(digits)) == length and allowed(digits)
        for digits in product(values, repeat=length)
    )


def fixtures():
    """Return (family, slug, wording_a, wording_b, expected_integer) for 36 tasks."""
    cases = (
        (
            "geometry",
            "watercolor_border",
            (
                "A watercolor sheet is 17 centimeters wide and 13 centimeters tall. A 2-centimeter-wide "
                "border lies inside every edge. How many square centimeters are in the border?"
            ),
            (
                "A rectangle measuring 17 cm by 13 cm has a smaller, centered unpainted rectangle. Its edges "
                "are 2 cm inward from all four outer edges. How many square centimeters are painted outside it?"
            ),
            104,
            len(_cells(0, 0, 17, 13) - _cells(2, 2, 13, 9)),
        ),
        (
            "geometry",
            "two_width_mosaic",
            (
                "A rectangular mosaic measures 21 by 16 centimeters. Its side borders are each 3 centimeters "
                "wide. Its top and bottom borders are each 2 centimeters wide. Counting corners only once, "
                "how many square centimeters belong to the border?"
            ),
            (
                "A mosaic's central rectangle is everything left after taking away 3 cm from both sides of "
                "its 21 cm width and 2 cm from both ends of its 16 cm height. What is the total area removed, "
                "in square centimeters?"
            ),
            156,
            len(_cells(0, 0, 21, 16) - _cells(3, 2, 15, 12)),
        ),
        (
            "geometry",
            "square_photo_mat",
            (
                "The exposed photo inside a square mat is 9 centimeters along each edge. The mat adds "
                "a 2-centimeter rim on all four sides. How many square centimeters does the mat cover?"
            ),
            (
                "A square picture mount has a square opening of side 9 cm. The outer edge is 2 cm "
                "farther out than the opening edge on each side. Find the area outside the opening and "
                "inside the mount, in square centimeters."
            ),
            88,
            len(_cells(0, 0, 13, 13) - _cells(2, 2, 9, 9)),
        ),
        (
            "geometry",
            "panel_openings",
            (
                "A 24-by-18-centimeter display panel has two separate openings. One measures 4 by 3 centimeters "
                "and the other measures 6 by 5 centimeters. How many square centimeters of panel remain?"
            ),
            (
                "Two nonoverlapping rectangular holes of sizes 4 cm by 3 cm and 6 cm by 5 cm were cut "
                "entirely inside a 24 cm by 18 cm board. Find the area of the board excluding both holes, "
                "in square centimeters."
            ),
            390,
            len(_cells(0, 0, 24, 18) - _cells(1, 1, 4, 3) - _cells(10, 9, 6, 5)),
        ),
        (
            "geometry",
            "garden_corner_strips",
            (
                "Two garden strips are 18 meters by 3 meters and 14 meters by 3 meters. They meet at "
                "a right angle and overlap in one 3-by-3-meter square. What area do the strips cover together, "
                "in square meters?"
            ),
            (
                "A gardener places one 3-meter-wide strip along the full 18-meter edge of a rectangular plot "
                "and another along the adjoining full 14-meter edge. Both strips are inside the plot. "
                "How many distinct square meters are in at least one strip?"
            ),
            87,
            len(_cells(0, 0, 18, 3) | _cells(0, 0, 3, 14)),
        ),
        (
            "geometry",
            "tiles_outside_details",
            (
                "A tiled rectangle has 16 columns and 12 rows of tiles. All tiles touching an outside edge "
                "are border tiles. A 4-column by 3-row patch entirely inside the border is an accent. "
                "How many tiles are neither border nor accent?"
            ),
            (
                "A 12-by-16 array has a frame exactly one tile wide and a separate rectangular 3-by-4 "
                "accent patch that does not touch the frame. How many tiles remain after excluding both areas?"
            ),
            128,
            len(_cells(1, 1, 14, 10) - _cells(4, 4, 4, 3)),
        ),
        (
            "weighted_mean",
            "combined_sketch_ratings",
            (
                "Nine sketches earned an average of 14 points. Six other sketches earned an average of "
                "19 points. What was the average points per sketch across all 15 sketches?"
            ),
            (
                "The group of six sketches had a mean score of 19, and the group of nine had a mean of 14. "
                "Pooling their individual scores, what is the mean score?"
            ),
            16,
            Fraction(9 * 14 + 6 * 19, 15),
        ),
        (
            "weighted_mean",
            "replacement_reading",
            (
                "The average of eight readings is 24. A reading of 17 is replaced by a reading of 33. "
                "What is the new average of the eight readings?"
            ),
            (
                "A list with eight entries has mean 24. Keep seven entries unchanged and change the eighth "
                "from 17 to 33. What mean does the revised list have?"
            ),
            26,
            Fraction(8 * 24 - 17 + 33, 8),
        ),
        (
            "weighted_mean",
            "later_pottery_counts",
            (
                "Across 12 workshop sessions, an artist made an average of 17 pieces per session. "
                "The first five sessions averaged 10 pieces. What was the average for the last seven sessions?"
            ),
            (
                "The seven later pottery sessions are combined with five earlier sessions that averaged "
                "10 pieces each. The combined average is 17 pieces per session. Give the mean for the "
                "seven later sessions."
            ),
            22,
            Fraction(12 * 17 - 5 * 10, 7),
        ),
        (
            "weighted_mean",
            "corrected_mail_log",
            (
                "Seven days of mail deliveries were recorded with an average of 31 deliveries per day. "
                "On one of those days the true count was 39, but 25 was entered. What average does the "
                "corrected seven-day log give?"
            ),
            (
                "A one-week delivery log has seven daily counts and a reported daily mean of 31. "
                "Replace its mistaken value of 25 with the actual value of 39. What is the corrected daily mean?"
            ),
            33,
            Fraction(7 * 31 - 25 + 39, 7),
        ),
        (
            "weighted_mean",
            "music_without_two_scores",
            (
                "Four practice recordings average 15 points and a different eight average 21 points. "
                "The scores of 27 and 31 are then excluded, one recording for each score. "
                "What is the mean of the remaining scores?"
            ),
            (
                "Pool four scores with mean 15 and eight scores with mean 21. Cross out one 27 and one 31 "
                "from the pooled list. What is the average of the ten scores still on the list?"
            ),
            17,
            Fraction(4 * 15 + 8 * 21 - 27 - 31, 10),
        ),
        (
            "weighted_mean",
            "last_meter_reading",
            (
                "Ten readings have mean 21 and six separate readings have mean 27. With one more reading "
                "included, the mean of all 17 readings is exactly 24. What is the value of the last reading?"
            ),
            (
                "A final measurement makes the mean of 17 measurements equal to 24. Of the other 16, one "
                "group of six has mean 27 and the group of ten has mean 21. Find the final measurement."
            ),
            36,
            17 * 24 - 10 * 21 - 6 * 27,
        ),
        (
            "overlap",
            "no_park_route",
            (
                "Of 64 walkers, 34 tried the lake path, 28 tried the hill path, and 9 tried both. "
                "How many walkers tried neither path?"
            ),
            (
                "The lake-path group has 34 members and the hill-path group has 28. Exactly nine walkers "
                "belong to both groups. Among 64 walkers in total, how many belong to neither group?"
            ),
            11,
            64 - sum(_regions(34, 28, 0, 9, 0, 0, 0)),
        ),
        (
            "overlap",
            "both_gallery_sessions",
            (
                "A gallery surveyed 80 people. Of these, 42 attended its morning session, 37 attended its "
                "afternoon session, and 66 attended at least one. How many attended both sessions?"
            ),
            (
                "The morning and afternoon attendance lists contain 42 and 37 names. There are 66 distinct "
                "names across the two lists, from a survey of 80 people. How many names occur on both lists?"
            ),
            13,
            len(set(range(42)) & set(range(66 - 37, 66))),
        ),
        (
            "overlap",
            "one_club_station",
            (
                "At a club fair, 30 visitors tried drawing, 24 tried singing, and 20 tried dancing. "
                "The numbers who tried the drawing–singing, drawing–dancing, and singing–dancing pairs "
                "were 8, 6, and 5 respectively, including the 2 who tried all three. "
                "How many visitors tried exactly one activity?"
            ),
            (
                "Count visitors who participated in only one of drawing, singing, and dancing. Their "
                "individual attendance totals are 30, 24, and 20. The inclusive pair overlaps are "
                "drawing with singing 8, drawing with dancing 6, singing with dancing 5, and 2 did all three. "
                "What is the requested count?"
            ),
            42,
            sum(_regions(30, 24, 20, 8, 6, 5, 2)[:3]),
        ),
        (
            "overlap",
            "two_music_styles_minimum",
            (
                "At a music festival, 12 attendees chose both folk and jazz, 9 chose both folk and blues, "
                "and 8 chose both jazz and blues. Each pair count includes the 4 people who chose all three. "
                "How many attendees chose at least two of the three styles?"
            ),
            (
                "Four people selected all three of folk, jazz, and blues. The total overlap of folk with jazz "
                "is 12, folk with blues 9, and jazz with blues 8. Count each person once. "
                "How many selected two or three styles?"
            ),
            21,
            sum((12 - 4, 9 - 4, 8 - 4, 4)),
        ),
        (
            "overlap",
            "two_garden_crops_exactly",
            (
                "Ten gardeners grow basil and mint, seven grow basil and dill, and six grow mint and dill. "
                "All three pair counts include the three gardeners who grow all three herbs. "
                "How many grow exactly two of these herbs?"
            ),
            (
                "Among three herbs, the pair overlaps are 10 gardeners for basil plus mint, 7 for basil "
                "plus dill, and 6 for mint plus dill. Three of them belong to every pair overlap. "
                "How many belong to only one such overlap?"
            ),
            14,
            (10 - 3) + (7 - 3) + (6 - 3),
        ),
        (
            "overlap",
            "no_pattern_sticker",
            (
                "Of 67 notebooks, 33 have a star sticker, 22 have a leaf, and 18 have a moon. "
                "Star and leaf overlap on 9, star and moon on 8, and leaf and moon on 7. "
                "These counts are inclusive, and 4 have all three. How many have none of these stickers?"
            ),
            (
                "A set of 67 notebooks has three optional stickers. Star appears on 33, leaf on 22, "
                "and moon on 18. The numbers with both star and leaf, both star and moon, and both leaf and moon "
                "are 9, 8, and 7, including the 4 with all three. How many notebooks have zero of those three stickers?"
            ),
            14,
            67 - sum(_regions(33, 22, 18, 9, 8, 7, 4)),
        ),
        (
            "grid_walk",
            "first_north_step",
            (
                "A grid walk uses exactly three east steps and two north steps, all of length one. "
                "Its first step must be north. How many different ordered walks are possible?"
            ),
            (
                "Count the distinct five-step routes made of three E moves and two N moves that start with N. "
                "Routes differ if their move orders differ. What is the count?"
            ),
            4,
            _routes(3, 2, lambda steps, points: steps[0]),
        ),
        (
            "grid_walk",
            "waypoint_walks",
            (
                "A walker starts at (0, 0) and ends at (4, 3), using only unit east and north steps. "
                "How many different routes visit (2, 1) along the way?"
            ),
            (
                "Find the number of move sequences containing four E moves and three N moves in which, "
                "after some moves, exactly two E moves and one N move have been taken."
            ),
            18,
            _routes(4, 3, lambda steps, points: (2, 1) in points),
        ),
        (
            "grid_walk",
            "closed_crossing",
            (
                "Starting at (0, 0), use unit east and north steps to reach (4, 2). "
                "The grid point (2, 1) is closed, so a route cannot visit it. How many routes are possible?"
            ),
            (
                "Count the ways to order four east moves and two north moves, excluding any ordering that "
                "lands on the point two units east and one unit north of the start."
            ),
            6,
            _routes(4, 2, lambda steps, points: (2, 1) not in points),
        ),
        (
            "grid_walk",
            "alternating_walk",
            (
                "A walker must take three east steps and three north steps and must change direction "
                "at every step after the first. How many ordered walks meet the rule?"
            ),
            (
                "There are six moves, three E and three N. No two consecutive moves can have the same "
                "letter. Count the distinct allowed sequences."
            ),
            2,
            _routes(3, 3, lambda steps, points: all(x != y for x, y in pairwise(steps))),
        ),
        (
            "grid_walk",
            "final_two_steps_east",
            (
                "A path to a gate is six unit steps long, with four east steps and two north steps. "
                "The last two steps must both point east. How many paths are possible?"
            ),
            (
                "Order four E moves and two N moves to make a six-move walk. The final two moves must "
                "be E. How many orders meet that requirement?"
            ),
            6,
            _routes(4, 2, lambda steps, points: not any(steps[-2:])),
        ),
        (
            "grid_walk",
            "north_steps_separated",
            (
                "Use exactly four east steps and two north steps. At least one east step must occur "
                "between the two north steps. How many distinct step orders are possible?"
            ),
            (
                "Count six-move walks with exactly two N moves and four E moves, where the two N moves "
                "are not consecutive."
            ),
            10,
            _routes(4, 2, lambda steps, points: not any(x and y for x, y in pairwise(steps))),
        ),
        (
            "threshold_rules",
            "picture_badge_tiers",
            (
                "A drawing challenge grants 2 points for each of the first six drawings, 3 for each "
                "of the next four, and 5 for each after those. How many points does submitting 12 drawings earn?"
            ),
            (
                "The points per drawing are 2 for numbers 1 through 6, 3 for numbers 7 through 10, "
                "and 5 starting at number 11. Find the total points for drawings 1 through 12."
            ),
            34,
            _marks(12, 6, 10, (2, 3, 5)),
        ),
        (
            "threshold_rules",
            "poster_stamp_target",
            (
                "A poster challenge gives 5 stamps per poster for the first four posters and 8 stamps "
                "per poster after that. What is the smallest number of posters that earns at least 51 stamps?"
            ),
            (
                "It takes at least 51 stamps to finish a sticker card. Each of posters 1 to 4 adds five "
                "stamps, and each later poster adds eight. How many whole posters are needed at minimum?"
            ),
            8,
            next(n for n in range(20) if _marks(n, 4, 20, (5, 8, 8)) >= 51),
        ),
        (
            "threshold_rules",
            "reading_tick_tiers",
            (
                "A reading chart awards 4 ticks for each of pages 1 to 5, 3 ticks for each of pages 6 to 9, "
                "and 2 ticks per page after page 9. How many ticks does reading pages 1 through 12 earn?"
            ),
            (
                "For a continuous 12-page reading, the first five finished pages count four ticks each, "
                "the following four pages count three each, and the remaining pages count two each. "
                "What is the total tick count?"
            ),
            38,
            _marks(12, 5, 9, (4, 3, 2)),
        ),
        (
            "threshold_rules",
            "display_first_overtake",
            (
                "Display A starts at 12 points and adds 4 per round. Display B starts at 2 and adds 6 "
                "per round. After how many complete rounds is B's score greater than A's for the first time?"
            ),
            (
                "Two displays update simultaneously once per round. A starts with 12 and gains 4 each time. "
                "B begins with 2 and gains 6 each time. What is the first round that ends with B strictly ahead?"
            ),
            6,
            next(n for n in range(20) if 2 + 6 * n > 12 + 4 * n),
        ),
        (
            "threshold_rules",
            "stars_skip_two",
            (
                "Challenges 1 through 4 award 2 stars each, 5 through 7 award 4 each, and 8 through 10 award 7 each. "
                "A player completes all except challenges 6 and 9. How many stars are awarded?"
            ),
            (
                "A ten-item challenge board is worth 2 stars for each of the first four items, 4 for "
                "each of the next three, and 7 for each of the final three. The sixth and ninth items are "
                "uncompleted. What is the player's star total?"
            ),
            30,
            _marks(10, 4, 7, (2, 4, 7)) - 4 - 7,
        ),
        (
            "threshold_rules",
            "same_points_two_cards",
            (
                "One activity card starts at 5 points and gives 3 per completed stage. Another starts "
                "at 11 and gives 2 per completed stage. Both finish the same number of stages and end "
                "with equal points. What is the final score on each card?"
            ),
            (
                "The first card has score 5 plus three times its stage count. The second is 11 plus "
                "twice its stage count. What score occurs on both cards when their stage counts match "
                "and the scores are equal?"
            ),
            23,
            next(5 + 3 * n for n in range(20) if 5 + 3 * n == 11 + 2 * n),
        ),
        (
            "digit_constraints",
            "odd_digit_sum",
            (
                "Use digits 1, 3, 4, and 7 to form two-digit numbers without repeating a digit within a number. "
                "How many of the resulting numbers have an odd sum of their two digits?"
            ),
            (
                "Count two-digit integers with distinct digits taken from {1, 3, 4, 7} whose tens digit "
                "and units digit add to an odd number."
            ),
            6,
            _digits((1, 3, 4, 7), 2, lambda d: sum(d) % 2),
        ),
        (
            "digit_constraints",
            "even_two_digit_over_forty",
            (
                "Using only digits 0, 2, 5, and 8, how many even two-digit numbers greater than 40 "
                "can be formed without repeating a digit?"
            ),
            (
                "Count the integers with exactly two decimal digits that exceed 40 and are even. "
                "The two digits must be different and both must belong to {0, 2, 5, 8}."
            ),
            5,
            _digits((0, 2, 5, 8), 2, lambda d: 10 * d[0] + d[1] > 40 and d[1] % 2 == 0),
        ),
        (
            "digit_constraints",
            "descending_outer_digits",
            (
                "Build three-digit numbers from distinct digits chosen from 1, 2, 3, and 4. "
                "How many have an even tens digit and a hundreds digit larger than the units digit?"
            ),
            (
                "For a decimal number written ABC, use three different digits from {1, 2, 3, 4}. "
                "Count the possibilities for which A is larger than C and the middle digit B is even."
            ),
            6,
            _digits((1, 2, 3, 4), 3, lambda d: d[0] > d[2] and d[1] % 2 == 0),
        ),
        (
            "digit_constraints",
            "one_printed_two",
            (
                "The integers from 1 to 36 inclusive are printed as ordinary decimal labels without leading zeros. "
                "On how many labels does the digit 2 occur exactly once?"
            ),
            (
                "Look at the usual decimal representations of all whole numbers 1 through 36. "
                "Count a number only if it contains one 2, with no second 2. How many qualify?"
            ),
            12,
            sum(str(n).count("2") == 1 for n in range(1, 37)),
        ),
        (
            "digit_constraints",
            "odd_with_single_zero",
            (
                "Make three-digit odd numbers using distinct digits from 0, 1, 2, 3, and 4. "
                "How many of these numbers contain a zero?"
            ),
            (
                "Count three-digit decimal integers that are odd and use one zero along with two different "
                "nonzero digits, both selected from 1, 2, 3, and 4. Leading zeroes do not make a three-digit integer."
            ),
            6,
            _digits((0, 1, 2, 3, 4), 3, lambda d: 0 in d and d[-1] % 2 == 1),
        ),
        (
            "digit_constraints",
            "sum_eleven_tens_lead",
            (
                "How many two-digit decimal integers have digits that sum to 11, with the tens digit "
                "at least 3 greater than the units digit?"
            ),
            (
                "Count the numbers from 10 to 99 whose tens and ones digits add to 11 and whose "
                "tens digit minus ones digit is 3 or more."
            ),
            3,
            sum(n // 10 + n % 10 == 11 and n // 10 - n % 10 >= 3 for n in range(10, 100)),
        ),
    )
    for _, slug, _, _, expected, oracle in cases:
        if expected != oracle:
            raise ValueError(f"Authored answer disagrees with its oracle: {slug}")
    return [row[:-1] for row in cases]

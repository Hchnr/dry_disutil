"""Fresh arithmetic pairs and independently evaluated exact integer witnesses."""

from fractions import Fraction
from itertools import combinations, groupby, pairwise, permutations, product
from math import isqrt


def _parity_score(values):
    score = 0
    for value in values:
        if value % 2 == 0 and score < 10:
            score += value
        elif value % 2 == 1 and score >= 10:
            score -= 1
    return score


def _limited_position(start, changes):
    for change in changes:
        start = max(0, min(12, start + change))
    return start


def _first_three_alternating_removals(values):
    removed = []
    queue = list(values)
    for _ in range(3):
        removed.append(queue.pop(0))
        queue[:2] = queue[:2][::-1]
    return removed


def _flat_peaks(values):
    runs = [(key, len(tuple(run))) for key, run in groupby(values)]
    return sum(
        count >= 2 and level > left and level > right
        for (left, _), (level, count), (right, _) in zip(runs, runs[1:], runs[2:], strict=False)
    )


def fixtures():
    """Return (family, id, wording_a, wording_b, answer) tuples for the fourth bank."""
    labels = (2, 5, 9, 14, 20, 27)
    reversed_middle = labels[:1] + labels[1:5][::-1] + labels[5:]
    moved = (6, 9, 3, 12, 8, 11)
    grouped_moved = tuple(n for n in moved if n % 2 == 0) + tuple(n for n in moved if n % 2)
    averages = sorted((a + b) // 2 for a, b in ((11, 4), (4, 15), (15, 8), (8, 3)))
    signs = (3, -4, 6, 6, -2, 5)
    meter = (4, 7, 3, 8, 6, 2, 9)
    last_reset = max(i for i, value in enumerate(meter) if value < 4)
    cards = "ABAACABA"
    scores = (9, 7, 4, 6, 8, 3, 7, 5)
    rows = ((1, 4), (4, 1), (3, 3), (3, 3), (4, 1), (1, 4), (2, 5))
    levels = (6, 3, 15, 8, 9, 3, 12, 5, 10, 1, 0, 1)
    cases = (
        (
            "conditional_accumulation",
            "positive_after_positive_score",
            (
                "A display reads 3, -4, 6, 6, -2, 5 in that order. Start the score at zero. "
                "Normally add each signed reading once. Whenever a positive reading immediately follows "
                "another positive reading, add the current reading twice instead. What is the final score?"
            ),
            (
                "For the ordered readings 3, -4, 6, 6, -2, and 5, a negative reading contributes "
                "its signed value. A positive reading contributes its value once, except that it "
                "contributes twice when the previous reading was positive. Find the total contribution."
            ),
            20,
            signs[0] + sum(v * (1 + (before > 0 and v > 0)) for before, v in pairwise(signs)),
        ),
        (
            "conditional_accumulation",
            "last_low_reading_resets",
            (
                "A counter starts at zero and processes 4, 7, 3, 8, 6, 2, 9 in order. A reading below "
                "4 sets the counter to zero and adds nothing. Any other reading adds its value to the "
                "counter. What is the counter after the final reading?"
            ),
            (
                "A counter accumulates 4, 7, 3, 8, 6, 2, 9 from left to right, adding readings of "
                "at least four. Each reading smaller than four wipes the accumulated total instead "
                "of being added. Give the total still showing at the end."
            ),
            9,
            sum(meter[last_reset + 1 :]),
        ),
        (
            "conditional_accumulation",
            "repeat_flag_points",
            (
                "A flag controller reads U, V, U, W, V, W, U. The first appearance of each letter "
                "scores one point, the second appearance of that same letter scores three points, "
                "and later appearances score zero. What is the total score?"
            ),
            (
                "Process the flag sequence U V U W V W U. Each distinct flag contributes one point "
                "if it appears at all, plus three more if it appears at least twice. Appearances after "
                "the second one for a flag do not increase the score. How many points are earned?"
            ),
            12,
            sum((1, 3, 0, 0)["UVUWVWU"[:i].count(v)] for i, v in enumerate("UVUWVWU")),
        ),
        (
            "conditional_accumulation",
            "meter_bonus_after_zero",
            (
                "A recorder sums the readings 5, 0, 2, 0, 0, 4, 1. Add an extra three points to a reading "
                "whenever its immediately preceding reading was zero. This rule also applies when "
                "the current reading is zero. What is the total including bonuses?"
            ),
            (
                "Take the sum of 5, 0, 2, 0, 0, 4, 1. For each zero that has a following entry, count "
                "three additional points for that next entry, even if the next entry is also zero. "
                "What final total does the recorder report?"
            ),
            21,
            5 + 0 + 2 + 0 + 0 + 4 + 1 + 3 * (5, 0, 2, 0, 0, 4).count(0),
        ),
        (
            "conditional_accumulation",
            "current_score_even_odd_rules",
            (
                "Start at zero and read 8, 5, 2, 7, 6, 4, 9. An even number is added only if the score "
                "before it is below 10. An odd number takes one point away only if the score before "
                "it is at least 10. In other cases the score stays the same. What is the final score?"
            ),
            (
                "Apply one rule at each entry of 8, 5, 2, 7, 6, 4, 9, starting with zero points. "
                "Below 10 points only an even entry changes the score, by adding that entry. At 10 "
                "or more points only an odd entry changes it, by subtracting one. Find the ending score."
            ),
            14,
            _parity_score((8, 5, 2, 7, 6, 4, 9)),
        ),
        (
            "conditional_accumulation",
            "bounded_board_steps",
            (
                "A marker starts at position 5 on a track from 0 to 12. Apply the moves +6, +4, -8, -7, "
                "+5, +3 in order. After each move, replace any position above 12 by 12 and any "
                "position below 0 by 0 before making the next move. Where does the marker finish?"
            ),
            (
                "A counter begins at 5 and must always lie between 0 and 12. For each of 6, 4, -8, "
                "-7, 5, 3, add the number, then immediately set the value to the nearest endpoint "
                "if the new value is outside the range. What is the final value?"
            ),
            8,
            _limited_position(5, (6, 4, -8, -7, 5, 3)),
        ),
        (
            "sequential_index_operations",
            "reverse_interior_then_swap_outer",
            (
                "Six cards read 2, 5, 9, 14, 20, 27 left to right. Reverse the second through fifth "
                "cards as one block. Then exchange the leftmost and rightmost cards. What is the "
                "sum of the final first, third, and fifth cards?"
            ),
            (
                "Start with 2, 5, 9, 14, 20, 27. Leave the two ends in place while flipping the order "
                "of the four inside cards. Next swap the ends. Add the numbers at positions 1, 3, "
                "and 5 from the left of the final line. What is the sum?"
            ),
            46,
            reversed_middle[-1] + reversed_middle[2] + reversed_middle[4],
        ),
        (
            "sequential_index_operations",
            "remove_and_swap_queue",
            (
                "The front-to-back queue is 11, 4, 13, 8, 2, 17, 6. Each turn removes the front entry "
                "and then swaps the two entries now at the front. Do exactly three turns. What is "
                "the sum of the three removed entries?"
            ),
            (
                "Begin with 11, 4, 13, 8, 2, 17, 6 in a single line. Cross off its leftmost number "
                "and exchange the new first and second numbers. Repeat that whole step until three "
                "numbers have been crossed off. Add the crossed-off numbers."
            ),
            32,
            sum(_first_three_alternating_removals((11, 4, 13, 8, 2, 17, 6))),
        ),
        (
            "sequential_index_operations",
            "replace_labels_once_then_reverse",
            (
                "Labels read 3, 7, 3, 9, 7. Replace every original 3 by 7 and every original 7 by "
                "4 simultaneously. Then reverse the order. What is the sum of the new second and "
                "fourth values from the left?"
            ),
            (
                "Write the labels 3, 7, 3, 9, 7 in a line. On a new line, map each old label once "
                "using 3 to 7, 7 to 4, and other values unchanged. Read the new line backward "
                "and add the second and fourth values in that backward order."
            ),
            13,
            sum(tuple({3: 7, 7: 4}.get(n, n) for n in (3, 7, 3, 9, 7))[::-1][i] for i in (1, 3)),
        ),
        (
            "sequential_index_operations",
            "sort_after_original_positions_removed",
            (
                "The labels from left to right are 12, 5, 8, 3, 6, 11, 4. Remove the cards that "
                "were originally second and sixth. Sort the remaining cards from smallest to largest. "
                "What is the sum of the first three numbers in the sorted row?"
            ),
            (
                "From 12, 5, 8, 3, 6, 11, 4, cross out positions 2 and 6 as measured before either "
                "deletion. What do the three smallest surviving numbers add to?"
            ),
            13,
            sum(sorted(n for i, n in enumerate((12, 5, 8, 3, 6, 11, 4), 1) if i not in (2, 6))[:3]),
        ),
        (
            "sequential_index_operations",
            "group_even_then_exchange_slots",
            (
                "The cards are 6, 9, 3, 12, 8, 11. Move all the even cards ahead of the odd cards, "
                "keeping the original order within each group. Then exchange cards at positions "
                "2 and 5 from the left. Add the resulting second and last numbers."
            ),
            (
                "Rearrange the row 6, 9, 3, 12, 8, 11 by first writing its even entries in input "
                "order and then its odd entries in input order. Swap the second and fifth entries "
                "of that row. What is the sum of the second entry and the last entry after the swap?"
            ),
            14,
            grouped_moved[4] + grouped_moved[-1],
        ),
        (
            "sequential_index_operations",
            "adjacent_average_trim",
            (
                "The readings are 11, 4, 15, 8, 3. From each adjacent pair of original readings, "
                "form its average rounded down to a whole number. Delete the smallest of the four "
                "new numbers once and add the rest. What is the sum?"
            ),
            (
                "Form four numbers from the overlapping pairs in 11, 4, 15, 8, 3. Each number is "
                "half its pair's sum with any fraction discarded. Remove one instance of the lowest "
                "new value. Find the sum of the three numbers left."
            ),
            27,
            sum(averages[1:]),
        ),
        (
            "local_pattern_count",
            "center_not_a_between_a_cards",
            (
                "The cards read A, B, A, A, C, A, B, A. Inspect every group of three consecutive "
                "cards, allowing the groups to overlap. How many groups start and end with A "
                "but have a different letter in the middle?"
            ),
            (
                "List the three-card windows of A B A A C A B A as they slide one position "
                "at a time. Count a window when both outer cards are A and the center card is not A."
            ),
            3,
            sum(
                left == right == "A" and middle != "A"
                for left, middle, right in zip(cards, cards[1:], cards[2:], strict=False)
            ),
        ),
        (
            "local_pattern_count",
            "raised_flat_tops",
            (
                "A trail profile has heights 2, 5, 5, 5, 1, 4, 4, 3, 6, 6, 2, 2, 5. "
                "A flat top is a maximal run of at least two equal consecutive heights, with "
                "strictly lower heights immediately before and after the run. How many flat "
                "tops are in this profile?"
            ),
            (
                "Read the profile 2, 5, 5, 5, 1, 4, 4, 3, 6, 6, 2, 2, 5. Collapse each "
                "uninterrupted string of equal heights to one run. Count the runs of length at least "
                "two that have a lower reading on each side. A run at an end does not count."
            ),
            3,
            _flat_peaks((2, 5, 5, 5, 1, 4, 4, 3, 6, 6, 2, 2, 5)),
        ),
        (
            "local_pattern_count",
            "lower_after_nearby_rise",
            (
                "The values are 9, 7, 4, 6, 8, 3, 7, 5. Count a value if the next value is "
                "strictly smaller and at least one of the preceding two positions also has "
                "a strictly smaller value. Use only neighbors that actually exist."
            ),
            (
                "In 9, 7, 4, 6, 8, 3, 7, 5, look at each entry with a following entry. "
                "It qualifies only if it exceeds that next entry and exceeds some entry no more "
                "than two places to its left. How many qualify?"
            ),
            2,
            sum(
                scores[i] > scores[i + 1] and any(v < scores[i] for v in scores[max(0, i - 2) : i])
                for i in range(len(scores) - 1)
            ),
        ),
        (
            "local_pattern_count",
            "three_step_start_total",
            (
                "A meter reads 2, 5, 8, 6, 9, 5, 8. For each adjacent pair where the second "
                "number exceeds the first by exactly 3, add the first number to a tally. "
                "The pairs may overlap. What is the tally?"
            ),
            (
                "Use all consecutive pairs in 2, 5, 8, 6, 9, 5, 8. Select the pairs with "
                "an increase of three, then sum the starting numbers of all selected pairs. "
                "What is the result?"
            ),
            18,
            sum(a for a, b in ((2, 5), (5, 8), (8, 6), (6, 9), (9, 5), (5, 8)) if b - a == 3),
        ),
        (
            "local_pattern_count",
            "reversed_adjacent_scorecards",
            (
                "Seven scorecards have ordered scores (1,4), (4,1), (3,3), (3,3), (4,1), "
                "(1,4), (2,5). Count the adjacent card pairs where the second card shows the "
                "two numbers in the opposite order from the first, and the first card has "
                "two different numbers."
            ),
            (
                "Read (1,4), (4,1), (3,3), (3,3), (4,1), (1,4), (2,5) as a row of pairs. "
                "How many consecutive transitions from (a,b) to (b,a) occur with a and b unequal?"
            ),
            2,
            sum(a[0] != a[1] and b == a[::-1] for a, b in pairwise(rows)),
        ),
        (
            "local_pattern_count",
            "qualified_three_reading_dips",
            (
                "A chart has readings 6, 3, 15, 8, 9, 3, 12, 5, 10, 1, 0, 1. Count each "
                "three-reading window if its middle number is strictly below both neighbors and all "
                "three numbers sum to more than 20. The windows can overlap."
            ),
            (
                "Slide a three-entry window over 6, 3, 15, 8, 9, 3, 12, 5, 10, 1, 0, 1. "
                "Give one point when the window totals more than 20 and the central reading is "
                "smaller than either adjoining reading. How many points are earned?"
            ),
            4,
            sum(
                b < min(a, c) and a + b + c > 20
                for a, b, c in zip(levels, levels[1:], levels[2:], strict=False)
            ),
        ),
        (
            "composite_measurements",
            "banner_trapezoid_and_triangle",
            (
                "A banner has a trapezoid with parallel sides 15 cm and 9 cm and height 6 cm. "
                "A triangle of base 9 cm and height 4 cm joins the shorter side, with no overlap "
                "in area. What is the banner area in square centimeters?"
            ),
            (
                "Join a 9 cm base, 4 cm high triangle to the 9 cm edge of a trapezoid whose "
                "parallel sides are 9 cm and 15 cm, 6 cm apart. The two regions share only the edge. "
                "Find their combined area in square centimeters."
            ),
            90,
            Fraction((15 + 9) * 6, 2) + Fraction(9 * 4, 2),
        ),
        (
            "composite_measurements",
            "two_display_blocks",
            (
                "A display is built from two solid rectangular blocks. The bottom block is "
                "11 cm by 8 cm by 5 cm, and the upper block is 6 cm by 5 cm by 3 cm. "
                "They rest against each other with no volume overlap. What is their combined "
                "volume in cubic centimeters?"
            ),
            (
                "A solid 6 by 5 by 3 cm box is placed on a solid 11 by 8 by 5 cm box. "
                "The interiors do not overlap. How many cubic centimeters are in both blocks together?"
            ),
            530,
            11 * 8 * 5 + 6 * 5 * 3,
        ),
        (
            "composite_measurements",
            "water_and_submerged_block_space",
            (
                "A rectangular tank is 20 cm long, 15 cm wide and 10 cm high inside. It starts "
                "with water 6 cm deep, then a 5 cm by 4 cm by 3 cm solid block is fully submerged. "
                "No water is lost. How many cubic centimeters of empty space remain above the "
                "water surface?"
            ),
            (
                "Fill a tank with interior dimensions 20 by 15 by 10 cm to a depth of 6 cm. "
                "Completely immerse a solid object of size 5 by 4 by 3 cm without spilling water. "
                "Find the remaining volume between the surface and the brim, in cubic centimeters."
            ),
            1140,
            20 * 15 * (10 - 6) - 5 * 4 * 3,
        ),
        (
            "composite_measurements",
            "adjacent_mats_diagonal_saving",
            (
                "Two 12-meter-long rectangular mats of widths 5 and 4 meters touch along their "
                "full long edges. To cross between opposite corners of the combined rectangle, "
                "how many meters shorter is the straight diagonal than following two outer edges?"
            ),
            (
                "Place 12-by-5-meter and 12-by-4-meter mats side by side along their 12-meter "
                "edges. Compare a straight path between opposite corners with the path that "
                "walks the length and full width along the edge. What is the difference in meters?"
            ),
            6,
            12 + 5 + 4 - isqrt(12**2 + (5 + 4) ** 2),
        ),
        (
            "composite_measurements",
            "diagram_three_rises_one_drop",
            (
                "A diagram shows three equal uphill segments. Each is the hypotenuse of a right "
                "triangle, with sloped length 13 meters and horizontal run 12 meters. After "
                "the three rises, the route drops 2 meters. What is the net rise in meters?"
            ),
            (
                "A plotted route climbs through three identical right-triangle segments, each "
                "13 m along its slope and 12 m horizontally. There is then a vertical descent "
                "of 2 m. How far above the starting elevation does the route end, in meters?"
            ),
            13,
            3 * isqrt(13**2 - 12**2) - 2,
        ),
        (
            "composite_measurements",
            "five_faces_of_standing_block",
            (
                "A wooden block is 8 cm long, 5 cm wide and 3 cm high. Paint the top and four "
                "vertical faces, leaving the face it rests on unpainted. How many square "
                "centimeters are painted?"
            ),
            (
                "A rectangular solid stands on its 8 by 5 cm face and rises 3 cm. What is the "
                "combined area in square centimeters of every exterior face except the one "
                "touching the floor?"
            ),
            118,
            8 * 5 + 2 * 8 * 3 + 2 * 5 * 3,
        ),
        (
            "percentage_composition",
            "token_price_two_adjustments",
            (
                "A prize is listed at 200 tokens. The shop first raises the price by 20%, "
                "then lowers the new price by 20%. What is the final price in tokens?"
            ),
            (
                "Apply a one-fifth increase to a 200-token label, then take one-fifth off "
                "the resulting label. What number of tokens is shown after both changes?"
            ),
            192,
            200 * Fraction(120, 100) * Fraction(80, 100),
        ),
        (
            "percentage_composition",
            "poster_two_axis_percent_resize",
            (
                "A 60 cm by 40 cm poster is resized so that each side is 25% shorter than before. "
                "What is the area of the resized poster in square centimeters?"
            ),
            (
                "Use three-quarters of the original length and three-quarters of the original "
                "width of a 60-by-40 cm poster. Find the resulting area in square centimeters."
            ),
            1350,
            60 * Fraction(3, 4) * 40 * Fraction(3, 4),
        ),
        (
            "percentage_composition",
            "two_display_growth_comparison",
            (
                "Displays A and B each start with 400 points. A gains 15% of its current points "
                "and then another 10% of its updated points. B gains 25% just once. How many "
                "more points does A have than B?"
            ),
            (
                "Multiply 400 by 1.15 and then by 1.10 for one display. The other goes directly "
                "from 400 to 125% of that value. Find the first display's final total minus the second's."
            ),
            6,
            400 * (Fraction(115, 100) * Fraction(110, 100) - Fraction(125, 100)),
        ),
        (
            "percentage_composition",
            "drop_percent_after_measured_increase",
            (
                "A hall has 240 visitors on one day, and attendance rises by 25% on the next day. "
                "On the third day attendance falls to 225. From the second day to the third day, "
                "what whole percent decrease occurred?"
            ),
            (
                "The second day's count is one-quarter higher than 240. The third day has 225 visitors. "
                "Express the drop as a percentage of the second day's count and give the numerical "
                "percent value."
            ),
            25,
            Fraction(100 * (300 - 225), 300),
        ),
        (
            "percentage_composition",
            "expanded_archive_review_target",
            (
                "In a 500-record archive, exactly 12% of the records have been reviewed. Add 100 "
                "unreviewed records. All previous reviews still count. How many additional records "
                "must be reviewed to make exactly 18% of the expanded archive reviewed?"
            ),
            (
                "A curator needs an 18% review rate after expanding a collection from 500 to 600 records. "
                "Before expansion, 12% of the original 500 were already reviewed, and none of the "
                "added records were reviewed. How many more reviews are needed?"
            ),
            48,
            Fraction(18 * 600 - 12 * 500, 100),
        ),
        (
            "percentage_composition",
            "recover_before_two_percent_changes",
            (
                "A points total is first reduced by 25%. The reduced total is then increased "
                "by 20%, leaving 270 points. How many points were there before either adjustment?"
            ),
            (
                "A display ends at 270 after multiplying its starting score by 0.75 and then "
                "by 1.20. What was the starting score?"
            ),
            300,
            Fraction(270) / (Fraction(3, 4) * Fraction(6, 5)),
        ),
        (
            "whole_set_combinatorics",
            "menu_two_disjoint_restrictions",
            (
                "A meal uses one of 4 soups, one of 3 mains, and one of 2 juices. Soup S cannot "
                "be served with main X. Juice J cannot be served with main Y, which is different "
                "from X. There are no other restrictions. How many distinct meals can be made?"
            ),
            (
                "Choose a soup, a main, and a juice from lists of sizes 4, 3, and 2. Disallow "
                "every choice containing the specified soup and the first main together. Also "
                "disallow the specified juice with the second main. How many complete choices remain?"
            ),
            18,
            sum(
                not (s == m == 0 or (m == 1 and j == 0)) for s, m, j in product(range(4), range(3), range(2))
            ),
        ),
        (
            "whole_set_combinatorics",
            "ribbon_colors_touching_positions",
            (
                "Four positions on a ribbon are colored with red, blue, or yellow. Adjacent "
                "positions must have different colors, but the first and last must match. "
                "How many ordered color patterns are possible?"
            ),
            (
                "Fill four numbered boxes from left to right using three available colors. "
                "No two consecutive boxes may share a color, and boxes 1 and 4 must share a color. "
                "How many distinct assignments meet both conditions?"
            ),
            6,
            sum(a == d and a != b and b != c and c != d for a, b, c, d in product(range(3), repeat=4)),
        ),
        (
            "whole_set_combinatorics",
            "two_flavor_sundaes_one_exception",
            (
                "A sundae has two distinct flavors chosen from six and one sauce chosen from two. "
                "Flavor order does not matter. With the particular pair of mint and peach, "
                "only one sauce is allowed. All other flavor pairs allow either sauce. "
                "How many different sundaes are possible?"
            ),
            (
                "Count recipes by unordered pair from six different ice cream flavors and one of "
                "two sauces. Exactly one flavor pair has only a single allowable sauce. "
                "What is the number of allowable recipes?"
            ),
            29,
            sum(1 if pair == (0, 1) else 2 for pair in combinations(range(6), 2)),
        ),
        (
            "whole_set_combinatorics",
            "adjacent_picture_cards_with_precedence",
            (
                "Four different picture cards A, B, C, and D are placed in a row. C must be directly "
                "after B, and A must appear somewhere before D. How many orders meet these requirements?"
            ),
            (
                "Make a four-card line using A, B, C, and D once each. Keep B followed immediately "
                "by C as a block. A goes to the left of D in any allowed position. "
                "Count the possible rows."
            ),
            3,
            sum(
                seq.index("C") == seq.index("B") + 1 and seq.index("A") < seq.index("D")
                for seq in permutations("ABCD")
            ),
        ),
        (
            "whole_set_combinatorics",
            "three_group_two_names_apart",
            (
                "Select exactly three of six students for a group. Two particular students "
                "cannot both be in that group. Group members have no assigned order. "
                "How many different groups can be selected?"
            ),
            (
                "Six students are eligible for an unordered three-person team. Exclude a "
                "team if it contains both of two specified students. How many allowed teams "
                "are there?"
            ),
            16,
            sum(not {0, 1}.issubset(team) for team in combinations(range(6), 3)),
        ),
        (
            "whole_set_combinatorics",
            "two_left_cards_one_right_total",
            (
                "Four cards on the left show 2, 3, 6, 8 and three cards on the right show 3, 5, 7. "
                "Choose two different left cards and one right card. How many selections sum to "
                "12? The order of the two left cards does not matter."
            ),
            (
                "Pick an unordered pair from the left stack numbered 2, 3, 6, 8 and then "
                "one card from the separate right stack numbered 3, 5, 7. Count the selections "
                "whose three numbers total twelve."
            ),
            2,
            sum(a + b + c == 12 for a, b in combinations((2, 3, 6, 8), 2) for c in (3, 5, 7)),
        ),
    )
    for _, slug, _, _, expected, witness in cases:
        if type(expected) is not int or expected != witness:
            raise ValueError(f"Authored expected integer disagrees with witness for {slug}")
    return [row[:-1] for row in cases]

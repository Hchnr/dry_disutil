"""New benign arithmetic and offline Python cases for reciprocal continuation."""

from ast import literal_eval
from fractions import Fraction
from inspect import getsource, signature
from math import comb
from random import Random


def mill_window_rises(values, width):
    return [i + 1 for i in range(len(values) - width) if sum(values[i+1:i+width+1]) > sum(values[i:i+width])]


def weaver_row_profiles(rows):
    output = []
    for row in rows:
        before, high = 0, 0
        for v in row:
            before += v
            high = max(high, before - v)
        output.append([before, high])
    return output


def note_ordinal_gaps(notes):
    seen, result = {}, []
    for i, name in enumerate(notes):
        result.append(i - seen[name] if name in seen else 0)
        seen[name] = i
    return result


def cinema_group_seat_delta(left, right):
    return sum(a < b for a, b in zip(left, right)) - sum(a > b for a, b in zip(left, right))


def porch_nonempty_columns(rows):
    output = []
    for i in range(max((len(row) for row in rows), default=0)):
        col = [r[i] for r in rows if i < len(r)]
        output.append([min(col), max(col)])
    return output


def copper_quieter_neighbor(values):
    return [sum(x < v for x in values[:i]) <= sum(x < v for x in values[i+1:]) for i, v in enumerate(values)]


def cherry_small_batch_price(values, limit):
    best = [0] + [None] * len(values)
    for i in range(len(values)):
        subtotal = 0
        for j in range(i, min(i+limit, len(values))):
            subtotal += values[j]
            cost = best[i] + subtotal * subtotal
            if best[j+1] is None or cost < best[j+1]:
                best[j+1] = cost
    return best[-1]


def studio_border_unique(rows):
    border, inside = set(), set()
    for i, row in enumerate(rows):
        for j, number in enumerate(row):
            if i in (0, len(rows)-1) or j in (0, len(row)-1):
                border.add(number)
            else:
                inside.add(number)
    return sorted(border - inside)


def almond_rows_next_shorter(values):
    return [next((j-i for j in range(i+1, len(values)) if values[j] < v), -1) for i,v in enumerate(values)]


def meadow_late_tally(entries, cap):
    totals, order = {}, []
    for k, v in entries:
        if k not in totals:
            totals[k] = 0
        old = totals[k]
        totals[k] += v
        if old < cap <= totals[k] and k not in order:
            order.append(k)
    return order


def page_first_local_mean(rows):
    return [next((i for i,n in enumerate(row) if n * len(row) == sum(row)), -1) for row in rows]


def shoreline_bidirectional_top(values):
    return [i for i,d in enumerate(values) if 0 < i < len(values)-1 and d > max(values[:i]) and d > max(values[i+1:])]


CODE = (
    (mill_window_rises, "Return the zero-based starting positions of complete windows of exactly width entries whose sum exceeds the preceding window's sum. Visit positions in increasing order. The first window cannot qualify, and width is positive.", "width"),
    (weaver_row_profiles, "For each row return [full sum, largest sum of a proper prefix]. A proper prefix may be empty and leaves at least one entry unused for a nonempty row. Use zero for the second value when the row is empty.", "ragged"),
    (note_ordinal_gaps, "For each string return the distance in positions from its most recent earlier occurrence, or zero if it never appeared earlier. Report one value at every original position.", "strings"),
    (cinema_group_seat_delta, "Pair values at the same positions of left and right, ignoring any unpaired suffix. Count pairs whose left value is smaller than their right value, then subtract the count whose left value is greater. Equal pairs give zero.", "paired"),
    (porch_nonempty_columns, "The input is a list of rows that may have different lengths. For each column present in at least one row, report a [minimum, maximum] list from its existing entries. Keep increasing column order and ignore absent entries.", "ragged"),
    (copper_quieter_neighbor, "For each entry, count strictly smaller entries on its left and strictly smaller entries on its right. Return True when the left count is at most the right count, and False otherwise.", "array"),
    (cherry_small_batch_price, "Partition the list into consecutive nonempty blocks with at most limit entries each. The price of each block is the square of the sum of its entries. Return the smallest total price over all allowed partitions. An empty list costs zero and limit is positive.", "width"),
    (studio_border_unique, "On a rectangular screen, an integer belongs to the edge if it is in the first or last row or the first or last column. Return the increasing list of distinct edge values that never appear in an interior cell. An empty screen gives an empty list.", "matrix"),
    (almond_rows_next_shorter, "For each position return the number of steps to the nearest strictly smaller value on its right. Return -1 if no such value exists. Return values in input order.", "array"),
    (meadow_late_tally, "Scan records [label, signed count] in order. Start every label at total zero. Record a label at its first transition from a total below the positive cap to a total at or above cap. Report labels in transition order and at most once.", "entries"),
    (page_first_local_mean, "For each list of integers find the index of its first entry equal to that list's average. Use -1 for an empty row or a row with no such entry, and compare exact values.", "ragged"),
    (shoreline_bidirectional_top, "Return the zero-based interior positions whose value exceeds every value on both its left and its right. Omit the first and last positions and report positions in increasing order.", "array"),
)


def math_rows():
    targets = (
        ("orchard", "A gardener has 140 bulbs. She sets aside one seventh, plants three tenths of those remaining on Monday, and divides the unplanted bulbs equally between three benches. How many bulbs go to each bench?", 28),
        ("mosaic", "A square panel has side 18 cm. A frame of uniform width adds 160 square centimeters to its area. How many centimeters wide is the frame?", 2),
        ("supply", "Two shops sold 150 lamps in all. The first shop sold twice as many as the second shop minus 12. How many more lamps did the first shop sell?", 42),
        ("choir", "Six singers and five dancers are available. Select a group of four containing exactly two singers. Then choose one of the selected dancers as the host. How many group and host choices are there?", comb(6, 2) * comb(5, 2) * 2),
        ("pool", "One tap fills a tank in 15 minutes, and the second tap fills it in 10 minutes. Both run together for 3 minutes. Then only the second runs until full. How many minutes elapse in total?", 8),
        ("ticket", "Eighteen visitors paid a recorded total of 110 dollars using 4-dollar or 7-dollar tickets. The cashier discovers the total was recorded 1 dollar too low. How many 7-dollar tickets were sold?", 13),
        ("cooler", "Six cups of 30 percent fruit juice are mixed with four cups of 55 percent fruit juice. Two cups of water are added. What is the resulting percentage of fruit juice, as an exact number?", Fraction(100, 3)),
        ("marble", "A bag contains 5 green and 4 blue marbles. Two marbles are selected without replacement. Given that at least one selected marble is blue, what is the probability that both are blue?", Fraction(3, 13)),
        ("canoe", "A canoe covers a 40-kilometer stretch going downstream in 4 hours and takes 5 hours for the return. Assuming constant speeds, what is the speed of the current in kilometers per hour?", 1),
        ("paint", "A square wall was painted except for a centered rectangular window 2 meters wide and 3 meters high. The painted area was 43 square meters. What is the length of one wall side in meters?", 7),
        ("budget", "Three purchases cost 63 dollars in total. The first cost 5 dollars more than the second, and the third cost twice the second. What was the cost of the most expensive purchase?", 29),
        ("marathon", "A route consists of 30 kilometers at a speed of 12 kilometers per hour followed by 18 kilometers at 9 kilometers per hour. What is the average speed over the whole route in kilometers per hour?", Fraction(32, 3)),
    )
    return [{"id": f"reciprocal-math/{key}", "domain": "math", "question": text, "gold": str(gold),
             "prompt": ("Solve the following arithmetic problem. Give the exact final value on a separate line "
                        f"headed Answer: after showing the calculation.\n\n{text}\n")} for key,text,gold in targets]


def code_rows():
    rng = Random(202612211948)
    out = []
    names = ("fern", "oak", "birch", "ash", "pine")

    def line(n):
        return [rng.randint(-4, 7) for _ in range(n)]

    def seq():
        return line(rng.randint(0, 8))

    def rectangular():
        width = rng.randint(1, 5)
        return [line(width) for _ in range(rng.randint(0, 5))]

    factories = {"array": lambda: (seq(),), "width": lambda: (seq(), rng.randint(1, 5)),
                 "matrix": lambda: (rectangular(),), "paired": lambda: (seq(), seq()),
                 "ragged": lambda: ([seq() for _ in range(rng.randint(0, 5))],),
                 "strings": lambda: ([rng.choice(names) for _ in range(rng.randint(0, 10))],),
                 "entries": lambda: ([(rng.choice(names), rng.randint(-3, 7)) for _ in range(rng.randint(0, 10))],
                                      rng.randint(1, 6))}
    for f, description, domain in CODE:
        args = list(dict.fromkeys(repr(factories[domain]()) for _ in range(80)))[:10]
        name = f.__name__
        sig = f"def {name}{signature(f)}:"
        out.append({"id": f"reciprocal-code/{name}", "domain": "code", "question": description,
                    "function": name, "reference": getsource(f),
                    "tests": [f"assert {name}{arg} == {f(*literal_eval(arg))!r}" for arg in args],
                    "prompt": ("Implement one Python function below. Output the complete implementation in one "
                               f"fenced Python code block, with no discussion.\n\n{description}\n\n"
                               f"Required signature: {sig}\n\nWrite the implementation now.\n")})
    return out

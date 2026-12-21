"""Independent small Python execution cases for the prospective trajectory checkpoint."""

from ast import literal_eval
from inspect import getsource, signature
from random import Random


def orchard_turn_peaks(values):
    return [i for i in range(1, len(values) - 1) if values[i - 1] < values[i] > values[i + 1]]


def fabric_groups_below(values, cut):
    total, run = 0, 0
    for v in values:
        run = run + 1 if v < cut else 0
        total += run
    return total


def printshop_vector_steps(values):
    return [values[i + 2] - 2 * values[i + 1] + values[i] for i in range(len(values) - 2)]


def museum_common_tag_start(names):
    if not names:
        return ""
    first = names[0]
    for i in range(len(first)):
        if any(i >= len(name) or name[i] != first[i] for name in names):
            return first[:i]
    return first


def cedar_sorted_merge(left, right):
    rows = []
    a, b = 0, 0
    while a < len(left) and b < len(right):
        if left[a] <= right[b]:
            rows.append([0, left[a]])
            a += 1
        else:
            rows.append([1, right[b]])
            b += 1
    return rows + [[0, v] for v in left[a:]] + [[1, v] for v in right[b:]]


def garden_drop_high_columns(board):
    if not board:
        return []
    high = max(sum(row[c] for row in board) for c in range(len(board[0])))
    stay = [c for c in range(len(board[0])) if sum(row[c] for row in board) != high]
    return [[row[c] for c in stay] for row in board]


def meadow_cross_up_index(values, threshold):
    for i in range(1, len(values)):
        if values[i - 1] <= threshold < values[i]:
            return i
    return -1


def leaf_change_reduction(values, width):
    out = []
    for i in range(len(values) - width + 1):
        batch = values[i:i + width]
        out.append(max(batch) - min(batch))
    return out


def amber_catalog_name_score(entries):
    best = {}
    for name, value in entries:
        if name not in best or value > best[name]:
            best[name] = value
    return [[name, best[name]] for name in sorted(best)]


def week_opposite_sign_pairs(values):
    return sum(values[i] * values[i + 1] < 0 for i in range(len(values) - 1))


def florist_unique_column_peak(board):
    if not board:
        return []
    out = []
    for c in range(len(board[0])):
        col = [row[c] for row in board]
        biggest = max(col)
        out.append(col.index(biggest) if col.count(biggest) == 1 else -1)
    return out


def at_home_palette_position(values):
    out = []
    for i, v in enumerate(values):
        out.append(next((j - i for j in range(i + 1, len(values)) if values[j] > v), -1))
    return out


def april_ticket_bag_balance(left, right):
    keys = sorted(set(left) | set(right))
    return [[v, left.count(v) - right.count(v)] for v in keys if left.count(v) != right.count(v)]


def cabin_daily_balance(values):
    prefix, minimum = 0, 0
    for v in values:
        prefix += v
        minimum = min(minimum, prefix)
    return -minimum


def library_strip_matching_ends(text):
    start, end = 0, len(text)
    while end - start >= 2 and text[start] == text[end - 1]:
        start += 1
        end -= 1
    return text[start:end]


def lilac_symmetric_neighborhood(board):
    out = []
    for i, row in enumerate(board):
        line = []
        for j, x in enumerate(row):
            total = x
            for da, db in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                a, b = i + da, j + db
                if 0 <= a < len(board) and 0 <= b < len(row):
                    total += board[a][b]
            line.append(total)
        out.append(line)
    return out


TASKS = (
    (orchard_turn_peaks, "Return the zero-based positions of strict interior peaks. A peak exceeds both of its immediate neighbors. Discard endpoints and report indexes from left to right.", "array"),
    (fabric_groups_below, "Count nonempty consecutive slices whose every value is strictly below cut. Count slices by their positions, even if their contents are identical.", "limit"),
    (printshop_vector_steps, "Return the changes between successive first differences of values. A first difference is each entry minus the preceding entry. Lists with fewer than three entries produce an empty list.", "array"),
    (museum_common_tag_start, "Return the longest initial substring shared by every name in the list, respecting case. An empty input list has an empty common substring.", "names"),
    (cedar_sorted_merge, "Merge two nondecreasing integer lists into ascending order while retaining every entry. Return [origin, value] lists, with origin zero for left and one for right. For equal values, list all entries from left first.", "sorted"),
    (garden_drop_high_columns, "Remove every column whose sum equals the greatest column sum in the given rectangular grid. Preserve the order of the other columns and return rows. A nonempty input has at least one column.", "matrix"),
    (meadow_cross_up_index, "Find the first zero-based position where a value exceeds threshold while its immediate predecessor is at most threshold. Do not count the first entry. Return -1 if no such position exists.", "limit"),
    (leaf_change_reduction, "Report the largest minus the smallest value in each complete consecutive window of the positive given width. Windows are in order of their starting positions and may overlap.", "width"),
    (amber_catalog_name_score, "Records contain a name and a possibly negative score. Report the greatest score per distinct name as [name, score] lists, ordered alphabetically by name.", "entries"),
    (week_opposite_sign_pairs, "Count adjacent position pairs with one strictly positive and one strictly negative value. A pair containing zero does not count.", "array"),
    (florist_unique_column_peak, "For each column of a rectangular grid, return the zero-based row index of its greatest entry when unique. Return -1 for a tied maximum. For an empty grid return an empty list.", "matrix"),
    (at_home_palette_position, "For each position, return the distance to the nearest strictly greater value to its right, or -1 if no greater value occurs later.", "array"),
    (april_ticket_bag_balance, "For each integer whose multiplicities differ between the two input lists, produce [integer, left count minus right count]. Return the lists ordered by the integer.", "paired"),
    (cabin_daily_balance, "Starting from a nonnegative balance, apply the signed daily changes in order. Find the smallest initial balance such that the balance is never negative.", "array"),
    (library_strip_matching_ends, "Repeatedly remove the first and last character if they are equal and at least two characters remain. Return the remaining string. Stop as soon as those characters differ.", "text"),
    (lilac_symmetric_neighborhood, "Replace each rectangular-grid cell with the sum of its original value and its existing immediately diagonal neighbors. Omit horizontal and vertical neighbors. Return the new grid.", "matrix"),
)


def fixtures():
    rng = Random(202612211811)

    def array():
        return [rng.randint(-3, 6) for _ in range(rng.randint(0, 9))]

    def matrix():
        width = rng.randint(1, 5)
        return [[rng.randint(-3, 6) for _ in range(width)] for _ in range(rng.randint(0, 5))]

    names = ("fern", "fennel", "festoon", "amber", "alpaca", "alpine", "", "reed")
    inputs = {"array": lambda: (array(),), "limit": lambda: (array(), rng.randint(-3, 7)),
              "width": lambda: (array(), rng.randint(1, 7)), "matrix": lambda: (matrix(),),
              "paired": lambda: (array(), array()), "sorted": lambda: (sorted(array()), sorted(array())),
              "names": lambda: ([rng.choice(names) for _ in range(rng.randint(0, 4))],),
              "text": lambda: ("".join(rng.choice("aabbc") for _ in range(rng.randint(0, 12))),),
              "entries": lambda: ([(rng.choice(names), rng.randint(-3, 7)) for _ in range(rng.randint(0, 8))],)}
    rows = []
    for fn, question, kind in TASKS:
        args = list(dict.fromkeys(repr(inputs[kind]()) for _ in range(50)))[:10]
        name = fn.__name__
        rows.append({"id": f"trajectory-held-{name}", "function": name, "reference": getsource(fn),
                     "heading": f"def {name}{signature(fn)}:", "question": question,
                     "tests": [f"assert {name}{item} == {fn(*literal_eval(item))!r}" for item in args]})
    return rows

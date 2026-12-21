"""Benign author-written function problems for the attention-null replication."""

from inspect import getsource, signature


def weighted_arrival_count(n, links, start, limit):
    dist = [float('inf')] * n
    dist[start] = 0
    for _ in range(n - 1):
        for a, b, w in links:
            dist[b] = min(dist[b], dist[a] + w)
    return sum(d <= limit for d in dist)


def exit_rounds(n, links):
    living = set(range(n))
    result = [-1] * n
    current = 0
    while living:
        senders = {a for a, b in links if a in living and b in living}
        free = living - senders
        if not free:
            break
        for a in free:
            result[a] = current
        living -= free
        current += 1
    return result


def chart_two_color(n, pairs):
    color = [None] * n
    adj = [[] for _ in range(n)]
    for x, y in pairs:
        adj[x].append(y)
        adj[y].append(x)
    for i in range(n):
        if color[i] is not None:
            continue
        color[i] = 0
        waiting = [i]
        while waiting:
            a = waiting.pop()
            for b in adj[a]:
                if color[b] is None:
                    color[b] = 1 - color[a]
                    waiting.append(b)
                elif color[b] == color[a]:
                    return False
    return True


def can_chain_tagged_rows(pairs):
    return all(v == pairs[i + 1][0] for i, (_, v) in enumerate(pairs[:-1]))


def route_exactly_one_way(n, links, a, b):
    def reachable(start):
        known = {start}
        moves = [start]
        while moves:
            u = moves.pop()
            for v, w in links:
                if v == u and w not in known:
                    known.add(w)
                    moves.append(w)
        return known

    return (b in reachable(a)) != (a in reachable(b))


def strip_terrain_cavities(board):
    return [(i, j) for i in range(1, len(board) - 1) for j in range(1, len(board[i]) - 1)
            if all(board[i][j] < board[a][b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)))]


def rectangular_row_rise(board):
    if not board or not board[0]:
        return 0
    best = [0] * len(board[0])
    for i, row in enumerate(board):
        for j, value in enumerate(row):
            if i and j:
                best[j] = value + min(best[j], best[j - 1])
            elif i:
                best[j] += value
            elif j:
                best[j] = best[j - 1] + value
            else:
                best[j] = value
    return best[-1]


def two_rook_pair_count(marked):
    return sum(a == c or b == d for i, (a, b) in enumerate(marked) for c, d in marked[i + 1:])


def checkerboard_row_transitions(grid):
    if len(grid) < 2:
        return 0
    return sum((a ^ b ^ c ^ d) != 0 for top, bottom in zip(grid, grid[1:])
               for a, b, c, d in zip(top, top[1:], bottom, bottom[1:]))


def rotate_border_symbols(board):
    if not board or not board[0]:
        return [row[:] for row in board]
    h, w = len(board), len(board[0])
    sites = [(0, j) for j in range(w)]
    sites += [(i, w - 1) for i in range(1, h)]
    if h > 1:
        sites += [(h - 1, j) for j in range(w - 2, -1, -1)]
    if w > 1:
        sites += [(i, 0) for i in range(h - 2, 0, -1)]
    new = [row[:] for row in board]
    for (a, b), (c, d) in zip(sites, sites[1:] + sites[:1]):
        new[c][d] = board[a][b]
    return new


def paired_shelf_intervals(widths):
    answer = 0
    for i in range(len(widths)):
        low = widths[i]
        for j in range(i, len(widths)):
            low = min(low, widths[j])
            answer = max(answer, low * (j - i + 1))
    return answer


def bounded_descending_pairs(values, gap):
    return sum(values[i] > values[j] for i in range(len(values))
               for j in range(i + 1, min(len(values), i + gap + 1)))


def separated_triplet_floor(ticks):
    if len(ticks) < 3:
        return None
    values = sorted(ticks)
    return max(min(values[j] - values[0], values[-1] - values[j]) for j in range(1, len(values) - 1))


def strict_ascent_with_removal(values):
    for k in range(-1, len(values)):
        v = [p for i, p in enumerate(values) if i != k]
        if all(a < b for a, b in zip(v, v[1:])):
            return True
    return False


def orderfree_alt_pick_sum(values):
    minus, plus = -float('inf'), 0
    for value in values:
        minus, plus = max(minus, plus + value), max(plus, minus - value)
    return max(minus, plus)


def depth_bucket_totals(text):
    depth = 0
    bins = []
    i = 0
    while i < len(text):
        char = text[i]
        if char == '[':
            depth += 1
        elif char == ']':
            depth -= 1
        elif char.isdigit() or char == '-':
            last = i + 1
            while last < len(text) and text[last].isdigit():
                last += 1
            while len(bins) < depth:
                bins.append(0)
            bins[depth - 1] += int(text[i:last])
            i = last - 1
        i += 1
    return bins


def quoted_semicolon_count(text):
    quoted = False
    count = 1
    for char in text:
        if char == '"':
            quoted = not quoted
        elif char == ';' and not quoted:
            count += 1
    return count


def descending_reversed_words(text):
    words = text.split()
    return ' '.join(words[i][::-1] if i % 2 else words[i] for i in range(len(words)))


def sparse_key_last_integer(text):
    saved = {}
    for part in text.split(','):
        if not part.strip():
            continue
        key, value = part.split('=')
        saved[key.strip()] = int(value)
    return sorted(saved.items())


def scan_reversed_command_stream(commands):
    trail = [0]
    for c in commands:
        if c == 'L':
            trail.append(trail[-1] - 1)
        elif c == 'R':
            trail.append(trail[-1] + 1)
        elif len(trail) > 1:
            trail.pop()
    return trail[-1]


def distinct_positive_summands(total):
    ways = [0] * (total + 1)
    ways[0] = 1
    for x in range(1, total + 1):
        for t in range(total, x - 1, -1):
            ways[t] += ways[t - x]
    return ways[total]


def minimum_varied_transition_cost(costs):
    last = [0, 0, 0]
    for row in costs:
        last = [value + min(last[(i + 1) % 3], last[(i + 2) % 3]) for i, value in enumerate(row)]
    return min(last)


def tri_ascending_pick_count(values):
    return sum(values[i] < values[j] < values[k] for i in range(len(values))
               for j in range(i + 1, len(values)) for k in range(j + 1, len(values)))


def count_last_step_without_repeat(n):
    ways = [(1, 0, 0)]
    for k in range(1, n + 1):
        a, b, c = ways[k - 1]
        x, y, z = ways[k - 2] if k > 1 else (0, 0, 0)
        ways.append((0, a + c, x + y))
    return sum(ways[n])


def exact_pairing_under_limit(weights, limit):
    items = sorted(weights)
    i, j = 0, len(items) - 1
    result = 0
    while i < j:
        if items[i] + items[j] <= limit:
            i += 1
            result += 1
        j -= 1
    return result


def inverse_triangular_floor(value):
    k = 0
    while (k + 1) * (k + 2) // 2 <= value:
        k += 1
    return k


def number_line_union_size(ranges):
    integers = set()
    for a, b in ranges:
        integers.update(range(a, b + 1))
    return len(integers)


def rational_step_vouchers(numerator, denominator, budget):
    return (denominator * budget) // numerator


def nearest_multiple_ties_lower(value, step):
    low = value // step * step
    high = low + step
    return low if value - low <= high - value else high


def rectangle_corner_transforms(x, y, turns):
    for _ in range(turns % 4):
        x, y = -y, x
    return x, y


PROGRAMS = (
    ("graphs", weighted_arrival_count, "The links are directed triples (u,v,w) with nonnegative travel cost. Starting at start in a graph on 0 through n−1, count the vertices whose minimum travel cost is at most limit. Count start itself and ignore unreachable vertices.", [(4, [(0, 1, 8), (0, 2, 2), (2, 1, 2)], 0, 4), (2, [], 1, 0), (3, [(1, 2, 0), (0, 1, 0)], 0, 0), (3, [(1, 0, 1)], 0, 2), (1, [(0, 0, 6)], 0, 1)]),
    ("graphs", exit_rounds, "Repeatedly delete all vertices with no outgoing arc to any still-present vertex, using simultaneous rounds numbered from zero. Return the deletion round of each of vertices 0 through n−1, or −1 for a vertex that is never removed.", [(5, [(0, 1), (1, 2), (3, 4), (4, 3)]), (3, []), (0, []), (3, [(0, 0), (1, 0)]), (4, [(0, 1), (0, 2), (2, 3)])]),
    ("graphs", chart_two_color, "The undirected pairs require their endpoints among n integer vertices to have different colors. Return whether two colors suffice. A self-pair makes the requirement impossible; isolated vertices impose no requirements.", [(4, [(0, 1), (1, 2), (2, 0)]), (0, []), (3, [(0, 1), (1, 2)]), (2, [(1, 1)]), (4, [(0, 1), (1, 2), (2, 3), (0, 3)])]),
    ("graphs", can_chain_tagged_rows, "A catalogue contains ordered pairs of start and end labels, in a fixed order. Check that every pair's end equals the next pair's start. Return True for an empty list or a single pair.", [([(0, 1), (1, 3), (3, 0)],), ([],), ([('x', 'y')],), ([(1, 2), (3, 2)],), ([(0, 0), (0, 0), (1, 1)],)]),
    ("graphs", route_exactly_one_way, "Given directed ordered links on integer vertices, decide whether exactly one of these statements holds: b can be reached from a, or a can be reached from b. You may follow any number of directed links, including zero.", [(3, [(0, 1), (1, 2)], 0, 2), (2, [(0, 1), (1, 0)], 0, 1), (2, [], 1, 0), (3, [(0, 1)], 2, 2), (4, [(1, 2), (2, 3)], 3, 1)]),
    ("grids", strip_terrain_cavities, "Return a list of (row, column) tuples for interior cells of a rectangular board whose integer height is strictly lower than each of the four orthogonal neighbors. Order by row and then column. Boundary cells are never included.", [([[2, 2, 2], [2, 0, 2], [2, 2, 2]],), ([],), ([[0, 0, 0], [2, 0, 2], [2, 2, 2]],), ([[9]],), ([[4, 4, 4, 4], [4, 0, 3, 4], [4, 4, 4, 4]],)]),
    ("grids", rectangular_row_rise, "Return the minimum sum of visited cells in a rectangular board when moving from the top-left to the bottom-right using only one-cell moves down or right. Count both endpoints. An empty board has cost zero; values may be negative.", [([[1, 4, 2], [3, 1, 5]],), ([],), ([[7]],), ([[0, -1], [-2, 7]],), ([[2], [3], [4]],)]),
    ("grids", two_rook_pair_count, "Distinct rook locations are given as coordinate pairs. Count unordered pairs of rooks on the same row or same column. Intervening rooks do not block this count.", [([(0, 0), (0, 1), (1, 0)],), ([],), ([(0, 1)],), ([(0, 1), (0, 2), (0, 3)],), ([(1, 2), (2, 1)],)]),
    ("grids", checkerboard_row_transitions, "Count the adjacent 2-by-2 windows in a rectangular binary board that contain an odd number of 1 entries. A board with fewer than two rows or columns has count zero.", [([[0, 0], [0, 1]],), ([],), ([[1, 1], [1, 1]],), ([[1, 0, 0], [1, 0, 1]],), ([[1], [0], [1]],)]),
    ("grids", rotate_border_symbols, "Make a copy of the rectangular board. Read the border starting at the top-left, across the top, down the right, across the bottom in reverse, and up the left, visiting each cell only once. Each border value moves to the next position in that order, with wraparound. Interior cells remain unchanged.", [([[1, 2], [4, 3]],), ([[1, 2, 3, 4]],), ([[1], [2], [3]],), ([[8]],), ([[1, 2, 3], [4, 9, 5], [6, 7, 8]],), ([],)]),
    ("sequences", paired_shelf_intervals, "A histogram has consecutive bars of the given nonnegative integer heights, each of unit width. Return the largest area of a rectangle resting on the ground and contained below the tops of consecutive bars, or zero for no bars.", [([2, 1, 5, 6, 2, 3],), ([],), ([0, 0],), ([2, 2, 2],), ([4, 3, 2, 1],)]),
    ("sequences", bounded_descending_pairs, "In an ordered integer list, count index pairs i,j with i strictly before j, values[i] strictly greater than values[j], and j−i at most the nonnegative gap.", [([4, 1, 3, 1], 2), ([], 0), ([3, 2, 1], 0), ([-3, -4, -5], 1), ([2, 2, 2], 9)]),
    ("sequences", separated_triplet_floor, "Choose three distinct list positions and sort their three coordinate values. Maximize the smaller of the two adjacent coordinate gaps. Equal coordinates may occupy different positions. Return None if there are fewer than three positions.", [([9, 0, 4, 8],), ([],), ([3, 3, 3],), ([-10, 0, 10],), ([1, 1, 10, 12],)]),
    ("sequences", strict_ascent_with_removal, "Return whether the given list can be made strictly increasing by deleting at most one element without reordering. Empty and singleton lists are already strictly increasing.", [([1, 4, 2, 3],), ([],), ([2, 2, 2],), ([7, 6],), ([2, 1, 2, 1],)]),
    ("sequences", orderfree_alt_pick_sum, "Pick a subsequence, retaining order, and add its first value, subtract its second, add its third, and so on. Return the largest possible alternating sum, with the empty choice worth zero. Values may be negative.", [([4, 2, 5, 3],), ([],), ([-8, -2, -5],), ([-1, -9],), ([7, 7, 7],)]),
    ("parsing", depth_bucket_totals, "The input is the textual representation of a nested bracketed list of signed decimal integers with no spaces. The outer list has depth one. Return totals indexed from depth one to the deepest depth that contains an integer, using zero for missing intermediate depths. Return an empty list when there are no integers.", [("[1,[2,-4],[],[[-3]]]",), ("[]",), ("[[[5]],4]",), ("[[-1,1],-2]",), ("[[],[[]]]",)]),
    ("parsing", quoted_semicolon_count, "Treat semicolons appearing outside double-quoted regions as field separators. Count the fields, including empty ones. Quotes are balanced, are never escaped, and toggle whether the scanner is currently inside a quoted region.", [("a;\"b;c\";",), ("",), (";;",), ("\";\"",), ("a;\"\";b",)]),
    ("parsing", descending_reversed_words, "Split a string into whitespace-separated words. Reverse the characters of every second word, considering the first word number one. Join the resulting words with exactly one space and omit any leading or trailing spaces.", [(" alpha beta gamma delta ",), ("",), ("a     bb\tc",), ("foobar",), ("red blue green violet",)]),
    ("parsing", sparse_key_last_integer, "Parse comma-separated fields written key=value, ignoring empty fields. Keys contain no commas or equals signs. Strip surrounding whitespace, parse signed decimal integers, and keep the most recent value for each key. Return a list of (key, value) tuples sorted by key.", [("a=1, b=-3,a=7",), ("",), (",x=0,, a=+2,",), ("q=-0,q=4",), ("  bb = 12, a=01",)]),
    ("parsing", scan_reversed_command_stream, "A cursor starts at zero. Each L records a move left and R records a move right. A U reverses the most recent move that has not already been reversed; it does nothing if none remain. Undo operations themselves are not moves. Return the final position.", [("RRLUU",), ("UU",), ("",), ("LRUUR",), ("RRULU",)]),
    ("optimization", distinct_positive_summands, "Count unordered decompositions of a nonnegative integer into distinct positive integer parts. Every part may be used at most once. The empty decomposition counts once for zero.", [(0,), (1,), (3,), (5,), (8,), (12,)]),
    ("optimization", minimum_varied_transition_cost, "Each row has the costs of choosing options zero, one, or two. Choose one option per row with different choices on adjacent rows. Return the minimum possible total cost, or zero when there are no rows. Costs may be negative.", [([],), ([[3, 1, 7]],), ([[2, 4, 1], [0, -2, 2]],), ([[0, 0, 0], [1, 5, 6], [0, 2, 1]],), ([[2, 2, 2], [2, 2, 2]],)]),
    ("optimization", tri_ascending_pick_count, "Count triples of distinct positions i<j<k for which the corresponding three values are strictly increasing. Count by positions even if values repeat elsewhere in the list.", [([1, 2, 3],), ([],), ([4, 3, 2, 1],), ([1, 2, 2, 3],), ([3, 1, 4, 2, 6],)]),
    ("optimization", count_last_step_without_repeat, "Count strings of step sizes one and two whose sum equals n, with no two adjacent steps of equal size. Order matters. The empty sequence has sum zero and is counted once.", [(0,), (1,), (2,), (3,), (4,), (9,)]),
    ("optimization", exact_pairing_under_limit, "Choose the maximum number of disjoint pairs of positions such that each pair's two nonnegative weights sum to at most limit. Unused positions are permitted. Return the number of pairs.", [([1, 9, 2, 8], 10), ([], 5), ([4, 4, 4], 7), ([4, 1, 3, 2, 0], 4), ([0, 0, 0], 0)]),
    ("arithmetic", inverse_triangular_floor, "For a nonnegative integer value, return the largest nonnegative k whose triangular number k(k+1)/2 is at most value.", [(0,), (1,), (2,), (3,), (14,), (10000,)]),
    ("arithmetic", number_line_union_size, "Each pair gives inclusive low and high integer endpoints with low at most high. Return how many distinct integers lie in at least one of the ranges. An empty list describes no integers.", [([(1, 4), (3, 7)],), ([],), ([(-2, 0), (0, 0), (4, 5)],), ([(0, 0)],), ([(-1, 1), (-1, 1)],)]),
    ("arithmetic", rational_step_vouchers, "A voucher costs numerator/denominator units, where both integers are positive. Return the largest integer number of vouchers purchasable with the nonnegative integer budget, using exact arithmetic.", [(3, 2, 5), (3, 100, 1), (4, 1, 0), (5, 3, 20), (1, 4, 11), (8, 7, 1)]),
    ("arithmetic", nearest_multiple_ties_lower, "Round the signed integer value to the nearest integer multiple of the positive step. When equally distant from two multiples, return the smaller multiple.", [(11, 5), (-7, 4), (-6, 4), (8, 4), (0, 11), (10, 4)]),
    ("arithmetic", rectangle_corner_transforms, "Rotate an integer coordinate pair in the plane counterclockwise around the origin by the given number of quarter-turns. Negative turns mean clockwise. Return the resulting pair as a tuple.", [(1, 2, 1), (-3, 5, -1), (0, 0, 7), (4, 1, 2), (4, 1, 4), (1, -2, 11)]),
)


def cases():
    for category, reference, question, arguments in PROGRAMS:
        name = reference.__name__
        tests = [f"assert {name}({', '.join(map(repr, args))}) == {reference(*args)!r}" for args in arguments]
        yield {"id": f"attention-null-held-{name}", "question": question, "family": category,
               "function": name, "heading": f"def {name}{signature(reference)}:",
               "reference": getsource(reference), "tests": tests}

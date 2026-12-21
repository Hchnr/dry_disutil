"""Authored, closed-function problems for the Q/K restoration holdout."""

from inspect import getsource, signature


def allocate_proportional_cents(cents, weights):
    if not weights:
        return []
    total = sum(weights)
    shares = [divmod(cents * weight, total) for weight in weights]
    result = [whole for whole, remainder in shares]
    priority = sorted(range(len(weights)), key=lambda i: (-shares[i][1], i))
    for i in priority[:cents - sum(result)]:
        result[i] += 1
    return result


def common_clock_hours(first, second):
    def hours(windows):
        result = set()
        for start, end in windows:
            result.update((start + offset) % 24 for offset in range((end - start) % 24))
        return result

    return len(hours(first) & hours(second))


def decimal_borrow_positions(larger, smaller):
    positions = []
    index = 0
    borrowed = 0
    while larger or smaller:
        larger, upper = divmod(larger, 10)
        smaller, lower = divmod(smaller, 10)
        borrowed = int(upper - borrowed < lower)
        if borrowed:
            positions.append(index)
        index += 1
    return positions


def normalize_mixed_counter(counts, bases):
    result = counts[:]
    for index, base in enumerate(bases):
        carry, result[index] = divmod(result[index], base)
        result[index + 1] += carry
    return result


def capped_reinvestment(balance, percent, cap, rounds):
    for _ in range(rounds):
        balance += min(cap, balance * percent // 100)
    return balance


def matching_catalog_cuts(labels):
    left = set()
    right = {}
    for label in labels:
        right[label] = right.get(label, 0) + 1
    cuts = []
    for index, label in enumerate(labels[:-1], 1):
        left.add(label)
        right[label] -= 1
        if not right[label]:
            del right[label]
        if left == right.keys():
            cuts.append(index)
    return cuts


def cancel_full_runs(items, size):
    runs = []
    for item in items:
        if runs and runs[-1][0] == item:
            runs[-1][1] += 1
        else:
            runs.append([item, 1])
        if runs[-1][1] == size:
            runs.pop()
    return [item for item, count in runs for _ in range(count)]


def merge_source_switches(left, right):
    i = j = switches = 0
    previous = None
    while i < len(left) or j < len(right):
        if j == len(right) or (i < len(left) and left[i] <= right[j]):
            source = 0
            i += 1
        else:
            source = 1
            j += 1
        switches += previous is not None and source != previous
        previous = source
    return switches


def prior_strictly_higher(prices):
    high = []
    result = []
    for i, price in enumerate(prices):
        while high and prices[high[-1]] <= price:
            high.pop()
        result.append(high[-1] if high else -1)
        high.append(i)
    return result


def overlap_token_matches(tokens, pattern):
    length = len(pattern)
    return [i for i in range(len(tokens) - length + 1) if tokens[i:i + length] == pattern]


def mirror_table_minimum_edits(board):
    height = len(board)
    width = len(board[0]) if height else 0
    edits = 0
    for row in range((height + 1) // 2):
        for column in range((width + 1) // 2):
            rows = {row, height - 1 - row}
            columns = {column, width - 1 - column}
            ones = sum(board[r][c] for r in rows for c in columns)
            edits += min(ones, len(rows) * len(columns) - ones)
    return edits


def reflect_diagonal_walk(height, width, start, direction, moves):
    row, column = start
    vertical, horizontal = direction
    visits = [[0] * width for _ in range(height)]
    for _ in range(moves):
        visits[row][column] += 1
        if height > 1:
            if not 0 <= row + vertical < height:
                vertical = -vertical
            row += vertical
        if width > 1:
            if not 0 <= column + horizontal < width:
                horizontal = -horizontal
            column += horizontal
    visits[row][column] += 1
    return visits


def settle_partitioned_columns(board):
    result = [list(row) for row in board]
    width = len(board[0]) if board else 0
    for column in range(width):
        target = len(board) - 1
        for row in range(len(board) - 1, -1, -1):
            if result[row][column] == '#':
                target = row - 1
            elif result[row][column] != '.':
                result[row][column], result[target][column] = result[target][column], result[row][column]
                target -= 1
    return [''.join(row) for row in result]


def nearest_named_anchor(board):
    anchors = [(row, col) for row, line in enumerate(board) for col, value in enumerate(line) if value != '.']
    if not anchors:
        return board[:]
    result = []
    for row, line in enumerate(board):
        filled = []
        for col in range(len(line)):
            a, b = min(anchors, key=lambda point: (abs(point[0] - row) + abs(point[1] - col), *point))
            filled.append(board[a][b])
        result.append(''.join(filled))
    return result


def largest_monochrome_square(board):
    width = len(board[0]) if board else 0
    previous = [0] * width
    largest = 0
    for row, line in enumerate(board):
        current = [1] * width
        for col in range(1, width):
            if row and line[col] == line[col - 1] == board[row - 1][col] == board[row - 1][col - 1]:
                current[col] += min(current[col - 1], previous[col], previous[col - 1])
        previous = current
        largest = max(largest, max(current, default=0))
    return largest


def canonical_catalog_path(path):
    components = []
    for part in path.split('/'):
        if part == '..':
            if components:
                components.pop()
        elif part and part != '.':
            components.append(part)
    return '/' + '/'.join(components)


def continued_comment_lines(lines):
    result = []
    pending = ''
    continuing = False
    for line in lines:
        line = line.split('#', 1)[0].rstrip()
        continuing = line.endswith('\\')
        if continuing:
            pending += line[:-1]
        else:
            result.append(pending + line)
            pending = ''
    if continuing:
        result.append(pending)
    return result


def fill_numbered_slots(template, values):
    index = 0
    output = []
    while index < len(template):
        pair = template[index:index + 2]
        if pair in ('[[', ']]'):
            output.append(pair[0])
            index += 2
        elif template[index] == '[':
            end = template.index(']', index + 1)
            number = int(template[index + 1:end])
            output.append(values[number] if number < len(values) else template[index:end + 1])
            index = end + 1
        else:
            output.append(template[index])
            index += 1
    return ''.join(output)


def release_label_order(labels):
    def key(label):
        main, separator, preview = label.partition('-')
        version = tuple(map(int, main.split('.')))
        return version, not separator, int(preview) if separator else 0

    return sorted(labels, key=key)


def sum_ledger_cents(entries):
    total = 0
    for entry in entries:
        token = entry.strip()
        sign = -1 if token.startswith('-') else 1
        whole, _, fraction = token.lstrip('+-').partition('.')
        total += sign * (100 * int(whole) + int(fraction.ljust(2, '0')))
    return total


def single_connection_failures(vertex_count, links):
    failures = []
    for ignored, (start, end) in enumerate(links):
        adj = [[] for _ in range(vertex_count)]
        for index, (a, b) in enumerate(links):
            if index != ignored:
                adj[a].append(b)
                adj[b].append(a)
        seen = {start}
        todo = [start]
        while todo:
            for neighbor in adj[todo.pop()]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    todo.append(neighbor)
        if end not in seen:
            failures.append(ignored)
    return failures


def rooted_network_totals(weights, links, root):
    adj = [[] for _ in weights]
    for a, b in links:
        adj[a].append(b)
        adj[b].append(a)
    order = [root]
    parent = {root: root}
    for a in order:
        for b in adj[a]:
            if b not in parent:
                parent[b] = a
                order.append(b)
    totals = weights[:]
    for a in reversed(order[1:]):
        totals[parent[a]] += totals[a]
    return totals


def best_mutual_contacts(vertex_count, links, person):
    contacts = [set() for _ in range(vertex_count)]
    for a, b in links:
        contacts[a].add(b)
        contacts[b].add(a)
    scores = {other: len(contacts[person] & contacts[other])
              for other in range(vertex_count) if other != person and other not in contacts[person]}
    best = max(scores.values(), default=0)
    return [other for other, score in scores.items() if score == best and score > 0]


def smallest_complete_arc_walk(vertex_count, arcs, start):
    adj = [[] for _ in range(vertex_count)]
    for a, b in arcs:
        adj[a].append(b)
    for options in adj:
        options.sort(reverse=True)
    stack = [start]
    backwards = []
    while stack:
        options = adj[stack[-1]]
        if options:
            stack.append(options.pop())
        else:
            backwards.append(stack.pop())
    route = backwards[::-1]
    if len(route) != len(arcs) + 1:
        return None
    used = {}
    for arc in arcs:
        used[arc] = used.get(arc, 0) + 1
    for arc in zip(route, route[1:]):
        if not used.get(arc):
            return None
        used[arc] -= 1
    return route


def count_oriented_triangles(vertex_count, arcs):
    edges = set(arcs)
    return sum((a, b) in edges and (b, c) in edges and (c, a) in edges
               for a in range(vertex_count)
               for b in range(a + 1, vertex_count)
               for c in range(a + 1, vertex_count) if b != c)


def minimum_supply_bundle_cost(bundles, demand):
    best = [0] + [float('inf')] * demand
    for supplied in range(demand):
        for amount, price in bundles:
            next_supply = min(demand, supplied + amount)
            best[next_supply] = min(best[next_supply], best[supplied] + price)
    return None if best[-1] == float('inf') else best[-1]


def minimum_trip_recharges(legs, capacity):
    if any(leg > capacity for leg in legs):
        return None
    left = capacity
    stops = 0
    for leg in legs:
        if leg > left:
            stops += 1
            left = capacity
        left -= leg
    return stops


def minimum_distinct_shift_cost(costs):
    minimum = {0: 0}
    for row in costs:
        updated = {}
        for used, cost in minimum.items():
            for column, extra in enumerate(row):
                bit = 1 << column
                if extra is not None and not used & bit:
                    after = used | bit
                    updated[after] = min(updated.get(after, float('inf')), cost + extra)
        minimum = updated
    return min(minimum.values(), default=None)


def minimum_caption_raggedness(words, width):
    best = [float('inf')] * len(words) + [0]
    for start in range(len(words) - 1, -1, -1):
        occupied = 0
        for end in range(start, len(words)):
            occupied += len(words[end]) + (end != start)
            unused = width - occupied
            if unused < 0:
                break
            penalty = unused ** 2 if end < len(words) - 1 else 0
            best[start] = min(best[start], penalty + best[end + 1])
    return None if best[0] == float('inf') else best[0]


def minimum_neighbor_merge_toll(piles):
    size = len(piles)
    if size < 2:
        return 0
    prefix = [0]
    for pile in piles:
        prefix.append(prefix[-1] + pile)
    best = [[0] * (size + 1) for _ in piles]
    for length in range(2, size + 1):
        for start in range(size - length + 1):
            end = start + length
            best[start][end] = prefix[end] - prefix[start] + min(
                best[start][cut] + best[cut][end] for cut in range(start + 1, end)
            )
    return best[0][size]


SPECS = (
    ("arithmetic", allocate_proportional_cents,
     "Divide a nonnegative integer number of cents among recipients with nonnegative integer weights. First assign the floor of each recipient's exact proportional share. Give the remaining cents one each to recipients by descending fractional share, breaking ties by lower input index. Return assigned cents in input order. Nonempty weights have positive sum. For empty weights return [].",
     [(7, [1, 1, 1]), (11, [1, 3, 2]), (5, [0, 9, 0]), (0, [1, 2]), (4, []), (23, [4, 4, 7])]),
    ("arithmetic", common_clock_hours,
     "Two lists describe availability on the same repeating 24-hour clock. Each pair (start, end) has integer endpoints from 0 to 23 and includes the hours starting at start and ending just before end, wrapping through midnight if start > end. Equal endpoints describe zero hours. Count distinct whole hours included in both lists.",
     [([(22, 4)], [(0, 5)]), ([(1, 3), (2, 5)], [(2, 6)]), ([], [(0, 23)]), ([(2, 2)], [(1, 3)]), ([(23, 0)], [(0, 1), (23, 0)]), ([(6, 10)], [(10, 12)])]),
    ("arithmetic", decimal_borrow_positions,
     "Perform ordinary base-10 column subtraction of nonnegative integers larger minus smaller, where larger is at least smaller. Return the ascending list of digit positions that borrow from the next higher column. The units position is zero. A position that cannot pay back an incoming borrow without borrowing again is included.",
     [(1000, 1), (543, 29), (11, 11), (705, 506), (0, 0), (1000, 999)]),
    ("arithmetic", normalize_mixed_counter,
     "A list of integer counts orders denominations from smallest to largest. Each positive bases[i] specifies how many units of count i equal one unit of count i+1. There is one more count than base. Preserve the total while normalizing every count except the largest into 0 through bases[i]-1. Counts may be negative and the largest normalized count is unrestricted. Return a new list in the original order.",
     [([73, 65, 0], [60, 60]), ([-1, 0, 0], [10, 10]), ([12, -1, 5], [6, 4]), ([7], []), ([0, 3, 2], [1, 1]), ([59, 59, 4], [60, 60])]),
    ("arithmetic", capped_reinvestment,
     "Start with the given integer balance. For each round, calculate floor(current balance times percent divided by 100), cap that round's addition at cap, and add it back to the balance before the next round. All arguments are nonnegative integers. Return the final balance.",
     [(100, 10, 13, 4), (19, 15, 100, 3), (75, 8, 3, 3), (15, 10, 12, 0), (0, 200, 100, 4), (100, 10, 0, 2)]),
    ("sequences", matching_catalog_cuts,
     "For every split into a nonempty prefix and nonempty suffix, compare the sets of distinct string labels on the two sides. Return the lengths of the prefixes whose label sets equal their suffix label sets, in increasing order. Repeated labels need not occur equally often on the two sides.",
     [(['a', 'b', 'b', 'a', 'b'],), ([],), (['x'],), (['x', 'x', 'x'],), (['a', 'b', 'a', 'c', 'b'],), (['a', 'b', 'a', 'b'],)]),
    ("sequences", cancel_full_runs,
     "Scan the list from left to right into a working list. After appending each item, if the final size items are all equal, delete those size items immediately before advancing. Return the final working list. size is positive and equal items are identified by ordinary equality.",
     [([1, 2, 2, 1], 2), ([1, 1, 1, 1], 3), (['a', 'b'], 1), ([], 2), ([3, 1, 1, 1, 3, 3, 2], 3), ([2, 1, 2], 4)]),
    ("sequences", merge_source_switches,
     "Merge two ascending integer lists in sorted order, taking items from left before equal items from right. Count the adjacent output positions at which the source list changes. Return zero for an empty merge or a merge supplied entirely by one side.",
     [([1, 4, 4], [2, 3, 4, 9]), ([1, 1], [1, 1]), ([], []), ([], [3, 4]), ([-2, 0], [-3, -1, 2]), ([7], [2])]),
    ("sequences", prior_strictly_higher,
     "For each integer price, return the largest earlier index with a strictly higher price, or -1 when no such earlier price exists. Return one index per price in original order. Indices start at zero.",
     [([8, 3, 6, 6, 2, 9],), ([],), ([2],), ([5, 5, 5],), ([-1, -3, -4, -2],), ([5, 4, 3, 2],)]),
    ("sequences", overlap_token_matches,
     "Return the ascending list of zero-based starting indices where the integer list pattern occurs contiguously in tokens. Include overlapping matches. An empty pattern matches at every boundary, including one immediately after the final token.",
     [([1, 1, 1], [1, 1]), ([4, 7], []), ([], []), ([], [1]), ([4, 3, 4, 3, 4], [3, 4]), ([2], [2, 2])]),
    ("grids", mirror_table_minimum_edits,
     "Flip individual bits of a rectangular 0/1 board to make it invariant under both reversing the rows and reversing the columns. Return the fewest flips required. Empty boards or boards with zero columns need zero flips.",
     [([[1, 0, 0], [1, 1, 0]],), ([[0, 1]],), ([[1], [0], [0]],), ([],), ([[], []],), ([[0, 1, 0], [1, 0, 1], [0, 1, 0]],)]),
    ("grids", reflect_diagonal_walk,
     "Walk on a height-by-width board from the given zero-based (row, column) start. The direction contains a row and column increment, each +1 or -1. In each move, reverse an increment before stepping if it would leave that axis's bounds. On an axis of size one stay fixed. Return a matrix of visit counts including the initial cell and the cell reached after each of moves moves. Both dimensions are positive.",
     [(2, 3, (0, 0), (1, 1), 4), (1, 3, (0, 2), (-1, 1), 3), (3, 1, (1, 0), (1, -1), 4), (1, 1, (0, 0), (1, 1), 8), (2, 2, (0, 1), (-1, 1), 2), (3, 4, (0, 1), (1, 1), 0)]),
    ("grids", settle_partitioned_columns,
     "A rectangular board is a list of strings. A dot is empty, # is a fixed shelf, and every other character is a movable item. In each column, settle items as far down as possible, staying within their original shelf-separated segment and keeping their vertical order. Return the resulting list of strings.",
     [(['AB', 'C.', '..'],), (['a#', '.b', '#.', 'c.', '..'],), ([],), (['', ''],), (['a#b'],), (['a.', '#b', 'c#', '..', 'd.'],)]),
    ("grids", nearest_named_anchor,
     "A rectangular board is a list of strings where dots are blanks and other characters are named anchors. Replace each blank by the character of the nearest original anchor in Manhattan distance. For a tie, select the anchor with the smaller row, then smaller column. Return a list of strings. With no anchors, return the board as given.",
     [(['A.B', '...'],), (['.C.', 'D..'],), ([],), (['...', '...'],), (['', ''],), (['..z..', 'x...y', '.....'],)]),
    ("grids", largest_monochrome_square,
     "Return the side length of the largest axis-aligned square region in a rectangular integer board whose cells all have the same value. A one-cell square qualifies. Return zero for a board with no cells.",
     [([[2, 2, 1], [2, 2, 1], [1, 1, 1]],), ([],), ([[], []],), ([[5]],), ([[0, 0, 0], [0, 1, 0], [0, 0, 0]],), ([[2, 2, 2, 3], [2, 2, 2, 3], [2, 2, 2, 3]],)]),
    ("parsing", canonical_catalog_path,
     "Normalize an absolute slash-separated catalog path. Ignore empty components and components equal to a single dot. Each component equal to two dots removes the most recent retained component if any. All other components are literal. Return a path with a single leading slash and single separators, ending in a slash only for the root.",
     [('/a//b/./../c/',), ('/a/../../..',), ('/',), ('/..hidden/.../x',), ('////',), ('/north/./east/../east',)]),
    ("parsing", continued_comment_lines,
     "Process a list of physical lines without newline characters. Strip the first # and all text after it on each line, then remove trailing whitespace. If the result ends in a backslash, remove just that backslash and concatenate the next processed line directly, without inserting a separator. Otherwise end the current logical line. Preserve leading spaces and empty logical lines. An unfinished continuation at the end still yields a logical line.",
     [(['red\\ # note', '  blue  ', '# only'],), ([],), (['one\\', 'two\\', 'three'],), (['\\'],), (['x\\', '# comment', 'y'],), (['  ', 'abc  #comment', 'x\\\\', 'y'],)]),
    ("parsing", fill_numbered_slots,
     "Read the template left to right. A double open bracket [[ is a literal [ and a double close bracket ]] is a literal ]. Otherwise a single open bracket begins a placeholder of the form [decimal digits]. Replace it with the string at that zero-based index in values, or keep the placeholder verbatim if the index is out of range. The template is well formed under these rules and replacements are inserted verbatim without further expansion.",
     [('[0] sees [1]', ['abc', 'xyz']), ('[[0]] [00] [09]', ['X']), ('', []), ('[1] [0]', ['[1]', '']), ('[[[2]]]', ['x', 'y', 'z']), ('[[open]] [0]', ['x'])]),
    ("parsing", release_label_order,
     "Each release has three dot-separated nonnegative integers, optionally followed by a hyphen and a nonnegative preview number. Sort the labels by the three numeric version components. Within the same numeric version, previews come before the release without a preview and order by numeric preview number. Preserve the original order of equal keys and return original label strings.",
     [(['2.0.0', '1.10.0', '1.2.0'],), (['1.2.3', '1.2.3-10', '1.2.3-2'],), ([],), (['01.2.0-1', '1.02.0-01'],), (['1.1.1-0', '1.1.1', '1.1.0'],), (['0.0.0', '0.0.0'],)]),
    ("parsing", sum_ledger_cents,
     "Each string contains a decimal money amount with optional surrounding whitespace and optional leading + or -. The whole-dollar part has at least one digit and the optional decimal point is followed by one or two digits. Return the sum in integer cents using exact arithmetic. One fractional digit denotes tenths of a dollar.",
     [([' +2.1 ', '-0.05', '0.01'],), ([],), (['-01.01', '+0.9'],), (['2', '-2.00'],), (['9999999999999999.99', '0.01'],), (['-0.00', '1.05', '-1.1'],)]),
    ("graphs", single_connection_failures,
     "An undirected graph has vertex_count vertices numbered from zero and links given in list order. Return the ascending list of link indices whose individual removal increases the number of connected components. Parallel links and loops are allowed and only the indexed link is removed in each trial.",
     [(4, [(0, 1), (1, 2), (2, 0), (2, 3)]), (0, []), (4, [(0, 1), (2, 3)]), (3, [(0, 1), (1, 0), (1, 2)]), (2, [(1, 1)]), (4, [(3, 2), (2, 1), (1, 0)])]),
    ("graphs", rooted_network_totals,
     "The weights list supplies one signed weight per vertex of a nonempty undirected tree. Number vertices by list index. Orient the tree away from root, and return for each vertex the sum of its own weight and the weights of all its descendants. Return totals in vertex-index order.",
     [([3, 1, 4, 2], [(0, 1), (0, 2), (2, 3)], 0), ([3, 1, 4, 2], [(0, 1), (0, 2), (2, 3)], 3), ([7], [], 0), ([0, -5, 2], [(1, 2), (0, 1)], 1), ([2, -2], [(1, 0)], 1), ([5, 0, 2], [(0, 1), (2, 1)], 0)]),
    ("graphs", best_mutual_contacts,
     "An undirected graph on vertex_count vertices describes direct contacts. For person, consider candidates other than that person and their direct contacts. Score each candidate by the number of distinct neighbors shared with person. Return all candidate indices tied for the highest positive score in ascending order. Ignore repeated links and assume there are no self-links.",
     [(5, [(0, 1), (0, 2), (3, 1), (3, 2), (4, 1)], 0), (3, [], 1), (4, [(0, 1), (1, 2), (1, 3)], 0), (2, [(0, 1)], 0), (5, [(0, 1), (1, 3), (1, 3), (2, 4)], 0), (5, [(0, 2), (4, 2), (1, 2), (1, 0)], 0)]),
    ("graphs", smallest_complete_arc_walk,
     "Given numbered graph vertices and directed arcs as ordered vertex pairs, return the lexicographically smallest list of vertices of a walk starting at start that uses every arc exactly once. Repeated arcs and loops are allowed. Return None when no such walk exists. With no arcs, return a list containing start.",
     [(3, [(0, 1), (0, 2), (2, 0)], 0), (3, [(0, 2), (2, 0), (0, 1), (1, 0)], 0), (2, [(0, 1), (0, 1)], 0), (4, [(2, 3)], 0), (2, [(0, 0), (0, 1), (1, 0), (0, 1)], 0), (3, [], 2)]),
    ("graphs", count_oriented_triangles,
     "Count directed cycles on three distinct vertices in a graph with vertex_count vertices numbered from zero. Count each cycle once regardless of starting vertex. Count opposite traversals separately when both exist. Ignore repeated arcs and loops.",
     [(3, [(0, 1), (1, 2), (2, 0)]), (3, [(0, 1), (1, 2), (2, 0), (0, 2), (2, 1), (1, 0)]), (0, []), (2, [(0, 1), (1, 0), (0, 0)]), (4, [(0, 1), (1, 2), (2, 0), (1, 2), (2, 3), (3, 1)]), (3, [(0, 1), (1, 2), (0, 2)])]),
    ("optimization", minimum_supply_bundle_cost,
     "Each bundle gives a positive integer quantity and nonnegative integer price. You may buy any number of each bundle. Minimize total cost to obtain at least the nonnegative integer demand, allowing excess. Return None when demand is impossible.",
     [([(5, 8), (3, 3)], 7), ([(4, 2)], 10), ([], 3), ([], 0), ([(2, 0), (3, 2)], 5), ([(5, 2), (3, 2), (4, 9)], 8)]),
    ("optimization", minimum_trip_recharges,
     "Travel consecutive legs with the given nonnegative integer lengths on a battery of integer capacity. Start fully charged. At any junction between legs you may restore to full capacity. Each distance unit consumes one unit of charge and no charging is possible mid-leg. Return the minimum number of recharges or None for an impossible trip.",
     [([3, 2, 4, 1], 5), ([6], 5), ([], 0), ([0, 0, 0], 0), ([5, 0, 5, 1], 5), ([2, 1, 2], 5)]),
    ("optimization", minimum_distinct_shift_cost,
     "Each row in a rectangular cost matrix describes a worker, and each column describes a shift. Assign every worker one distinct shift to minimize total cost. A None entry forbids that assignment and integer costs may be negative. Unused shifts are allowed. Return None if a complete assignment is impossible, or zero for no workers.",
     [([[2, 5], [1, 9]],), ([],), ([[None, 0], [None, -2]],), ([[None, -4, 1], [2, None, -5]],), ([[], []],), ([[9], [1]],)]),
    ("optimization", minimum_caption_raggedness,
     "Wrap the list of nonempty words into lines of at most width characters, keeping order and putting exactly one space between words on the same line. A nonfinal line incurs the square of its unused width, and the final line incurs zero penalty. Return the minimum total penalty, zero for an empty list, or None if a word cannot fit.",
     [(['aaa', 'b', 'cc', 'ddddd'], 6), ([], 0), (['abcd'], 3), (['abc'], 3), (['a', 'b', 'c', 'd'], 1), (['a', 'bb', 'a', 'bbbb'], 5)]),
    ("optimization", minimum_neighbor_merge_toll,
     "Repeatedly merge two adjacent piles into one pile whose size is the sum of their sizes. Each merge incurs a toll equal to the resulting pile size. For the given ordered list of nonnegative sizes, return the smallest total toll to merge all piles into one. Zero or one pile has zero toll.",
     [([4, 1, 2, 4],), ([],), ([5],), ([0, 0, 0],), ([3, 1, 1],), ([10, 1, 1, 1, 10],)]),
)


def cases():
    for family, reference, question, inputs in SPECS:
        name = reference.__name__
        source = getsource(reference)
        scope = {}
        exec(source, scope)
        tests = [
            f"assert {name}({', '.join(map(repr, arguments))}) == {scope[name](*arguments)!r}"
            for arguments in inputs
        ]
        yield {
            "id": f"qk-restore-held-{name}",
            "question": question,
            "family": family,
            "function": name,
            "heading": f"def {name}{signature(reference)}:",
            "reference": source,
            "tests": tests,
        }

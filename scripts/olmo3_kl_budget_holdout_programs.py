"""Independent, closed Python function tasks for the KL-budget holdout."""

from inspect import getsource, signature


def booklet_page_order(page_count):
    padded = (page_count + 3) // 4 * 4
    pages = []
    for low in range(1, padded // 2 + 1, 2):
        high = padded + 1 - low
        order = (high, low, low + 1, high - 1)
        pages.append(tuple(number if number <= page_count else 0 for number in order))
    return pages


def recover_mean_entry(values, mean):
    return (len(values) + 1) * mean - sum(values)


def plan_shaded_cutout(outer, cutout):
    x, y, right, top = outer
    a, b, far_right, far_top = cutout
    overlap_width = max(0, min(right, far_right) - max(x, a))
    overlap_height = max(0, min(top, far_top) - max(y, b))
    return (right - x) * (top - y) - overlap_width * overlap_height


def alternating_digit_blocks(number, width):
    digits = str(abs(number))
    total = 0
    sign = 1
    for end in range(len(digits), 0, -width):
        total += sign * int(digits[max(0, end - width):end])
        sign = -sign
    return total


def compare_recipe_strength(first, second):
    a, b = first
    c, d = second
    difference = a * d - b * c
    return (difference > 0) - (difference < 0)


def overlapping_gear_teeth(first_size, second_size, engagements):
    from math import lcm

    return min(engagements, lcm(first_size, second_size))


def displacement_after_throttle(initial, segments):
    speed = initial
    distance = 0
    for count, increment in segments:
        distance += count * speed + increment * count * (count + 1) // 2
        speed += count * increment
    return distance, speed


def first_sorted_complement_pair(values, target):
    first = {}
    best = None
    for right, value in enumerate(values):
        if target - value in first:
            candidate = (first[target - value], right)
            if best is None or candidate < best:
                best = candidate
        first.setdefault(value, right)
    return best


def merge_with_source_quotas(left, right, left_quota, right_quota):
    output = []
    i = j = 0
    while i < len(left) or j < len(right):
        output.extend(left[i:i + left_quota])
        output.extend(right[j:j + right_quota])
        i += left_quota
        j += right_quota
    return output


def earliest_complete_label_cycle(arrivals, labels):
    target = set(labels)
    if not target:
        return 0
    remaining = target.copy()
    for index, item in enumerate(arrivals, 1):
        remaining.discard(item)
        if not remaining:
            return index
    return -1


def exact_window_endpoint_means(values):
    count = 0
    for i in range(len(values)):
        inside_sum = 0
        for j in range(i + 2, len(values)):
            inside_sum += values[j - 1]
            count += 2 * inside_sum == (values[i] + values[j]) * (j - i - 1)
    return count


def longest_fixed_frequency_fragment(values, limit):
    counts = {}
    start = longest = 0
    for end, value in enumerate(values):
        counts[value] = counts.get(value, 0) + 1
        while counts[value] > limit:
            removed = values[start]
            counts[removed] -= 1
            start += 1
        longest = max(longest, end - start + 1)
    return longest


def stable_axis_winner(tags, points):
    totals = {}
    for tag, point in zip(tags, points):
        totals[tag] = totals.get(tag, 0) + point
    return max(totals, key=totals.get, default=None)


def aligned_repeated_measurements(values, offsets):
    answer = []
    for start in range(len(values)):
        if all(0 <= start + offset < len(values) and values[start + offset] == values[start]
               for offset in offsets):
            answer.append(start)
    return answer


def labeled_region_rectangles(board):
    limits = {}
    for row, line in enumerate(board):
        for col, label in enumerate(line):
            if label == '.':
                continue
            if label not in limits:
                limits[label] = (row, col, row, col)
            top, left, _, right = limits[label]
            limits[label] = (top, min(left, col), row, max(right, col))
    return [(label, *limits[label]) for label in sorted(limits)]


def cross_out_marked_axes(board):
    rows = {row for row, line in enumerate(board) if 0 in line}
    cols = {col for line in board for col, cell in enumerate(line) if cell == 0}
    return [[0 if row in rows or col in cols else cell for col, cell in enumerate(line)]
            for row, line in enumerate(board)]


def snake_fill_board(values, width, padding):
    board = []
    for index in range(0, len(values), width):
        row = values[index:index + width]
        row.extend([padding] * (width - len(row)))
        board.append(row[::-1] if len(board) % 2 else row)
    return board


def orthogonal_label_variety(board):
    height = len(board)
    width = len(board[0]) if height else 0
    result = []
    for row in range(height):
        line = []
        for col in range(width):
            touching = {
                board[a][b] for a, b in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
                if 0 <= a < height and 0 <= b < width
            }
            touching.discard(board[row][col])
            line.append(len(touching))
        result.append(line)
    return result


def active_rectangle_corners(board):
    count = 0
    for top in range(len(board)):
        for bottom in range(top + 1, len(board)):
            shared = sum(a and b for a, b in zip(board[top], board[bottom]))
            count += shared * (shared - 1) // 2
    return count


def transpose_preserving_absences(ragged, missing):
    width = max(map(len, ragged), default=0)
    return [[row[col] if col < len(row) else missing for row in ragged] for col in range(width)]


def knight_distance_mask(height, width, start):
    board = [[False] * width for _ in range(height)]
    row, col = start
    for vertical, horizontal in ((1, 2), (2, 1)):
        for dr in (vertical, -vertical):
            for dc in (horizontal, -horizontal):
                if 0 <= row + dr < height and 0 <= col + dc < width:
                    board[row + dr][col + dc] = True
    return board


def position_token_spans(text):
    result = []
    start = None
    for index, char in enumerate(text + ' '):
        is_letter = 'A' <= char <= 'Z' or 'a' <= char <= 'z'
        if is_letter and start is None:
            start = index
        if not is_letter and start is not None:
            result.append((text[start:index], start, index))
            start = None
    return result


def unescape_display_controls(text):
    controls = {'n': chr(10), 't': chr(9), '~': '~'}
    output = []
    i = 0
    while i < len(text):
        if text[i] == '~' and i + 1 < len(text) and text[i + 1] in controls:
            output.append(controls[text[i + 1]])
            i += 2
        else:
            output.append(text[i])
            i += 1
    return ''.join(output)


def evaluate_postfix_stack(tokens):
    stack = []
    for token in tokens:
        if token in ('+', '-', '*'):
            right = stack.pop()
            left = stack.pop()
            if token == '+':
                stack.append(left + right)
            elif token == '-':
                stack.append(left - right)
            else:
                stack.append(left * right)
        else:
            stack.append(int(token))
    return stack[0]


def summary_by_tag_path(line):
    result = {}
    names = []
    for token in line.split():
        if token.startswith('<'):
            if token.startswith('</'):
                names.pop()
            else:
                names.append(token[1:-1])
        else:
            path = '/'.join(names)
            result[path] = result.get(path, 0) + int(token)
    return sorted(result.items())


def unpack_named_fields(line):
    fields = ['']
    index = 0
    while index < len(line):
        if line[index:index + 2] == '||':
            fields[-1] += '|'
            index += 2
        elif line[index] == '|':
            fields.append('')
            index += 1
        else:
            fields[-1] += line[index]
            index += 1
    return fields


def contiguous_prefixed_number(text, prefix):
    numbers = []
    for index, char in enumerate(text):
        if char != prefix:
            continue
        end = index + 1
        while end < len(text) and '0' <= text[end] <= '9':
            end += 1
        if end > index + 1:
            numbers.append(int(text[index + 1:end]))
    return numbers


def compare_stock_tag_sequences(reference, scanned):
    def tokens(text):
        return [word.strip().lower() for word in text.split(',') if word.strip()]

    original, received = tokens(reference), tokens(scanned)
    matched = 0
    for expected, actual in zip(original, received):
        if expected != actual:
            break
        matched += 1
    return matched


def graph_degree_inventory(vertex_count, links):
    degrees = [0] * vertex_count
    for a, b in links:
        degrees[a] += 1
        degrees[b] += 1
    counts = {}
    for degree in degrees:
        counts[degree] = counts.get(degree, 0) + 1
    return sorted(counts.items())


def first_discovery_parent(vertex_count, arcs, source):
    adj = [set() for _ in range(vertex_count)]
    for a, b in arcs:
        adj[a].add(b)
    parent = [-1] * vertex_count
    parent[source] = source
    queue = [source]
    for a in queue:
        for b in sorted(adj[a]):
            if parent[b] == -1:
                parent[b] = a
                queue.append(b)
    return parent


def maximum_route_capacity(vertex_count, roads, origin, destination):
    best = [None] * vertex_count
    best[origin] = float('inf')
    for _ in range(vertex_count - 1):
        for a, b, capacity in roads:
            if best[a] is not None:
                candidate = min(capacity, best[a])
                if best[b] is None or candidate > best[b]:
                    best[b] = candidate
    return best[destination]


def track_walk_shortcuts(walk, links):
    positions = {vertex: i for i, vertex in enumerate(walk)}
    shortcuts = set()
    for a, b in links:
        if a in positions and b in positions and abs(positions[a] - positions[b]) > 1:
            shortcuts.add(frozenset((a, b)))
    return len(shortcuts)


def terminal_branch_path_counts(n, arcs):
    predecessors = [[] for _ in range(n)]
    remaining = [0] * n
    for a, b in arcs:
        predecessors[b].append(a)
        remaining[a] += 1
    totals = [int(count == 0) for count in remaining]
    ready = [vertex for vertex, count in enumerate(remaining) if count == 0]
    for b in ready:
        for a in predecessors[b]:
            totals[a] += totals[b]
            remaining[a] -= 1
            if remaining[a] == 0:
                ready.append(a)
    return totals


def all_pairs_tree_hops(vertex_count, links):
    adj = [[] for _ in range(vertex_count)]
    for a, b in links:
        adj[a].append(b)
        adj[b].append(a)
    total = 0
    for start in range(vertex_count):
        todo = [(start, -1, 0)]
        for vertex, parent, hops in todo:
            if start < vertex:
                total += hops
            todo.extend((neighbor, vertex, hops + 1) for neighbor in adj[vertex] if neighbor != parent)
    return total


def directed_arc_transposes(arcs):
    unmatched = set(arcs)
    return sorted((a, b) for a, b in unmatched if (b, a) not in unmatched)


def fewest_interval_sensors(windows):
    sensors = []
    for low, high in sorted(windows, key=lambda window: window[1]):
        if not sensors or sensors[-1] < low:
            sensors.append(high)
    return len(sensors)


def best_single_exchange(quotes, fee):
    profit = 0
    cheapest = float('inf')
    for quote in quotes:
        profit = max(profit, quote - cheapest - fee)
        cheapest = min(quote, cheapest)
    return profit


def least_score_step_increases(scores, gap):
    if not scores:
        return 0
    previous = scores[0]
    added = 0
    for score in scores[1:]:
        previous = max(score, previous + gap)
        added += previous - score
    return added


def minimum_rank_coupons(ranks):
    coupons = [1] * len(ranks)
    for index in range(1, len(ranks)):
        if ranks[index] > ranks[index - 1]:
            coupons[index] = coupons[index - 1] + 1
    for index in range(len(ranks) - 2, -1, -1):
        if ranks[index] > ranks[index + 1]:
            coupons[index] = max(coupons[index], coupons[index + 1] + 1)
    return sum(coupons)


def smallest_exact_distinct_slates(items, target):
    best = {0: 0}
    for item in items:
        for subtotal, count in list(best.items()):
            total = subtotal + item
            if total <= target:
                best[total] = min(best.get(total, float('inf')), count + 1)
    return best.get(target)


def grouped_rental_time_bookings(visits, day_price, week_price):
    days = sorted(set(visits))
    best = [0] * (len(days) + 1)
    end = len(days)
    for index in range(len(days) - 1, -1, -1):
        while end > index and days[end - 1] >= days[index] + 7:
            end -= 1
        best[index] = min(day_price + best[index + 1], week_price + best[end])
    return best[0]


def split_deliveries_with_return(positions, capacity):
    charge = 0
    for distances in ([value for value in positions if value > 0],
                      [-value for value in positions if value < 0]):
        distances.sort(reverse=True)
        charge += 2 * sum(distances[::capacity])
    return charge


SPECS = (
    ("arithmetic", booklet_page_order,
     "Arrange sequential pages into folded booklet sheets. Page numbers start at one. Pad the page count up to a multiple of four with blank pages, represented by zero. Starting with the outermost sheet, take the current highest and lowest remaining padded page numbers for the front left and right, then the next lowest and next highest for the back left and right. Return one tuple of four entries per sheet in that order. A zero page count uses no sheets.",
     [(0,), (1,), (4,), (5,), (8,), (11,)]),
    ("arithmetic", recover_mean_entry,
     "Exactly one signed integer is missing from a list of signed integer measurements. The complete list has the exact integer arithmetic mean given by mean. Return the missing measurement.",
     [([1, 2, 3], 3), ([], -5), ([8], 4), ([-1, -2, -3], -3), ([0, 0, 0], 0), ([100, 1, -99], -7)]),
    ("arithmetic", plan_shaded_cutout,
     "Two axis-aligned rectangles are each given as (left, bottom, right, top) with ordered integer endpoints. Remove the overlapping portion of cutout from outer and return the remaining area. Either rectangle can have zero width or height.",
     [((0, 0, 4, 5), (2, -2, 7, 2)), ((0, 0, 1, 1), (1, 0, 2, 1)), ((0, 0, 1, 2), (-1, -1, 3, 3)), ((1, 0, 1, 5), (0, 0, 3, 4)), ((-3, -3, 3, 3), (-1, -2, 2, 1)), ((0, 0, 5, 5), (4, 4, 4, 4))]),
    ("arithmetic", alternating_digit_blocks,
     "Take the ordinary decimal digits of abs(number). Split from the right into blocks of width digits, allowing a shorter first block. Read each block as an integer. Starting at the rightmost block, add, subtract, add, and so on. Return the resulting signed sum. width is positive.",
     [(1234567, 2), (-1001001, 3), (0, 1), (54, 20), (8888, 1), (23000005, 2)]),
    ("arithmetic", compare_recipe_strength,
     "Each pair (ingredient, total) is a ratio with nonnegative integer ingredient and positive integer total. Compare the exact ratios first and second. Return -1 if first is smaller, 0 if equal, or 1 if first is larger. Do not round.",
     [((2, 3), (3, 5)), ((1, 3), (2, 6)), ((0, 2), (1, 90)), ((0, 1), (0, 200)), ((10, 10), (1, 1)), ((10000000000000001, 10000000000000002), (10000000000000000, 10000000000000001))]),
    ("arithmetic", overlapping_gear_teeth,
     "Two gears have first_size and second_size teeth, each numbered from zero in clockwise order. At engagement zero both tooth indices are zero. On each successive engagement first advances by one and second goes backward by one, both wrapping. Count distinct ordered tooth pairs seen in the first engagements engagements. Gear sizes are positive and engagements is nonnegative.",
     [(3, 4, 20), (4, 6, 40), (3, 4, 5), (1, 7, 9), (2, 2, 0), (1, 1, 10)]),
    ("arithmetic", displacement_after_throttle,
     "A vehicle starts at signed integer speed initial. Each segment (count, increment) specifies a nonnegative number of ticks. Before each tick's movement, add the signed increment to speed. Then move by the new speed, which may be negative. Return (total displacement, final speed).",
     [(0, [(3, 2), (2, -1)]), (5, []), (-3, [(2, 1)]), (6, [(0, -9), (3, 0)]), (0, [(1000000, 1)]), (2, [(1, -4), (1, 2)])]),
    ("sequences", first_sorted_complement_pair,
     "Return the lexicographically smallest tuple of zero-based indices (i, j) with i < j and values[i] + values[j] equal to target. Return None if there is no such pair.",
     [([7, 3, 2, 5], 12), ([5, 1, 7, 3], 8), ([3, 3, 3], 6), ([], 0), ([0], 0), ([-4, 2, 4, -2], 0)]),
    ("sequences", merge_with_source_quotas,
     "Take up to left_quota successive items from left, then up to right_quota successive items from right. Repeat until both lists are exhausted, skipping exhausted sides. Return the combined output in the order taken. Both quotas are positive.",
     [([1, 2, 3], [4, 5, 6, 7], 2, 1), ([], [1, 2, 3], 3, 2), ([1, 2], [], 1, 1), ([], [], 9, 3), ([7], [8], 9, 9), ([2, 2, 3], [4, 5, 5, 6], 1, 3)]),
    ("sequences", earliest_complete_label_cycle,
     "Find the shortest prefix of arrivals that contains every required label at least once. Return the prefix length, zero for no required labels, or -1 if some required label never arrives. Repeated required labels each still need only one arrival.",
     [(['x', 'b', 'b', 'a', 'x'], ['a', 'b']), ([], []), ([], ['a']), (['a'], ['a', 'a']), (['a', 'c'], ['a', 'b']), ([3, 1, 2, 3], [1, 3])]),
    ("sequences", exact_window_endpoint_means,
     "Count contiguous sublists of at least three integers for which the arithmetic mean of the two endpoint values equals the arithmetic mean of all values strictly between the endpoints. Count by positions, using exact arithmetic.",
     [([1, 2, 3, 4],), ([],), ([0, 0],), ([0, 1, 0],), ([-3, 0, 3],), ([0, 0, 0, 0, 0],)]),
    ("sequences", longest_fixed_frequency_fragment,
     "Find the maximum length of a contiguous fragment in which each distinct value occurs at most limit times. An empty fragment is allowed. Values are integers and limit is nonnegative.",
     [([1, 2, 1, 3, 2, 2], 2), ([], 4), ([1, 2], 0), ([3, 3, 3], 2), ([1, 2, 1, 3], 1), ([-2, 0, -2], 5)]),
    ("sequences", stable_axis_winner,
     "Add the signed points belonging to each string tag, pairing entries in the two equal-length lists by index. Return the tag with the highest total, breaking ties by earliest first appearance. Return None when there are no entries.",
     [(['a', 'b', 'a'], [2, 7, 6]), ([], []), (['b', 'a', 'b'], [0, -3, -3]), (['a'], [-9]), (['b', 'a'], [0, 0]), (['old', 'new', 'new'], [-5, -2, -4])]),
    ("sequences", aligned_repeated_measurements,
     "Return all zero-based indices i such that for every signed offset, i + offset stays inside values and the value there equals values[i]. Return indices in ascending order. With no offsets every existing index qualifies.",
     [([2, 2, 4, 2, 2], [-1, 1]), ([1, 2, 1, 2, 1], [-2, 2]), ([], [0]), ([3, 4], []), ([5], [0, 0]), ([9, 9], [3])]),
    ("grids", labeled_region_rectangles,
     "A board is a list of equal-length strings. Dots are blank and every other character is a label. For each different label return (label, top, left, bottom, right) of the smallest rectangle containing its occurrences. Endpoints are inclusive zero-based indices. Sort the tuples by label.",
     [(['b.a', '.ba'],), ([],), (['', ''],), (['...'],), (['ZzZ'],), (['.x.', 'xx.', '...'],)]),
    ("grids", cross_out_marked_axes,
     "Return a copy of the rectangular integer board with every row or column containing an original zero set entirely to zero. New zeroes must have no additional effect.",
     [([[1, 0, 2], [3, 4, 5]],), ([],), ([[], []],), ([[0]],), ([[1, 2], [3, 4]],), ([[0, 1, 0], [2, 3, 4], [5, 6, 7]],)]),
    ("grids", snake_fill_board,
     "Fill rows of positive width using values in input order. First row fills left to right, second right to left, then alternate. For an incomplete final row put padding in cells not reached by the fill. Return rows from top to bottom, each listed left to right. With no values return [].",
     [([1, 2, 3, 4, 5], 3, 0), ([], 2, 8), ([1, 2, 3], 1, 0), ([7], 4, -1), ([1, 2, 3, 4, 5, 6], 2, 9), (['a', 'b', 'c'], 2, '.')]),
    ("grids", orthogonal_label_variety,
     "At each cell of an integer board count distinct values among its up, down, left, and right in-bounds neighbors, ignoring any value equal to the cell's own value. Return the counts in a rectangular board of the same shape.",
     [([[1, 2, 1], [2, 0, 3]],), ([[7]],), ([],), ([[], []],), ([[1, 1, 1]],), ([[-1], [2], [-1], [0]],)]),
    ("grids", active_rectangle_corners,
     "Count all axis-aligned rectangles whose four corner cells are 1 in a rectangular binary board. The corner rows must differ and the corner columns must differ. The rectangle may contain any cell values elsewhere.",
     [([[1, 1, 1], [1, 0, 1]],), ([],), ([[1, 1, 1]],), ([[1], [1]],), ([[1, 1, 1], [1, 1, 1], [1, 1, 1]],), ([[0, 1], [1, 0]],)]),
    ("grids", transpose_preserving_absences,
     "Transpose a ragged list of rows, producing one output row per column index that appears anywhere in the input. In each output row, include one item per original row in order, using missing where that original row is too short.",
     [([[1, 2, 3], [], [4]], 0), ([], 9), ([[], []], None), ([[4], [5]], -1), ([['x'], ['y', 'z']], '.'), ([[None], []], None)]),
    ("grids", knight_distance_mask,
     "Return a height-by-width boolean board marking all cells attainable by exactly one jump from the given valid zero-based (row, column) start. A jump changes one coordinate by plus or minus one and the other by plus or minus two. A jump must end inside the board.",
     [(3, 3, (0, 0)), (5, 5, (2, 2)), (2, 4, (1, 1)), (1, 10, (0, 4)), (1, 1, (0, 0)), (4, 2, (1, 1))]),
    ("parsing", position_token_spans,
     "Find each maximal nonempty run of ASCII letters A through Z or a through z. Return a tuple (original substring, start index, exclusive end index) for each run, in text order. Indices count Python string characters.",
     [('Ab-xyz 1Q',), ('',), ('éabc ΩZ',), ('...',), ('ABC',), ('_id99x_Y',)]),
    ("parsing", unescape_display_controls,
     "Scan text left to right. A tilde followed by n produces a newline, a tilde followed by t produces a tab, and a pair of tildes produces one tilde. Consume both characters of a recognized pair. Copy any other character literally and continue scanning.",
     [('a~nb~tX',), ('',), ('~~~n',), ('~?~',), ('line n t',), ('~x~~t',)]),
    ("parsing", evaluate_postfix_stack,
     "Evaluate a well-formed postfix expression given as a list of string tokens. A signed decimal integer pushes its value. An operator +, -, or * pops the right operand followed by the left operand and pushes their result. Return the single value remaining.",
     [(['12', '2', '-', '3', '*'],), (['-4'],), (['1', '2', '3', '*', '+'],), (['0', '-3', '*'],), (['005', '+4', '-'],), (['3', '10', '-'],)]),
    ("parsing", summary_by_tag_path,
     "The string contains whitespace-separated tokens. Each is a signed decimal integer, an opening tag such as <a>, or its matching closing tag </a>. Tags are properly nested, and names contain letters only. Sum integers separately by their exact current slash-joined stack of tag names. Integers outside all tags use the empty string. Return (path, sum) tuples sorted by path. Include paths containing integers even when their sum is zero.",
     [('1 <a> 2 <b> -3 </b> 5 </a>',), ('',), ('<x> </x>',), ('7 -7',), ('<k> 1 </k> <k> 2 </k>',), ('<a> <a> 1 </a> -1 </a> <z> -3 3 </z>',)]),
    ("parsing", unpack_named_fields,
     "Parse fields by scanning left to right. Two consecutive pipes || consume both pipes and append one literal pipe to the current field. A single pipe starts a new field. Copy other characters literally. Return all fields, including empty ones.",
     [('a|b||c|',), ('',), ('|',), ('|||',), ('||||',), ('|a || b|c',)]),
    ("parsing", contiguous_prefixed_number,
     "For each occurrence of the given single prefix character, read the maximal run of ASCII digits immediately after it. Return the integers from nonempty runs in occurrence order, ignoring a prefix with no following digit. The prefix is never a digit.",
     [('x#12 #003#4.', '#'), ('', '#'), ('##', '#'), ('!0!02', '!'), ('#-7# 8#5', '#'), ('@1²@٢@4', '@')]),
    ("parsing", compare_stock_tag_sequences,
     "In each comma-separated string, trim whitespace around each field, discard empty fields, and convert retained fields to lowercase. Return how many positions the resulting lists match from the beginning before their first mismatch or the end of either list.",
     [(' Red, green,Blue', 'red,,GREEN, black'), ('', ','), ('a,b,c', 'A,B,c'), ('a,b', 'A'), ('x', 'y,x'), ('X, ,X', ',x,x,x')]),
    ("graphs", graph_degree_inventory,
     "An undirected graph uses vertices numbered from zero. Count how many vertices have each degree and return (degree, vertex count) pairs in increasing degree order. A loop contributes two to its vertex's degree, and repeated edges count separately.",
     [(5, [(0, 1), (0, 2), (3, 3)]), (0, []), (4, []), (2, [(0, 1), (0, 1)]), (1, [(0, 0), (0, 0)]), (4, [(0, 1), (1, 2), (2, 3), (3, 0)])]),
    ("graphs", first_discovery_parent,
     "Run breadth-first search from source in a directed graph with vertices 0 through vertex_count-1. Process discovered vertices in first-in-first-out order, and inspect each one's distinct outgoing neighbors in increasing order. Return the predecessor that first discovered each vertex. The source is its own predecessor, and unreachable vertices have predecessor -1.",
     [(5, [(0, 2), (0, 1), (2, 3), (1, 3)], 0), (1, [], 0), (3, [], 1), (3, [(0, 1), (1, 2), (2, 0)], 2), (3, [(0, 0), (0, 1), (0, 1)], 0), (4, [(0, 2), (2, 1), (0, 1), (1, 3)], 0)]),
    ("graphs", maximum_route_capacity,
     "In a directed graph of numbered vertices, each road triple gives (from, to, nonnegative integer capacity). The capacity of a route equals the smallest capacity of any road it uses. Return the largest achievable route capacity from origin to the distinct destination, or None if there is no route.",
     [(3, [(0, 2, 4), (0, 1, 9), (1, 2, 7)], 0, 2), (2, [], 0, 1), (2, [(0, 1, 0)], 0, 1), (2, [(0, 1, 3)], 1, 0), (2, [(0, 1, 2), (0, 1, 8)], 0, 1), (4, [(2, 3, 1), (1, 2, 9), (0, 1, 9), (1, 0, 10)], 0, 3)]),
    ("graphs", track_walk_shortcuts,
     "The list walk contains distinct vertex labels in the order of a path. Count distinct undirected links that connect two vertices on the path whose indices differ by more than one. Ignore links whose endpoints are outside the path, loops, edges between adjacent path vertices, and repeated copies of the same link.",
     [([3, 1, 8, 2], [(3, 8), (8, 3), (1, 2), (3, 1), (5, 8)]), ([], []), ([1], [(1, 1)]), ([1, 2], [(1, 2)]), ([3, 5, 8, 9], [(9, 3), (5, 5), (8, 3), (8, 9)]), (['a', 'b', 'c'], [('a', 'c')])]),
    ("graphs", terminal_branch_path_counts,
     "A directed acyclic graph has n vertices numbered from zero. For each vertex count paths starting there that stop at a vertex with no outgoing arc. Count a zero-arc path at a terminal vertex. Parallel arcs count as distinct choices. Return counts in vertex order.",
     [(4, [(0, 1), (0, 2), (1, 3), (2, 3)]), (0, []), (3, []), (2, [(0, 1), (0, 1)]), (4, [(3, 2), (2, 0), (2, 1)]), (4, [(0, 1), (0, 2), (0, 3)])]),
    ("graphs", all_pairs_tree_hops,
     "Given a simple undirected tree on vertex_count vertices numbered from zero, sum the number of edges on the unique path between every unordered pair of distinct vertices. Return zero for a single vertex or an empty graph.",
     [(4, [(0, 1), (1, 2), (2, 3)]), (4, [(0, 1), (0, 2), (0, 3)]), (0, []), (1, []), (2, [(0, 1)]), (5, [(4, 2), (4, 1), (1, 0), (4, 3)])]),
    ("graphs", directed_arc_transposes,
     "Return all distinct directed arcs (a, b) for which the reverse arc (b, a) is absent. Sort the returned arc tuples lexicographically. Duplicate copies do not affect the result and a loop is its own reverse.",
     [([(0, 1), (2, 0), (1, 0)],), ([],), ([(1, 1)],), ([(2, 0), (2, 0)],), ([(2, 1), (1, 2)],), ([(5, 4), (0, 5), (5, 0), (0, 4)],)]),
    ("optimization", fewest_interval_sensors,
     "Each window (low, high) is a nonempty closed interval of allowed integer sensor positions. Place the fewest sensors so that every window contains at least one sensor. Sensors may serve multiple windows. Return the minimum number.",
     [([(1, 4), (3, 6), (5, 7)],), ([],), ([(4, 4), (4, 5)],), ([(-4, -3), (-2, -1)],), ([(1, 9), (2, 8), (3, 7)],), ([(4, 6), (1, 3), (3, 4)],)]),
    ("optimization", best_single_exchange,
     "Each signed integer quote is a price in time order. You may buy at one position and sell at a later position, paying a nonnegative fee once for the whole trade. Return the maximum profit if you may also skip trading for zero profit.",
     [([8, 2, 6, 3, 10], 3), ([], 0), ([3], 0), ([8, 7, 0], 1), ([-4, -1, 1], 2), ([1, 4], 3)]),
    ("optimization", least_score_step_increases,
     "Increase any signed integer scores by nonnegative integer amounts so each final score after the first is at least gap greater than the previous final score. Minimize and return the sum of all increases. gap is nonnegative.",
     [([1, 5, 2, 4], 2), ([], 3), ([-5], 7), ([2, 1, 0], 0), ([-10, -8, -7], 1), ([0, 0, 0], 3)]),
    ("optimization", minimum_rank_coupons,
     "Give each person in a line a positive integer number of coupons. For any neighboring pair with unequal ranks, the higher ranked person must get strictly more coupons. Equal ranks impose no mutual rule. Return the smallest possible total coupon count.",
     [([1, 0, 2],), ([],), ([8],), ([2, 2, 2],), ([0, 1, 2, 3, 0],), ([4, 3, 2, 1],)]),
    ("optimization", smallest_exact_distinct_slates,
     "Find the minimum number of positions to select from items, whose entries are positive integers, so the selected values sum exactly to the nonnegative target. Each position can be used once. Equal values at different positions may both be selected. Return None if there is no solution.",
     [([1, 2, 2, 5], 5), ([4], 8), ([], 0), ([], 1), ([3, 3, 4], 6), ([2, 3, 4, 5], 9)]),
    ("optimization", grouped_rental_time_bookings,
     "An integer list gives visit days, with duplicate visits on a day needing only one entry right. A day pass covers one chosen day and a week pass covers seven consecutive integer days from its chosen start. Given nonnegative prices, return the lowest cost to cover all visit days.",
     [([1, 4, 8, 9], 3, 5), ([], 4, 3), ([7, 7, 7], 4, 9), ([1, 7, 8], 5, 6), ([-3, 0, 3, 4], 8, 10), ([4, 1, 2], 9, 0)]),
    ("optimization", split_deliveries_with_return,
     "Each integer position on a line needs one item delivered. A courier starts each trip at position zero, holds up to capacity items, and returns to zero after delivering them. Each traveled unit costs one. Duplicated positions require multiple items. Position zero costs no travel. Return the minimum total cost. capacity is positive.",
     [([-6, -1, 2, 5, 8], 2), ([], 1), ([0, 0], 3), ([4, 4, 4], 2), ([-3, 7], 10), ([1, 2, 3, 4], 1)]),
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
            "id": f"kl-budget-held-{name}",
            "question": question,
            "family": family,
            "function": name,
            "heading": f"def {name}{signature(reference)}:",
            "reference": source,
            "tests": tests,
        }

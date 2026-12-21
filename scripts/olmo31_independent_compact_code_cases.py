"""New offline Python function specifications, references, and hidden assertions."""

from dataclasses import dataclass
from textwrap import dedent, indent


@dataclass(frozen=True)
class Function:
    family: str
    name: str
    args: str
    description: str
    body: str
    examples: tuple
    properties: tuple

    @property
    def stub(self):
        return f'def {self.name}({self.args}):\n    """{self.description} Treat inputs as read-only."""\n'

    @property
    def reference(self):
        return self.stub + indent(dedent(self.body).strip("\n"), "    ") + "\n"

    @property
    def tests(self):
        s = self.name
        checks = [f"assert {s}(*{args!r}) == {want!r}" for args, want in self.examples]
        checks.extend(prop.replace("FN(", f"{s}(") for prop in self.properties)
        provided, expected = self.examples[0]
        checks.append(f"args = {provided!r}\nassert type({s}(*args)) is {type(expected).__name__}\n"
                      f"assert args == {provided!r}\nassert {s}(*args) == {expected!r}")
        return checks


def sequence():
    return (
        Function("sequence", "capacity_slice_headers", "weights, limit",
                 "Scan nonnegative package weights in order. Each weighs at most the positive limit. Start a "
                 "new batch only when adding the next package would exceed the limit. Return a list of "
                 "(starting_index, total_weight) pairs for the nonempty batches.",
                 """
                 batches = []
                 start = current = 0
                 for i, weight in enumerate(weights):
                     if current + weight > limit:
                         batches.append((start, current))
                         start, current = i, 0
                     current += weight
                 if weights:
                     batches.append((start, current))
                 return batches
                 """,
                 ((([3, 2, 0, 4, 1, 1], 5), [(0, 5), (3, 5), (5, 1)]),
                  (([], 4), []), (([0, 0], 2), [(0, 0)]),
                  (([5, 5, 1], 5), [(0, 5), (1, 5), (2, 1)]), (([0, 5, 0], 5), [(0, 5)]),
                  (([1, 4, 1, 4], 5), [(0, 5), (2, 5)])),
                 ("assert sum(w for _, w in FN([4, 1, 1, 3, 2], 4)) == 11",
                  "assert FN([2, 4, 2], 6) == [(i, w // 2) for i, w in FN([4, 8, 4], 12)]")),
        Function("sequence", "lost_permutation_links", "before, after",
                 "The lists are two orders of the same distinct strings. Return the adjacent pairs from "
                 "before that do not occur as neighbors in either order in after. Use tuples, with both "
                 "the pair orientation and the output order taken from before.",
                 """
                 live = {frozenset((a, b)) for a, b in zip(after, after[1:])}
                 return [(a, b) for a, b in zip(before, before[1:]) if frozenset((a, b)) not in live]
                 """,
                 (((["r", "s", "t", "u"], ["t", "s", "u", "r"]), [("r", "s"), ("t", "u")]),
                  (([], []), []), ((["a"], ["a"]), []),
                  ((["a", "b", "c"], ["c", "b", "a"]), []),
                  ((["a", "b", "c", "d"], ["b", "a", "d", "c"]), [("b", "c")]),
                  ((["aa", "A", "é"], ["é", "aa", "A"]), [("A", "é")])),
                 ("assert FN(['x','y','z','w'], ['w','y','x','z']) == FN(['x','y','z','w'], ['z','x','y','w'])",
                  "assert FN(['1','0','2','3'], ['0','3','1','2']) == [('1','0'),('0','2'),('2','3')]")),
        Function("sequence", "right_complement_histogram", "values, split, target",
                 "Use split as a boundary between two parts of the integer list, with 0 <= split <= "
                 "len(values). For each position strictly before split, return how many positions at or "
                 "after split have a value that sums with it to target. Keep left positions in input order.",
                 """
                 counts = {}
                 for value in values[split:]:
                     counts[value] = counts.get(value, 0) + 1
                 return [counts.get(target - value, 0) for value in values[:split]]
                 """,
                 ((([5, 4, 4, 2, 1, 2, 4], 3, 6), [1, 2, 2]),
                  (([], 0, 2), []), (([1, 2], 0, 3), []), (([1, 2], 2, 3), [0, 0]),
                  (([-3, 0, 4, 3, 0, 3], 3, 0), [2, 1, 0]), (([2, 2, 2, 2], 2, 4), [2, 2])),
                 ("assert FN([1,3,7,4,0,4], 3, 7) == FN([1,3,7,4,4,0], 3, 7)",
                  "assert FN([11,13,17,14,10,14], 3, 27) == FN([1,3,7,4,0,4], 3, 7)")),
        Function("sequence", "lagged_prefix_minima", "values, lag",
                 "For each zero-based index i >= lag, compare its integer value to every value at indices "
                 "0 through i-lag inclusive. Report i exactly when its value is strictly smaller than every "
                 "such earlier value. Return indices in increasing order. The lag is a positive integer.",
                 """
                 found = []
                 smallest = None
                 for i in range(lag, len(values)):
                     new = values[i - lag]
                     smallest = new if smallest is None else min(new, smallest)
                     if values[i] < smallest:
                         found.append(i)
                 return found
                 """,
                 ((([5, 1, 4, 0, 2], 2), [2, 3]), (([], 1), []), (([5], 3), []),
                  (([5, 4, 3, 2], 1), [1, 2, 3]), (([0, 0, 0], 1), []),
                  (([1, -3, -1, -2, -4], 2), [2, 4])),
                 ("assert FN([9,8,3,6,0,1], 2) == FN([0,-1,-6,-3,-9,-8], 2)",
                  "assert FN([1,2,3,4,5], 3) == []")),
        Function("sequence", "retained_balances_at_gates", "deltas, gates",
                 "Start a balance at zero. Add each signed integer delta in order. At an index listed in "
                 "gates, append the current balance and reset it to zero before continuing. Gate indices "
                 "are valid and distinct but can be unsorted. Omit any remaining balance after the last gate.",
                 """
                 stops = set(gates)
                 found = []
                 balance = 0
                 for i, change in enumerate(deltas):
                     balance += change
                     if i in stops:
                         found.append(balance)
                         balance = 0
                 return found
                 """,
                 ((([3, 6, -8, 5, -2], [4, 2]), [1, 3]), (([], []), []),
                  (([5, 7], []), []), (([5, -6, 7, 9], [0, 1, 2]), [5, -6, 7]),
                  (([4, -1, 2], [2]), [5]), (([0, 0, 3], [1]), [0])),
                 ("assert sum(FN([5,-2,1,3], [0,3,2])) == 7",
                  "assert FN([5,-2,1,3], [3,0]) == FN([5,-2,1,3], [0,3])")),
        Function("sequence", "borrowed_units_per_bin", "supply, need",
                 "The lists of nonnegative integers have the same length. Start with no stock. At each "
                 "position add its supply and meet its need from available stock. Borrow only the shortfall "
                 "needed at that position, then carry any leftover stock forward. Return per-position borrowed amounts.",
                 """
                 result = []
                 stock = 0
                 for incoming, outgoing in zip(supply, need):
                     stock += incoming - outgoing
                     result.append(max(0, -stock))
                     stock = max(0, stock)
                 return result
                 """,
                 ((([4, 0, 3, 0], [1, 2, 6, 1]), [0, 0, 2, 1]),
                  (([], []), []), (([0, 0], [3, 1]), [3, 1]),
                  (([5, 0, 0], [0, 2, 3]), [0, 0, 0]), (([0, 8], [6, 2]), [6, 0]),
                  (([3, 3, 0, 1], [3, 0, 5, 1]), [0, 0, 2, 0])),
                 ("assert FN([6,0,3], [1,2,8]) == [0,0,2]",
                  "assert FN([0,0,0], [2,4,0]) == [2,4,0]")),
    )


def text():
    return (
        Function("text", "lowercase_curly_contents", "text",
                 "A string contains balanced curly braces, possibly nested. Convert characters inside at "
                 "least one pair of braces using Python str.lower on each character. Keep all braces, "
                 "outside characters and order unchanged. An empty pair has no content.",
                 """
                 depth = 0
                 output = []
                 for ch in text:
                     if ch == "{":
                         depth += 1
                     elif ch == "}":
                         depth -= 1
                     elif depth:
                         ch = ch.lower()
                     output.append(ch)
                 return "".join(output)
                 """,
                 ((("OUT{Ab{CD}X}END",), "OUT{ab{cd}x}END"), (("",), ""),
                  (("Hi{}THERE",), "Hi{}THERE"), (("{Äİ7}",), "{äi̇7}"),
                  (("{{ABC}}{}D",), "{{abc}}{}D"), (("Σ{ΣΣ}Σ",), "Σ{σσ}Σ")),
                 ("assert FN(FN('AB{É{}Z}C')) == FN('AB{É{}Z}C')",
                  "assert FN('NO{X}{Y}KEEP') == FN('NO{X}') + FN('{Y}KEEP')")),
        Function("text", "word_line_free_columns", "words, width",
                 "Greedily pack the nonempty words onto successive lines of the positive width, using "
                 "exactly one space between words on a line. A word fits on an empty line. Return the "
                 "number of unused columns on each nonempty line. Use Python character counts.",
                 """
                 free = []
                 used = 0
                 for word in words:
                     count = len(word)
                     if used and used + 1 + count > width:
                         free.append(width - used)
                         used = 0
                     used += count + bool(used)
                 if used:
                     free.append(width - used)
                 return free
                 """,
                 (((["an", "eel", "in", "pond"], 6), [0, 4, 2]), (([], 4), []),
                  ((["aa", "aa"], 5), [0]), ((["x", "y", "z"], 1), [0, 0, 0]),
                  ((["é", "家", "x"], 3), [0, 2]), ((["cat", "b", "dd", "b"], 4), [1, 0, 3])),
                 ("assert FN(['p','oo','q'], 20) == [14]",
                  "assert FN(['aaa','b','c'], 3) == [0,0]")),
        Function("text", "folded_label_intersection", "left, right",
                 "Use Python str.casefold to compare string labels. Return the original spelling of the "
                 "first occurrence in left for every casefolded label present in both lists. Preserve "
                 "the order of these first occurrences and emit each matching folded label once.",
                 """
                 live = {s.casefold() for s in right}
                 found = []
                 for word in left:
                     folded = word.casefold()
                     if folded in live:
                         found.append(word)
                         live.remove(folded)
                 return found
                 """,
                 (((["Blue", "ß", "BLUE", "ss", "Green"], ["SS", "blue"]), ["Blue", "ß"]),
                  (([], ["x"]), []), ((["A", "a"], []), []), ((["", "A", ""], ["", "a"]), ["", "A"]),
                  ((["Σ", "ΣΣ", "σ", "ς"], ["ς"]), ["Σ"]),
                  ((["Bob", "A", "bob"], ["a", "BOB"]), ["Bob", "A"])),
                 ("assert FN(['ALFA','Beta','beta'], ['alfa','beta']) == FN(['ALFA','Beta','beta'], ['BETA','AlFa','beta'])",
                  "assert FN(['a','b','a'], ['b','A']) == ['a','b']")),
        Function("text", "marked_scalar_columns", "text, marker, gap",
                 "Return the zero-based indices of a one-character marker in text using this greedy rule. "
                 "Take the first marker, then take each later marker only when its index is at least the "
                 "positive gap greater than the last index taken. Non-marker characters still count in indices.",
                 """
                 chosen = []
                 for idx, char in enumerate(text):
                     if char == marker and (not chosen or idx - chosen[-1] >= gap):
                         chosen.append(idx)
                 return chosen
                 """,
                 ((("x...x.xxxx", "x", 3), [0, 4, 7]), (("", "x", 1), []),
                  (("oooo", "o", 2), [0, 2]), (("!🙂!🙂🙂!🙂", "🙂", 2), [1, 3, 6]),
                  (("zz", "z", 100), [0]), (("abc", "z", 1), [])),
                 ("assert FN(',,,', ',', 1) == list(range(3))",
                  "assert FN('zz!x!x!!', '!', 2) == [2+i for i in FN('!x!x!!', '!', 2)]")),
        Function("text", "successor_initial_echoes", "words",
                 "For each adjacent word pair, report the second word's zero-based index if the final "
                 "character of the first word equals the initial character of the second word. Words are "
                 "nonempty and comparison is case-sensitive. Use increasing indices.",
                 """
                 return [i for i in range(1, len(words)) if words[i - 1][-1] == words[i][0]]
                 """,
                 (((["tile", "elm", "moon", "nest", "Tile"],), [1, 2, 3]), (([],), []),
                  ((["a"],), []), ((["A", "a", "A", "a"],), []),
                  ((["à", "àl", "l", "là"],), [1, 2, 3]),
                  ((["x.", ".", "?"],), [1])),
                 ("assert FN(['red','dusk','kite','east']) == [1,2,3]",
                  "assert FN(['p','pp','p','p','p']) == FN(['q','qq','q','q','q'])")),
        Function("text", "replace_final_delimited_fields", "text, sep, replacements",
                 "Split text on the nonempty literal separator, retaining empty fields. For each key in "
                 "replacements, replace only the last field with that original value by its mapped string. "
                 "Decisions use original fields, so replacements never trigger more matches. Rejoin on sep.",
                 """
                 fields = text.split(sep)
                 consumed = set()
                 for i in range(len(fields) - 1, -1, -1):
                     word = fields[i]
                     if word in replacements and word not in consumed:
                         fields[i] = replacements[word]
                         consumed.add(word)
                 return sep.join(fields)
                 """,
                 ((("a,b,a,b,c", ",", {"a": "b", "b": "a"}), "a,b,b,a,c"),
                  (("", ";", {"": "X"}), "X"), ((":a::", ":", {"": "x"}), ":a::x"),
                  (("one<>two<>one", "<>", {"one": "", "two": "one"}), "one<>one<>"),
                  (("a,a", ",", {}), "a,a"), (("a", "<>", {"x": "y"}), "a")),
                 ("assert FN('a|x|a|x','|',{'z':'Y'}) == 'a|x|a|x'",
                  "assert FN('a|b|c','|',{'a':'b','b':'c','c':'d'}) == 'b|c|d'")),
    )


def grid():
    return (
        Function("grid", "snake_nonzero_offsets", "grid",
                 "Visit a rectangular integer grid row by row, left to right on even zero-based rows "
                 "and right to left on odd rows. Return the zero-based visit offsets of nonzero cells. "
                 "Every cell, including zero, uses one visit offset.",
                 """
                 offsets = []
                 position = 0
                 for i, row in enumerate(grid):
                     for value in row if i % 2 == 0 else reversed(row):
                         if value:
                             offsets.append(position)
                         position += 1
                 return offsets
                 """,
                 ((([[0, 1, 0], [2, 0, -1], [0, 0, 4]],), [1, 3, 5, 8]), (([],), []),
                  (([[], []],), []), (([[1], [0], [-1]],), [0, 2]),
                  (([[0, 0], [0, 2]],), [2]), (([[1, 1], [2, 2]],), [0, 1, 2, 3])),
                 ("assert FN([[0,5,0],[1,0,0]]) == FN([[0,-7,0],[11,0,0]])",
                  "assert len(FN([[0,2,3],[0,0,-3],[4,1,-1]])) == 6")),
        Function("grid", "visible_exhibit_counts", "board",
                 "The rectangular board consists of strings with '.', '*' and '#'. For every '.' give "
                 "(row, column, visible count) in row-major order. Look along its row and column in all "
                 "four directions. Count each '*' before the first '#' or edge in its direction. "
                 "A '*' does not stop visibility.",
                 """
                 results = []
                 for i, row in enumerate(board):
                     for j, cell in enumerate(row):
                         if cell != ".":
                             continue
                         found = 0
                         for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                             a, b = i + di, j + dj
                             while 0 <= a < len(board) and 0 <= b < len(row) and board[a][b] != "#":
                                 found += board[a][b] == "*"
                                 a, b = a + di, b + dj
                         results.append((i, j, found))
                 return results
                 """,
                 ((([".*#*", "*..."],), [(0, 0, 2), (1, 1, 2), (1, 2, 1), (1, 3, 2)]),
                  (([],), []), (([""],), []), ((["*#.*"],), [(0, 2, 1)]),
                  ((["*", ".", "*", "#", "."],), [(1, 0, 2), (4, 0, 0)]),
                  (([".**."],), [(0, 0, 2), (0, 3, 2)])),
                 ("assert FN(['##','**']) == []",
                  "assert FN(['.*.','*.*','.*.'])[2] == (1,1,4)")),
        Function("grid", "cross_neighbor_products", "grid",
                 "Return a matrix of the same shape. For each cell, add the products of its left and "
                 "right neighbors and of its upper and lower neighbors. Include a product only when "
                 "both of its neighbors exist. Use integers and ignore the cell's own value.",
                 """
                 return [[(row[j - 1] * row[j + 1] if 0 < j < len(row) - 1 else 0) +
                          (grid[i - 1][j] * grid[i + 1][j] if 0 < i < len(grid) - 1 else 0)
                          for j in range(len(row))] for i, row in enumerate(grid)]
                 """,
                 ((([[1, 2, 3], [4, 5, -6], [7, 8, 9]],), [[0, 3, 0], [7, -8, 27], [0, 63, 0]]),
                  (([],), []), (([[], []],), [[], []]), (([[4, 7, 3, 5]],), [[0, 12, 35, 0]]),
                  (([[1], [2], [-5]],), [[0], [-5], [0]]), (([[3, 4], [1, 1]],), [[0, 0], [0, 0]])),
                 ("assert FN([[1,2,3], [4,500,6], [7,8,9]])[1][1] == FN([[1,2,3], [4,0,6], [7,8,9]])[1][1]",
                  "assert FN([[2,2,2],[2,2,2],[2,2,2]]) == [[0,4,0],[4,8,4],[0,4,0]]")),
        Function("grid", "supported_tile_numbers", "grid",
                 "Return coordinates (row, column) in row-major order. Select a cell exactly when its "
                 "integer value has appeared both somewhere earlier in its own row and somewhere "
                 "above it in its own column. Neither supporting cell needs to be adjacent.",
                 """
                 columns = [set() for _ in grid[0]] if grid else []
                 output = []
                 for i, row in enumerate(grid):
                     seen = set()
                     for j, value in enumerate(row):
                         if value in seen and value in columns[j]:
                             output.append((i, j))
                         seen.add(value)
                         columns[j].add(value)
                 return output
                 """,
                 ((([[1, 1, 2], [1, 2, 2], [1, 1, 2]],), [(1, 2), (2, 1)]),
                  (([],), []), (([[], []],), []), (([[1, 1, 1]],), []),
                  (([[7, 7], [7, 7], [7, 7]],), [(1, 1), (2, 1)]),
                  (([[0, -1, 0], [-1, 1, -1], [0, -1, 0]],), [(2, 2)])),
                 ("assert FN([[1,0,1],[1,2,1]]) == FN([[5,4,5],[5,6,5]])",
                  "assert FN([[1,1],[2,2],[3,3]]) == []")),
        Function("grid", "rearrange_columns_by_bottom", "matrix",
                 "In a rectangular integer matrix, sort columns by the value in their last row, "
                 "ascending, with original left-to-right order breaking ties. Return new rows using "
                 "that same column permutation for every row. Preserve empty rows.",
                 """
                 if not matrix:
                     return []
                 order = sorted(range(len(matrix[-1])), key=lambda j: (matrix[-1][j], j))
                 return [[row[j] for j in order] for row in matrix]
                 """,
                 ((([[8, 6, 9, 4], [2, 0, 2, -1]],), [[4, 6, 8, 9], [-1, 0, 2, 2]]),
                  (([],), []), (([[], []],), [[], []]), (([[3, 1, 2]],), [[1, 2, 3]]),
                  (([[4], [2]],), [[4], [2]]),
                  (([[9, 1], [4, 4]],), [[9, 1], [4, 4]])),
                 ("assert FN(FN([[1,5,0],[2,0,-2]])) == FN([[1,5,0],[2,0,-2]])",
                  "assert FN([[0,10,5,8],[0,1,1,0]])[0] == [0,8,10,5]")),
        Function("grid", "border_transition_counts", "grid",
                 "For each concentric rectangular border from outside in, traverse its cells clockwise "
                 "starting at its upper left, visiting each exactly once. Return counts of unequal "
                 "adjacent values on each border, including the last-to-first comparison. A single-row "
                 "or single-column border is traversed in increasing coordinate order.",
                 """
                 if not grid or not grid[0]:
                     return []
                 result = []
                 upper, left, lower, right = 0, 0, len(grid) - 1, len(grid[0]) - 1
                 while upper <= lower and left <= right:
                     ring = [grid[upper][j] for j in range(left, right + 1)]
                     if upper < lower:
                         ring.extend(grid[i][right] for i in range(upper + 1, lower + 1))
                         if left < right:
                             ring.extend(grid[lower][j] for j in range(right - 1, left - 1, -1))
                             ring.extend(grid[i][left] for i in range(lower - 1, upper, -1))
                     result.append(sum(a != b for a, b in zip(ring, ring[1:] + ring[:1])))
                     upper, left, lower, right = upper + 1, left + 1, lower - 1, right - 1
                 return result
                 """,
                 ((([[1, 1, 2], [2, 0, 1], [2, 2, 1]],), [4, 0]), (([],), []),
                  (([[], []],), []), (([[1, 2, 1, 2]],), [4]),
                  (([[7], [7], [3]],), [2]), (([[0, 1], [1, 0]],), [4])),
                 ("assert FN([[1,1,1,1],[1,0,2,1],[1,1,1,1]]) == [0,2]",
                  "assert FN([[5,5,5],[5,5,5],[5,5,5],[5,5,5]]) == [0,0]")),
    )


def timeline():
    return (
        Function("timeline", "next_service_start_and_wait", "arrivals, durations",
                 "Jobs arrive at nondecreasing nonnegative integer times and use one worker in input "
                 "order. The worker starts each as soon as it arrives and the earlier job is finished, "
                 "whichever is later. Return (start_time, wait_time) for each job. Durations are "
                 "nonnegative, and both lists have the same length.",
                 """
                 ready = 0
                 result = []
                 for arrival, length in zip(arrivals, durations):
                     start = max(ready, arrival)
                     result.append((start, start - arrival))
                     ready = start + length
                 return result
                 """,
                 ((([0, 2, 2, 8], [3, 2, 0, 1]), [(0, 0), (3, 1), (5, 3), (8, 0)]),
                  (([], []), []), (([6], [5]), [(6, 0)]),
                  (([0, 0, 0], [0, 3, 7]), [(0, 0), (0, 0), (3, 3)]),
                  (([1, 4, 7], [3, 3, 3]), [(1, 0), (4, 0), (7, 0)]),
                  (([3, 4, 10], [3, 0, 1]), [(3, 0), (6, 2), (10, 0)])),
                 ("assert FN([10,11,12], [3,2,5]) == [(a+10,b) for a,b in FN([0,1,2],[3,2,5])]",
                  "assert all(wait >= 0 for _, wait in FN([0,0,2,8], [5,4,3,1]))")),
        Function("timeline", "credit_after_limited_refills", "initial, cap, events",
                 "An integer balance starts at initial, with 0 <= initial <= cap. After a ('refill', k) "
                 "event raise it by k but at most to cap. A ('charge', k) event subtracts k only when "
                 "the entire charge can be paid, otherwise leave the balance as is. Amounts are "
                 "nonnegative. Return the balance after each event.",
                 """
                 balance = initial
                 output = []
                 for kind, count in events:
                     if kind == "refill":
                         balance = min(cap, balance + count)
                     elif count <= balance:
                         balance -= count
                     output.append(balance)
                 return output
                 """,
                 (((3, 5, [("refill", 5), ("charge", 7), ("charge", 5), ("refill", 1)]), [5, 5, 0, 1]),
                  ((0, 0, [("refill", 9), ("charge", 0)]), [0, 0]), ((3, 5, []), []),
                  ((5, 5, [("charge", 0), ("charge", 6)]), [5, 5]),
                  ((0, 4, [("refill", 2), ("refill", 2), ("charge", 4)]), [2, 4, 0]),
                  ((1, 2, [("charge", 2), ("refill", 0), ("refill", 7)]), [1, 1, 2])),
                 ("assert all(0 <= x <= 7 for x in FN(2,7,[('refill',20),('charge',6),('charge',6)]))",
                  "assert FN(4,8,[('charge',3),('refill',3)])[-1] == 4")),
        Function("timeline", "debounced_threshold_indices", "values, threshold, confirmations",
                 "An active run consists of consecutive integer samples at or above threshold. Return "
                 "the zero-based start index of each maximal active run with at least the positive "
                 "number confirmations of samples. Return indices in input order.",
                 """
                 output = []
                 streak = 0
                 for i, value in enumerate(values):
                     streak = streak + 1 if value >= threshold else 0
                     if streak == confirmations:
                         output.append(i - confirmations + 1)
                 return output
                 """,
                 ((([2, 3, 1, 5, 5, 5, 0, 4], 2, 2), [0, 3]),
                  (([], 0, 2), []), (([0, 0, 0], 0, 1), [0]), (([1, 0, 1], 1, 2), []),
                  (([-2, -3, -2, -2, -4, 0], -2, 2), [2]),
                  (([5, 1, 6, 1, 1], 5, 1), [0, 2])),
                 ("assert FN([1,1,3,4,0,2,2], 1, 3) == [0]",
                  "assert FN([0,4,4,0,4], 4, 2) == FN([10,14,14,10,14], 14, 2)")),
        Function("timeline", "shared_calendar_duration", "first, second",
                 "Each list gives sorted, disjoint half-open time spans (start, stop), with integer "
                 "endpoints and start <= stop. Return the total duration when both calendars are "
                 "occupied. Adjacent endpoints alone contribute zero.",
                 """
                 i = j = total = 0
                 while i < len(first) and j < len(second):
                     a, b = first[i]
                     c, d = second[j]
                     total += max(0, min(b, d) - max(a, c))
                     if b <= d:
                         i += 1
                     else:
                         j += 1
                 return total
                 """,
                 ((([(0, 4), (5, 8)], [(2, 6), (8, 10)]), 3), (([], []), 0),
                  (([(-4, 2)], [(-1, 1)]), 2), (([(1, 2)], [(2, 8)]), 0),
                  (([(1, 9)], [(1, 1), (1, 3), (4, 9)]), 7),
                  (([(0, 2), (3, 4)], [(0, 10)]), 3)),
                 ("assert FN([(0,4),(6,9)],[(1,7),(8,9)]) == FN([(1,7),(8,9)],[(0,4),(6,9)])",
                  "assert FN([(0,5)],[(1,2),(2,4)]) == FN([(0,5)],[(1,4)])")),
        Function("timeline", "delayed_release_samples", "events, delay, queries",
                 "Each event is a (time, signed amount) integer pair. Its amount applies permanently "
                 "starting at time plus the nonnegative delay. For each integer query time, return "
                 "the sum of amounts applied at or before that time. Neither input is necessarily sorted.",
                 """
                 return [sum(value for time, value in events if time + delay <= q) for q in queries]
                 """,
                 ((([(5, 4), (0, 3), (5, -1)], 2, [7, 1, 2, 6, 10]), [6, 0, 3, 3, 6]),
                  (([], 2, [0, 3]), [0, 0]), (([(1, 2)], 0, []), []),
                  (([(-3, 8), (0, -5)], 1, [-3, -2, 0, 1]), [0, 8, 8, 3]),
                  (([(1, 2), (1, -2)], 0, [0, 1, 2]), [0, 0, 0]),
                  (([(0, 4)], 3, [3, 3]), [4, 4])),
                 ("assert FN([(0,1),(3,4)], 3, [2,3,9]) == FN([(0,1),(3,4)], 0, [-1,0,6])",
                  "assert FN([(1,2),(2,3)], 0, [2,1]) == FN([(2,3),(1,2)], 0, [2,1])")),
        Function("timeline", "duration_by_posted_route", "changes, end",
                 "Each (time, route) pair establishes the route active from that time until the "
                 "next posted change, or end for the last entry. The integer times are nondecreasing "
                 "and at most end. The last change at a tied time is the active one. Return pairs of "
                 "route and total active duration in order of their first appearance, including "
                 "routes with zero duration.",
                 """
                 totals = {}
                 for i, (time, route) in enumerate(changes):
                     stop = changes[i + 1][0] if i + 1 < len(changes) else end
                     totals[route] = totals.get(route, 0) + stop - time
                 return list(totals.items())
                 """,
                 ((([(0, "A"), (2, "B"), (5, "A")], 8), [("A", 5), ("B", 3)]),
                  (([], 3), []), (([(3, "a"), (3, "b")], 5), [("a", 0), ("b", 2)]),
                  (([(-4, "s")], -1), [("s", 3)]),
                  (([(1, "p"), (2, "p"), (5, "q")], 5), [("p", 4), ("q", 0)]),
                  (([(0, ""), (2, "Z"), (4, "")], 6), [("", 4), ("Z", 2)])),
                 ("assert FN([(2,'h'),(5,'h'),(7,'e')], 10) == FN([(2,'h'),(7,'e')], 10)",
                  "assert sum(length for _,length in FN([(-5,'a'),(3,'b'),(7,'a')], 9)) == 14")),
    )


def records():
    return (
        Function("records", "chosen_offer_by_item", "offers",
                 "Each offer is an (item, seller, price) tuple. For each item choose the lowest-price "
                 "offer, breaking a tie by the lexicographically smaller seller string. Return the "
                 "chosen tuples in order of each item's first appearance in offers.",
                 """
                 best = {}
                 for item, seller, price in offers:
                     option = (price, seller)
                     if item not in best or option < best[item]:
                         best[item] = option
                 return [(item, seller, price) for item, (price, seller) in best.items()]
                 """,
                 ((([("b", "Z", 4), ("a", "K", 1), ("b", "A", 4), ("a", "Z", 0)],),
                   [("b", "A", 4), ("a", "Z", 0)]), (([],), []),
                  (([("q", "p", 3)],), [("q", "p", 3)]),
                  (([("a", "b", 2), ("a", "b", 2)],), [("a", "b", 2)]),
                  (([("x", "z", 2), ("x", "A", 4)],), [("x", "z", 2)]),
                  (([("x", "b", 0), ("y", "b", 0), ("x", "a", 0)],),
                   [("x", "a", 0), ("y", "b", 0)])),
                 ("assert FN([('a','p',5),('a','q',3),('a','r',11)]) == FN([('a','p',5),('a','q',3)])",
                  "assert FN([('a','y',2),('a','x',2),('a','z',2)]) == [('a','x',2)]")),
        Function("records", "lineage_status_path", "parents, start",
                 "The dictionary maps string labels to their immediate parent label or None. Starting "
                 "at start, follow parent links, collecting each label just once. Return a tuple of "
                 "status and the list of collected labels. Status is 'root' if a None parent is found, "
                 "'missing' if the current label is absent (include it), and 'cycle' before collecting "
                 "an already visited label again.",
                 """
                 path = []
                 seen = set()
                 node = start
                 while node not in seen:
                     seen.add(node)
                     path.append(node)
                     if node not in parents:
                         return "missing", path
                     if parents[node] is None:
                         return "root", path
                     node = parents[node]
                 return "cycle", path
                 """,
                 ((({"a": "b", "b": "c", "c": None}, "a"), ("root", ["a", "b", "c"])),
                  (({}, "x"), ("missing", ["x"])), (({"n": "n"}, "n"), ("cycle", ["n"])),
                  (({"a": "b", "b": "c", "c": "b"}, "a"), ("cycle", ["a", "b", "c"])),
                  (({"a": "b"}, "a"), ("missing", ["a", "b"])),
                  (({"": None, "a": ""}, "a"), ("root", ["a", ""]))),
                 ("assert FN({'a':'b','b':None,'x':'x'}, 'a') == FN({'b':None,'a':'b'}, 'a')",
                  "assert len(FN({'a':'b','b':'a'}, 'b')[1]) == 2")),
        Function("records", "changed_fields_for_common_ids", "left, right",
                 "The two dictionaries map record IDs to dictionaries with string field names. For each "
                 "record ID present in both inputs, find the fields with unequal values or present on "
                 "just one side. Return a dictionary from IDs having changes to sorted lists of those "
                 "field names. A present field with value None is distinct from an absent field.",
                 """
                 result = {}
                 for key in left.keys() & right.keys():
                     a, b = left[key], right[key]
                     fields = sorted(k for k in a.keys() | b.keys()
                                     if k not in a or k not in b or a[k] != b[k])
                     if fields:
                         result[key] = fields
                 return result
                 """,
                 ((({"a": {"z": 1, "x": None}, "b": {"m": 2}}, {"a": {"z": 2, "k": False}, "c": {}}),
                   {"a": ["k", "x", "z"]}), (({}, {}), {}),
                  (({"a": {"b": None}}, {"a": {}}), {"a": ["b"]}),
                  (({"a": {"b": None}}, {"a": {"b": None}}), {}),
                  (({"a": {"q": 7}, "b": {}}, {"a": {"q": 7}, "b": {"f": 1}}), {"b": ["f"]}),
                  (({"a": {}}, {"c": {"f": 1}}), {})),
                 ("assert FN({'q':{'a':2,'b':None}}, {'q':{'c':7,'a':1}}) == FN({'q':{'c':7,'a':1}}, {'q':{'a':2,'b':None}})",
                  "assert FN({'a':{}}, {'a':{'a':1,'z':None}}) == {'a':['a','z']}")),
        Function("records", "tag_winner_by_group", "rows",
                 "Each row is a (group, tag) pair. For every group, choose its most frequent tag, "
                 "breaking ties by the tag's first appearance within that group. Return tuples "
                 "(group, chosen_tag, frequency) in order of the groups' first appearances.",
                 """
                 groups = {}
                 for group, tag in rows:
                     counts = groups.setdefault(group, {})
                     counts[tag] = counts.get(tag, 0) + 1
                 result = []
                 for group, counts in groups.items():
                     chosen = max(counts, key=counts.get)
                     result.append((group, chosen, counts[chosen]))
                 return result
                 """,
                 ((([("g", "r"), ("h", "z"), ("g", "b"), ("g", "b"), ("h", "a")],),
                   [("g", "b", 2), ("h", "z", 1)]), (([],), []),
                  (([("x", "b"), ("x", "a")],), [("x", "b", 1)]),
                  (([("b", "q"), ("a", "q"), ("b", "q")],), [("b", "q", 2), ("a", "q", 1)]),
                  (([("", "x")],), [("", "x", 1)]),
                  (([("x", "b"), ("x", "a"), ("x", "a"), ("x", "b")],), [("x", "b", 2)])),
                 ("assert FN([('g','p'),('g','q'),('g','q')]*2) == [('g','q',4)]",
                  "assert FN([('h','a'),('g','a'),('h','b')]) == [('h','a',1),('g','a',1)]")),
        Function("records", "join_consumed_record_positions", "labels, requests",
                 "For each requested string, return the zero-based index of the earliest still-unused "
                 "occurrence of that string in labels. Mark each successful index as used for later "
                 "requests. Return None in the result for a request with no unused occurrence.",
                 """
                 available = {}
                 for i, name in enumerate(labels):
                     available.setdefault(name, []).append(i)
                 held = {}
                 output = []
                 for request in requests:
                     offset = held.get(request, 0)
                     indices = available.get(request, [])
                     if offset < len(indices):
                         output.append(indices[offset])
                         held[request] = offset + 1
                     else:
                         output.append(None)
                 return output
                 """,
                 (((["b", "a", "a", "b"], ["a", "b", "c", "a", "a", "b"]), [1, 0, None, 2, None, 3]),
                  (([], ["x", "x"]), [None, None]), ((["x"], []), []),
                  ((["a", "b", "b"], ["b", "b", "b", "a"]), [1, 2, None, 0]),
                  (([""], ["", ""]), [0, None]), ((["q", "Q"], ["Q", "q"]), [1, 0])),
                 ("assert len({x for x in FN(['a','b','a'], ['a','a','b','b']) if x is not None}) == 3",
                  "assert FN(['x','a','b'], ['a','b']) == [1+i for i in FN(['a','b'], ['a','b'])]")),
        Function("records", "row_key_presence_bitmap", "rows, fields",
                 "Each row is a dictionary. For every row return an integer whose bit i (bit 0 is "
                 "the units bit) is set exactly when the key fields[i] is present in that row. "
                 "Values including None are irrelevant, and fields can repeat.",
                 """
                 return [sum(1 << i for i, name in enumerate(fields) if name in row) for row in rows]
                 """,
                 ((([{"p": False, "k": None}, {"x": 1}, {"p": 0, "x": 0}], ["p", "x", "k", "p"]), [13, 2, 11]),
                  (([], ["a"]), []), (([{}, {"a": 0}], []), [0, 0]),
                  (([{}, {"a": None}], ["a"]), [0, 1]),
                  (([{"": 0, "y": 3}], ["", "z", "y"]), [5]), (([{"x": 1}], ["x", "x", "x"]), [7])),
                 ("assert FN([{'a':1},{'b':None}], ['a','b','q']) == FN([{'a':False},{'b':7}], ['a','b'])",
                  "assert FN([{'a':1},{'b':2}], ['a','b']) == [1,2]")),
    )


def arithmetic():
    return (
        Function("arithmetic", "unit_rounding_gap", "units, numerator, denominator",
                 "Convert each nonnegative integer in units by the same nonnegative ratio numerator / "
                 "denominator, with positive denominator. Round to nearest integer, choosing the higher "
                 "one on an exact half. Return the sum after rounding individual conversions minus the "
                 "rounded conversion of the sum. Use exact integer arithmetic.",
                 """
                 def rounded(amount):
                     return (2 * amount * numerator + denominator) // (2 * denominator)
                 return sum(rounded(u) for u in units) - rounded(sum(units))
                 """,
                 ((([1, 1, 1], 1, 2), 1), (([], 2, 3), 0), (([0, 1, 2], 0, 5), 0),
                  (([1, 1], 2, 5), -1), (([100, 50], 3, 2), 0),
                  (([10**20+1, 10**20+1], 1, 2), 1)),
                 ("assert FN([3,1,4,2], 2, 4) == FN([3,1,4,2], 1, 2)",
                  "assert FN([9,0,3], 7, 1) == 0")),
        Function("arithmetic", "cumulative_gap_extrema", "changes, origin",
                 "Start at the integer origin at step zero. Add one signed integer change per step. "
                 "Return ((minimum, first_step_at_minimum), (maximum, first_step_at_maximum)) over "
                 "all balances including step zero. The first change is applied at step one.",
                 """
                 balance = origin
                 lo = hi = (origin, 0)
                 for i, delta in enumerate(changes, 1):
                     balance += delta
                     if balance < lo[0]:
                         lo = balance, i
                     if balance > hi[0]:
                         hi = balance, i
                 return lo, hi
                 """,
                 ((([3, -5, 1, 4, 0], 0), ((-2, 2), (3, 1))),
                  (([], -4), ((-4, 0), (-4, 0))), (([0, 0], 8), ((8, 0), (8, 0))),
                  (([-3, -1], 10), ((6, 2), (10, 0))), (([9, 2], -8), ((-8, 0), (3, 2))),
                  (([-2, 2, -2, 8, -6], 1), ((-1, 1), (7, 4)))),
                 ("assert FN([1,-3,9],5) == tuple((v+5,i) for v,i in FN([1,-3,9],0))",
                  "assert FN([1,-1,1,-1], 0) == ((0,0),(1,1))")),
        Function("arithmetic", "primitive_ratio_vector", "fractions",
                 "A list gives fractions as (integer numerator, positive integer denominator) pairs. "
                 "Return the smallest positive common denominator and a list of scaled numerators in "
                 "input order representing exactly the same values. Reduce fractions before finding "
                 "the common denominator. For no fractions return (1, []).",
                 """
                 from math import gcd
                 reduced = []
                 common = 1
                 for num, den in fractions:
                     factor = gcd(num, den)
                     num, den = num // factor, den // factor
                     reduced.append((num, den))
                     common = common * den // gcd(common, den)
                 return common, [n * (common // d) for n, d in reduced]
                 """,
                 ((([(2, 4), (-6, 9), (0, 29)],), (6, [3, -4, 0])), (([],), (1, [])),
                  (([(10, 2), (9, 3)],), (1, [5, 3])), (([(1, 3), (1, 4)],), (12, [4, 3])),
                  (([(-1, 7)],), (7, [-1])), (([(0, 40), (0, 6)],), (1, [0, 0]))),
                 ("assert FN([(2,6),(3,9)]) == FN([(1,3),(1,3)])",
                  "assert FN([(1,2),(2,3)].copy()) == (6,[3,4])")),
        Function("arithmetic", "lookup_chair_location", "row_lengths, ticket",
                 "Rows contain the given nonnegative numbers of chairs. Flatten rows in order, keeping "
                 "chairs in left-to-right order. Use ticket as a zero-based flattened index, with "
                 "negative indices counting from the end as in Python. Return (row, column) with both "
                 "coordinates zero-based, or None for an index outside the existing chairs.",
                 """
                 if ticket < 0:
                     ticket += sum(row_lengths)
                 if ticket < 0:
                     return None
                 for i, count in enumerate(row_lengths):
                     if ticket < count:
                         return i, ticket
                     ticket -= count
                 return None
                 """,
                 ((([0, 2, 0, 3], 2), (3, 0)), (([], 0), None), (([1, 2], -1), (1, 1)),
                  (([1, 2], -3), (0, 0)), (([1, 2], -4), None),
                  (([1, 2], 3), None), (([0, 0, 4], 3), (2, 3))),
                 ("assert FN([2,0,3],0) == FN([2,0,3],-5)",
                  "assert FN([4,1],4) == (1,0)")),
        Function("arithmetic", "round_robin_supply", "units, capacities",
                 "Allocate nonnegative integer units one at a time. Start at the first bin, giving "
                 "one unit to each bin in index order per round if that bin has room within its "
                 "nonnegative capacity. Stop when units or all room run out. Return allocations per bin.",
                 """
                 filled = [0] * len(capacities)
                 while units:
                     moved = False
                     for i, cap in enumerate(capacities):
                         if filled[i] == cap:
                             continue
                         filled[i] += 1
                         units -= 1
                         moved = True
                         if not units:
                             break
                     if not moved:
                         break
                 return filled
                 """,
                 (((7, [1, 5, 2, 0]), [1, 4, 2, 0]), ((4, []), []),
                  ((0, [1, 3, 0]), [0, 0, 0]), ((8, [1, 0, 2]), [1, 0, 2]),
                  ((5, [9, 9, 9]), [2, 2, 1]), ((3, [0, 0, 10]), [0, 0, 3])),
                 ("assert sum(FN(7,[2,0,3])) == 5",
                  "assert all(a <= b for a,b in zip(FN(6,[8,2,7]),FN(7,[8,2,7])))")),
        Function("arithmetic", "stepped_invoice", "total, bands, rates",
                 "The nonnegative integer total spans consecutive pricing tiers. The strictly increasing "
                 "positive list bands gives cumulative tier endpoints. Start counting at zero. rates has "
                 "one integer price per tier, including the unbounded last tier. Return the invoice "
                 "by charging each unit only at its own tier's rate.",
                 """
                 cost = prior = 0
                 for endpoint, rate in zip(bands, rates):
                     used = min(total, endpoint)
                     cost += (used - prior) * rate
                     prior = used
                 return cost + (total - prior) * rates[-1]
                 """,
                 (((11, [3, 8], [4, 1, 2]), 23), ((0, [4], [7, 9]), 0),
                  ((5, [], [4]), 20), ((3, [3, 8], [4, 1, 2]), 12),
                  ((8, [3, 8], [4, 1, 2]), 17), ((4, [1, 3], [2, 0, 7]), 9)),
                 ("assert FN(16,[3,8],[4,1,2]) - FN(15,[3,8],[4,1,2]) == 2",
                  "assert FN(7,[3,6],[5,5,5]) == FN(7,[],[5])")),
    )


def fixtures():
    return tuple(case for group in (sequence, text, grid, timeline, records, arithmetic) for case in group())

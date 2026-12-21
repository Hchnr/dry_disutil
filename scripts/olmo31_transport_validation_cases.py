"""Original deterministic Python functions for a source-blind transport check."""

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

    @property
    def stub(self):
        return f'def {self.name}({self.args}):\n    """{self.description} Treat inputs as read-only."""\n'

    @property
    def reference(self):
        return self.stub + indent(dedent(self.body).strip("\n"), "    ") + "\n"

    @property
    def tests(self):
        result = []
        for args, want in self.examples:
            order = f"assert list(out) == {list(want)!r}\n" if isinstance(want, dict) else ""
            result.append(
                f"args = {args!r}\n"
                f"out = {self.name}(*args)\n"
                f"assert type(out) is {type(want).__name__} and out == {want!r}\n"
                f"{order}"
                f"assert args == {args!r}\n"
                f"assert {self.name}(*args) == {want!r}\n"
                f"assert args == {args!r}"
            )
        return result


def fixtures():
    return (
        Function(
            "nested",
            "all_matching_leaf_paths",
            "tree, target",
            (
                "A tree is a list containing integers and possibly nested lists. Return a list of tuples of "
                "zero-based indices giving the paths to all integer leaves equal to target. Traverse "
                "each list from left to right before visiting later sibling items."
            ),
            """
            def visit(node, prefix):
                if isinstance(node, int):
                    return [prefix] if node == target else []
                return [p for i, child in enumerate(node) for p in visit(child, prefix + (i,))]
            return visit(tree, ())
            """,
            (
                (([], 4), []),
                (([2, 1, 2], 2), [(0,), (2,)]),
                (([[1, [1]], 2, [1]], 1), [(0, 0), (0, 1, 0), (2, 0)]),
                (([[[]], [3, []]], 0), []),
                (([[-2, 2], -2], -2), [(0, 0), (1,)]),
                (([[[4]], [], 4, [[4, 4]]], 4), [(0, 0, 0), (2,), (3, 0, 0), (3, 0, 1)]),
            ),
        ),
        Function(
            "nested",
            "alternating_nested_leaf_sum",
            "tree",
            (
                "A tree is a list containing integers and possibly nested lists. Add integers directly "
                "in the outer list, subtract integers one list deeper, add at the next depth, and "
                "continue alternating by depth. Empty lists contribute zero."
            ),
            """
            def subtotal(node):
                return sum(val if isinstance(val, int) else -subtotal(val) for val in node)
            return subtotal(tree)
            """,
            (
                (([],), 0),
                (([1, 2, 3],), 6),
                (([1, [2, [4]], 6],), 9),
                (([[], [[], [-2]], -1],), -3),
                (([[[-2, 3], 5]],), -4),
                (([8, [8], [[8]], [[[8]]]],), 0),
            ),
        ),
        Function(
            "nested",
            "root_branch_leaf_sizes",
            "tree",
            (
                "The outer list contains integers and nested lists. Return one integer for each outer "
                "element, in order, counting the integer leaves anywhere inside that element. An "
                "integer element contributes one and an empty list contributes zero."
            ),
            """
            def leaves(branch):
                return 1 if isinstance(branch, int) else sum(leaves(child) for child in branch)
            return [leaves(branch) for branch in tree]
            """,
            (
                (([],), []),
                (([0, 1, 0],), [1, 1, 1]),
                (([[], [1, [2, 2]], 0],), [0, 3, 1]),
                (([[[[5]]]],), [1]),
                (([[[], []], [[2, -2], [8]]],), [0, 3]),
                (([[], [], [-1], [4, [3, [2], []], 1]],), [0, 0, 1, 4]),
            ),
        ),
        Function(
            "nested",
            "unwrap_inner_singletons",
            "tree",
            (
                "Return a new tree of integers and lists. Recursively replace every non-root list "
                "of length one with its only element until no such wrapper remains. Keep the outer "
                "list itself and preserve empty lists and the order of elements."
            ),
            """
            def simplify(node):
                if not isinstance(node, list):
                    return node
                children = [simplify(v) for v in node]
                return children[0] if len(children) == 1 else children
            return [simplify(v) for v in tree]
            """,
            (
                (([],), []),
                (([[[[6]]]],), [6]),
                (([[1, [2]], [], [[[]]]],), [[1, 2], [], []]),
                (([3],), [3]),
                (([[[1, 2]]],), [[1, 2]]),
                (([[[], [4]], 0, [[-2]]],), [[[], 4], 0, -2]),
            ),
        ),
        Function(
            "composition",
            "full_product_terms",
            "left, right",
            (
                "The lists give polynomial coefficients in increasing order of exponent. Return all "
                "product coefficients in that order, including trailing zeros, with length "
                "len(left) + len(right) - 1. If either list is empty, return an empty list."
            ),
            """
            if not left or not right:
                return []
            out = [0] * (len(left) + len(right) - 1)
            for i, a in enumerate(left):
                for j, b in enumerate(right):
                    out[i+j] += a*b
            return out
            """,
            (
                (([], [3]), []),
                (([1, 2], []), []),
                (([1, 1], [1, -1]), [1, 0, -1]),
                (([2], [0, -3, 0]), [0, -6, 0]),
                (([-1, 3, 0], [2, 4]), [-2, 2, 12, 0]),
                (([0, 0], [0, 7]), [0, 0, 0]),
            ),
        ),
        Function(
            "composition",
            "chain_defined_item_maps",
            "first, second",
            (
                "The dictionaries map strings to strings. Return a dictionary mapping each key k of "
                "first to second[first[k]], retaining k only when first[k] is a key in second. "
                "Use first's iteration order for retained keys."
            ),
            """
            return {key: second[value] for key, value in first.items() if value in second}
            """,
            (
                (({}, {"a": "x"}), {}),
                (({"a": "v"}, {}), {}),
                (({"b": "x", "a": "x", "c": "z"}, {"x": "r"}), {"b": "r", "a": "r"}),
                (({"a": "", "b": "y"}, {"": "", "y": "Z"}), {"a": "", "b": "Z"}),
                (({"a": "a"}, {"a": "a"}), {"a": "a"}),
                (({"u": "m", "v": "n"}, {"m": "n", "n": "q", "q": "s"}), {"u": "n", "v": "q"}),
            ),
        ),
        Function(
            "composition",
            "prefix_scale_shift_rules",
            "rules",
            (
                "Each integer pair (scale, shift) updates x to scale*x + shift. After each rule "
                "in input order, return the pair of coefficients (a, b) such that all rules so far "
                "take any starting x to a*x + b. Return the coefficient pairs in a list."
            ),
            """
            a, b = 1, 0
            out = []
            for scale, shift in rules:
                a, b = scale*a, scale*b + shift
                out.append((a, b))
            return out
            """,
            (
                (([],), []),
                (([(2, 1)],), [(2, 1)]),
                (([(2, 1), (3, 4)],), [(2, 1), (6, 7)]),
                (([(0, 6), (4, -1)],), [(0, 6), (0, 23)]),
                (([(-1, 4), (-1, 4), (1, 1)],), [(-1, 4), (1, 0), (1, 1)]),
                (([(1, -3), (0, 0), (-2, 8)],), [(1, -3), (0, 0), (0, 8)]),
            ),
        ),
        Function(
            "composition",
            "growth_steps_at_ceiling",
            "start, multiplier, ceiling",
            (
                "Start at the positive integer start. Append the current value to the result while it "
                "is at most ceiling, then multiply it by the integer multiplier of at least two. Return "
                "the resulting list, including start if it is within the ceiling."
            ),
            """
            out = []
            while start <= ceiling:
                out.append(start)
                start *= multiplier
            return out
            """,
            (
                ((1, 2, 8), [1, 2, 4, 8]),
                ((3, 3, 80), [3, 9, 27]),
                ((5, 2, 4), []),
                ((11, 9, 11), [11]),
                ((2, 3, 18), [2, 6, 18]),
                ((100, 2, 0), []),
            ),
        ),
        Function(
            "planar",
            "turn_orientation_codes",
            "points",
            (
                "The list contains planar integer points (x, y). For each consecutive triple A, B, C "
                "return 1 for a left turn from A-to-B to B-to-C, -1 for a right turn, and 0 for "
                "collinear or repeated points. Return the codes in triple order."
            ),
            """
            out = []
            for (x, y), (a, b), (u, v) in zip(points, points[1:], points[2:]):
                cross = (a-x)*(v-b) - (b-y)*(u-a)
                out.append((cross > 0) - (cross < 0))
            return out
            """,
            (
                (([],), []),
                (([(0, 0), (4, 1)],), []),
                (([(0, 0), (1, 0), (1, 1)],), [1]),
                (([(0, 0), (1, 1), (2, 0), (3, 1)],), [-1, 1]),
                (([(2, 1), (2, 1), (1, 1), (0, 1)],), [0, 0]),
                (([(2, -1), (1, -1), (1, 0), (2, 0), (2, 2)],), [-1, -1, 1]),
            ),
        ),
        Function(
            "planar",
            "square_cover_extra_area",
            "points",
            (
                "Return the area of the smallest axis-aligned square containing all integer points "
                "minus the area of the smallest axis-aligned rectangle containing them. Dimensions "
                "may be zero. Return zero for no points."
            ),
            """
            if not points:
                return 0
            x, y = zip(*points)
            w, h = max(x)-min(x), max(y)-min(y)
            return max(w, h)**2 - w*h
            """,
            (
                (([],), 0),
                (([(5, -1)],), 0),
                (([(0, 0), (5, 2), (2, 1)],), 15),
                (([(-2, 3), (-2, -1)],), 16),
                (([(1, 1), (4, 4)],), 0),
                (([(-5, 2), (-4, 7), (-1, 3)],), 5),
            ),
        ),
        Function(
            "planar",
            "sample_integral_segment",
            "start, end, steps",
            (
                "Divide the straight segment from integer point start to integer point end into "
                "steps equal parts. Steps is positive, and all intermediate points have integer "
                "coordinates. Return a list of integer coordinate tuples for all division points "
                "in travel order, including both endpoints."
            ),
            """
            x, y = start
            dx, dy = (end[0]-x)//steps, (end[1]-y)//steps
            return [(x+i*dx, y+i*dy) for i in range(steps+1)]
            """,
            (
                (((0, 0), (3, 6), 3), [(0, 0), (1, 2), (2, 4), (3, 6)]),
                (((4, -2), (0, -2), 2), [(4, -2), (2, -2), (0, -2)]),
                (((2, 5), (2, 5), 2), [(2, 5), (2, 5), (2, 5)]),
                (((0, 0), (-3, 8), 1), [(0, 0), (-3, 8)]),
                (((-4, 4), (2, -2), 3), [(-4, 4), (-2, 2), (0, 0), (2, -2)]),
                (((-1, 1), (-1, -2), 3), [(-1, 1), (-1, 0), (-1, -1), (-1, -2)]),
            ),
        ),
        Function(
            "planar",
            "opposite_corner_overlap",
            "first, second",
            (
                "Each argument contains two opposite corner points of an axis-aligned rectangle, "
                "in either order. Return the integer area covered by both rectangles. Touching edges "
                "or points alone contribute zero, and degenerate rectangles have area zero."
            ),
            """
            def overlap(a, b, c, d):
                return max(0, min(max(a,b), max(c,d))-max(min(a,b), min(c,d)))
            (ax, ay), (bx, by) = first
            (cx, cy), (dx, dy) = second
            return overlap(ax,bx,cx,dx) * overlap(ay,by,cy,dy)
            """,
            (
                ((((0, 0), (5, 4)), ((3, 1), (7, 6))), 6),
                ((((5, 4), (0, 0)), ((2, 3), (1, 1))), 2),
                ((((0, 0), (2, 2)), ((2, 0), (4, 2))), 0),
                ((((1, -5), (1, 5)), ((0, 0), (2, 3))), 0),
                ((((-4, -5), (-1, -2)), ((1, 3), (2, 5))), 0),
                ((((-2, 3), (0, -1)), ((2, 2), (-1, 4))), 1),
            ),
        ),
        Function(
            "layout",
            "center_fixed_width_captions",
            "captions, width",
            (
                "Each caption fits within width, measured by Python len. Surround it with enough ASCII spaces "
                "to reach width, with an equal number on both sides when possible and the extra one "
                "on the right when the difference is odd. Return the padded captions in order."
            ),
            """
            out = []
            for caption in captions:
                padding = width-len(caption)
                out.append(" "*(padding//2) + caption + " "*(padding-padding//2))
            return out
            """,
            (
                (([], 3), []),
                ((["cat"], 4), ["cat "]),
                ((["a", "bb", ""], 4), [" a  ", " bb ", "    "]),
                ((["", ""], 0), ["", ""]),
                ((["  ", "x y"], 3), ["   ", "x y"]),
                ((["a", "é", "猫"], 3), [" a ", " é ", " 猫 "]),
            ),
        ),
        Function(
            "layout",
            "remove_shared_space_margin",
            "lines",
            (
                "Find the minimum number of leading ASCII spaces among lines containing at least one "
                "non-space character. Remove exactly that many leading spaces from each such line "
                "and keep its other characters. Replace empty and all-space lines with empty strings."
            ),
            """
            text = [line for line in lines if line.strip(" ")]
            margin = min((len(line)-len(line.lstrip(" ")) for line in text), default=0)
            return [line[margin:] if line.strip(" ") else "" for line in lines]
            """,
            (
                (([],), []),
                ((["   ", ""],), ["", ""]),
                ((["  a", "   b", "", " "],), ["a", " b", "", ""]),
                ((["none", "  a"],), ["none", "  a"]),
                ((["  \tx ", "  y "],), ["\tx ", "y "]),
                (([" x", "    y", " z "],), ["x", "   y", "z "]),
            ),
        ),
        Function(
            "layout",
            "reverse_ascii_vowel_slots",
            "text",
            (
                "Reverse the order of ASCII vowel characters a, e, i, o, u and their uppercase forms "
                "while keeping all non-vowel character positions unchanged. Move each vowel character "
                "with its original case. Treat all other characters as non-vowels."
            ),
            """
            vowels = set("aeiouAEIOU")
            reverse = iter([c for c in text if c in vowels][::-1])
            return "".join(next(reverse) if c in vowels else c for c in text)
            """,
            (
                (("",), ""),
                (("x1!",), "x1!"),
                (("Ae?i",), "ie?A"),
                (("aéI",), "Iéa"),
                (("Hello",), "Holle"),
                (("a-B-OO u",), "u-B-OO a"),
            ),
        ),
        Function(
            "layout",
            "neighbor_common_prefixes",
            "words",
            (
                "For each consecutive pair of strings, return the longest common prefix, comparing "
                "characters case-sensitively from the beginning. Keep empty prefixes and return "
                "one result for each neighboring pair in input order."
            ),
            """
            out = []
            for a, b in zip(words, words[1:]):
                limit = 0
                for x, y in zip(a,b):
                    if x != y:
                        break
                    limit += 1
                out.append(a[:limit])
            return out
            """,
            (
                (([],), []),
                ((["x"],), []),
                ((["cave", "cat", "dog"],), ["ca", ""]),
                ((["a", "a", "abc", ""],), ["a", "a", ""]),
                ((["ABC", "aBC", "aBc"],), ["", "aB"]),
                ((["éa", "éz", "é"],), ["é", "é"]),
            ),
        ),
        Function(
            "state",
            "replay_integer_edit_history",
            "initial, events",
            (
                "The displayed integer starts at initial. Each event is ('put', value), ('undo', None), "
                "or ('redo', None). Every put adds one edit and clears the redo history. Undo reverses "
                "the latest applied edit and redo reapplies the latest undone edit. Unavailable undo "
                "or redo leaves the integer unchanged. Return the display after every event."
            ),
            """
            current = initial
            past, future, out = [], [], []
            for kind, value in events:
                if kind == "put":
                    past.append(current)
                    current = value
                    future.clear()
                elif kind == "undo" and past:
                    future.append(current)
                    current = past.pop()
                elif kind == "redo" and future:
                    past.append(current)
                    current = future.pop()
                out.append(current)
            return out
            """,
            (
                ((5, []), []),
                ((1, [("undo", None), ("redo", None)]), [1, 1]),
                ((0, [("put", 2), ("put", 3), ("undo", None), ("redo", None)]), [2, 3, 2, 3]),
                ((0, [("put", 2), ("undo", None), ("put", 5), ("redo", None)]), [2, 0, 5, 5]),
                (
                    (
                        6,
                        [
                            ("put", 1),
                            ("put", 2),
                            ("undo", None),
                            ("undo", None),
                            ("redo", None),
                            ("redo", None),
                        ],
                    ),
                    [1, 2, 1, 6, 1, 2],
                ),
                ((3, [("put", 3), ("put", 4), ("undo", None), ("undo", None)]), [3, 4, 3, 3]),
            ),
        ),
        Function(
            "state",
            "observed_value_after_swaps",
            "values, swaps, watch",
            (
                "Apply the valid pairs of zero-based positions in swaps to exchange items in a copy "
                "of values, one swap at a time. Return the item at the fixed valid position watch "
                "after each swap. Swapping a position with itself is allowed."
            ),
            """
            copy = list(values)
            out = []
            for a, b in swaps:
                copy[a], copy[b] = copy[b], copy[a]
                out.append(copy[watch])
            return out
            """,
            (
                (([7], [], 0), []),
                (([1], [(0, 0)], 0), [1]),
                (([10, 20, 30], [(0, 2), (0, 1), (1, 2)], 0), [30, 20, 20]),
                ((["a", "b", "c"], [(1, 2), (2, 0), (2, 0)], 2), ["b", "a", "b"]),
                (([2, 2, 3], [(0, 1), (0, 2), (1, 2)], 1), [2, 2, 2]),
                (([4, 8], [(0, 1), (0, 1), (1, 1)], 1), [4, 8, 8]),
            ),
        ),
        Function(
            "state",
            "apply_caption_cursor_edits",
            "text, events",
            (
                "The cursor starts at the end of text. An ('insert', s) event inserts s at the cursor "
                "and moves the cursor past s, ('left', None) or ('right', None) moves by one within "
                "the text bounds, and ('backspace', None) removes the character just before the cursor "
                "if present and moves the cursor back one. Return the final text."
            ),
            """
            pos = len(text)
            for kind, payload in events:
                if kind == "insert":
                    text = text[:pos]+payload+text[pos:]
                    pos += len(payload)
                elif kind == "left":
                    pos = max(0, pos-1)
                elif kind == "right":
                    pos = min(len(text), pos+1)
                elif pos:
                    text = text[:pos-1]+text[pos:]
                    pos -= 1
            return text
            """,
            (
                (("", []), ""),
                (("x", [("left", None), ("backspace", None)]), "x"),
                (("ab", [("left", None), ("insert", "XY"), ("backspace", None)]), "aXb"),
                (("", [("right", None), ("backspace", None), ("insert", "hello")]), "hello"),
                (("abc", [("left", None), ("left", None), ("right", None), ("backspace", None)]), "ac"),
                (("1", [("right", None), ("insert", ""), ("backspace", None)]), ""),
            ),
        ),
        Function(
            "state",
            "toggle_board_lines",
            "board, events",
            (
                "The board is a rectangular list of lists of zeros and ones. Each event is either "
                "('row', index) or ('column', index), with valid zero-based indices. Swap zero and one "
                "in every cell of the indicated line for each event. Return the resulting board."
            ),
            """
            out = [row[:] for row in board]
            for kind, i in events:
                if kind == "row":
                    out[i] = [1-v for v in out[i]]
                else:
                    for row in out:
                        row[i] = 1-row[i]
            return out
            """,
            (
                (([], []), []),
                (([[], []], [("row", 1)]), [[], []]),
                (([[0, 0], [1, 0]], [("row", 0), ("column", 0)]), [[0, 1], [0, 0]]),
                (([[1], [0]], [("column", 0), ("column", 0)]), [[1], [0]]),
                (([[1, 0, 1]], [("row", 0)]), [[0, 1, 0]]),
                (([[1, 1], [1, 1]], [("column", 1), ("row", 1)]), [[1, 0], [0, 1]]),
            ),
        ),
        Function(
            "relation",
            "competition_places_with_ties",
            "scores",
            (
                "For each listed integer score return its one-based place, defined as one plus the "
                "number of entries with strictly greater scores. For example equal first places "
                "are followed by third place. Preserve original entry order."
            ),
            """
            return [1+sum(other > score for other in scores) for score in scores]
            """,
            (
                (([],), []),
                (([5],), [1]),
                (([9, 7, 9, 3],), [1, 3, 1, 4]),
                (([-4, -1, -4],), [2, 1, 2]),
                (([2, 2, 2],), [1, 1, 1]),
                (([3, 8, 1, 8, 3],), [3, 1, 5, 1, 3]),
            ),
        ),
        Function(
            "relation",
            "undominated_cost_benefit_rows",
            "options",
            (
                "Each row is a pair (cost, benefit). A row is dominated if another row has no greater "
                "cost and no smaller benefit and is strictly better on at least one of them. "
                "Return the zero-based indices of all undominated rows in increasing order. "
                "Exactly equal rows do not dominate each other."
            ),
            """
            out = []
            for i, (cost, benefit) in enumerate(options):
                if not any(c <= cost and b >= benefit and (c < cost or b > benefit) for c,b in options):
                    out.append(i)
            return out
            """,
            (
                (([],), []),
                (([(2, 3)],), [0]),
                (([(1, 2), (2, 1), (1, 2)],), [0, 2]),
                (([(2, 2), (3, 3), (1, 1)],), [0, 1, 2]),
                (([(4, 8), (3, 8), (3, 7)],), [1]),
                (([(5, 0), (0, 0), (3, 1), (0, -1), (3, 2)],), [1, 4]),
            ),
        ),
        Function(
            "relation",
            "missing_unordered_study_pairs",
            "names, seen",
            (
                "Names contains distinct strings. Seen lists pairs of different names that have already "
                "been paired, with duplicates and either orientation allowed. Return every remaining "
                "pair as a tuple, with the earlier name first and pairs ordered by their two positions "
                "in names."
            ),
            """
            known = {frozenset(pair) for pair in seen}
            return [(a,b) for i,a in enumerate(names) for b in names[i+1:]
                    if frozenset((a,b)) not in known]
            """,
            (
                (([], []), []),
                ((["x"], []), []),
                ((["b", "a", "c"], [("a", "b")]), [("b", "c"), ("a", "c")]),
                ((["x", "y"], [("y", "x"), ("x", "y")]), []),
                ((["3", "2", "1"], []), [("3", "2"), ("3", "1"), ("2", "1")]),
                (
                    (["a", "b", "c", "d"], [("a", "c"), ("d", "a"), ("d", "b")]),
                    [("a", "b"), ("b", "c"), ("c", "d")],
                ),
            ),
        ),
        Function(
            "relation",
            "max_matching_cut_lengths",
            "left, right, slack",
            (
                "The two lists contain integer lengths from different collections. A pair uses one "
                "entry from each list and may be formed when their absolute difference is at most "
                "the nonnegative slack. Each entry can be used at most once. Return the maximum "
                "possible number of pairs."
            ),
            """
            a, b = sorted(left), sorted(right)
            i = j = paired = 0
            while i < len(a) and j < len(b):
                if a[i] < b[j]-slack:
                    i += 1
                elif b[j] < a[i]-slack:
                    j += 1
                else:
                    paired += 1
                    i += 1
                    j += 1
            return paired
            """,
            (
                (([], [3], 10), 0),
                (([2, 2, 2], [2], 0), 1),
                (([6, 1], [4, 3], 2), 2),
                (([1, 7, 8], [3, 5, 10], 1), 0),
                (([9, 3, 4, 12], [2, 10, 4], 1), 3),
                (([1, 4], [2, 3, 7], 1), 2),
            ),
        ),
    )

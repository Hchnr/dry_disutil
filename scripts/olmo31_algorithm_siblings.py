"""Freeze independent numeric and executable questions about the same algorithms."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Callable

from tokenizers import Tokenizer

from scripts import olmo31_reciprocal_ffn_factorial as study
from scripts.ifeval_run import sha, write_json

REPORT = study.REPORT / "algorithm_siblings"
LOCK, CASES = REPORT / "protocol.json", REPORT / "cases.json"
NAME = "sibling_"  # Keep all authored prompt identities distinct from the old panels.


def cooler_reloads(loads, limit):
    remaining, reloads = limit, 0
    for load in loads:
        if load > remaining:
            remaining = limit
            reloads += 1
        remaining -= load
    return reloads


def weighted_handoffs(slots):
    best = 0
    for size in range(1, len(slots) + 1):
        for subset in combinations(sorted(slots), size):
            if all(a[1] <= b[0] for a, b in zip(subset, subset[1:])):
                best = max(best, sum(s[2] for s in subset))
    return best


def relay_loop(jump, start):
    first, now, steps = {}, start, 0
    while now not in first:
        first[now] = steps
        now = jump[now]
        steps += 1
    return steps - first[now]


def crossing_paths(board):
    target = len(board) - 1, len(board[0]) - 1

    @lru_cache(None)
    def visit(row, col, used):
        if row > target[0] or col > target[1] or board[row][col]:
            return 0
        if (row, col) == target:
            return int(used)
        return (visit(row + 1, col, used) + visit(row, col + 1, used)
                + (0 if used else visit(row + 1, col + 1, True)))

    return visit(0, 0, False)


def consecutive_capacity(crates, days):
    for limit in range(max(crates), sum(crates) + 1):
        groups, weight = 1, 0
        for crate in crates:
            if weight + crate > limit:
                groups, weight = groups + 1, 0
            weight += crate
        if groups <= days:
            return limit
    raise AssertionError("The total capacity always fits")


def one_discount_route(tolls):
    @lru_cache(None)
    def cost(i, redeemed):
        if i == len(tolls) - 1:
            return 0
        proposals = []
        for j in range(i + 1, min(len(tolls), i + 3)):
            proposals.append(tolls[j] + cost(j, redeemed))
            if not redeemed:
                proposals.append(tolls[j] // 2 + cost(j, True))
        return min(proposals)

    return cost(0, False)


def quiet_placement(values, count):
    return max(sum(values[j] for j in seq)
               for size in range(count + 1)
               for seq in combinations(range(len(values)), size)
               if all(b - a > 1 for a, b in zip(seq, seq[1:])))


def overlapping_reservations(intervals):
    return max([0] + [sum(w for s, e, w in intervals if s <= t < e) for t, _, _ in intervals])


def affordable_distinct_pairs(prices, labels, budget):
    return sum(prices[i] + prices[j] <= budget and labels[i] != labels[j]
               for i, j in combinations(range(len(prices)), 2))


def split_stream_score(values):
    return min(abs(sum(values[:k]) - sum(values[k:])) for k in range(1, len(values)))


def admissible_jump_paths(goal, forbidden, steps):
    @lru_cache(None)
    def visit(i, previous):
        if i > goal or i in forbidden:
            return 0
        if i == goal:
            return 1
        return sum(visit(i + step, step) for step in steps if step != previous)

    return visit(0, 0)


def comparable_repair(cells):
    best = max(size for size in range(len(cells) + 1)
               if any(all(a > b for a, b in zip(seq, seq[1:])) for seq in combinations(cells, size)))
    return len(cells) - best


@dataclass(frozen=True)
class Fixture:
    reference: Callable
    names: str
    problem: str
    inputs: tuple[tuple, ...]

FIXTURES = (
    Fixture(cooler_reloads, "loads, limit",
            "A cooler starts full with capacity limit. Process the integer loads in the given order. Each load "
            "is at most limit. Before serving a load that exceeds the remaining amount, refill to limit and count "
            "one refill. Then subtract that load. Return the total number of refills after all loads.",
            (([4, 2, 3, 5, 2, 4, 1, 3], 7), ([8, 0, 8, 4], 8), ([], 5), ([7, 3, 5, 2, 2, 1], 10))),
    Fixture(weighted_handoffs, "slots",
            "Each slot is (start, end, value) with start less than end. Choose a subset of slots that never "
            "overlap. One slot may start exactly when another chosen slot ends. Return the greatest total "
            "value, including zero for the empty subset.",
            (([(0, 3, 8), (3, 6, 8), (6, 8, 5), (1, 5, 14), (5, 9, 12), (3, 4, 6), (4, 8, 11)],),
             ([(4, 6, 5), (0, 4, 6), (0, 6, 10)],), ([(1, 3, -1), (3, 5, -4)],), ([],))),
    Fixture(relay_loop, "jump, start",
            "There are numbered relay indices from 0 to len(jump)-1. Begin at index start and repeatedly "
            "move from i to jump[i], until an index is seen for the second time. Return the number of moves "
            "between the first visit and the second visit to that repeated index.",
            (([2, 6, 5, 7, 2, 7, 3, 4], 0), ([2, 1, 2], 1), ([1, 2, 3, 1], 0), ([1, 0, 3, 3], 2))),
    Fixture(crossing_paths, "board",
            "The rectangular integer board has a 1 at every blocked cell and 0 elsewhere. From its upper-left "
            "cell to its lower-right cell, move one cell at a time, down or right, except for exactly one "
            "down-right diagonal move. You may land only on open cells. Return the number of distinct move sequences.",
            (([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]],),
             ([[0, 0], [0, 0]],), ([[0, 1, 0]],), ([[0, 1, 1], [1, 0, 0], [1, 0, 0]],))),
    Fixture(consecutive_capacity, "crates, days",
            "The nonempty array crates holds positive weights in a fixed order. A day carries a consecutive "
            "group whose total weight does not exceed the capacity. All crates must be carried in at most days "
            "days. Each crate is indivisible. Return the smallest integer capacity that permits a schedule.",
            (([4, 7, 2, 6, 5, 3, 8, 1], 3), ([2, 2, 2], 1), ([9, 1, 4, 2], 10), ([7, 7, 1, 6, 2], 3))),
    Fixture(one_discount_route, "tolls",
            "You start at index 0 with no entry cost. Jump forward by one or two indices until you reach "
            "the last index. Pay the nonnegative integer toll of every index entered, including the last. "
            "On at most one arrival you may replace the toll with its floor half. Return the minimum total cost.",
            (([0, 7, 3, 8, 4, 12, 2, 7],), ([0, 13],), ([5],), ([0, 0, 7, 0, 7, 0],))),
    Fixture(quiet_placement, "values, count",
            "Choose at most count indices of values. No two chosen indices may be consecutive. Scores add, "
            "may be negative, and the empty selection has score zero. Return the maximum score.",
            (([7, 9, 2, 8, 4, 6, 11, 5, 3], 3), ([8, -4, 9, 2, 10], 1), ([-4, -8, -3], 4), ([], 2))),
    Fixture(overlapping_reservations, "intervals",
            "Each reservation (start, end, units) occupies units from its start inclusive to its end exclusive. "
            "All times and units are nonnegative integers, and end is greater than start. Return the largest "
            "total number of units occupied at any one time. Return zero if there are no reservations.",
            (([(0, 5, 4), (3, 8, 6), (5, 7, 9), (6, 9, 7), (7, 10, 3)],),
             ([(1, 3, 2), (3, 4, 8), (0, 7, 1)],), ([],), ([(2, 4, 5), (2, 4, 3)],))),
    Fixture(affordable_distinct_pairs, "prices, labels, budget",
            "Options have weights given by prices and categories given by labels at the same indices. "
            "Count unordered pairs of distinct indices whose prices sum to at most budget and whose "
            "categories differ. Return the count; identical prices at different indices still count separately.",
            (([2, 5, 3, 4, 2, 7, 1], [0, 1, 1, 0, 2, 2, 1], 6),
             ([2, 2, 2], [2, 0, 0], 4), ([1, 1, 1], [0, 0, 0], 2), ([], [], 0))),
    Fixture(split_stream_score, "values",
            "Pick a cut strictly inside the array of signed integers values, which has at least two entries. "
            "For a cut, compute the absolute difference between the sum to its left and the sum to its right. "
            "Return the smallest such difference.",
            (([8, -5, 3, -9, 12, 4, -2, 7],), ([-3, -8],), ([3, -1, -2, 0],), ([10, -100, 10],))),
    Fixture(admissible_jump_paths, "goal, forbidden, steps",
            "Start at coordinate 0. Each move adds one of the distinct positive lengths in steps. A landing "
            "on a position listed in forbidden is disallowed, and two consecutive moves cannot have the same "
            "length. Both endpoints are allowed. Return the number of ordered move sequences that end exactly at goal.",
            ((13, [4, 8, 9], [1, 2, 3, 4]), (4, [], [1, 2]), (6, [3], [3]), (0, [], [1, 2]))),
    Fixture(comparable_repair, "cells",
            "Delete any number of integer cells so the remaining cells are in their original relative order "
            "and each remaining cell is strictly greater than the next. Return the minimum number of deletions.",
            (([8, 3, 7, 5, 6, 4, 4, 2, 9, 1],), ([2, 2, 2],), ([],), ([0, -3, -5, -6],))),
)


def aligned_ids(tokenizers, prompt):
    seq = [tok.encode(prompt, add_special_tokens=False).ids for tok in tokenizers]
    if not seq[0] or any(ids != seq[0] for ids in seq[1:]):
        raise ValueError("The same algorithm prompt must reach all arms as identical native IDs")
    return seq[0]


def build(tokenizers):
    cases = []
    for fixture in FIXTURES:
        reference = fixture.reference
        family = reference.__name__
        function = NAME + family
        spec = fixture.problem
        answers = [reference(*values) for values in fixture.inputs]
        if not all(type(answer) is int for answer in answers):
            raise ValueError(f"An integer result is required in {family}")
        if len(fixture.inputs) != 4 or len(set(answers)) < 2:
            raise ValueError(f"A body returning a constant would satisfy too many tests in {family}")
        tests = [f"assert {function}({', '.join(repr(x) for x in vals)}) == {answer}"
                 for vals, answer in zip(fixture.inputs, answers, strict=True)]
        first = fixture.inputs[0]
        assignments = ", ".join(f"{n} = {v!r}" for n, v in zip(fixture.names.split(", "), first, strict=True))
        calculator = f"Question: {spec} For this instance, {assignments}. What number is returned? End with #### followed by the integer.\nAnswer:"
        program = f'def {function}({fixture.names}):\n    """{spec}"""\n'
        cases.append({"id": f"sibling-math-{family}", "family": family, "category": "math", "task": "gsm8k",
                      "question": calculator, "input_ids": aligned_ids(tokenizers, calculator), "answer": str(answers[0])})
        cases.append({"id": f"sibling-code-{family}", "family": family, "category": "code", "task": "humaneval",
                      "question": program, "input_ids": aligned_ids(tokenizers, program), "tests": tests})
    if len(cases) != len({tuple(q["input_ids"]) for q in cases}):
        raise ValueError("Show each authored prompt exactly once")
    return cases


def freeze(models):
    if LOCK.exists():
        return study.ffn.study.leases.pinned(LOCK)
    REPORT.mkdir(exist_ok=True)
    token_files = [Path(v["path"]) / "tokenizer.json" for v in models.values()]
    tokenizers = [Tokenizer.from_file(str(p)) for p in token_files]
    tasks = build(tokenizers)
    write_json(CASES, tasks)
    refs = (Path(__file__), CASES, *set(token_files))
    plan = {"pins": {str(p): sha(p) for p in refs}, "cases": str(CASES), "batch": 4,
            "math_cap": 640, "code_cap": 384, "families": len(FIXTURES), "roles": list(models),
            "scope": "Independent author panel. One concrete integer calculation and one general Python "
                     "function for each shared algorithm. No demonstrations in programming prompts. "
                     "Four executed assertions per function. No score from this panel may choose, "
                     "scale, or alter the frozen factorial checkpoint."}
    write_json(LOCK, plan)
    return plan

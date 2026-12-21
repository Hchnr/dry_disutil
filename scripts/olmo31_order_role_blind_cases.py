"""Freeze independently authored program families for order-role transfer."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent, indent

from tokenizers import Tokenizer

from drydistill import generation
from scripts import olmo31_order_role_contrast_cases as prior
from scripts.ifeval_run import sha, write_json

REPORT = prior.REPORT / "independent_families"
LOCK = REPORT / "cases_protocol.json"
CASES = REPORT / "held_cases.json"
study = prior.study
MODES = ("index", "scan")


@dataclass(frozen=True)
class Family:
    name: str
    arguments: str
    prompt: str
    role_words: tuple[str, str]
    prefix: str
    result: str
    examples: tuple[tuple[tuple, list[int]], ...]


# Each listed answer is the hand-enumerated visitation result. The paired
# index answer uses the same positions and orders them numerically.
FAMILIES = (
    Family(
        "pick_interlaced_cells", "cells",
        "Inspect odd-numbered cell offsets from smallest to largest, then even offsets "
        "from smallest to largest. Record an offset exactly when its integer cell is greater than zero.",
        ("Print the selected offsets as they would appear along the unmodified strip, starting at its left edge.",
         "Append an offset to the answer the moment its positive cell is encountered."),
        """
        schedule = list(range(1, len(cells), 2)) + list(range(0, len(cells), 2))
        picked = list(filter(lambda offset: cells[offset] > 0, schedule))
        """,
        "picked",
        (
            (([],), []),
            (([-3, -1],), []),
            (([3, 2, 0, 8, -2],), [1, 3, 0]),
            (([3, 2, 5, 0],), [1, 0, 2]),
            (([9, 0, 2, 1, 4, 7],), [3, 5, 0, 2, 4]),
        ),
    ),
    Family(
        "record_suffix_beacons", "values, threshold",
        "Visit all entries of the integer list from its last entry back to its first. Start a running total at "
        "zero. After adding the entry at a visit, mark its offset if the total is at least threshold.",
        ("Arrange the marked offsets so that the offset nearest the start of values comes first.",
         "The first mark produced must precede all marks produced by later visits."),
        """
        total = 0
        marks = []
        for place in reversed(range(len(values))):
            total += values[place]
            if total >= threshold:
                marks.append(place)
        """,
        "marks",
        (
            (([], 0), []),
            (([2, -1, 3, 4], 5), [2, 1, 0]),
            (([4, 3, -2, 1], 3), [0]),
            (([0, 2, 2, 0], 2), [2, 1, 0]),
            (([-3, 5, -1, 5], 4), [3, 2, 1, 0]),
        ),
    ),
    Family(
        "collect_relay_labels", "labels, itinerary",
        "The itinerary is a sequence of in-bounds offsets into the string list labels. Inspect only the "
        "offsets in that sequence. Keep an offset iff its label ends in !, and record each offset at most once.",
        ("Lay out the retained offsets as a transcript of their left-to-right placement in labels.",
         "Lay out the retained offsets as a transcript of their first appearances on the itinerary."),
        """
        seen = {}
        for slot in itinerary:
            if labels[slot].endswith("!"):
                seen.setdefault(slot, None)
        relay = list(seen)
        """,
        "relay",
        (
            (([], []), []),
            ((["a", "b!"], []), []),
            ((["a!", "b!", "c", "d!"], [3, 1, 3, 2, 0, 1]), [3, 1, 0]),
            ((["", "b!", "!!", "d"], [2, 2, 0, 1, 3]), [2, 1]),
            ((["same!", "same!", "same!"], [1, 2, 0, 1]), [1, 2, 0]),
        ),
    ),
    Family(
        "extract_lit_grid_tiles", "board",
        "The board is a rectangular list of lists of booleans, possibly empty. Visit column zero top to "
        "bottom, then column one top to bottom, and continue across the board. Keep the offset of each "
        "true tile. The offset is its row number times the number of columns, plus its column number.",
        ("Show the kept offsets as though you were reading the board one full row at a time.",
         "Show the kept offsets one full column at a time, completing each column before the next."),
        """
        columns = len(board[0]) if board else 0
        lit = []
        for column, tiles in enumerate(zip(*board)):
            lit.extend(row * columns + column for row, value in enumerate(tiles) if value)
        """,
        "lit",
        (
            (([],), []),
            (([[], []],), []),
            (([[False, True], [True, True]],), [2, 1, 3]),
            (([[True, False, True], [False, True, False], [True, False, True]],), [0, 6, 4, 2, 8]),
            (([[False, True], [True, False], [True, False]],), [2, 4, 1]),
        ),
    ),
    Family(
        "route_status_cards", "cards",
        "Inspect the strings in cards in two groups. Inspect all strings equal to 'review' first, then "
        "all strings equal to 'ready'. Within either group step from the front of cards toward the back. "
        "Record all inspected offsets and ignore every other status.",
        ("Interleave the recorded offsets by physical placement in cards, with the frontmost one first.",
         "Keep the review group before the ready group in the answer."),
        """
        bins = {"review": [], "ready": []}
        for offset, status in enumerate(cards):
            if status in bins:
                bins[status].append(offset)
        located = bins["review"] + bins["ready"]
        """,
        "located",
        (
            (([],), []),
            ((["wait", "ready", "review", "ready", "review"],), [2, 4, 1, 3]),
            ((["ready", "ready", "pass", "review"],), [3, 0, 1]),
            ((["review", "other", "ready", "review"],), [0, 3, 2]),
            ((["review", "review", "done"],), [0, 1]),
        ),
    ),
    Family(
        "collect_ring_retries", "values, start",
        "Imagine the list of integer values as a ring. For a nonempty list, begin at start modulo its "
        "length, advance one slot at a time with wraparound, and stop after one lap. Mark the offsets "
        "whose values are zero. An empty list has no marks.",
        ("Unroll the marked offsets against the fixed origin at slot zero, irrespective of start.",
         "Unroll the marked offsets starting where this lap began, crossing the wrap point only if the lap does."),
        """
        length = len(values)
        misses = []
        for step in range(length):
            slot = (start + step) % length
            if values[slot] == 0:
                misses.append(slot)
        """,
        "misses",
        (
            (([], -1), []),
            (([0, 8, 0, 1, 0], 3), [4, 0, 2]),
            (([4, 0, 0, 0], -2), [2, 3, 1]),
            (([0, 0, 7, 0], 7), [3, 0, 1]),
            (([0, 2, 0], 0), [0, 2]),
        ),
    ),
    Family(
        "retain_last_key_slots", "keys",
        "Read the string keys from the trailing end of the list back toward the leading end. Keep the "
        "offset of a key the first time that string is read during this walk. Skip subsequent reads of "
        "that same key.",
        ("In the result, an offset farther from the leading end always goes after one nearer to it.",
         "In the result, a later walk encounter never jumps ahead of an earlier one."),
        """
        found = set()
        winners = []
        position = len(keys)
        while position:
            position -= 1
            key = keys[position]
            if key in found:
                continue
            found.add(key)
            winners.append(position)
        """,
        "winners",
        (
            (([],), []),
            ((["a", "b", "a", "c", "b"],), [4, 3, 2]),
            ((["x", "x", "x"],), [2]),
            ((["", "x", "", "y"],), [3, 2, 1]),
            ((["k", "p", "q", "z"],), [3, 2, 1, 0]),
        ),
    ),
    Family(
        "audit_edgeward_readings", "readings, minimum",
        "Use integer readings. Inspect the rightmost unread entry, then the leftmost unread entry, "
        "and repeat until no unread entries remain. A final middle entry is inspected only once. "
        "Record the offset of each examined reading that is at least minimum.",
        ("Write the selected addresses in ordinary array layout from the left edge onward.",
         "Write the selected addresses in the order this alternating edge routine examined them."),
        """
        lo, hi = 0, len(readings) - 1
        inward = []
        while lo <= hi:
            frontier = (hi, lo) if lo != hi else (lo,)
            inward.extend(point for point in frontier if readings[point] >= minimum)
            lo += 1
            hi -= 1
        """,
        "inward",
        (
            (([], 9), []),
            (([3, 1, 8, 0, 7], 3), [4, 0, 2]),
            (([2, 8, 5, 7], 4), [3, 2, 1]),
            (([6, 1, 0, 5, 4, 9], 4), [5, 0, 4, 3]),
            (([-3], -3), [0]),
        ),
    ),
    Family(
        "list_flagged_reachable_nodes", "links, flagged, origin",
        "Path links is a list of lists, each containing the valid node IDs an arc leaves for, in listed "
        "neighbor order. IDs are offsets into links and flagged. Starting at the valid origin, traverse "
        "reachable nodes breadth first using the neighbor order within each node. Visit each node once "
        "even when arcs repeat or form cycles. Flagged is a boolean list. Collect the IDs of the visited "
        "nodes whose flag is true. Walk through nodes with false flags too.",
        ("A smaller numbered node must appear earlier in the answer than a larger numbered one.",
         "A node reached first by the breadth-first traversal has precedence in the answer."),
        """
        queue, visited = [origin], {origin}
        nodes = []
        for node in queue:
            if flagged[node]:
                nodes.append(node)
            for adjacent in links[node]:
                if adjacent not in visited:
                    visited.add(adjacent)
                    queue.append(adjacent)
        """,
        "nodes",
        (
            (([[]], [False], 0), []),
            (([[2, 1], [0], [3], [0]], [True, True, True, True], 0), [0, 2, 1, 3]),
            (([[3], [], [3, 0, 1], [2]], [True, True, False, True], 2), [3, 0, 1]),
            (([[0, 1, 1], [3], [1, 0], [3, 2]], [True, True, True, True], 3), [3, 2, 1, 0]),
            (([[1], [0], [1]], [False, False, True], 0), []),
        ),
    ),
    Family(
        "log_word_length_checks", "words",
        "Consider the input strings in increasing length, keeping their relative input placement for "
        "equal lengths. Flag a word if it contains an even count of lowercase x, including a count of zero. "
        "Report the offsets of all flagged words.",
        ("The answer should reconstruct where the flags fall in the list that was passed in.",
         "The answer should mirror the length-priority walk, omitting any words which were not flagged."),
        """
        indexed = enumerate(words)
        by_length = sorted(indexed, key=lambda entry: len(entry[1]))
        approved = [offset for offset, word in by_length if word.count("x") % 2 == 0]
        """,
        "approved",
        (
            (([],), []),
            ((["xxxy", "a", "", "xx", "xyz"],), [2, 1, 3]),
            ((["long", "hi", "a", "b", "xx"],), [2, 3, 1, 4, 0]),
            ((["xxx", "x", "xax"],), [2]),
            ((["hijk", "q", "xx", ""],), [3, 1, 2, 0]),
        ),
    ),
    Family(
        "locate_triple_block_alarms", "flags",
        "Make consecutive blocks of three integer readings from the front of flags. The final block "
        "can have fewer than three. Examine the blocks front to back, but examine readings inside "
        "each block backwards. A reading of two or higher triggers an alarm at its offset.",
        ("Present the alarm offsets as if plotting markers over the original row of flags.",
         "Present the last qualifying reading in each block before the earlier qualifying readings of that block."),
        """
        alarms = []
        for begin in range(0, len(flags), 3):
            end = min(begin + 3, len(flags))
            alarm_range = range(end - 1, begin - 1, -1)
            alarms += [idx for idx in alarm_range if flags[idx] >= 2]
        """,
        "alarms",
        (
            (([],), []),
            (([2, 0, 5, 6, 7],), [2, 0, 4, 3]),
            (([0, 0, 3, 1, 2, 2, 10],), [2, 5, 4, 6]),
            (([1, 2],), [1]),
            (([4, 3, -1, 2, 0, 9],), [1, 0, 5, 3]),
        ),
    ),
    Family(
        "tag_probe_landings", "values, steps",
        "Begin a cursor at offset -1 and add each signed integer step in succession. Mark a landing "
        "if it lies inside values and the integer stored there is positive. Multiple qualifying visits "
        "to a single slot produce just one mark, on the first qualifying visit. An out-of-range "
        "landing produces no mark, and the cursor stays there until the next step.",
        ("List marks in address-book order, from the lowest memory offset upward.",
         "List marks in release order, based on when the cursor first issued each mark."),
        """
        address = -1
        events = {}
        for step in steps:
            address += step
            if 0 <= address < len(values) and values[address] > 0:
                events.setdefault(address, None)
        landings = list(events)
        """,
        "landings",
        (
            (([], [2, -1]), []),
            (([3, 0, 5, 9], [4, -1, -2, 2, 1]), [3, 2, 0]),
            (([5, 2, 1, 0], [3, 8, -9, -1, 0]), [2, 1, 0]),
            (([1, 0, 1, 0], [-2, 5, 0, -2, 1]), [2, 0]),
            (([1], [0, 1, 0, -3, 3]), [0]),
        ),
    ),
)


def build(tokenizers):
    rows = []
    for family in FAMILIES:
        decisive = [i for i, (_, marks) in enumerate(family.examples) if marks != sorted(marks)]
        if len(decisive) < 3:
            raise ValueError(f"{family.name} has too few cases distinguishing the roles")
        prefix = indent(dedent(family.prefix).strip("\n"), "    ") + "\n    return"
        alternatives = (f" sorted({family.result})\n", f" {family.result}\n")
        common = f"{family.prompt} Return a list of zero-based integers."
        for role_number, (role, words) in enumerate(zip(MODES, family.role_words, strict=True)):
            head = f'def {family.name}({family.arguments}):\n    """{common} {words}"""\n'
            prompt = head + prefix
            ids = prior.native_ids(tokenizers, prompt)
            choices = []
            for tail in alternatives:
                joined = prior.native_ids(tokenizers, prompt + tail)
                if joined[:len(ids)] != ids or len(joined) <= len(ids):
                    raise ValueError(f"{family.name} has a return-action tokenizer boundary")
                choices.append(joined[len(ids)])
            if len(set(choices)) != 2:
                raise ValueError(f"{family.name} shares the first token for both actions")
            assertions = []
            for arguments, scan in family.examples:
                args = ", ".join(repr(argument) for argument in arguments)
                expected = sorted(scan) if role == "index" else scan
                assertions.append(f"assert {family.name}({args}) == {expected!r}")
            task = {
                "id": f"independent-{family.name}-0-{role}",
                "family": family.name,
                "style": 0,
                "mode": role,
                "category": role,
                "task": "humaneval",
                "question": prompt,
                "input_ids": ids,
                "free_prompt": head,
                "free_ids": prior.native_ids(tokenizers, head),
                "tests": assertions,
                "choice_ids": choices,
                "distinct_assertions": decisive,
            }
            right, wrong = alternatives[role_number], alternatives[1 - role_number]
            if generation.score(task, right)["verdict"] != "pass":
                for assertion in assertions:
                    individual = task | {"tests": [assertion]}
                    if generation.score(individual, right)["verdict"] != "pass":
                        raise ValueError(f"{family.name}: hand-written answer differs from its implementation: {assertion}")
                raise ValueError(f"{family.name}: could not validate the complete reference")
            for example in decisive:
                individual = task | {"tests": [assertions[example]]}
                if generation.score(individual, wrong)["verdict"] != "wrong":
                    raise ValueError(f"{family.name} case {example} does not reject the opposite action")
            free_task = task | {"question": head, "input_ids": task["free_ids"]}
            if generation.score(free_task, prefix + right)["verdict"] != "pass":
                raise ValueError(f"{family.name} reference fails with an open-body prompt")
            rows.append(task)
    return rows


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    registered = study.freeze()
    tokenizer_paths = [Path(registered["models"][role]["path"]) / "tokenizer.json" for role in prior.MODELS]
    tokenizers = [Tokenizer.from_file(str(path)) for path in tokenizer_paths]
    rows = build(tokenizers)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(CASES, rows)
    refs = [Path(__file__), Path(prior.__file__), study.LOCK, *tokenizer_paths, CASES]
    protocol = {
        "pins": {str(path): sha(path) for path in refs},
        "held": str(CASES),
        "families": len(FAMILIES),
        "tasks": len(rows),
        "assertions": sum(len(task["tests"]) for task in rows),
        "distinguishing_assertions": sum(len(task["distinct_assertions"]) for task in rows),
        "anchored_cap": 80,
        "free_cap": 384,
        "shapes": [1, 4],
        "models": prior.MODELS,
        "scope": "Independent author program and prose families. Pairs differ only in final output ordering. "
                 "Reference programs and every order-distinguishing opposite action execute in the project "
                 "judge. Pass requires full assertions, with natural termination checked in model evaluation. "
                 "The families are held for evaluation and cannot be used for fitting or candidate selection.",
    }
    write_json(LOCK, protocol)
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze",))
    parser.parse_args()
    print(freeze(), flush=True)

"""Held-out ranking pairs with varied loop shapes and traversal mechanisms."""

import random


FAMILIES = (
    ("folded_scan_entries",
     "    for cursor in range(len(values)-1, -1, -1):\n"
     "        if values[cursor] + threshold > 0:\n            {out}.append(cursor)"),
    ("woven_lane_entries",
     "    for lane in (1, 0):\n        for cursor in range(lane, len(values), 2):\n"
     "            if abs(values[cursor]) > threshold:\n                {out}.append(cursor)"),
    ("deduplicated_scan_entries",
     "    for value in reversed(sorted(set(values))):\n"
     "        for cursor, item in enumerate(values):\n"
     "            if item == value and item != threshold:\n                {out}.append(cursor)"),
    ("columnwise_scan_entries",
     "    for lane in (2, 0, 1):\n        for cursor in range(lane, len(values), 3):\n"
     "            if values[cursor] != threshold:\n                {out}.append(cursor)"),
    ("reverse_channel_entries",
     "    for cursor, value in reversed(list(enumerate(values))):\n"
     "        if cursor + value != threshold:\n            {out}.append(cursor)"),
    ("signed_tier_entries",
     "    for negative in (True, False):\n        for cursor, value in enumerate(values):\n"
     "            if (value < 0) == negative and abs(value) != abs(threshold):\n"
     "                {out}.append(cursor)"),
    ("ordered_bucket_entries",
     "    for cutoff in (2, 1, 0):\n        for cursor, value in enumerate(values):\n"
     "            if value % 3 == cutoff and cursor + value > threshold:\n"
     "                {out}.append(cursor)"),
    ("pivot_distance_entries",
     "    visits = sorted(range(len(values)), key=lambda i: (abs(values[i]-threshold), -i))\n"
     "    while visits:\n        cursor = visits.pop()\n        if values[cursor] != threshold:\n"
     "            {out}.append(cursor)"),
)
WORDS = {
    "index": (
        "Return the chosen locations in increasing order of their original integer index.",
        "The result must be in source-position order, from the smallest numerical index to the largest.",
        "List the chosen original offsets from left to right in the input array.",
        "Earlier positions of the input must appear first in the returned list, regardless of the walk.",
    ),
    "visit": (
        "Return the chosen locations in the order that the supplied program visits them.",
        "Keep the append order established by the loops, with the first collected location first.",
        "The sequence must follow the actual walk order, including the order between passes.",
        "List the chosen locations exactly in the order the routine accumulates them.",
    ),
}


def cohort():
    rng = random.Random(2026122207)
    out = []
    for j,(name,body) in enumerate(FAMILIES):
        variable = ("accepted","offsets","picks","indices")[j%4]
        heading = f"def {name}(values, threshold):"
        prefix = f"{heading}\n    {variable} = []\n{body.format(out=variable)}\n    return"
        env = {}
        exec(compile(prefix+" "+variable,"<fixed-traversal-reference>","exec"),env)
        cases = [([],0),([0],1)]
        while len(cases)<11:
            values = [rng.randint(-10,10) for _ in range(rng.randint(5,13))]
            threshold = rng.randint(-5,5)
            positions = env[name](values,threshold)
            if positions!=sorted(positions):
                cases.append((values,threshold))
        for mode in ("index","visit"):
            outputs = [env[name](a,b) for a,b in cases]
            if mode=="index":
                outputs = [sorted(x) for x in outputs]
            tests = [f"assert {name}({a!r}, {b}) == {gold!r}"
                     for (a,b),gold in zip(cases,outputs,strict=True)]
            right = f" sorted({variable})" if mode=="index" else f" {variable}"
            foil = f" {variable}" if mode=="index" else f" sorted({variable})"
            out.append({"id":f"sort-guard-independent-{name}-{mode}","family":name,"function":name,
                        "heading":heading,"mode":mode,"prefix":prefix,"tests":tests,
                        "right":right,"foil":foil,
                        "question":"Finish the return expression in the supplied Python function that collects "
                                   "zero-based selected locations. " + WORDS[mode][j%4]})
    rng.shuffle(out)
    return out

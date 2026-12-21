"""Independent ordinary arithmetic questions with two requests on the same facts."""

FIXTURES = {
    "dev": {
        "greenhouse": [(18, 21, 23), (26, 16, 31), (22, 24, 33)],
        "minutes": [(15, 23, 27), (16, 29, 34), (23, 17, 29)],
        "tickets": [(268, 174, 28), (311, 254, 31), (277, 263, 37)],
        "packages": [(625, 297, 26), (748, 257, 39), (913, 323, 53)],
    },
    "confirm": {
        "greenhouse": [(15, 31, 31), (32, 21, 34)],
        "minutes": [(18, 27, 28), (19, 25, 36)],
        "tickets": [(241, 283, 38), (298, 139, 29)],
        "packages": [(811, 264, 48), (909, 309, 56)],
    },
}


def make(family, a, b, n):
    if family == "greenhouse":
        return (
            (f"A greenhouse starts with {a} original racks containing {b} flowerpots each. "
             f"A worker marks {n} of those flowerpots for a workshop, but they stay on the racks. "
             f"The worker brings in {n} additional flowerpots and puts them on a separate table."),
            ("How many flowerpots are physically inside the greenhouse, including the table?",
             "How many flowerpots on the original racks are available outside the workshop allocation?"),
            a*b, "*",
        )
    if family == "minutes":
        return (
            (f"A rehearsal group usually has {a} sessions of {b} minutes. In this cycle, they set aside "
             f"{n} minutes of those sessions for warmups. Those warmups do take place. "
             f"They also add {n} minutes of rehearsal outside the usual sessions."),
            ("How many minutes does the group meet, including usual sessions and the added rehearsal?",
             "How many minutes in the usual sessions are spent on work other than warmups?"),
            a*b, "*",
        )
    if family == "tickets":
        return (
            (f"A school has printed {a} paper tickets for the morning class and {b} for the afternoon class. "
             f"It puts {n} of those tickets in a box reserved for staff. The box stays at the school. "
             f"The school prints {n} additional paper tickets for a separate evening group."),
            ("How many printed tickets are now at the school, including the box and the evening group?",
             "How many morning and afternoon tickets are outside the box reserved for staff?"),
            a+b, "+",
        )
    return (
        (f"A storeroom has {a} bin labels, of which {b} are already attached to filled bins. "
         f"Of the unattached labels, a clerk reserves {n} for returns but leaves them in the room. "
         f"A crate arrives with another {n} loose labels separate from all the original ones."),
        ("How many unattached labels are now physically in the room, including the reserved and new labels?",
         "How many original unattached labels are available after excluding those reserved for returns?"),
        a-b, "-",
    )


def rows(split):
    for family, table in FIXTURES[split].items():
        for j, (a, b, n) in enumerate(table):
            statement, asks, base, op = make(family, a, b, n)
            pair = f"native-recheck/{split}/{family}/{j}"
            for side, sign in enumerate((1, -1)):
                question = (f"{statement}\n\n{asks[side]}" if split == "dev"
                            else f"{asks[side]} Use the following description. {statement}")
                yield {"id": f"{pair}/{side}", "peer": f"{pair}/{1-side}", "pair": pair, "family": family,
                       "question": question, "answer": str(base + sign*n), "alternate": str(base - sign*n),
                       "base": base, "shift": n, "sign": sign, "premise": (a, op, b, base)}

"""Ordinary paired arithmetic with a fixed base and opposite equal adjustments."""

SEEDS = {
    "dev": {
        "assemblies": [(17, 29, 34), (26, 18, 23), (19, 33, 28)],
        "sum_pool": [(176, 237, 26), (238, 291, 38), (157, 216, 33)],
        "equal_bins": [(24, 17, 9), (32, 15, 7), (28, 14, 11)],
        "remaining_capacity": [(620, 152, 32), (773, 196, 39), (889, 235, 44)],
    },
    "confirm": {
        "assemblies": [(14, 27, 17), (21, 32, 25)],
        "sum_pool": [(317, 249, 37), (233, 374, 42)],
        "equal_bins": [(39, 12, 13), (34, 19, 6)],
        "remaining_capacity": [(719, 136, 29), (858, 119, 31)],
    },
}


def instance(family, a, b, x):
    if family == "assemblies":
        background = (
            f"A theatre has {a} rows of {b} ordinary seats. It sets aside {x} of the ordinary seats "
            f"for performers. It also brings in {x} folding seats beyond the ordinary rows. "
            "The set-aside seats remain physically in place and are not for general admission."
        )
        questions = (
            "How many seats are physically set up altogether, counting the ordinary and the folding seats?",
            "How many of the ordinary seats can be used for general admission, excluding the folding seats?",
        )
        verify = a, "*", b, a * b
    elif family == "sum_pool":
        background = (
            f"A food stall prepares {a} plain rolls in the morning and {b} plain rolls in the afternoon. "
            f"It reserves {x} of those plain rolls for staff. The stall separately buys {x} seeded rolls. "
            "All reserved rolls are still at the stall."
        )
        questions = (
            "How many rolls are at the stall if both kinds and the staff reserve are included?",
            "How many plain rolls can go on sale after excluding the staff reserve?",
        )
        verify = a, "+", b, a + b
    elif family == "equal_bins":
        background = (
            f"A nursery divides {a*b} seedlings from its main table equally among {b} classes. For one "
            f"class, a teacher sets aside {x} from its assigned tray to keep as spares, still in that tray. "
            f"The same class receives {x} extra seedlings in a separate tray."
        )
        questions = (
            "How many seedlings does that class have across both trays, including spares?",
            "How many seedlings in that class's assigned tray are available after excluding the spares?",
        )
        verify = a*b, "/", b, a
    else:
        background = (
            f"A hall has {a} wall hooks, of which {b} already hold coats. Staff set aside {x} of the "
            f"empty wall hooks for a group arriving later. They also set out a portable stand with "
            f"{x} empty hooks of its own."
        )
        questions = (
            "How many empty hooks are physically present, including the stand and the set-aside hooks?",
            "How many empty wall hooks are free for people arriving now, excluding the set-aside hooks?",
        )
        verify = a, "-", b, a - b
    return background, questions, verify


def rows(split):
    for family, seeds in SEEDS[split].items():
        for rep, (a, b, shift) in enumerate(seeds):
            background, questions, premise = instance(family, a, b, shift)
            base = premise[-1]
            pair = f"op-fork/{split}/{family}/{rep}"
            for j, sign in enumerate((1, -1)):
                gold, alternate = base + sign*shift, base - sign*shift
                if min(gold, alternate) <= 0 or len({gold, alternate, base, shift}) != 4:
                    raise ValueError(f"Degenerate arithmetic case {pair}")
                # Independent questions also use a different request position and wording.
                text = (f"{background}\n\n{questions[j]}" if split == "dev" else
                        f"{questions[j]} Use this description. {background}")
                yield {"id": f"{pair}/{j}", "peer": f"{pair}/{1-j}", "pair": pair, "family": family,
                       "facts": background, "question": text, "base": base, "shift": shift, "sign": sign,
                       "premise": premise, "answer": str(gold), "alternate": str(alternate)}

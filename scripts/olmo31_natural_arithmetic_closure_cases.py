"""Independent integer arithmetic cohorts and admissible exact equality witnesses."""

FAMILIES = ("nest", "rank", "boxes", "credit", "floor", "basket")
DEV_SEEDS = ((51, 4, 7, 9), (34, 3, 8, 5), (77, 5, 9, 11),
             (43, 6, 11, 10), (61, 4, 13, 14))
CONFIRM_SEEDS = ((46, 3, 7, 12), (89, 6, 8, 13), (53, 5, 11, 15), (67, 4, 9, 16))


def case(family, k, seed, split):
    a, b, c, d = seed
    objects = ("terracotta figures", "folded towels", "wooden blocks", "foam models", "fabric sacks")
    settings = ("shop", "market stall", "cooperative", "school store", "visitor center")
    item = objects[(k + (2 if split == "confirm" else 0)) % len(objects)]
    place = settings[(2 * k + (1 if split == "confirm" else 0)) % len(settings)]
    if family == "nest":
        text = (f"A bin in a {place} can hold {a} large {item}. It can hold {b} times as many medium ones "
                f"as large ones. Exactly {c} small ones occupy the same space as one medium one. "
                "How many small ones fit in the bin when it holds only small ones?")
        answer = a * b * c
        witness = [([a * b, c], "*"), ([b * c, a], "*"), ([a * c, b], "*"), ([a, b, c], "*")]
    elif family == "rank":
        final = d - 1
        start = b + 2
        middle = start + c - b + d
        text = (f"A cyclist starts in place {start}. Exactly {c} competitors pass the cyclist, then the cyclist "
                f"overtakes {b}. Later another {d} competitors pass the cyclist. The cyclist overtakes {final} "
                "in the final stretch. What is the cyclist's finishing place?")
        answer = middle - final
        witness = [([middle, final], "-")]
    elif family == "boxes":
        lot = a * b
        total = lot + c
        out = total - d
        size = (out % 7) + 5
        answer = out // size
        piece = "boxes" if split == "dev" else "trays"
        text = (f"A {place} combines {b} crates of {a} items each with another {c} loose items. "
                f"It sets aside {d} of the combined items, then fills as many complete {piece} of {size} as it can. "
                f"How many complete {piece} can it fill?")
        witness = [([out - out % size, size], "/")] + ([([out, size], "floor/")] if out % size else [])
    elif family == "credit":
        spend = c * (b + 1)
        pre = a + d
        answer = pre - spend
        text = (f"An account at a {place} has an initial balance of ${a}. A refund adds ${d}. "
                f"The owner makes {b+1} purchases of ${c} each. What is the final balance in dollars? "
                "A negative answer represents a debt.")
        witness = [([pre, spend], "-"), ([a - spend, d], "+")]
    elif family == "floor":
        w = b + 3
        outer, holes = a * w, c * d
        answer = outer - holes
        text = (f"A maker cuts a rectangular sheet that measures {a} by {w} units. Inside it the maker cuts "
                f"{d} separate square holes, each with an area of {c} square units. What solid area remains?")
        witness = [([outer, holes], "-")]
    else:
        charge = a * b + c
        returned = a + d
        answer = charge - returned
        text = (f"A {place} sells {b} baskets at ${a} each and adds a single ${c} handling charge. "
                f"Later it refunds ${returned} from the order. What was the final cost in dollars?")
        witness = [([charge, returned], "-"), ([a * b - returned, c], "+")]
    return {"id": f"arithmetic-closure/{split}/{family}/{k}", "family": family, "question": text,
            "answer": str(answer), "equalities": witness}


def rows(split):
    seeds = DEV_SEEDS if split == "dev" else CONFIRM_SEEDS
    return [case(family, k, seed, split) for family in FAMILIES for k, seed in enumerate(seeds)]

"""Deterministic arithmetic fixtures with a numerical distractor of the same schema."""

from itertools import accumulate
from random import Random

FAMILIES = {
    "elapsed_completion_quantile": "minutes",
    "successive_fraction_transfer": "liters",
    "periodic_screened_assignments": "checks",
    "maximum_running_inventory": "units",
}


def completion(rng, label, at_least):
    times = rng.sample(range(6, 63), 8)
    display = ", ".join(map(str, times))
    desc = (f"The {label} record lists eight teams. All begin at minute zero and work in parallel, "
            f"each preparing one acceptance batch. The elapsed durations in minutes, in roster order, "
            f"are {display}. Each duration includes cleanup. There are no delays and no second batches.")
    answer = sorted(times)[at_least - 1]
    witness = next(t for t in range(64) if sum(v <= t for v in times) >= at_least)
    return desc, answer, witness


def transfer(rng, label):
    a, b, c = 12*rng.randint(5, 16), 4*rng.randint(7, 20), rng.randint(12, 72)
    extra = rng.randint(6, 22)
    desc = (f"The {label} line has three vats A, B, and C containing {a}, {b}, and {c} liters, respectively. "
            f"First move one third of A to B. Next move one quarter of the updated B to C. "
            f"Finally add {extra} liters to C from an external cart. No liquid is lost.")
    answer = c + (b + a//3)//4 + extra
    inventory = {"A": a, "B": b, "C": c}
    for left, right, parts in (("A", "B", 3), ("B", "C", 4)):
        moved, remainder = divmod(inventory[left], parts)
        assert remainder == 0
        inventory[left] -= moved
        inventory[right] += moved
    inventory["C"] += extra
    return desc, answer, inventory["C"]


def screened(rng, label):
    first = rng.randint(3, 9)
    step = rng.randint(3, 7)
    upper = rng.randint(68, 142)
    skip = rng.randint(3, 6)
    low = rng.randint(11, 27)
    desc = (f"The {label} board covers stations numbered {low} through {upper}, endpoints included. "
            f"A check is proposed at station {first} and repeatedly every {step} stations thereafter. "
            f"Any proposal outside the board is discarded. Number the proposals inside the board "
            f"from one in increasing order, then cancel every {skip}th proposal. Each other proposal becomes one check.")
    start = max(0, (low-first + step-1)//step)
    end = (upper-first)//step
    proposed = end-start+1
    answer = proposed-proposed//skip
    proposals = [position for position in range(low, upper+1)
                 if position >= first and (position-first) % step == 0]
    return desc, answer, sum(i % skip != 0 for i, _ in enumerate(proposals, start=1))


def inventory(rng, label):
    initial = rng.randint(48, 83)
    magnitudes = rng.sample(range(3, 24), 8)
    changes = [n if i in (0, 2, 3, 6) else -n for i, n in enumerate(magnitudes)]
    readings = ", ".join(f"{value:+d}" for value in changes)
    desc = (f"The {label} inventory starts with {initial} units before any work. Eight consecutive "
            f"events change the stock by {readings} units, in the order listed. A positive change is "
            f"a delivery and a negative change is a dispatch. The stock is recorded immediately after "
            f"each event without adjustments between events.")
    answer = initial + max(accumulate(changes))
    return desc, answer, max(initial + sum(changes[:i]) for i in range(1, len(changes)+1))


def fixtures():
    rng = Random(84021671)
    records = []
    for family, task in zip(FAMILIES, (completion, transfer, screened, inventory), strict=True):
        for i in range(12):
            names = ("Harbor", "Depot") if i % 2 == 0 else ("Depot", "Harbor")
            goal, other = names
            at_least = 3 + i % 4
            args = (at_least,) if task is completion else ()
            facts, correct, check = task(rng, goal, *args)
            distractor, wrong, other_check = task(rng, other, *args)
            while wrong == correct:
                distractor, wrong, other_check = task(rng, other, *args)
            assert correct == check and wrong == other_check and correct > 0
            if task is completion:
                ask = f"For {goal}, what is the earliest elapsed time in minutes when at least {at_least} teams have finished?"
            elif task is transfer:
                ask = f"For {goal}, what is the final amount in liters in vat C?"
            elif task is screened:
                ask = f"For {goal}, how many checks actually take place?"
            else:
                ask = f"For {goal}, what is the highest inventory in units among the eight recorded values?"
            records.append((family, f"qk-matched-records-{family}-{i:02d}", facts, distractor, ask, correct))
    return records

"""Pure Python functions with one deliberately changed semantic rule per pair."""

from ast import literal_eval
from inspect import getsource, signature
from random import Random


def gallery_receipt_spans(totals, width, limit, variant):
    result = []
    for i in range(len(totals) - width + 1):
        values = totals[i:i + width]
        if (sum(values) <= limit if variant else sum(values) < limit) and max(values) - min(values) <= width:
            result.append(i)
    return result


def station_notice_groups(notices, minute, variant):
    active = []
    for start, end, label in notices:
        if start <= minute and (minute <= end if variant else minute < end) and label not in active:
            active.append(label)
    return active


def pottery_order_changes(orders, limit, variant):
    selected = []
    for label, old, new in orders:
        step = abs(new - old)
        if old > 0 and new > 0 and (step >= limit if variant else step > limit):
            selected.append([label, new - old])
    return selected


def stairs_ready_totals(steps, floor, variant):
    balance = 0
    result = []
    for i, n in enumerate(steps):
        balance += n
        if n > 0 and (balance >= floor if variant else balance > floor):
            result.append([i, balance])
    return result


def banquet_table_choice(tables, guests, variant):
    best, seats = -1, 0
    for i, (total, held) in enumerate(tables):
        available = total - held
        if available >= guests and (best < 0 or available < seats or (variant and available == seats)):
            best, seats = i, available
    return best


def library_shelf_peak(shelves, month, variant):
    totals, labels = {}, []
    for year, label, amount in shelves:
        if year != month:
            continue
        if label not in totals:
            totals[label] = 0
            labels.append(label)
        totals[label] += amount
    best = None
    for label in labels:
        if best is None or totals[label] > totals[best] or (variant and totals[label] == totals[best]):
            best = label
    return best


def frosted_ticket_streak(tickets, variant):
    left, best_left, best_length = 0, -1, 0
    while left < len(tickets):
        if tickets[left] < 0:
            left += 1
            continue
        right = left + 1
        while right < len(tickets) and tickets[right] >= 0:
            right += 1
        length = right - left
        if length > best_length or (variant and length == best_length):
            best_left, best_length = left, length
        left = right
    return [best_left, best_length]


def garden_path_record(changes, width, variant):
    best, distance = -1, 0
    for i in range(len(changes) - width + 1):
        score = abs(sum(changes[i:i + width]))
        if best < 0 or score < distance or (variant and score == distance):
            best, distance = i, score
    return best


def lake_kiosk_inventory(records, marker, variant):
    quantities, seen = {}, []
    for zone, name, delta in records:
        if zone != marker:
            continue
        if name not in quantities:
            quantities[name] = 0
            seen.append(name)
        quantities[name] += delta
    names = sorted(seen) if variant else seen
    return [[name, quantities[name]] for name in names if quantities[name] > 0]


def fern_album_index(albums, variant):
    by_label = {}
    for label, prior, newer in albums:
        if newer > prior:
            by_label[label] = by_label.get(label, 0) + newer - prior
    return [[name, by_label[name]] for name in sorted(by_label, reverse=variant)]


def choir_ticket_report(names, variant):
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    allowed = [name for name in counts if counts[name] >= 2]
    ordered = sorted(allowed, key=lambda name: (-counts[name], -len(name) if variant else len(name), name))
    return [[name, counts[name]] for name in ordered]


def chestnut_daily_listing(entries, variant):
    totals = {}
    ordering = []
    for name, day, quantity in entries:
        key = (name, day)
        if key not in totals:
            totals[key] = 0
            ordering.append(key)
        totals[key] += quantity
    if variant:
        ordering.reverse()
    return [[name, day, totals[(name, day)]] for name, day in ordering if totals[(name, day)] != 0]


# Each row has two equivalent descriptions of the invariant contract and two phrasings of each changed rule.
TASKS = (
    (gallery_receipt_spans, "limit",
     "Inspect each contiguous slice of exactly width entries in totals. Output its zero-based starting index when its largest minus smallest entry is at most width and its sum passes the stated rule. Preserve increasing indexes.",
     "Visit all overlapping windows of length width in totals in left-to-right order. A window qualifies when its value range is no larger than width and it meets the total test below. Return its starting position for each qualifying window.",
     "The sum must be strictly less than limit.", "The sum may equal limit but cannot exceed it.",
     "Reject a window whose sum is at or above limit.", "Reject a window only if its sum is above limit."),
    (station_notice_groups, "notices",
     "Each notice is [start, end, label] with start <= end. Return distinct labels of notices active at minute in input order of their first active occurrence, using the boundary rule below.",
     "Scan triples [start, end, label] in their given order. Whenever minute falls inside a notice, add the label the first time an active notice bears it. The left endpoint is always included.",
     "A notice is active from start up to but excluding end.", "A notice is active from start through end, including both endpoints.",
     "A notice starts being active at start and has already expired at end.", "A notice is active at every minute from start through end."),
    (pottery_order_changes, "orders",
     "Each order is [label, old, new]. Consider rows with positive old and new values. Return [label, new minus old] for the qualifying rows in original order.",
     "Read the labeled old and replacement quantities in order. Discard any with either quantity nonpositive. For all remaining rows that meet the change requirement, return a label and its signed change.",
     "Keep a row when the absolute change is greater than limit.", "Keep a row when the absolute change is at least limit.",
     "The magnitude must exceed limit, excluding exact equality.", "The magnitude may equal or exceed limit."),
    (stairs_ready_totals, "steps",
     "Start with a cumulative balance of zero. After each signed change in steps, return a [zero-based index, updated balance] pair if the change is positive and the updated balance qualifies under the rule below.",
     "Apply signed changes to a running total, initially zero. Among positive changes, collect their positions and new totals when they qualify. Return the pair list in input order.",
     "Qualify only when the new balance is strictly above floor.", "Qualify when the new balance is at least floor.",
     "Record an updated total above floor, excluding exact equality.", "Record an updated total at or above floor."),
    (banquet_table_choice, "tables",
     "Each [total, held] describes a table. Choose among tables with total minus held at least guests. Pick the qualifying table having the smallest number of available seats, return its zero-based index, and return -1 when no table qualifies.",
     "Compute empty seats for each table by subtracting its held seats from its total. Find a table that can seat all guests with as few empty seats as possible and return its position. Return -1 if none can seat the group.",
     "If several tables have that number of seats, choose the earliest.", "If several tables have that number of seats, choose the latest.",
     "Resolve equal availability in favor of the first table.", "Resolve equal availability in favor of the last table."),
    (library_shelf_peak, "shelves",
     "Each record is [record_month, label, signed_count]. Use only records for the requested month. For each label sum its signed counts. Return the label with maximum sum, or None if none occur.",
     "Filter the records to the supplied month first. Add all signed counts associated with each remaining shelf name. Return a name with the highest total. When no record remains return None.",
     "Break a total tie by the earliest first qualifying occurrence.", "Break a total tie by the latest first qualifying occurrence.",
     "When totals match, choose the tied label first encountered in that month.", "When totals match, choose the tied label whose first occurrence in that month came last."),
    (frosted_ticket_streak, "array",
     "Find a longest contiguous run of nonnegative entries in tickets. Return [zero-based starting index, number of entries]. Return [-1, 0] if there is no such run.",
     "Treat a negative entry as a separator. Among the maximal groups between separators, return the start and length of a largest nonempty group. If every entry is negative or the list is empty, return [-1, 0].",
     "If lengths tie choose the earliest start.", "If lengths tie choose the latest start.",
     "Prefer the first of the longest runs.", "Prefer the last of the longest runs."),
    (garden_path_record, "width",
     "Inspect every contiguous slice of exactly width signed changes. For each compute the absolute value of its sum. Return the zero-based starting index of a slice attaining the minimum. Return -1 if none exists.",
     "Find a full window of length width whose net signed change is closest to zero. Return the position where it begins or -1 if the input contains no full window.",
     "For equal minima use the earliest start.", "For equal minima use the latest start.",
     "Choose the leftmost window among equal distances from zero.", "Choose the rightmost window among equal distances from zero."),
    (lake_kiosk_inventory, "records",
     "Each [zone, name, signed_quantity] is an inventory record. Use only records whose zone equals marker. Sum each name's quantities. Return [name, total] for positive totals.",
     "Filter the inventory triples to the requested zone, combine quantities per product, and discard products whose combined total is nonpositive. Return name and total pairs.",
     "Order names by first occurrence in the retained records.", "Order names alphabetically.",
     "Preserve the order in which product names were first seen in the requested zone.", "List retained products alphabetically by name."),
    (fern_album_index, "albums",
     "Each entry is [label, earlier, later]. For each label add the positive increases later minus earlier across its entries. Return [label, total increase] for labels with any positive increase.",
     "For each record with a strictly positive gain, add that gain to the named group's total. Discard records with no gain. Return two-element lists containing the name and aggregate gain.",
     "Order output by label from A to Z.", "Order output by label from Z to A.",
     "Use ascending alphabetical name order.", "Use descending alphabetical name order."),
    (choir_ticket_report, "names",
     "Return [name, occurrence count] for each name occurring at least twice. Sort by decreasing count. When both counts and lengths tie, use ascending alphabetical order.",
     "Make a frequency report containing only labels seen two or more times, with the highest counts first. Use alphabetic order as the final tie criterion after comparing name lengths.",
     "Among equal counts prefer shorter names first.", "Among equal counts prefer longer names first.",
     "Use ascending name length as the secondary criterion.", "Use descending name length as the secondary criterion."),
    (chestnut_daily_listing, "entries",
     "Each record is [name, day, signed_quantity]. Sum quantities for each identical name and day. Discard zero totals. Return the remaining records as [name, day, total].",
     "Group the triples by their first two fields, add the signed quantities, and omit any total of zero. Output name, day and total for each retained group.",
     "List groups in the order of their first appearance.", "List groups in reverse order of their first appearance.",
     "The earliest first appearance comes first.", "The latest first appearance comes first."),
)


def arguments(kind, rand):
    labels = ("elm", "ash", "spruce", "oak", "fir", "birch")

    def seq(lo, hi, size):
        return [rand.randint(lo, hi) for _ in range(size)]

    size = rand.randint(0, 9)
    if kind == "limit":
        return seq(-2, 5, size), rand.randint(1, 4), rand.randint(-2, 10)
    if kind == "notices":
        minute = rand.randint(8, 29)
        starts = [minute + x for x in seq(-3, 2, size)]
        return [[s, s + rand.randint(0, 4), rand.choice(labels)] for s in starts], minute
    if kind == "orders":
        return [[rand.choice(labels), rand.randint(0, 10), rand.randint(0, 10)] for _ in range(size)], rand.randint(0, 6)
    if kind == "steps":
        return seq(-3, 5, size), rand.randint(-2, 9)
    if kind == "tables":
        held = seq(0, 5, size)
        return [[h + rand.randint(0, 7), h] for h in held], rand.randint(0, 7)
    if kind == "shelves":
        month = rand.randint(1, 12)
        return [[rand.choice((month, month + 1)), rand.choice(labels[:3]), rand.randint(-4, 4)]
                for _ in range(size)], month
    if kind == "array":
        return seq(-2, 5, size),
    if kind == "width":
        return seq(-2, 3, size), rand.randint(1, 5)
    if kind == "records":
        return [[rand.choice(("east", "west")), rand.choice(labels), rand.randint(-3, 5)]
                for _ in range(size)], rand.choice(("east", "west"))
    if kind == "albums":
        return [[rand.choice(labels), rand.randint(-2, 3), rand.randint(-2, 5)] for _ in range(size)],
    if kind == "names":
        return [rand.choice(labels) for _ in range(3 + size)],
    if kind == "entries":
        return [[rand.choice(labels), rand.randint(1, 5), rand.randint(-3, 4)] for _ in range(size)],
    raise ValueError("Could not generate an offline argument group")


def examples(fn, kind, rand, excluded):
    split, alike = [], []
    accepted = set(excluded)
    for _ in range(900):
        args = arguments(kind, rand)
        key = repr(args)
        if key in accepted:
            continue
        accepted.add(key)
        outcomes = (fn(*args, False), fn(*args, True))
        bucket = alike if outcomes[0] == outcomes[1] else split
        if len(bucket) < (4 if bucket is alike else 6):
            bucket.append((key, outcomes))
        if len(split) == 6 and len(alike) == 4:
            break
    if len(split) != 6 or len(alike) != 4:
        raise ValueError(f"Insufficient peer-discriminating fixtures for {fn.__name__}")
    return split + alike


def fixtures():
    output = []
    for i, (fn, kind, wording, other_wording, a, b, rewrite_a, rewrite_b) in enumerate(TASKS):
        previous = set()
        axis = ("boundary", "tie", "order")[i // 4]
        for style, text, rules in (("first", wording, (a, b)), ("rewrite", other_wording, (rewrite_a, rewrite_b))):
            rand = Random(f"ordinary-code-pair-2026122158/{fn.__name__}/{style}")
            assertions = examples(fn, kind, rand, previous)
            previous.update(args for args, _ in assertions)
            name = fn.__name__ if style == "first" else f"rev_{fn.__name__}"
            pair = f"semantic-code/{axis}/{fn.__name__}/{style}"
            params = list(signature(fn).parameters)[:-1]
            sig = f"def {name}({', '.join(params)}):"
            for v in (0, 1):
                ref = getsource(fn).replace(f"def {fn.__name__}({', '.join(params)}, variant):",
                                            sig + f"\n    variant = {bool(v)}", 1)
                tests = [f"assert {name}{args} == {values[v]!r}" for args, values in assertions]
                peer = [f"assert {name}{args} == {values[1-v]!r}" for args, values in assertions]
                if sum(x != y for x, y in zip(tests, peer, strict=True)) != 6:
                    raise ValueError("The exact paired assertions differ in the wrong number of cases")
                if any(not isinstance(literal_eval(args), tuple) for args, _ in assertions):
                    raise ValueError("Invalid function arguments")
                output.append({"id": f"{pair}/{v}", "peer": f"{pair}/{1-v}", "pair": pair, "axis": axis,
                               "style": style, "family": fn.__name__, "variant": v, "function": name,
                               "heading": sig, "question": f"{text} {rules[v]}", "reference": ref,
                               "tests": tests, "peer_tests": peer})
    return output

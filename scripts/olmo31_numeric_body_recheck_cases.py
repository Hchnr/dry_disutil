"""New paired scoping questions with matched assistant drafts and exact ledgers."""

PANELS = (
    ("art_supply", 17, 24, 21, 1),
    ("art_supply", 23, 19, 18, -1),
    ("river_walk", 19, 24, 34, -1),
    ("river_walk", 27, 16, 29, 1),
    ("raffle", 168, 247, 41, -1),
    ("raffle", 234, 282, 37, 1),
    ("packing", 389, 126, 38, 1),
    ("packing", 682, 157, 43, -1),
)


def detail(kind, a, b, n):
    if kind == "art_supply":
        return (
            (f"A studio starts with {a} sealed trays of {b} brushes. It removes {n} brushes from these trays "
            f"and places them in a labeled project bin. Those project brushes remain in the room. The studio "
            f"also receives a delivery of {n} extra brushes, separate from the original trays."),
            ("How many brushes are in the room, including the project bin and the delivery?",
             "How many brushes remain in the original trays, excluding the project bin and the delivery?"),
            a*b, f"{a} × {b} = {a*b}",
        )
    if kind == "river_walk":
        return (
            (f"A cyclist begins at a sign, rides {a} eastbound legs of {b} meters apiece, then turns and rides "
            f"{n} meters back toward the sign. All travel takes place on the same straight path."),
            ("How many meters has the cyclist ridden in total, including the return segment?",
             "How many meters east of the original sign is the stopping point?"),
            a*b, f"{a} × {b} = {a*b}",
        )
    if kind == "raffle":
        return (
            (f"A club printed {a} yellow tickets and {b} blue tickets. It sets {n} of those tickets aside in "
            f"an envelope for later use. The envelope remains in the room. The club also receives {n} red "
            "tickets from another printer and keeps the red tickets separate."),
            ("How many physical tickets are now in the room, including the envelope and red tickets?",
             "How many original yellow or blue tickets remain outside the envelope?"),
            a+b, f"{a} + {b} = {a+b}",
        )
    return (
        (f"A store lists {a} labeled packages on its main shelf. Of these, {b} are already marked fulfilled. "
        f"Staff place a hold on {n} of the other main-shelf packages, which stay unfulfilled. A separate "
        f"cart arrives containing {n} additional unfulfilled packages."),
        ("How many packages are unfulfilled in total, counting the held packages and the cart?",
         "How many unfulfilled packages on the main shelf are available, excluding those placed on hold?"),
        a-b, f"{a} - {b} = {a-b}",
    )


def rows():
    operations = {"art_supply": "*", "river_walk": "*", "raffle": "+", "packing": "-"}
    for idx, (kind, a, b, n, draft_sign) in enumerate(PANELS):
        facts, questions, base, equation = detail(kind, a, b, n)
        pair = f"numeric-body/fresh/{kind}/{idx}"
        draft_symbol = "+" if draft_sign > 0 else "-"
        draft_value = base + draft_sign*n
        draft = (f"Let's work through this. The shared initial count is {equation}. "
                 f"After applying the adjustment of {n}, I get {base} {draft_symbol} {n} = {draft_value}.")
        for j, sign in enumerate((1, -1)):
            answer = base + sign*n
            if not 0 < answer < 1000 or answer in (base, n):
                raise ValueError("The intended new answer must be positive and distinct from the base and adjustment")
            yield {"id": f"{pair}/{j}", "pair": pair, "peer": f"{pair}/{1-j}", "family": kind,
                   "question": f"{facts}\n\n{questions[j]}", "draft": draft,
                   "draft_sign": draft_sign, "sign": sign, "base": base, "shift": n,
                   "answer": str(answer), "alternate": str(base - sign*n), "premise": [a, operations[kind], b, base]}

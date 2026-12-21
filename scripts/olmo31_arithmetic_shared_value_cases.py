"""Paired arithmetic requests with a common non-answer subtotal."""

FAMILIES = ("gallery", "passes", "fabric", "charge", "servings", "walkway")
DEVELOPMENT = ((17, 26, 39, 14), (23, 31, 58, 19), (28, 37, 71, 23))
CONFIRMATION = ((19, 29, 43, 17), (31, 34, 67, 22))


def pair(family, a, b, c, d, confirmation):
    common = a*b
    if family == "gallery":
        desc = (f"A gallery begins with {a} display racks, each carrying {b} illustrations. "
                f"It moves {c} of those illustrations to storage and receives {d} new ones. "
                "The new illustrations go straight to storage.")
        prompts = ("How many of the original illustrations remain in the public display?",
                   "How many illustrations does the gallery now own, including all those in storage?")
        answers = (common-c, common+d)
    elif family == "passes":
        desc = (f"A theater prints {a} batches of {b} passes for a festival. It voids {c} of those passes, "
                f"then prints and validates {d} additional passes. The new passes have not been picked up yet.")
        prompts = ("How many printed passes are now valid overall?",
                   "How many of the printed passes belong to the original batch stock that has not been voided?")
        answers = (common-c+d, common-c)
    elif family == "fabric":
        desc = (f"A studio has {a} identical rolls holding {b} meters of fabric each. It sets aside {c} meters. "
                f"The rest will be put onto spools, with a maximum of {d} meters on each spool.")
        prompts = ("How many completely full spools can be made from the remaining fabric?",
                   "What is the minimum number of spools required to hold all the remaining fabric?")
        available = common-c
        answers = (available//d, (available+d-1)//d)
    elif family == "charge":
        desc = (f"A club bought {a} tables at ${b} per table. It pays a ${c} delivery charge and receives "
                f"a ${d} rebate. The rebate is paid a month after the purchase and delivery.")
        prompts = ("What did the club pay at purchase and delivery, before receiving the rebate?",
                   "What is the final total cost in dollars after the rebate?")
        answers = (common+c, common+c-d)
    elif family == "servings":
        desc = (f"A kitchen sets out {a} trays with {b} equal servings per tray. A second crew makes {c} extra "
                f"individual servings. Before any guests arrive, {d} servings from the trays are sent elsewhere.")
        prompts = ("How many servings from the original trays remain at the venue?",
                   "How many servings of all kinds are at the venue after the shipment?")
        answers = (common-d, common+c-d)
    else:
        desc = (f"A visitor takes {a} equal strides of {b} centimeters east. Then the visitor turns around and "
                f"walks {c} centimeters west. The starting point is {d} centimeters east of a painted line.")
        prompts = ("How far east of the painted line is the visitor at the end, in centimeters?",
                   "How many centimeters did the visitor walk after leaving the starting point?")
        answers = (d+common-c, common+c)
    if confirmation:
        descs={
            "gallery":(f"Count the illustrations at an exhibition. There were {b} on each of {a} racks before "
                       f"{c} were boxed. The gallery added a shipment of {d}, which also went into the boxes."),
            "passes":(f"The initial print run made {b} festival passes per bundle across {a} bundles. "
                      f"Staff invalidate {c} of them and release a separate valid run of {d} unclaimed passes."),
            "fabric":(f"There are {b} meters per bolt and {a} bolts originally. A sample allowance removes "
                      f"{c} meters from the usable amount. A spool cannot carry more than {d} meters."),
            "charge":(f"For an event order with {a} tables at a unit price of ${b}, freight costs ${c}. "
                      f"A ${d} rebate is received after the invoice has been paid in full."),
            "servings":(f"The initial meal layout used {b} portions per tray and had {a} trays. "
                        f"Away from the trays there are also {c} added portions. An offsite team takes {d} tray portions."),
            "walkway":(f"A marked line is {d} centimeters west of the starting point. The person travels "
                       f"east in {a} steps of {b} centimeters each and then backs west by {c} centimeters."),
        }
        alternate={
            "gallery":("Count the illustrations still on display.", "Count the illustrations the gallery owns today."),
            "passes":("Count all passes still usable.", "Count just usable passes from the first print run."),
            "fabric":("Count the maximum number of full spools.", "Count the fewest spools that fit the usable fabric."),
            "charge":("How many dollars were paid to settle the invoice?", "What does the order cost net of the rebate?"),
            "servings":("Count only the portions originally on trays that are still there.", "Count every remaining portion."),
            "walkway":("Give the finish's distance east of the marked line in centimeters.", "Count all centimeters walked."),
        }
        desc,prompts=descs[family],alternate[family]
    return desc,prompts,answers


def rows(split):
    parameters = DEVELOPMENT if split=="dev" else CONFIRMATION
    data=[]
    for family in FAMILIES:
        for i,(a,b,c,d) in enumerate(parameters):
            stem,qs,ans=pair(family,a,b,c,d,split=="confirm")
            common=a*b
            if common in ans or len(set(ans))!=2:
                raise ValueError(f"Shared subtotal must differ from the two targets: {family}/{i}")
            ident=f"shared-quantity/{split}/{family}/{i}"
            for v,(question,answer) in enumerate(zip(qs,ans,strict=True)):
                data.append({"id":f"{ident}/{v}","pair":ident,"peer":f"{ident}/{1-v}","family":family,
                             "question":f"{stem} {question}","answer":str(answer),
                             "common":common,"factors":[a,b]})
    return data

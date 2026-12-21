"""Fresh paired numerical targets that swap a gold and a semantic distractor."""

FAMILIES = ("badge", "posts", "walk", "ratings", "samples", "border")
DEV = ((26, 13, 8), (31, 19, 11), (38, 16, 12))
CONFIRM = ((29, 14, 9), (44, 21, 13))


def paired(family, params, context):
    a,b,c = params
    if family == "badge":
        intro = (f"At a community fair, {a} people chose a blue badge and {b} people chose a green badge. "
                 f"Exactly {c} of those people chose both colors.")
        requests = ("How many people chose at least one of these two colors?",
                    "How many people chose exactly one of these two colors?")
        numbers = (a+b-c, a+b-2*c)
    elif family == "posts":
        extent = a*c
        intro = (f"A straight path is {extent} meters long. Markers are placed every {c} meters, "
                 "with a marker at each end. Neighboring markers are the same distance apart.")
        requests = ("How many marker positions are there along the entire path?",
                    "How many gaps between neighboring markers are there along the entire path?")
        numbers = (a+1, a)
    elif family == "walk":
        outbound, returning = a*b, c*b
        intro = (f"A walker starts at a bench, walks {outbound} meters east, then turns and walks "
                 f"{returning} meters west. The walker stops there.")
        requests = ("How far is the final position from the bench in meters?",
                    "How many meters did the walker travel in total?")
        numbers = (outbound-returning, outbound+returning)
    elif family == "ratings":
        points = [a-2, a-1, a-1, a, a+1, a+2, a+7*c+1]
        shuffled = [points[i] for i in ((4,0,6,2,3,5,1), (2,1,3,6,0,5,4), (1,5,4,6,2,3,0))[context]]
        text_points = ", ".join(map(str,shuffled))
        intro = f"A club recorded seven scores in this order: {text_points}."
        requests = ("What is the median score?",
                    "What is the arithmetic mean of all seven scores?")
        numbers = (a, a+c)
    elif family == "samples":
        n = b
        intro = (f"An art show has {n} different tile samples. The display uses exactly two different samples, "
                 "and each chosen sample is used once.")
        requests = ("How many different sets of two samples can it use if their placement order does not matter?",
                    "How many different arrangements can it use if the left and right positions are distinct?")
        numbers = (n*(n-1)//2, n*(n-1))
    else:
        length, width = a, b
        intro = (f"A rectangular garden is {length} centimeters long and {width} centimeters wide. "
                 "Square paving tiles are one centimeter on each side.")
        requests = ("How many tiles cover the full rectangle when fitted in a grid, with no overlap?",
                    "How many tiles cover just the single layer of cells along the outer edge, including each corner once?")
        numbers = (length*width, length*width-(length-2)*(width-2))
    return intro, requests, numbers


def rows(split):
    out = []
    for family in FAMILIES:
        for context, p in enumerate(DEV if split == "dev" else CONFIRM):
            intro, requests, answers = paired(family,p,context)
            pair = f"arithmetic-candidate-state/{split}/{family}/{context}"
            for offset, (ask, answer) in enumerate(zip(requests,answers,strict=True)):
                out.append({"id":f"{pair}/{offset}","peer":f"{pair}/{1-offset}","pair":pair,
                            "family":family,"question":f"{intro} {ask}",
                            "answer":str(answer),"distractor":str(answers[1-offset])})
    return out

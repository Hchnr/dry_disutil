"""Ordinary two-quantity arithmetic with mirrored requested labels."""

DEV = ((19,24,37,13),(23,27,41,16))
CONFIRM = ((31,22,47,19),(26,33,53,21))
FAMILIES = ("tickets","seating","rolls","fruit","reading","shipping","fountain","baking")
STRUCTURES = {"tickets":"capacity_and_credit","seating":"capacity_and_credit",
              "rolls":"staged_debits","reading":"staged_debits","fruit":"two_products",
              "shipping":"rounding","fountain":"combined_products","baking":"quotient_and_remainder"}


def quantity(f,a,b,c,d):
    total=a*b
    if f=="tickets":
        setup=(f"A ticket desk issues {a} strips of {b} passes. It voids {c} of the original passes. "
               f"Later it issues {d} separate valid loose passes.")
        roles=("valid passes from the original strips","valid passes altogether including the loose passes")
        numbers=(total-c,total-c+d)
    elif f=="seating":
        setup=(f"A meeting hall has {a} rows of {b} seats. Staff close {c} of them, and "
               f"there are {d} separate movable chairs that can also be used.")
        roles=("fixed seats still open","all usable seats including the movable chairs")
        numbers=(total-c,total-c+d)
    elif f=="rolls":
        setup=(f"A store starts with {a} equal rolls, each {b} meters long. It sells {c} meters in the "
               f"morning and {d} more in the afternoon.")
        roles=("meters remaining after the morning sale","meters remaining after both sales")
        numbers=(total-c,total-c-d)
    elif f=="fruit":
        setup=(f"A vendor buys {a} baskets containing {b} oranges each. A separate donation contains "
               f"{c} baskets with {d} oranges each.")
        roles=("oranges from the purchased baskets","oranges from the separate donation")
        numbers=(total,c*d)
    elif f=="reading":
        setup=(f"A book group plans to read {a} equal chapters of {b} pages each. It skips an appendix of "
               f"{c} of those pages, and the members have already finished {d} of the pages they will read.")
        roles=("pages in the reading plan after skipping the appendix","pages the members still have to read")
        numbers=(total-c,total-c-d)
    elif f=="shipping":
        setup=(f"A shop has {a} cartons of {b} items each. It holds back {c} items. The rest go "
               f"into containers that can hold up to {d} items apiece.")
        roles=("number of completely full containers","minimum number of containers for all items being sent")
        count=total-c
        numbers=(count//d,(count+d-1)//d)
    elif f=="fountain":
        setup=(f"A fountain starts empty and receives {b} liters per minute for {a} minutes. "
               f"Then a slower supply runs at {d} liters per minute for another {c} minutes.")
        roles=("liters contributed by the slower supply","liters accumulated across both periods")
        numbers=(c*d,total+c*d)
    else:
        setup=(f"A bakery bakes {a} batches with {b} buns each. It sets {d} buns aside, "
               f"then packs the others into boxes with {c} buns per box.")
        roles=("number of completed boxes","number of unpacked buns when no more boxes can be filled")
        numbers=divmod(total-d,c)
    return setup,roles,numbers


def rows(split):
    output=[]
    parameters=DEV if split=="dev" else CONFIRM
    labels=("Amber","Blue") if split=="dev" else ("Lake","Hill")
    families=FAMILIES if split=="dev" else FAMILIES[:6]
    for f in families:
        for j,(a,b,c,d) in enumerate(parameters):
            # Keep the quotient pair distinct for the two shipping instances.
            if f=="shipping" and (a*b-c)%d==0:
                c+=1
            desc,meaning,answers=quantity(f,a,b,c,d)
            assigned=labels if (j+FAMILIES.index(f))%2==0 else labels[::-1]
            if answers[0]==answers[1] or any(n in (a,b,c,d) for n in answers):
                raise ValueError("The paired answers should be distinct and derived from the given facts")
            pair=f"target-binding/{split}/{f}/{j}"
            for i in range(2):
                site=(f"{desc}\nThe {assigned[0]} column means {meaning[0]}. "
                      f"The {assigned[1]} column means {meaning[1]}.")
                request=(f"Which integer should be reported for {assigned[i]}?"
                         if split=="dev" else f"The final report uses the {assigned[i]} column. Give only its value as the final answer.")
                output.append({"id":f"{pair}/{i}","pair":pair,"peer":f"{pair}/{1-i}","family":f,
                               "structure":STRUCTURES[f],
                               "question":f"{site}\n{request}","target":assigned[i],"opposite":assigned[1-i],
                               "answer":str(answers[i]),"other_value":str(answers[1-i]),
                               "descriptions":dict(zip(assigned,meaning,strict=True))})
    return output

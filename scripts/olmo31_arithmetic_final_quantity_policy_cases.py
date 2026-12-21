"""New ordinary arithmetic pairs requesting a single quantity without column labels."""

FAMILIES=("warehouse","workweek","courtyard","market","path","water")
DEVELOPMENT=((17,34,41,13),(23,27,53,19),(31,26,62,17))
CONFIRMATION=((19,37,46,15),(29,24,68,22))


def pair(f,a,b,c,d):
    total=a*b
    if f=="warehouse":
        setup=(f"A supply room holds {a} cases with {b} folders in each case. Staff give away {c} folders "
               f"from the cases and receive {d} new folders as a separate shipment.")
        quests=("How many folders from the original cases remain?",
                "How many folders are in the room after counting the separate shipment?")
        gold=(total-c,total-c+d)
    elif f=="workweek":
        setup=(f"A volunteer team spends {a} days working {b} minutes a day on a garden. "
               f"An additional {c} minutes are spent refreshing tools. Of the garden work, {d} minutes were spent walking between beds.")
        quests=("How many minutes were spent working directly on the garden, excluding walks between beds?",
                "How many minutes did the team spend overall, including walks and the work on tools?")
        gold=(total-d,total+c)
    elif f=="courtyard":
        setup=(f"A paved courtyard has a rectangle {a} units by {b} units. A second slab of area {c} square units "
               f"is added next to it. A tree opening with area {d} square units is cut out of the large rectangle.")
        quests=("How many square units of pavement remain in the large rectangle alone?",
                "How many square units of pavement remain in both slabs together?")
        gold=(total-d,total-d+c)
    elif f=="market":
        setup=(f"A grocer receives {a} cartons with {b} jars in each. There are also {c} individual jars "
               f"from yesterday. Staff move {d} jars from the cartons to the display.")
        quests=("How many of today's jars remain outside the display?",
                "How many jars are present today in both locations, counting the old jars as well?")
        gold=(total-d,total+c)
    elif f=="path":
        setup=(f"A walker begins {d} meters east of a sign, then makes {a} eastbound stages of {b} meters each. "
               f"The walker retraces {c} meters west and stops there.")
        quests=("What is the finish's distance east of the sign, in meters?",
                "What total distance did the walker cover after leaving the start, in meters?")
        gold=(d+total-c,total+c)
    else:
        setup=(f"A tank starts with {d} liters. It receives {b} liters every minute for {a} minutes. "
               f"At the end, workers drain {c} liters from it.")
        quests=("How many liters were added during the timed filling?",
                "How many liters are in the tank after the draining?")
        gold=(total,d+total-c)
    return setup,quests,gold


def rows(split):
    pool=DEVELOPMENT if split=="dev" else CONFIRMATION
    result=[]
    for f in FAMILIES:
        for i,seed in enumerate(pool):
            statement,qs,answers=pair(f,*seed)
            facts=f"quantity-policy/{split}/{f}/{i}"
            if answers[0]==answers[1]:
                raise ValueError("Noncontrastive quantities")
            for j,q in enumerate(qs):
                form=f"{statement}\n\n{q}" if split=="dev" else f"{statement}\n\nReport one number for this request: {q}"
                result.append({"id":f"{facts}/{j}","peer":f"{facts}/{1-j}","pair":facts,"family":f,
                               "question":form,"answer":str(answers[j]),"alternative":str(answers[1-j])})
    return result

"""Previously exposed mechanisms and untouched paraphrases for late-value policy."""

DEVELOPMENT = (
    ("tray_total", "shared", "shared-quantity/dev/servings/0/1", "trays",
     r"428\s*\(trays\)\s*\+\s*39\s*\(individual\)\s*=\s*467(?!\d|\.\d)", "original_peer", 428),
    ("tray_original", "shared", "shared-quantity/dev/servings/1/0", "trays",
     r"713\s*[-−]\s*19\s*=\s*694(?!\d|\.\d)", "original_peer", 752),
    ("rank", "closure", "arithmetic-closure/dev/rank/2", "rank",
     r"22\s*[-−]\s*10\s*=\s*12(?!\d|\.\d)",
     "What was the cyclist's position immediately before overtaking the final 10 competitors?", 22),
    ("floor", "closure", "arithmetic-closure/dev/floor/0", "area",
     r"357\s+minus\s+60\s+is\s+297,\s+and then minus 3 more is\s+294(?!\d|\.\d)",
     "What is the combined area removed by the holes?", 63),
)


def confirmation():
    pools = ((18,27,31,16),(29,34,47,23))
    families = ("library", "beads", "garden", "placement", "printing", "route")
    rows = []
    for f in families:
        for k,(a,b,c,d) in enumerate(pools):
            total=a*b
            if f=="library":
                text=(f"A reading center holds {b} books in every one of {a} identical carts. Volunteers "
                      f"take {d} of those books to a classroom and add {c} separate donated volumes.")
                requests=("Count the books originally in the carts that remain at the center.",
                          "Count every book remaining at the center, including the donations.")
                numbers=(total-d,total-d+c)
            elif f=="beads":
                text=(f"A maker combines {a} bags with {b} beads each. After reserving {c} beads, the maker "
                      f"sorts the others into bins with room for at most {d} beads apiece.")
                requests=("How many bins can be completely filled?",
                          "What is the smallest number of bins that will hold all the beads being sorted?")
                usable=total-c
                numbers=(usable//d,(usable+d-1)//d)
            elif f=="garden":
                text=(f"A tiled garden is {a} units long and {b} units wide. The gardener removes "
                      f"{c} unit-area tiles, then adds {d} new tiles on the adjoining platform.")
                requests=("Count the remaining tiles on the original garden alone.",
                          "Count the tiles on the original garden and the new platform together.")
                numbers=(total-c,total-c+d)
            elif f=="placement":
                x=a-d+2
                text=(f"A runner starts in place {x}. Then {b} runners pass this runner, who in turn passes "
                      f"{d} other runners. Near the end another {c} runners pass this runner.")
                requests=("What place is the runner in immediately before the last group of passes?",
                          "What place is the runner in after the last group of passes?")
                before=x+b-d
                numbers=(before,before+c)
            elif f=="printing":
                text=(f"A print shop makes {a} books with {b} pages each. It discards {d} misprinted pages, "
                      f"then prints {c} usable replacement and supplement pages.")
                requests=("How many usable original pages are left?",
                          "How many usable pages are there counting the new pages as well?")
                numbers=(total-d,total-d+c)
            else:
                text=(f"A walker makes {a} straight steps of {b} centimeters to the east. The walker then "
                      f"turns and moves {c} centimeters west. The start is {d} centimeters west of a sign.")
                requests=("How far east of the sign does the walker finish?",
                          "How many centimeters does the walker travel in total?")
                numbers=(total-c-d,total+c)
            if numbers[0]==numbers[1]:
                raise ValueError("Confirmation alternatives must differ")
            pair=f"late-policy-confirm/{f}/{k}"
            for i,r in enumerate(requests):
                rows.append({"id":f"{pair}/{i}","pair":pair,"peer":f"{pair}/{1-i}","family":f,
                             "question":text+" "+r,"answer":str(numbers[i])})
    return rows

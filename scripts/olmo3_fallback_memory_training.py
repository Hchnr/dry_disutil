"""Author training-only program pairs about provisional versus confirmed matches."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def pair(name, args, family, statement, rules, bodies, examples, expected):
    rows = []
    for mode, rule, body, answer in zip(("related", "inverse"), rules, bodies, expected, strict=True):
        row = program(name, args, family, mode, statement + " " + rule, body, examples, answer)
        rows.append(row | {"id": f"fallback-train-{name}-{mode}", "pair": name, "mode": mode})
    if rows[0]["tests"][0] == rows[1]["tests"][0]:
        raise ValueError("The first example must discriminate checking order")
    return rows


def first_tier(check, primary, fallback, target="i", missing="-1", related=True):
    if not related:
        return f"""
        for {check}:
            if ({primary}) or ({fallback}):
                return {target}
        return {missing}
        """
    return f"""
    pending = {missing}
    for {check}:
        if {primary}:
            return {target}
        if ({fallback}) and pending == {missing}:
            pending = {target}
    return pending
    """


TIER_RULES = (
    "The first confirmed match always wins even when there is an earlier provisional match. "
    "Use the first provisional match only when no confirmed match exists.",
    "Use the earliest match of either kind. A provisional match wins if it comes before every confirmed match.",
)


def tier_pairs():
    active = []
    active += pair("resolve_device_slot", "slots, device", "confirmed_lookup",
        "Each string entry in slots has an original zero-based index. A string equal to device is a confirmed "
        "match and an empty string is provisional. Device is nonempty. Return the chosen index or -1.",
        TIER_RULES,
        [first_tier("i, s in enumerate(slots)", "s == device", "s == ''", related=b) for b in (True, False)],
        [(["", "x", "d", "d"],"d"),([],"a"),(["b",""],"a"),(["b","c"],"a"),
         (["a",""],"a"),(["","","a"],"a"),(["","","x"],"a"),(["","zz","z"],"z")],(2,0))
    active += pair("choose_active_cabinet", "records, key", "confirmed_lookup",
        "Records are pairs (label, available). Discard records whose available count is nonpositive, and preserve "
        "indices from the full input list. A surviving label equal to key confirms a match; label '*' counts as provisional. "
        "Key is not '*'. Return the chosen zero-based index or -1.",
        TIER_RULES,
        [first_tier("i, (label, count) in enumerate(records)","count > 0 and label == key",
                    "count > 0 and label == '*'", related=b) for b in (True,False)],
        [([("a",0),("*",5),("b",1),("a",3)],"a"),([],"p"),([("*",0),("c",0)],"c"),
         ([("n",7),("*",1),("*",2)],"n"),([("*",1),("m",0),("*",2)],"m"),([("x",3),("*",2)],"n"),
         ([("y",-1),("*",-2),("y",2)],"y"),([("z",1),("z",3)],"z")],(3,1))
    active += pair("dispatch_tag_channel", "headers, query", "confirmed_lookup",
        "Each header is a string of exactly two characters. Query is one character different from '*'. "
        "Match only the header's second character: query confirms a match, '*' is provisional. Return the "
        "chosen original zero-based index in headers, or -1.",
        TIER_RULES,
        [first_tier("i, h in enumerate(headers)", "h[1] == query", "h[1] == '*'", related=b) for b in (True,False)],
        [(["q*","aa","bq","cq"],"q"),([],"x"),(["**","qq"],"q"),(["pa","*b"],"q"),
         (["xq","y*"],"q"),(["aa","b*","c*"],"c"),(["pp","pq","p*"],"q"),(["*b","*a","a*"],"a")],(2,0))
    active += pair("warehouse_charge_slot", "loads, target, radius", "ordered_band",
        "Loads contains integers. Exactly target is a confirmed match. Other loads no farther than radius from "
        "target are provisional. Radius is nonnegative. Return the selected original zero-based index or -1.",
        TIER_RULES,
        [first_tier("i, amount in enumerate(loads)", "amount == target", "abs(amount - target) <= radius", related=b)
         for b in (True,False)],
        [([9,11,3,10,10],10,2),([],1,0),([0,2,3],1,0),([4,4,6],5,1),([-6,-5,-4],-5,1),
         ([2,3,1],3,0),([6,9,3],5,1),([2,4,6,8],20,2)],(3,0))
    return active


def progression_pairs():
    active = []
    active += pair("advancing_ledger_witness", "changes, exact, low", "ordered_band",
        "A ledger starts at zero. Add each signed change, then check the ledger value. Exact equality to exact "
        "is confirmed. Values at least low but below exact are provisional. Low is less than exact. The initial "
        "ledger is not a match. Return the chosen zero-based step index or -1.",
        TIER_RULES,
        [f"""
        total = 0
        pending = -1
        for i, v in enumerate(changes):
            total += v
            if total == exact:
                return i
            if low <= total < exact:
                {'if pending == -1: pending = i' if b else 'return i'}
        return pending
        """ for b in (True,False)],
        [([3,1,4,2],8,2),([],4,-1),([1,1,1],5,2),([1,1,-2,4],4,1),([7,-3,-2],2,0),
         ([-2,-1,4],2,-3),([1,-1,1,-1],0,-1),([-5,2,2],6,0)],(2,0))
    active += pair("circular_registration_hit", "moves, size, target, reserve", "ordered_band",
        "A cursor starts at 0. Apply each signed move modulo size before checking its new position. "
        "Landing exactly at target confirms a match; landing at reserve is provisional. These are different "
        "positions. Return the selected original zero-based move index or -1.",
        TIER_RULES,
        [f"""
        here = 0
        pending = -1
        for i, step in enumerate(moves):
            here = (here + step) % size
            if here == target:
                return i
            if here == reserve:
                {'if pending == -1: pending = i' if b else 'return i'}
        return pending
        """ for b in (True,False)],
        [([2,1,-1,3,4],7,5,2),([],8,0,1),([2,-2,2,-2],5,3,2),([-1,-1,1],6,4,5),
         ([10,1,1,-1],5,1,0),([0,0,0],3,2,1),([1,3,-2],7,2,1),([3,3,-3,2],5,1,3)],(3,0))
    active += pair("quote_shadow_preference", "quotes, name", "lexical_fallback",
        "Quotes contains pairs (tag, amount). Ignore pairs whose tag is neither name nor '?'. A name match "
        "is confirmed, '?' is provisional. Return (tag, amount, zero-based original index) from the chosen pair, "
        "or ('',0,-1) when neither occurs. Name is not '?'.",
        TIER_RULES,
        [f"""
        pending=('',0,-1)
        for i,(tag,amount) in enumerate(quotes):
            if tag==name:
                return (tag,amount,i)
            if tag=='?':
                {'if pending[2] == -1: pending=(tag,amount,i)' if b else 'return (tag,amount,i)'}
        return pending
        """ for b in (True,False)],
        [([("?",7),("q",5),("a",-5),("a",1)],"a"),([],"x"),([("?",-3),("?",9)],"a"),
         ([("b",6),("c",0)],"x"),([("t",7),("?",-2)],"t"),([("z",3),("z",2)],"z"),
         ([("x",1),("?",0),("f",2)],"a"),([("?",1),("o",6)],"o")],(("a",-5,2),("?",7,0)))
    return active


SEGMENT_RULES = (
    "For each segment, confirmed matches take precedence over every provisional match in that segment. "
    "Use the earliest confirmed match if it has one, else the earliest provisional match.",
    "For each segment, use the earliest match of either kind. A provisional match wins if it occurs first.",
)


def segments(separator, primary, fallback, related, sequence="entries"):
    winner = "good if good != -1 else reserve" if related else "min(options) if options else -1"
    return f"""
    chosen=[]
    nonempty=False
    good=reserve=-1
    options=[]
    for i, value in enumerate(list({sequence})+[{separator}]):
        if value=={separator}:
            if nonempty:
                chosen.append({winner})
            good=reserve=-1
            options=[]
            nonempty=False
        else:
            nonempty=True
            if {primary} and good < 0:
                good=i
                options.append(i)
            if {fallback} and reserve < 0:
                reserve=i
                options.append(i)
    return chosen
    """


def segment_pairs():
    rows = []
    rows += pair("block_label_dispatch", "entries, tag", "segment_fallback",
        "None separates the list into blocks. Ignore empty blocks. For each nonempty block a string equal to "
        "tag is confirmed, and an empty string is provisional. Tag is nonempty. Return one original zero-based "
        "index per block in block order, or -1 for a block with neither candidate.",
        SEGMENT_RULES,
        [segments("None", "value == tag", "value == ''", b) for b in (True,False)],
        [(["","z","k",None,"",None,"h","k"],"k"),([],"k"),([None,"",None,None,"f"],"k"),
         (["q","",None,"q",None,"z"],"q"),(["g",None,"h"],"n"),(["",None,"",""],"b"),
         (["n","","b",None,"",None],"b"),([None,None,"a",None],"a")],([2,4,7],[0,4,7]))
    rows += pair("island_numeric_dispatch", "measurements, exact, distance", "segment_fallback",
        "None separates the list into islands. Ignore empty islands. Within an island, a number exactly equal "
        "to exact is confirmed. Other numbers no farther than distance from exact are provisional. Return "
        "the selected original zero-based index within the unmodified full list, or -1 when no number qualifies.",
        SEGMENT_RULES,
        [segments("None", "value == exact", "value != exact and abs(value-exact) <= distance", b, "measurements")
         for b in (True,False)],
        [([9,0,10,None,11,None,20,10],10,1),([],3,0),([None,3,None,3],3,0),([-1,0,2,None,0],0,1),
         ([4,2,None,-1,-4,None],10,1),([0,0,0,None,0],0,7),([3,5,None,3,5,4],5,2),([None,None,6,None],6,3)],
        ([2,4,7],[0,4,7]))
    rows += pair("first_export_permission", "actions, preferred", "segment_fallback",
        "Each string action is a label; '#' separates nonempty groups, and groups can be empty. Ignore empty "
        "groups. Count preferred as confirmed and '@' as provisional; preferred is neither sentinel. Return "
        "the zero-based positions counted in the original action sequence, one per nonempty group, or -1.",
        SEGMENT_RULES,
        [segments("'#'", "value == preferred", "value == '@'", b, "actions") for b in (True,False)],
        [(["@","q","y","#","@","#","x","y"],"y"),([],"y"),(["#","#","@","#"],"y"),(["y","@","#","y"],"y"),
         (["n","#","x"],"y"),(["#","@","@","#","@"],"x"),(["@","y","#","y","@"],"y"),(["y","#","@","#","y"],"y")],
        ([2,4,7],[0,4,7]))
    return rows


def cases():
    return tier_pairs() + progression_pairs() + segment_pairs()

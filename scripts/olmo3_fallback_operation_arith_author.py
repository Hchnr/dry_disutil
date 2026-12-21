"""Prospective paired specifications that reverse a small stateful operation."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def fixture(name,args,family,mode,question,inverse_question,body,inverse_body,examples,expected,inverse_expected):
    def one(spec,implementation,outcomes):
        item = program(name,args,family,mode,spec,implementation,examples,outcomes[0])
        expected_tests = [f"assert {name}({', '.join(map(repr, row))}) == {value!r}"
                          for row,value in zip(examples,outcomes,strict=True)]
        if item["tests"]!=expected_tests:
            raise ValueError(f"Independent manual outcomes disagree for {name}")
        return item
    ordinary=one(question,body,expected)
    inverse=one(inverse_question,inverse_body,inverse_expected)
    kept=("question","oracle","tests")
    return ordinary | {"id":f"fallback-operation-arith-{name}","mode":mode,
                       "inverse":{field:inverse[field] for field in kept}}


def prospective():
    return [
        fixture("inspection_balance","events, account","market-inspection-window","recovery",
                "Each event is (kind, account_name, value). Ignore other accounts and unknown kinds. The "
                "balance starts at zero. Set replaces it with value; add increments it. Return the balance "
                "at the first inspect event for account, ignoring its value and all later events. Return "
                "None when there is no inspect event for the requested account.",
                "Each event is (kind, account_name, value). Ignore other accounts and unknown kinds. The "
                "balance starts at zero. Set replaces it with value; add increments it. Remember the "
                "balance at every inspect event for account, ignoring the event's value, and continue. "
                "Return the balance recorded at the last inspection, or None if there was no inspection.",
                """
                balance = 0
                for kind, key, value in events:
                    if key != account:
                        continue
                    if kind == 'set':
                        balance = value
                    elif kind == 'add':
                        balance += value
                    elif kind == 'inspect':
                        return balance
                return None
                """,
                """
                balance = 0
                snapshot = None
                for kind, key, value in events:
                    if key != account:
                        continue
                    if kind == 'set':
                        balance = value
                    elif kind == 'add':
                        balance += value
                    elif kind == 'inspect':
                        snapshot = balance
                return snapshot
                """,
                [([("add","a",4),("inspect","a",0),("add","a",3),("inspect","a",0)],"a"),
                 ([("inspect","a",9),("set","a",5),("inspect","a",0),("add","a",4)],"a"),
                 ([("set","b",17),("inspect","b",2),("add","a",3),("inspect","a",0)],"a"),
                 ([("add","a",6),("inspect","b",0)],"a"),
                 ([],"a"),
                 ([("set","a",8),("inspect","a",0),("set","a",-3),("inspect","a",5)],"a"),
                 ([("add","a",9),("inspect","a",0),("noise","a",22)],"a"),
                 ([("inspect","a",0),("add","a",-2),("inspect","a",0),("add","a",2),("inspect","a",0)],"a")],
                [4,0,3,None,None,8,9,0],[7,5,3,None,None,-3,9,0]),
        fixture("tray_tiles","tiles, limit","kiln-load-selection","state",
                "Given positive tile weights and a nonnegative tray capacity, read tiles in input order. "
                "Store each tile that fits in the remaining capacity. When a tile does not fit, stop "
                "immediately with the list already stored. Return that list of weights.",
                "Given positive tile weights and a nonnegative tray capacity, read tiles in input order. "
                "Store each tile that fits in the remaining capacity. When a tile does not fit, skip it "
                "and try the next one. Return the weights stored in their original order.",
                """
                accepted = []
                remaining = limit
                for tile in tiles:
                    if tile > remaining:
                        return accepted
                    accepted.append(tile)
                    remaining -= tile
                return accepted
                """,
                """
                accepted = []
                remaining = limit
                for tile in tiles:
                    if tile <= remaining:
                        accepted.append(tile)
                        remaining -= tile
                return accepted
                """,
                [([2,8,1,2],5),([4,2,1],3),([1,2,6,3],6),([1,2,3],6),
                 ([],0),([9,1],0),([2,3,8,1,1],6),([5],8)],
                [[2],[],[1,2],[1,2,3],[],[],[2,3],[5]],
                [[2,1,2],[2,1],[1,2,3],[1,2,3],[],[],[2,3,1],[5]]),
        fixture("catalog_edition","actions, title","catalog-edition-replacement","related",
                "Each action is (kind, book_title, edition). Ignore other book titles and unknown kinds. "
                "A book begins unlisted. Store the edition of a 'shelve' action only when the book is "
                "currently unlisted. A second shelve action leaves the listed edition in place. A "
                "'discard' action unlists the book, regardless of its edition field. Return the listed "
                "edition after all actions, or None if unlisted. Editions are integers.",
                "Each action is (kind, book_title, edition). Ignore other book titles and unknown kinds. "
                "A book begins unlisted. Store the edition of every 'shelve' action, replacing a currently "
                "listed edition if there is one. A 'discard' action unlists the book, regardless of its "
                "edition field. Return the listed edition after all actions, or None if unlisted. Editions "
                "are integers.",
                """
                current = None
                for kind, book, edition in actions:
                    if book != title:
                        continue
                    if kind == 'discard':
                        current = None
                    elif kind == 'shelve' and current is None:
                        current = edition
                return current
                """,
                """
                current = None
                for kind, book, edition in actions:
                    if book != title:
                        continue
                    if kind == 'discard':
                        current = None
                    elif kind == 'shelve':
                        current = edition
                return current
                """,
                [([("shelve","A",2),("shelve","A",4)],"A"),
                 ([("shelve","A",0),("shelve","B",4),("shelve","A",6)],"A"),
                 ([("shelve","A",5),("discard","A",5),("shelve","A",7),("shelve","A",3)],"A"),
                 ([("shelve","B",5),("discard","A",7)],"A"),
                 ([("shelve","A",3),("discard","B",8),("noise","A",1)],"A"),
                 ([("shelve","A",1),("shelve","A",5),("discard","A",0)],"A"),
                 ([("discard","B",1),("shelve","B",9),("shelve","B",2)],"B"),
                 ([],"A")],
                [2,0,7,None,3,None,9,None],[4,6,3,None,3,None,2,None]),
        fixture("front_clamp","values, stop","counter-prefix-filter","neutral",
                "Read the nonnegative integer values in order. Collect all values before the first occurrence "
                "of stop, excluding the occurrence of stop itself and everything later. Return the collected "
                "list. If stop never appears, return a list containing all values.",
                "Read the nonnegative integer values in order. Whenever stop occurs, ignore that value and "
                "continue reading. Return the list of all other values in their original order.",
                """
                result = []
                for value in values:
                    if value == stop:
                        return result
                    result.append(value)
                return result
                """,
                """
                result = []
                for value in values:
                    if value != stop:
                        result.append(value)
                return result
                """,
                [([1,3,2,3,4],3),([0,2,0,1],0),([8,0],4),([],0),([5,5],5),([1,2,9],9),
                 ([2,9,9,3,9,0],9),([0,0,0,4,1],0)],
                [[1],[],[8,0],[],[],[1,2],[2],[]],
                [[1,2,4],[2,1],[8,0],[],[],[1,2],[2,3,0],[4,1]]),
    ]

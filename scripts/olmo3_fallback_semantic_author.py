"""Independent prospective fixtures for priority and state retention."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def case(mode,name,args,family,question,body,examples,expected):
    item = program(name,args,family,mode,question,body,examples,expected[0])
    assertions = [f"assert {name}({', '.join(map(repr, args_))}) == {output!r}"
                  for args_,output in zip(examples,expected,strict=True)]
    if item["tests"] != assertions:
        raise ValueError(f"Fixture does not match its independently enumerated outcomes: {name}")
    return {**item,"id":f"fallback-semantic-author-{name}","mode":mode}


def prospective():
    return [
        case("recovery","pick_kiln_slot","slots, clay","ceramic-slot-selection",
             "Each kiln slot is (name, clay_type, temperature, access). A slot can be used only when its clay "
             "type exactly equals clay and its temperature is positive. An eligible 'open' slot always outranks "
             "an eligible 'shared' slot, even if the shared slot was listed earlier. Within the same access "
             "class choose the first listed slot. Ignore other access values. Return its name, or None.",
             """
             first_shared = None
             for name, material, temperature, access in slots:
                 if material != clay or temperature <= 0:
                     continue
                 if access == 'open':
                     return name
                 if access == 'shared' and first_shared is None:
                     first_shared = name
             return first_shared
             """,
             [([("A","red",600,"shared"),("B","red",500,"open")],"red"),
              ([("A","red",0,"open"),("B","red",400,"shared")],"red"),
              ([("A","blue",600,"open"),("B","red",400,"shared")],"red"),
              ([("A","red",600,"shared"),("B","red",400,"shared")],"red"),
              ([("A","red",600,"closed"),("B","red",400,"repair")],"red"),
              ([],"red"),
              ([("A","red",-2,"shared"),("B","red",2,"open"),("C","red",4,"open")],"red"),
              ([("A","red",500,"shared"),("B","blue",400,"shared"),("C","blue",500,"open")],"blue")],
             ["B","B","B","A",None,None,"B","C"]),
        case("state","doorbell_ledger","events","doorbell-permission-ledger",
             "Each event is (kind, visitor, count). Initially all visitors are barred and all counters are "
             "zero. 'permit' allows the visitor, 'block' bars the visitor, 'tap' adds count only for an "
             "allowed visitor, 'wipe' sets that visitor's count to zero without changing permission, and "
             "'read' appends the visitor's current count to the result list even if barred. The count field "
             "is ignored except for 'tap'. Unknown events have no effect. Return the list of read results.",
             """
             permitted = set()
             tallies = {}
             result = []
             for kind, visitor, count in events:
                 if kind == 'permit':
                     permitted.add(visitor)
                 elif kind == 'block':
                     permitted.discard(visitor)
                 elif kind == 'tap' and visitor in permitted:
                     tallies[visitor] = tallies.get(visitor, 0) + count
                 elif kind == 'wipe':
                     tallies[visitor] = 0
                 elif kind == 'read':
                     result.append(tallies.get(visitor, 0))
             return result
             """,
             [([("tap","a",4),("read","a",0)],),
              ([("permit","a",0),("tap","a",3),("block","a",0),("tap","a",4),("read","a",0)],),
              ([("permit","a",0),("tap","a",3),("wipe","a",0),("tap","a",2),("read","a",0)],),
              ([("permit","a",0),("tap","a",3),("block","a",0),("wipe","a",0),("tap","a",2),("read","a",0)],),
              ([("permit","a",0),("tap","a",2),("tap","b",20),("read","b",0),("read","a",0)],),
              ([("block","a",0),("permit","a",0),("tap","a",1),("read","a",0),("read","a",0)],),
              ([("permit","a",0),("tap","a",4),("noop","a",8),("read","a",0)],),
              ([],)],
             [[0],[3],[2],[0],[0,2],[1,1],[4],[]]),
        case("related","parcel_quota","stock, requests","parcel-reserve-ledger",
             "Given a dict of stock counts by zone and a list of requests (primary_zone, reserve_zone, amount), "
             "process requests in order. Each amount is positive. If the primary zone can supply the full "
             "amount, take it there. Otherwise take the full amount from the reserve zone if feasible. Missing "
             "zones have no stock. Do not split a request or change either stock if it cannot be filled. "
             "Subtract each successful amount from the chosen zone before considering the next request. "
             "Return the chosen zone or None for each request, without modifying the input stock dict.",
             """
             remaining = dict(stock)
             result = []
             for primary, reserve, amount in requests:
                 selected = None
                 if remaining.get(primary, 0) >= amount:
                     selected = primary
                 elif remaining.get(reserve, 0) >= amount:
                     selected = reserve
                 if selected is not None:
                     remaining[selected] -= amount
                 result.append(selected)
             return result
             """,
             [({"a":4,"b":5},[("a","b",3),("a","b",2)]),
              ({"a":4,"b":2},[("a","b",5),("a","b",4)]),
              ({"a":1,"b":2},[("a","b",3),("a","b",2),("a","b",1)]),
              ({"a":3},[("missing","a",3),("a","a",1)]),
              ({"a":5,"b":5},[("b","a",2),("a","b",4),("a","b",3),("a","b",2)]),
              ({},[("a","a",1)]),
              ({"a":5},[]),
              ({"q":5,"m":8},[("q","m",5),("m","q",7),("q","m",1)])],
             [["a","b"],[None,"a"],[None,"b","a"],["a",None],["b","a","b",None],
              [None],[],["q","m","m"]]),
        case("neutral","edge_totals","grid","integer-mosaic-edges",
             "The grid is rectangular and contains integers. Return a tuple with the sum of the first row, "
             "the last row, the first column, and the last column, in that order. In a one-row or one-column "
             "grid the corresponding two sums are equal. Return (0, 0, 0, 0) if there are no cells.",
             """
             if not grid or not grid[0]:
                 return (0, 0, 0, 0)
             return (sum(grid[0]), sum(grid[-1]), sum(row[0] for row in grid), sum(row[-1] for row in grid))
             """,
             [([[1,2],[3,4]],),([[]],),([],),([[5]],),([[3,-1,2]],),([[3],[-4],[2]],),
              ([[5,3,-9],[-2,6,4]],),([[1,7,2],[0,-9,1],[8,2,-5]],)],
             [(3,7,4,6),(0,0,0,0),(0,0,0,0),(5,5,5,5),(4,4,3,2),(3,2,1,1),
              (-1,8,3,-5),(10,5,9,-2)]),
    ]

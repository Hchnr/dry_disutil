"""Previously unused algorithmic functions with reference implementations and examples."""


def fixtures():
    return (
        ("runs", "bounded_repeat_positions", "values, allowance",
         ("Return the indices where the consecutive run of the current value has length greater than allowance. "
         "Assume allowance is at least one. Use zero-based indices in increasing order."),
         """    result = []
    length = 0
    for i, value in enumerate(values):
        length = length + 1 if i and value == values[i - 1] else 1
        if length > allowance:
            result.append(i)
    return result
""",
         [(([3,3,3,1,1,1,1],2),[2,5,6]), (([],1),[]), (([1,1,1],1),[1,2]),
          (([1,2,1],1),[]), (([1,1,2,2],2),[]), (([0,0,1,1],1),[1,3])]),
        ("interval", "trailing_covered_width", "intervals, beginning",
         ("For each pair (left, right) with left at most right, view it as a half-open interval. "
         "Return the sum of the lengths of the portions at or after beginning. Count overlaps separately."),
         """    return sum(max(0, right - max(left, beginning)) for left, right in intervals)
""",
         [(([(0,5),(2,8),(8,9)],3),8), (([],3),0), (([(-4,-1),(0,2)],-2),3),
          (([(2,2),(0,3)],3),0), (([(1,4),(1,4)],1),6), (([(9,12)],4),3)]),
        ("records", "total_after_label_reset", "records",
         ("Read pairs (label, amount) in order. A numeric amount increments that label's total; None sets its "
         "total to zero. A newly seen label starts at zero. Return all labels and their final totals in a dictionary."),
         """    totals = {}
    for label, amount in records:
        totals[label] = 0 if amount is None else totals.get(label, 0) + amount
    return totals
""",
         [(([],),{}), (([("a",5),("b",1),("a",None),("a",2)],),{"a":2,"b":1}),
          (([("a",None)],),{"a":0}), (([("a",-1),("a",-1)],),{"a":-2}),
          (([("x",0),("y",None)],),{"x":0,"y":0}), (([("",3),("",None),("",-1)],),{"":-1})]),
        ("sequence", "odd_layer_totals", "rows",
         ("Return one sum for each row of integers, using only entries at odd zero-based positions within that row. "
         "Keep the row order and return zero for a row with no odd-position entries."),
         """    return [sum(row[1::2]) for row in rows]
""",
         [(([[9,1,8,2],[7],[],[6,-1]],),[3,0,0,-1]), (([],),[]), (([[0,0]],),[0]),
          (([[-1,-2,-3,-4]],),[-6]), (([[1,3,5,7,9]],),[10]), (([[],[]],),[0,0])]),
        ("text", "after_last_separator", "text, separator",
         ("The separator is a single character. Return the substring after its last occurrence, or the original "
         "text if the character does not occur."),
         """    return text.rsplit(separator, 1)[-1]
""",
         [(("a:b:c",":"),"c"), (("a:",":"),""), (("abc",":"),"abc"), (("",":"),""),
          (("::a",":"),"a"), (("  a b"," "),"b")]),
        ("scan", "first_balanced_prefix", "values",
         ("Return the length of the earliest nonempty prefix of integers with sum zero. Return None if no such "
         "prefix exists. The empty prefix is never counted."),
         """    total = 0
    for i, value in enumerate(values, 1):
        total += value
        if total == 0:
            return i
    return None
""",
         [(([3,-3,4,-4],),2), (([],),None), (([0,3,-3],),1), (([1,0,2],),None),
          (([-2,1,1],),3), (([1,-3,3,-1],),4)]),
        ("grid", "diagonal_edge_steps", "board",
         ("Given a rectangular grid of integers, for every cell that has a down-right neighbor count one step "
         "if that neighbor is strictly larger. The grid can be empty or have zero columns."),
         """    return sum(b > a for upper, lower in zip(board, board[1:])
               for a, b in zip(upper, lower[1:]))
""",
         [(([[1,2,3],[4,5,6],[7,8,9]],),4), (([],),0), (([[],[]],),0),
          (([[5,7],[7,5]],),0), (([[1],[2],[3]],),0), (([[4,1,2],[0,0,8]],),1)]),
        ("group", "first_group_over_limit", "pairs, limit",
         ("Process (label, increment) pairs in order, with each label's starting total zero. Return the label "
         "whose updated total first exceeds limit, or None if no update does. Increments may be negative."),
         """    counts = {}
    for label, inc in pairs:
        counts[label] = counts.get(label, 0) + inc
        if counts[label] > limit:
            return label
    return None
""",
         [(([("a",2),("b",3),("a",2)],3),"a"), (([],0),None), (([("a",-5),("a",6)],0),"a"),
          (([("x",3),("y",3)],3),None), (([("",1)],0),""), (([("b",2),("a",9)],1),"b")]),
        ("ordering", "ordered_unique_remainder", "values, remove",
         "Return the distinct integers in values that are absent from remove, in order of first occurrence.",
         """    seen = set(remove)
    output = []
    for value in values:
        if value not in seen:
            output.append(value)
            seen.add(value)
    return output
""",
         [(([4,4,2,7,2,3],[2,3]),[4,7]), (([],[1]),[]), (([0,2,0,-1],[]),[0,2,-1]),
          (([1,1],[1]),[]), (([7,3],[5,5]),[7,3]), (([-4,-3,-4],[-3]),[-4])]),
        ("number", "unfilled_packet_space", "count, packet",
         ("Pack count items into as few packets as possible, each of positive capacity packet. "
         "Return the number of unused spaces among the packets used. Zero items use zero packets."),
         """    return (-count) % packet
""",
         [((10,4),2), ((0,4),0), ((4,4),0), ((1,4),3), ((9,1),0), ((15,8),1)]),
        ("table", "collect_column_minima", "rows",
         ("Rows are lists of integers and can have different lengths. Return the minimum of each column that "
         "exists anywhere, in index order. Ignore absent entries."),
         """    return [min(row[i] for row in rows if i < len(row))
            for i in range(max(map(len, rows), default=0))]
""",
         [(([[9,1],[3],[],[5,6,7]],),[3,1,7]), (([],),[]), (([[],[]],),[]),
          (([[-4],[-9,1]],),[-9,1]), (([[3,3]],),[3,3]), (([[0,1],[0,-3]],),[0,-3])]),
        ("tokens", "outermost_word_span", "words, target",
         ("Return the number of items from the first to the last occurrence of target, inclusive. "
         "If target does not occur, return zero."),
         """    positions = [i for i, word in enumerate(words) if word == target]
    return positions[-1] - positions[0] + 1 if positions else 0
""",
         [((["a","x","b","x","c"],"x"),3), (([],"x"),0), ((["x"],"x"),1),
          ((["","y","y",""],""),4), ((["a","b"],"x"),0), ((["x","x","x"],"x"),3)]),
        ("iteration", "second_pass_larger_neighbors", "values",
         ("Return each integer whose two immediate neighbors are both strictly smaller. Endpoints never "
         "qualify. Keep the order and retain duplicates when they qualify at different positions."),
         """    return [b for a, b, c in zip(values, values[1:], values[2:]) if a < b and c < b]
""",
         [(([1,4,2,4,1],),[4,4]), (([],),[]), (([1,7],),[]), (([0,3,3,0],),[]),
          (([-4,-2,-3,1],),[-2]), (([9,0,1,0,2],),[1])]),
        ("mapping", "coalesce_adjacent_amounts", "pairs",
         ("Merge consecutive pairs with the same label into one pair containing the label and the sum of "
         "their amounts. A label that recurs after a different label starts a new pair."),
         """    result = []
    for label, amount in pairs:
        if result and result[-1][0] == label:
            result[-1] = (label, result[-1][1] + amount)
        else:
            result.append((label, amount))
    return result
""",
         [(([("x",4),("x",-3),("y",0),("x",1)],),[("x",1),("y",0),("x",1)]), (([],),[]),
          (([("x",0)],),[("x",0)]), (([("a",3),("b",1)],),[("a",3),("b",1)]),
          (([("y",-3),("y",-5)],),[("y",-8)]), (([("",1),("",-1)],),[("",0)])]),
        ("string", "retain_odd_word_occurrences", "words",
         ("Return words at their first, third, fifth and other odd-numbered occurrences of that same word. "
         "Count each word independently and maintain the original order."),
         """    parity = set()
    result = []
    for word in words:
        if word in parity:
            parity.remove(word)
        else:
            parity.add(word)
            result.append(word)
    return result
""",
         [((["a","a","b","a","b","b"],),["a","b","a","b"]), (([],),[]), ((["x","x"],),["x"]),
          ((["","", ""],),["",""]), ((["b","a"],),["b","a"]), ((["c","d","d","c"],),["c","d"])]),
        ("series", "last_remaining_budget", "charges, budgets",
         ("The two sequences have the same length. For each position subtract the charge from the budget. "
         "Return the last resulting value that is nonnegative, or None if none exists."),
         """    result = None
    for charge, budget in zip(charges, budgets):
        if budget >= charge:
            result = budget - charge
    return result
""",
         [(([1,8,4],[3,5,4]),0), (([],[]),None), (([3,4],[2,1]),None), (([1,4],[7,3]),6),
          (([-4,8],[-3,0]),1), (([0,1,2],[1,4,5]),3)]),
    )

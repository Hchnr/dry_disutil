"""Independent pure-function references and authored expected results."""


def fixtures():
    return (
        ("groups","linden_label_turns","labels",
         "Return the number of adjacent pairs of labels that are different. An empty list or one label gives zero.",
         """    return sum(a != b for a, b in zip(labels, labels[1:]))
""",
         [((["a","b","b","c"],),2), (([],),0), ((["x"],),0), ((["x","x","x"],),0),
          ((["a","b","a","b"],),3), ((["","x",""],),2)]),
        ("nested","cairn_last_column_sums","rows",
         "For each nonempty row, sum its last two values, using just the available value for a one-item row. Return the individual sums in row order and skip empty rows.",
         """    return [sum(row[-2:]) for row in rows if row]
""",
         [(([[1,2,3],[],[4]],),[5,4]), (([],),[]), (([[],[]],),[]), (([[-2,2]],),[0]),
          (([[4],[7,8,9]],),[4,17]), (([[0],[],[5,-3,0]],),[0,-3])]),
        ("finite_loop","harbor_trip_fill","lots, width",
         "A truck carries up to width items, where width is positive. Lot sizes are nonnegative integers, and different lots cannot share a trip. Return the total number of trips needed.",
         """    return sum((n + width - 1) // width for n in lots)
""",
         [(([0,4,5],4),3), (([],3),0), (([0],9),0), (([5,5,1],10),3),
          (([12,1],1),13), (([14,7,8],7),5)]),
        ("state","plover_running_balance","changes, start",
         "Apply each signed change to the balance in order. Whenever the balance would fall below zero, set it to zero immediately. Return the balance after each change, excluding start itself. Start is nonnegative.",
         """    balance = start
    result = []
    for delta in changes:
        balance = max(0, balance + delta)
        result.append(balance)
    return result
""",
         [(([-8,4,-3],5),[0,4,1]), (([],5),[]), (([-1,-1,2],0),[0,0,2]),
          (([0,0,0],8),[8,8,8]), (([8,-3,-4,-2,1],0),[8,5,1,0,1]),
          (([-3,-3],7),[4,1])]),
        ("dictionary","quarry_group_spread","records",
         "Each record is a pair of a string label and an integer. Return a dictionary mapping each label to its maximum minus its minimum. A singleton label has spread zero.",
         """    ranges = {}
    for label, value in records:
        low, high = ranges.get(label, (value, value))
        ranges[label] = (min(low, value), max(high, value))
    return {label: high - low for label, (low, high) in ranges.items()}
""",
         [(([("a",1),("b",9),("a",5)],),{"a":4,"b":0}), (([],),{}),
          (([("p",-5),("p",-9),("p",-2)],),{"p":7}), (([("",0)],),{"":0}),
          (([("b",2),("a",3),("b",2),("a",1)],),{"b":0,"a":2}),
          (([("a",8),("a",4),("a",6)],),{"a":4})]),
        ("string","wren_bookend_trim","word",
         "If the first and last characters are equal, remove both and repeat. Never remove a lone middle character. Return the remaining string.",
         """    left, right = 0, len(word) - 1
    while left < right and word[left] == word[right]:
        left += 1
        right -= 1
    return word[left:right + 1]
""",
         [(("abca",),"bc"), (("abba",),""), (("x",),"x"), (("",),""),
          (("axa",),"x"), (("abc",),"abc"), (("aaxbaa",),"xb")]),
        ("iteration","terrace_weave_lanes","left, middle, right",
         "Take one item from each list in left, middle, right order, then repeat. Skip any list that is exhausted. Return the items in the order taken. Items can include None.",
         """    lanes = (left, middle, right)
    result = []
    for i in range(max(map(len, lanes))):
        result.extend(lane[i] for lane in lanes if i < len(lane))
    return result
""",
         [(([1,4],[2],[3,5,6]),[1,2,3,4,5,6]), (([],[],[]),[]),
          (([],[None,2],[3]),[None,3,2]), (([0],[1],[]),[0,1]), (([2,4],[],[]),[2,4]),
          (([1],[2,4],[3,5]),[1,2,3,4,5])]),
        ("times","ridge_day_load","entries, limit",
         "Read the nonnegative job lengths in order. Return how many consecutive jobs can be completed without their cumulative length exceeding limit. Stop at the first job that would exceed the limit. Zero-length jobs are allowed.",
         """    load = count = 0
    for value in entries:
        if load + value > limit:
            break
        load += value
        count += 1
    return count
""",
         [(([2,4,1],5),1), (([],10),0), (([0,0,1],0),2), (([3,2,0],5),3),
          (([5,1],4),0), (([2,2,2,0],6),4), (([1,7,1],2),1)]),
        ("aggregation","reed_valid_sum_count","samples",
         "The samples are integers or None. Ignore None and return a pair of the sum of the remaining integers and how many remain.",
         """    readings = [n for n in samples if n is not None]
    return sum(readings), len(readings)
""",
         [(([0,None,2,-3],),(-1,3)), (([],),(0,0)), (([None,None],),(0,0)),
          (([0],),(0,1)), (([-4,-6],),(-10,2)), (([None,7,None],),(7,1))]),
        ("threshold","marsh_count_openings","levels, threshold",
         "Return how many consecutive pairs of levels cross from strictly below threshold to at or above threshold. A first level with no preceding value is not counted.",
         """    return sum(a < threshold <= b for a, b in zip(levels, levels[1:]))
""",
         [(([1,3,5,1,3],3),2), (([3],3),0), (([],0),0), (([3,4,3],3),0),
          (([-1,0,-1,1],0),2), (([1,2,2,1],2),1)]),
        ("membership","merel_shared_labels","left, right",
         "Return a list made by retaining each item of left whose value occurs at least once in right. Preserve left order and repeated items.",
         """    allowed = set(right)
    return [item for item in left if item in allowed]
""",
         [((["b","a","b","c"],["a","b"]),["b","a","b"]), (([],["x"]),[]),
          ((["x"],[]),[]), (([""],["",""]),[""]), ((["b","a"],["a","b"]),["b","a"]),
          ((["y","x","y"],["x"]),["x"])]),
        ("parallel","cypress_straddling_pairs","lower, upper, marker",
         "Pair the two equally long lists by position. For each pair of integers (a, b), count it when a is at most marker and b is at least marker. Return the count.",
         """    return sum(a <= marker <= b for a, b in zip(lower, upper))
""",
         [(([1,3,4],[4,3,9],3),2), (([],[],0),0), (([2],[2],2),1), (([4],[2],3),0),
          (([-4,0,2],[-2,1,5],0),1), (([0,3,4],[0,8,8],8),2)]),
    )

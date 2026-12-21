"""Unseen sign-sequence relatives and structural program controls."""

from textwrap import dedent, indent


def program(name, args, family, stratum, question, body, examples, expected):
    heading = f"def {name}({args}):"
    reference = heading + "\n" + indent(dedent(body).strip(), "    ") + "\n"
    namespace = {}
    exec(compile(reference, f"<author-oracle {name}>", "exec"), namespace)
    values = [namespace[name](*row) for row in examples]
    if values[0] != expected or len(set(map(repr, examples))) != len(examples) or len(examples) < 8:
        raise ValueError(f"Invalid independent anchor or duplicated examples for {name}: {values[0]!r}")
    tests = [f"assert {name}({', '.join(map(repr, row))}) == {value!r}"
             for row, value in zip(examples, values, strict=True)]
    return {"id": f"alternate-zone-transfer-{name}", "function": name, "heading": heading, "question": question,
            "family": family, "stratum": stratum, "oracle": reference, "tests": tests}


def near(name, args, family, question, body, examples, expected):
    return program(name, args, family, "sign_sequence", question, body, examples, expected)


def control(name, args, family, question, body, examples, expected):
    return program(name, args, family, "structural", question, body, examples, expected)


def sign_sequences():
    return [
        near("first_sign_departures", "values", "sign_boundaries",
             "For each sign change between consecutive nonzero entries of values, return the original zero-based "
             "index of the new entry in order. The first nonzero entry has no predecessor. Zeros never count as either sign.",
             '''
             nonzero = [(i, value > 0) for i, value in enumerate(values) if value]
             return [b[0] for a, b in zip(nonzero, nonzero[1:]) if a[1] != b[1]]
             ''',
             [([0,4,0,-1,-3,0,2],),([],),([0,0],),([-1],),([-1,0,-2],),([2,-2,2,-2],),
              ([0,-1,1,0,-1,0],),([1,0,3,0,8,-2],)],[3,6]),
        near("signed_block_sums", "samples", "sign_boundaries",
             "Drop all zeros, split the remaining stream into maximal blocks of entries of equal sign, and return "
             "the arithmetic sum of each block in order. Return an empty list when every entry is zero.",
             '''
             from itertools import groupby
             return [sum(group) for _, group in groupby((x for x in samples if x), key=lambda x: x > 0)]
             ''',
             [([4,0,3,-1,0,-9,7],),([],),([0,0],),([-5],),([-2,0,-3,0],),([1,-4,1,-6],),
              ([100,-100,0,100],),([0,2,-3,0,4,5,-8,0],)],[7,-10,7]),
        near("longest_sign_run_bounds", "numbers", "sign_boundaries",
             "Ignore zeros when dividing the sequence into equal-sign runs. Return the original inclusive first and "
             "last indices of the run with the most nonzero entries, choosing the earliest first index on ties. "
             "Return (-1,-1) when there are no nonzero entries.",
             '''
             from itertools import groupby
             points = [i for i, x in enumerate(numbers) if x]
             runs = [list(group) for _, group in groupby(points, key=lambda i: numbers[i] > 0)]
             winner = max(runs, key=len, default=[])
             return (winner[0], winner[-1]) if winner else (-1,-1)
             ''',
             [([0,-2,0,-1,3,6,0],),([],),([0,0],),([2],),([1,0,-2,0,0,0,-3,1],),
              ([1,-1,1,-1],),([1,0,3,0,8,-2],),([-1,5,0,9,0,1],)],(1,3)),
        near("circular_signed_edge_total", "samples", "sign_boundaries",
             "Remove zeros from a circular sequence and count boundaries where adjacent entries have different signs. "
             "The last remaining entry precedes the first. When fewer than two entries remain, return zero.",
             '''
             signs = [x > 0 for x in samples if x]
             return sum(a != b for a, b in zip(signs, signs[1:] + signs[:1]))
             ''',
             [([3,0,-4],),([],),([0,0],),([-3],),([-3,-2,0,-1],),
              ([-2,5,-4,7],),([1,0,-2,0,3,0],),([4,6,-1,-2,-3,1,1],)],2),
        near("credited_sign_switches", "readings, min_abs", "sign_state",
             "Remove readings with absolute value at most min_abs, where min_abs is nonnegative. Starting with "
             "(0,0), increase the first total for a negative-to-positive transition and the second for a "
             "positive-to-negative transition between surviving readings. Return the two totals.",
             '''
             signs = [x > 0 for x in readings if abs(x) > min_abs]
             pairs = list(zip(signs, signs[1:]))
             return (pairs.count((False, True)), pairs.count((True, False)))
             ''',
             [([3,-2,4,-5,1,6],2),([],1),([0,1,-1],1),([3,-3],0),([-1,2,0,-3,4],0),
              ([2,-2,3,-4],2),([8,1,-6,-2,5],4),([5,5,-5,-5,5,0],4)],(1,1)),
        near("largest_zero_delimited_switches", "values", "sign_state",
             "Zeros divide the list into separate pieces. For each nonempty piece count adjacent sign changes, "
             "with no changes across a zero. Return the maximum count among pieces, or zero when no piece exists.",
             '''
             from itertools import groupby
             pieces = [list(chunk) for valid, chunk in groupby(values, key=bool) if valid]
             return max((sum((a>0)!=(b>0) for a,b in zip(x,x[1:])) for x in pieces), default=0)
             ''',
             [([-1,1,0,-2,3,-4,0,4],),([],),([0,0],),([1],),([1,-1,1,-1],),
              ([1,0,-1,0,1],),([0,5,6,7,0,-4,0],),([-3,3,-2,0,5,-2,1,-1,0],)],2),
        near("stable_sign_suffix_lengths", "values", "sign_state",
             "For every input position return the number of nonzero entries in the current equal-sign suffix, "
             "ignoring zeros observed so far. A zero reports the unchanged length. Before any nonzero entry, report zero.",
             '''
             out = []
             run = 0
             last = None
             for x in values:
                 if x:
                     sign = x > 0
                     run = run + 1 if sign == last else 1
                     last = sign
                 out.append(run)
             return out
             ''',
             [([0,-2,0,-3,2,0],),([],),([0,0],),([3],),([-3,0,3,0,-3],),
              ([1,2,3,0,0],),([0,-1,0,-2,0,-4],),([2,-1,4,-1,2],)],[0,1,1,2,1,1]),
        near("nonzero_sign_edit_distance", "values", "sign_state",
             "Erase zeros. You may flip individual surviving signs at unit cost. Return the fewest flips "
             "needed to obtain an alternating sign sequence, starting with either sign. Values' magnitudes do not matter.",
             '''
             signs = [x > 0 for x in values if x]
             flips = sum(sign != bool(i%2) for i,sign in enumerate(signs))
             return min(flips, len(signs)-flips)
             ''',
             [([0,1,0,2,3,-4],),([],),([0,0],),([1],),([-1,2,-3,4],),
              ([-1,-2,-3,-4,-5],),([1,2,-3,-4,5],),([1,0,-1,0,-1,1,1],)],1),
        near("shortest_bidirectional_span", "values", "signed_windows",
             "Return the shortest contiguous span length, in original positions, whose nonzero entries contain "
             "at least one negative-to-positive and one positive-to-negative adjacent sign transition. Return zero "
             "if no such span exists. Zeros are ignored for adjacency but count toward length.",
             '''
             best = len(values) + 1
             for left in range(len(values)):
                 for right in range(left+1, len(values)+1):
                     signs = [x>0 for x in values[left:right] if x]
                     if {(False,True),(True,False)} <= set(zip(signs,signs[1:])):
                         best = min(best,right-left)
             return best if best<=len(values) else 0
             ''',
             [([0,1,0,-1,0,1],),([],),([1,0,1],),([1,-1],),([-1,2,-3,4],),
              ([1,-1,0,0,-2,3],),([0,0,-1,0,2,0,-3],),([-1,2,3,-4,8],)],5),
        near("count_two_transition_windows", "values, width", "signed_windows",
             "Count overlapping contiguous windows of exactly width elements that contain exactly two sign changes "
             "after zeros in the window are ignored. width is positive. A list shorter than width has no windows.",
             '''
             result = 0
             for i in range(len(values)-width+1):
                 signs = [x>0 for x in values[i:i+width] if x]
                 result += sum(a!=b for a,b in zip(signs,signs[1:])) == 2
             return result
             ''',
             [([1,0,-1,1,-1],4),([],2),([1],1),([1,-1,1,-1],4),([1,-1,1,-1],3),
              ([0,0,0],2),([1,0,-2,0,3],5),([1,-1,-1,-1,1,1],5)],2),
        near("alternating_support_counts", "values", "signed_windows",
             "Count nonempty contiguous slices of the original list that contain a nonzero entry and are "
             "strictly alternating in sign after zeros are removed. Different slice endpoints count separately.",
             '''
             answer = 0
             for left in range(len(values)):
                 previous = None
                 for x in values[left:]:
                     if x:
                         sign = x>0
                         if sign == previous:
                             break
                         previous = sign
                     answer += previous is not None
             return answer
             ''',
             [([1,0,-1],),([],),([0,0],),([2,2],),([1,-1,1],),
              ([0,1,0,0],),([-1,0,-1,1],),([1,2,-3,0,4],)],5),
        near("max_weight_alternating_subsequence", "values", "signed_windows",
             "Choose a subsequence of nonzero entries with alternating signs, keeping the original order but "
             "allowing omissions. Return the maximum sum of absolute values of the chosen entries. The empty "
             "subsequence has weight zero.",
             '''
             best_positive = best_negative = 0
             for x in values:
                 if x > 0:
                     best_positive = max(best_positive, best_negative+x)
                 elif x < 0:
                     best_negative = max(best_negative, best_positive-x)
             return max(best_positive,best_negative)
             ''',
             [([2,4,0,-1,-2,3],),([],),([0],),([3,8,2],),([-2,-9,-1],),
              ([1,-2,3,-4],),([6,-1,0,5,-2],),([-2,10,0,-3,-20,5],)],9),
    ]


def structural_programs():
    return [
        control("escape_with_one_bridge", "board, start, goal", "grid_search",
                "In a rectangular board, 0 is land and 1 is water. The marked endpoints are on land. "
                "Find the fewest side-adjacent moves from start to goal while visiting at most one water cell "
                "along the route. Return -1 if impossible.",
                '''
                from collections import deque
                queue = deque([(*start, 0, 0)])
                seen = {(*start,0)}
                while queue:
                    r,c,used,d = queue.popleft()
                    if (r,c) == goal:
                        return d
                    for a,b in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                        if 0<=a<len(board) and 0<=b<len(board[0]):
                            state = (a,b,used+board[a][b])
                            if state[2]<=1 and state not in seen:
                                seen.add(state)
                                queue.append((*state,d+1))
                return -1
                ''',
                [([[0,1,0]],(0,0),(0,2)),([[0]],(0,0),(0,0)),([[0,1,1,0]],(0,0),(0,3)),
                 ([[0,1,0],[0,0,0]],(0,0),(0,2)),([[0,0],[1,0]],(0,0),(1,1)),
                 ([[0,1],[1,0]],(0,0),(1,1)),([[0,1,1],[0,1,0]],(0,0),(1,2)),
                 ([[0],[1],[1],[0]],(3,0),(0,0))],2),
        control("topological_choice_steps", "n, dependencies", "directed_order",
                "Return how many steps have two or more available nodes when performing a topological sort "
                "that always selects the smallest available node. Pair (a,b) requires a before b. Nodes are "
                "0 to n-1. Repeated edges impose one requirement. Return -1 if there is a cycle.",
                '''
                used = set()
                count = 0
                while len(used)<n:
                    options = [v for v in range(n) if v not in used and
                               all(a in used for a,b in dependencies if b==v)]
                    if not options:
                        return -1
                    count += len(options)>1
                    used.add(options[0])
                return count
                ''',
                [(4,[(0,2),(1,2),(2,3)]),(0,[]),(3,[]),(3,[(0,1),(1,2)]),(3,[(0,1),(1,0)]),
                 (3,[(0,2),(0,2),(1,2)]),(2,[(1,0)]),(1,[(0,0)])],1),
        control("deepest_tree_branch_with_labels", "parents, labels, a, b", "tree_path",
                "Node 0 is a root and parents[0] is -1. Return the deepest node whose subtree, including "
                "itself, contains both labels a and b. Break depth ties by smallest node index. For equal "
                "labels a single match suffices. Return -1 if no subtree contains both.",
                '''
                contents = [{label} for label in labels]
                depths = []
                for node,label in enumerate(labels):
                    depth = 0
                    p = parents[node]
                    while p != -1:
                        contents[p].add(label)
                        p = parents[p]
                        depth += 1
                    depths.append(depth)
                return max((i for i,x in enumerate(contents) if {a,b}<=x),key=lambda i:(depths[i],-i),default=-1)
                ''',
                [([-1,0,1,1],['z','x','a','b'],'a','b'),([],[],'a','b'),([-1],['a'],'a','a'),
                 ([-1],['a'],'a','b'),([-1,0,0],['r','x','y'],'x','y'),([-1,0,1],['r','x','y'],'q','q'),
                 ([-1,2,0],['r','a','b'],'b','a'),([-1,0,0],['x','x','y'],'y','y')],1),
        control("lowest_distance_majority_prefix", "parents, yes", "tree_path",
                "Each yes[i] is 0 or 1. For each node i, examine the inclusive path from root 0 to i. "
                "Return the minimum depth, root at depth 0, of a node whose path contains strictly more ones "
                "than zeros. Return -1 if no such path exists. parents[0] is -1.",
                '''
                depths = []
                for i in range(len(yes)):
                    vote = length = 0
                    while i != -1:
                        vote += 2*yes[i]-1
                        length += 1
                        i = parents[i]
                    if vote>0:
                        depths.append(length-1)
                return min(depths, default=-1)
                ''',
                [([-1,0,1,1],[0,1,1,0]),([],[]),([-1],[1]),([-1],[0]),([-1,0,0],[0,1,1]),
                 ([-1,0,1,2],[0,0,1,1]),([-1,3,0,2],[0,1,1,1]),([-1,0,0,1,1],[1,0,0,0,1])],2),
        control("non_overlapping_project_reward", "jobs, slots", "interval_selection",
                "Each job is (start, end, reward) with start < end. Pick at most slots jobs with disjoint "
                "half-open intervals. Return the largest total reward, at least zero. Jobs with endpoint "
                "touching are compatible.",
                '''
                from itertools import combinations
                best = 0
                for count in range(min(slots,len(jobs))+1):
                    for chosen in combinations(sorted(jobs),count):
                        if all(a[1]<=b[0] for a,b in zip(chosen,chosen[1:])):
                            best = max(best,sum(x[2] for x in chosen))
                return best
                ''',
                [([(0,2,4),(2,3,4),(1,4,7)],2),([],1),([(0,2,-10)],3),([(4,5,6)],0),
                 ([(0,2,4),(0,2,9)],3),([(-3,0,4),(0,6,5),(6,8,3)],3),
                 ([(0,2,3),(2,4,3),(4,6,3),(0,6,7)],2),([(9,10,70),(0,9,3),(0,1,69)],2)],8),
        control("last_empty_time_bin", "periods, end", "interval_selection",
                "For each integer t with 0 <= t < end, bin t represents the half-open interval [t,t+1). "
                "Each period is a half-open integer interval [a,b), possibly outside the range. Return the "
                "largest t whose bin is disjoint from every period, or -1 if no bin is free.",
                '''
                return max((t for t in range(end) if all(not a<=t<b for a,b in periods)),default=-1)
                ''',
                [([(0,2),(3,5)],5),([],0),([],8),([(-5,10)],4),([(2,2),(3,3)],4),
                 ([(0,3),(3,5)],5),([(4,20),(-10,0)],10),([(-8,2),(2,3),(5,8)],6)],2),
        control("dictionary_after_scope_removals", "events", "scoped_state",
                "An initial mapping is empty. ('begin',) starts a nested scope; ('end',) restores the mapping "
                "saved at the most recent begin, ignoring an unmatched end. ('put',key,value) sets a key. "
                "('drop',key) removes it if present. Leave open scopes as they are and return the final mapping.",
                '''
                current = {}
                stack = []
                for command,*args in events:
                    if command=='begin':
                        stack.append(current.copy())
                    elif command=='end':
                        if stack:
                            current=stack.pop()
                    elif command=='put':
                        current[args[0]]=args[1]
                    else:
                        current.pop(args[0],None)
                return current
                ''',
                [([('put','a',2),('begin',),('drop','a'),('end',)],),([],),([('end',),('drop','a')],),
                 ([('put','z',4),('begin',),('drop','z')],),([('begin',),('put','a',2),('end',)],),
                 ([('begin',),('put','a',3),('begin',),('put','a',5),('end',)],),
                 ([('put','a',0),('put','b',2),('drop','b')],),([('begin',),('begin',),('end',),('end',),('end',)],)],{'a':2}),
        control("print_queue_aging_order", "jobs", "queue_state",
                "Every job in jobs has an arrival time and a nonnegative priority. Jobs take one tick. At each "
                "integer tick choose an available unprinted job with highest priority plus ticks waited. "
                "Ties favor the smaller original index. Return the indices in print order.",
                '''
                waiting = set(range(len(jobs)))
                now = min((time for time,p in jobs),default=0)
                order = []
                while waiting:
                    ready = [i for i in waiting if jobs[i][0]<=now]
                    if not ready:
                        now = min(jobs[i][0] for i in waiting)
                        continue
                    i = max(ready,key=lambda j:(jobs[j][1]+now-jobs[j][0],-j))
                    order.append(i)
                    waiting.remove(i)
                    now += 1
                return order
                ''',
                [([(0,3),(0,7),(1,5)],),([],),([(9,0)],),([(4,0),(2,0),(3,0)],),
                 ([(1,0),(1,0),(1,0)],),([(0,10),(90,3),(1,0)],),([(0,0),(0,0),(1,8)],),
                 ([(7,0),(0,1),(2,1),(2,0)],)],[1,2,0]),
        control("fewest_bundle_purchases", "offers, target", "state_search",
                "offers contains positive bundle sizes, any of which can be reused. Return the fewest "
                "bundles with total size exactly target, or -1 if impossible. target is nonnegative.",
                '''
                reachable = {0:0}
                for total in range(1,target+1):
                    sources = [reachable[total-x] for x in offers if total-x in reachable]
                    if sources:
                        reachable[total] = 1+min(sources)
                return reachable.get(target,-1)
                ''',
                [([4,3,1],6),([],0),([],9),([5],11),([2,3],14),([2,2,4],8),
                 ([7,10],17),([6,4],9)],2),
        control("fewest_delete_chunks_for_palindrome", "text", "bounded_search",
                "Return the length of the smallest single contiguous substring that can be deleted to leave "
                "a palindrome. The deleted substring may be empty, and the remaining string may be empty.",
                '''
                for width in range(len(text)+1):
                    for start in range(len(text)-width+1):
                        left = text[:start]+text[start+width:]
                        if left==left[::-1]:
                            return width
                ''',
                [("abbca",),("",),("aba",),("abc",),("abcd",),("deifiedz",),("xabbay",),("abcrrba",)],1),
        control("decoded_bracket_counts", "text", "string_stack",
                "Return the number of matching pairs of parentheses in text. A backslash quotes exactly the "
                "next character, so a quoted parenthesis does not affect pairing. Ignore all other characters "
                "and unmatched parentheses, and ignore a trailing backslash.",
                '''
                escaped, opened, pairs = False,0,0
                for x in text:
                    if escaped:
                        escaped=False
                    elif x==chr(92):
                        escaped=True
                    elif x=='(':
                        opened += 1
                    elif x==')' and opened:
                        pairs += 1
                        opened -= 1
                return pairs
                ''',
                [(chr(92)+"(()())",),("",),("(()",),("))((",),("(a)(b)",),(chr(92)+"("+chr(92)+")",),
                 (chr(92)+chr(92)+"(())",),("("+chr(92)+")"+")"+chr(92),)],2),
        control("flatten_leaf_depth_profile", "nested", "recursive_structure",
                "The input is a nested list of lists and integers. Return integer-leaf counts at depths 1,2,... "
                "where integers directly in the outer list have depth 1. Include interior zero counts but "
                "omit trailing zeros. Return an empty list if no integer occurs.",
                '''
                counts = {}
                def walk(xs,depth):
                    for value in xs:
                        if isinstance(value,list):
                            walk(value,depth+1)
                        else:
                            counts[depth]=counts.get(depth,0)+1
                walk(nested,1)
                return [counts.get(i,0) for i in range(1,max(counts,default=0)+1)]
                ''',
                [([[2,[3,4]],7],),([],),([[],[[]]],),([[2]],),([[[],[[5]]]],),
                 ([1,2,3],),([[0],[-8],[4,[],[]]],),([0,[[[1]],2],[3]],)],[1,1,2]),
        control("unique_sums_after_one_swap", "left, right", "enumerative_matching",
                "For each way to swap one entry of left with one entry of right, compute the resulting sum "
                "of left. Return the sorted distinct sums. If either list is empty, return an empty list.",
                '''
                total = sum(left)
                return sorted({total-a+b for a in left for b in right})
                ''',
                [([1,3],[2,2]),([],[]),([1],[]),([],[2]),([1],[1]),([1,1],[4,5]),
                 ([-5,5],[-4,4]),([2,3,4],[8,8,0])],[3,5]),
        control("matching_color_displacements", "source, target", "enumerative_matching",
                "The same label may appear multiple times. Match the first source occurrence of each label "
                "with its first target occurrence, the second with the second, and so on. Return absolute index "
                "displacements in source index order, using -1 for an unpaired source occurrence.",
                '''
                used = set()
                result = []
                for i,label in enumerate(source):
                    j = next((k for k,x in enumerate(target) if x==label and k not in used),None)
                    result.append(-1 if j is None else abs(i-j))
                    if j is not None:
                        used.add(j)
                return result
                ''',
                [(['r','g','r'],['g','r']),([],[]),(['r'],[]),([],['g']),(['g','g'],['g','g']),
                 (['a','b','c'],['c','b','a']),(['a','a','b'],['b','a','a','a']),(['','a'],['a',''])],[1,1,-1]),
        control("highest_column_plateau", "matrix", "grid_scan",
                "Return (column,start,end) for the longest contiguous vertical run of identical entries in "
                "a rectangular matrix, with zero-based inclusive row indices. Ties favor the smaller column "
                "and then earlier start. Return (-1,-1,-1) for an empty matrix.",
                '''
                if not matrix or not matrix[0]:
                    return (-1,-1,-1)
                best = (0,0,0)
                for col in range(len(matrix[0])):
                    start = 0
                    for row in range(len(matrix)):
                        if row and matrix[row][col]!=matrix[row-1][col]:
                            start=row
                        if row-start>best[2]-best[1]:
                            best=(col,start,row)
                return best
                ''',
                [([[1,2],[3,2],[3,2]],),([],),([[]],),([[8]],),([[2],[2],[3],[3]],),([[2,4,1]],),
                 ([[5,0],[5,2],[0,2]],),([[-1,7],[0,8],[0,9],[0,9]],)],(1,0,2)),
        control("widest_distinct_corner_square", "matrix", "grid_scan",
                "Return the largest side length of an axis-aligned square block whose four corner values are "
                "pairwise distinct. Side length is measured in cells. Return zero if there is no such block "
                "or the rectangular matrix is empty.",
                '''
                if not matrix or not matrix[0]:
                    return 0
                h,w = len(matrix),len(matrix[0])
                return max((d+1 for d in range(1,min(h,w)) for r in range(h-d) for c in range(w-d)
                            if len({matrix[r][c],matrix[r+d][c],matrix[r][c+d],matrix[r+d][c+d]})==4),default=0)
                ''',
                [([[1,0,2],[7,7,7],[3,0,4]],),([],),([[]],),([[1]],),([[1,2],[3,4]],),
                 ([[1,2],[2,4]],),([[0,0,5],[0,1,6],[0,2,7]],),([[4,2,7,8],[5,6,8,9]],)],3),
    ]


def panel():
    nearby = iter(sign_sequences())
    controls = iter(structural_programs())
    return [next(nearby if i < near_count else controls)
            for near_count in (2,2,2,2,2,1,1) for i in range(4)]

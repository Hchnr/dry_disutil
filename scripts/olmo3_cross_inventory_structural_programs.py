"""Author closed structural and continuity programs with deterministic finite oracles."""

from textwrap import dedent, indent


def make(name, signature, family, stratum, question, body, samples, first_expected):
    heading = f"def {name}({signature}):"
    reference = heading + "\n" + indent(dedent(body).strip(), "    ") + "\n"
    namespace = {}
    exec(compile(reference, f"<author-oracle {name}>", "exec"), namespace)  # noqa: S102 - fixed author fixtures only
    values = [namespace[name](*args) for args in samples]
    if values[0] != first_expected or len(samples) < 8 or len(set(map(repr, samples))) != len(samples):
        raise ValueError(f"Independent hand fixture or distinct sample inventory failed for {name}: {values[0]!r}")
    tests = [f"assert {name}({', '.join(map(repr, args))}) == {value!r}" for args,value in zip(samples,values,strict=True)]
    return {"id":f"cross-inventory-structural-{name}","function":name,"heading":heading,
            "family":family,"stratum":stratum,"question":question,"oracle":reference,"tests":tests}


def structural():
    return [
        make("coupon_connection_hops", "n, edges, origin, destination", "graph", "structural",
             "Vertices are 0 through n-1. Every edge (u, v, closed) is directed and closed is 0 or 1. Return the minimum "
             "number of edges from origin to destination when at most one closed edge can be used along the whole route. "
             "Revisiting a vertex is allowed. An empty route takes zero edges. Return -1 if no route is allowed.",
             '''
             frontier = [(origin, 0)]
             used = set(frontier)
             distance = 0
             while frontier:
                 nxt = []
                 for here, cost in frontier:
                     if here == destination:
                         return distance
                     for a, b, closed in edges:
                         item = (b, cost + closed)
                         if a == here and item[1] <= 1 and item not in used:
                             used.add(item)
                             nxt.append(item)
                 frontier = nxt
                 distance += 1
             return -1
             ''',
             [(4,[(0,1,1),(1,3,0),(0,2,0),(2,3,1)],0,3),(1,[],0,0),(2,[],0,1),
              (3,[(0,1,1),(1,2,1)],0,2),(5,[(0,1,1),(0,2,0),(2,1,0),(1,3,1),(3,4,0)],0,4),
              (3,[(0,1,0),(1,0,0),(1,2,1),(1,2,1)],0,2),(3,[(0,1,0),(1,2,0)],2,0),
              (4,[(0,3,1),(0,1,0),(1,2,0),(2,3,0)],0,3)],2),
        make("parallel_dependency_finish", "durations, dependencies", "graph", "structural",
             "There is one job per index in durations. Pair (a,b) means job b can only start after job a finishes. "
             "There is unlimited parallel capacity and all jobs without predecessors can start at time zero. Return the earliest "
             "time when all jobs finish, 0 for no jobs, or -1 for a dependency cycle. Durations are nonnegative. Repeated pairs "
             "specify the same dependency.",
             '''
             pending = set(range(len(durations)))
             finished = {}
             while pending:
                 ready = [b for b in pending if all(a in finished for a, v in dependencies if v == b)]
                 if not ready:
                     return -1
                 for b in ready:
                     finished[b] = durations[b] + max((finished[a] for a, v in dependencies if v == b), default=0)
                 pending.difference_update(ready)
             return max(finished.values(), default=0)
             ''',
             [([4,7,3],[(0,2),(1,2)]),([],[]),([8,2,0],[]),([2,3],[(0,1),(1,0)]),
              ([0,3,2,5],[(0,1),(0,2),(1,3),(2,3),(1,3)]),([7],[(0,0)]),
              ([4,3,2,4],[(0,1),(1,2),(2,3)]),([9,2,3,1],[(1,2),(2,3)])],10),
        make("largest_equal_color_region", "board", "graph", "structural",
             "The rectangular grid holds integer colors. A region consists of equal nonzero colors connected through shared "
             "sides, never through a corner. Return a tuple (size,row,column) for a largest region, where (row,column) is "
             "its lexicographically earliest cell. Break size ties using that cell. Return (0,-1,-1) if there is no region.",
             '''
             if not board or not board[0]:
                 return (0,-1,-1)
             height,width=len(board),len(board[0])
             unseen={(r,c) for r in range(height) for c in range(width) if board[r][c]}
             best=(0,-1,-1)
             while unseen:
                 first=min(unseen)
                 unseen.remove(first)
                 queue=[first]
                 for r,c in queue:
                     for a,b in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                         if (a,b) in unseen and board[a][b]==board[r][c]:
                             unseen.remove((a,b))
                             queue.append((a,b))
                 if len(queue)>best[0]:
                     best=(len(queue),*first)
             return best
             ''',
             [([[0,2,2],[0,1,2],[1,1,0]],),([],),([[]],),([[0,0]],),([[1,0],[0,1]],),
              ([[-1,-1],[1,1]],),([[2,3,3,0],[2,0,3,0],[2,2,0,0]],),([[5,5,5]],)],(3,0,1)),
        make("unblocked_descendant_depths", "children, blocked", "tree", "structural",
             "The input is a rooted tree with root 0, and children[i] contains that vertex's children. A blocked vertex and "
             "its entire subtree are skipped. Return a list of counts of reachable vertices at depth 0,1,..., without "
             "trailing zeroes. If the input has no vertices or the root is blocked, return an empty list.",
             '''
             if not children or 0 in blocked:
                 return []
             frontier=[0]
             counts=[]
             while frontier:
                 counts.append(len(frontier))
                 frontier=[x for p in frontier for x in children[p] if x not in blocked]
             return counts
             ''',
             [([[1,2],[3],[4],[],[]],[1]),([],[]),([[]],[0]),([[]],[]),
              ([[1,2],[3,4],[],[],[]],[3,4]),([[1],[2],[3],[]],[2]),([[1,2],[],[]],[1,2]),
              ([[1,2],[3],[4],[5],[],[]],[])],[1,1,1]),
        make("maximum_exact_spaced_selection", "values, seats", "indexed_dp", "structural",
             "Select exactly seats indices from values, with no two consecutive indices selected. Return the largest possible "
             "sum. Values can be negative. Return None when no such selection exists; choosing zero indices has sum 0.",
             '''
             from itertools import combinations
             sums=[]
             for group in combinations(range(len(values)),seats):
                 if all(b-a>1 for a,b in zip(group,group[1:])):
                     sums.append(sum(values[i] for i in group))
             return max(sums,default=None)
             ''',
             [([7,2,6,8],2),([],0),([],1),([3,8],2),([-8,-3,-4],2),([2,100,2,100,2],3),
              ([4,9,1,7,4,12],2),([3,-1,3,0,3,0,3],4)],15),
        make("right_down_routes_with_turn_quota", "grid, quota", "indexed_dp", "structural",
             "In the rectangular grid, 0 is open and 1 is blocked. From top-left to bottom-right, only move one cell "
             "right or down. Count routes with at most quota changes between right and down. The first move is not a "
             "turn. Return 0 for an empty grid or blocked start or goal. An open single cell counts as one route.",
             '''
             if not grid or not grid[0] or grid[0][0] or grid[-1][-1]:
                 return 0
             h,w=len(grid),len(grid[0])
             def count(r,c,previous,turns):
                 if turns>quota:
                     return 0
                 if (r,c)==(h-1,w-1):
                     return 1
                 total=0
                 if c+1<w and not grid[r][c+1]:
                     total+=count(r,c+1,'R',turns+int(previous=='D'))
                 if r+1<h and not grid[r+1][c]:
                     total+=count(r+1,c,'D',turns+int(previous=='R'))
                 return total
             return count(0,0,None,0)
             ''',
             [([[0,0,0],[0,0,0]],1),([],2),([[0]],0),([[1]],3),([[0,0,0]],0),([[0],[0],[0]],0),
              ([[0,0],[0,0]],0),([[0,0,0],[0,1,0],[0,0,0]],2),([[0,0],[0,1]],4)],2),
        make("closest_signed_subset_total", "values, target", "indexed_dp", "structural",
             "Return the sum of some subset of the indexed signed values that is closest to target. The empty subset is "
             "allowed. Each index can be used at most once. Ties in distance use the numerically smaller sum.",
             '''
             sums={0}
             for value in values:
                 sums|={x+value for x in sums}
             return min(sums,key=lambda x:(abs(x-target),x))
             ''',
             [([4,9],6),([],97),([-3,-8],-4),([7,7],14),([4,4,-3],5),([2,6],3),
              ([200,-199,9,-7],1),([0,0,1],99),([-4,10,-3,6],-30)],4),
        make("grid_minimum_cost_with_waiver", "grid", "indexed_dp", "structural",
             "Return the minimum cost of a path from the top-left to the bottom-right, moving down or right and "
             "paying the signed integer in each visited cell, including endpoints. You may waive the cost of up to one "
             "visited nonendpoint cell. Waiving is optional. Return None for an empty grid.",
             '''
             if not grid or not grid[0]:
                 return None
             height,width=len(grid),len(grid[0])
             def paths(r,c,visited):
                 trail=visited+[grid[r][c]]
                 if (r,c)==(height-1,width-1):
                     yield sum(trail)-max([0]+trail[1:-1])
                 else:
                     if r+1<height: yield from paths(r+1,c,trail)
                     if c+1<width: yield from paths(r,c+1,trail)
             return min(paths(0,0,[]))
             ''',
             [([[1,100,4],[2,100,3]],),([],),([[]],),([[7]],),([[10,20]],),([[4,10,2]],),
              ([[2,-6,4]],),([[0,5,9],[3,5,4],[7,1,0]],),([[0,5],[2,-3]],)],6),
        make("total_coverage_at_layer_count", "intervals, layers", "interval", "structural",
             "Intervals [start,end) have integer endpoints with start <= end. Return the total length that belongs to at "
             "least layers intervals, with layers >= 1. Duplicated intervals count as separate coverage. Empty intervals contribute nothing.",
             '''
             knots=sorted({c for span in intervals for c in span})
             return sum(b-a for a,b in zip(knots,knots[1:]) if sum(l<=a<r for l,r in intervals)>=layers)
             ''',
             [([(0,4),(2,6),(3,5)],2),([],1),([(3,3)],1),([(-3,2),(-3,2)],2),([(0,2),(2,3)],2),
              ([(0,2),(2,3)],1),([(1,9),(2,4),(3,5),(4,7)],3),([(-100000,100000)],1),([(2,3)],8)],3),
        make("earliest_shared_free_block", "first, second, horizon, width", "interval", "structural",
             "The two lists contain half-open busy intervals with integer endpoints. They may be unsorted or overlapping. "
             "Return the earliest integer start for an uninterrupted shared free block of length width inside [0,horizon), "
             "with width positive, or -1 if none exists. Busy intervals can extend outside the horizon.",
             '''
             def usable(start):
                 return not any(a<b and a<start+width and start<b for a,b in first+second)
             return next((n for n in range(horizon-width+1) if usable(n)),-1)
             ''',
             [([(0,2),(7,8)],[(3,4)],10,2),([],[],7,7),([],[],2,3),([(0,4)],[],5,1),([(0,5)],[],5,1),
              ([(5,8),(1,3)],[(2,4)],10,2),([(-4,1),(4,9)],[],6,3),([(2,2)],[],5,5)],4),
        make("retractable_register_log", "events", "map_state", "structural",
             "Process commands in order. ('set',key,value) assigns a value and ('del',key) removes a key if present. "
             "('undo',) retracts the most recent set or del that is still in effect, even if the original del removed "
             "nothing. Ignore undo when no command can be retracted. Return the final dictionary.",
             '''
             snapshots=[{}]
             for event in events:
                 cmd=event[0]
                 if cmd=='undo':
                     if len(snapshots)>1: snapshots.pop()
                     continue
                 current=snapshots[-1].copy()
                 if cmd=='set': current[event[1]]=event[2]
                 else: current.pop(event[1],None)
                 snapshots.append(current)
             return snapshots[-1]
             ''',
             [([('set','a',1),('set','a',2),('undo',)],),([],),([('undo',)],),
              ([('set','a',4),('del','missing'),('undo',)],),([('set','a',1),('del','a'),('undo',)],),
              ([('set','a',1),('set','b',2),('undo',),('set','c',3),('undo',),('undo',)],),
              ([('del','x'),('set','x',0),('undo',),('undo',),('undo',)],),
              ([('set','x',0),('set','y',-1),('set','x',7),('undo',),('del','y')],)],{'a':1}),
        make("occurrence_after_index_queries", "values, queries", "indexed_map", "structural",
             "Each query (label, after, k) asks for the zero-based index of the k-th occurrence of label at an index "
             "strictly greater than after, with k starting at one. after can be negative. Return answers in query order, "
             "using -1 for missing occurrences.",
             '''
             results=[]
             for label,after,k in queries:
                 found=[i for i,x in enumerate(values) if i>after and x==label]
                 results.append(found[k-1] if len(found)>=k else -1)
             return results
             ''',
             [([3,1,3,3],[(3,0,1),(3,-1,3)]),([],[(2,-1,1)]),([1,1],[]),([6,6,6],[(6,0,1),(6,0,2),(6,0,3)]),
              ([1,2,1],[(4,-1,1)]),([5],[(5,10,1),(5,-9,1)]),([-2,3,-2,3],[(3,1,1),(-2,1,1)]),
              ([1,1,1,2],[(1,2,1),(2,2,1)])],[2,3]),
        make("earliest_balanced_bracket_span", "brackets", "stack", "structural",
             "The string contains only parentheses and square brackets. Return (start,length) for the longest contiguous "
             "substring that is well nested with matching bracket types. Use zero-based positions, picking the earliest start "
             "among equal lengths. Return (-1,0) if there is no nonempty valid substring.",
             '''
             best=(-1,0)
             pairs={')':'(',']':'['}
             for left in range(len(brackets)):
                 stack=[]
                 for right in range(left,len(brackets)):
                     c=brackets[right]
                     if c not in pairs:
                         stack.append(c)
                     elif not stack or stack.pop()!=pairs[c]:
                         break
                     if not stack and right-left+1>best[1]:
                         best=(left,right-left+1)
             return best
             ''',
             [('][()][]',),('',),('([)]',),('([])',),('[]]()',),('((((',),('[](()[()])',),(']()[][[',),('([[]])][()]',)],(1,6)),
        make("dispatch_ready_orders", "orders", "state_schedule", "structural",
             "Each order is (release, priority, duration) and keeps its zero-based input index. One worker starts at time 0. "
             "When free it starts the highest-priority released unfinished order, breaking ties by earliest release and then "
             "smallest input index. Once started an order finishes before any other begins. If no order is ready, jump to the "
             "earliest remaining release. Return the order of indices worked on. Release and duration are nonnegative.",
             '''
             time=0
             pending=set(range(len(orders)))
             result=[]
             while pending:
                 ready=[i for i in pending if orders[i][0]<=time]
                 if not ready:
                     time=min(orders[i][0] for i in pending)
                     continue
                 picked=min(ready,key=lambda i:(-orders[i][1],orders[i][0],i))
                 result.append(picked)
                 pending.remove(picked)
                 time+=orders[picked][2]
             return result
             ''',
             [([(0,1,4),(1,9,1),(0,0,2)],),([],),([(5,2,0),(5,2,0),(7,9,1)],),
              ([(0,1,3),(2,1,0),(1,1,0)],),([(0,-3,2),(0,-2,2)],),([(10,9,1),(1,0,1)],),
              ([(3,9,3),(0,0,10),(1,8,0),(2,8,0)],),([(0,1,1),(0,3,0),(0,2,0),(1,10,2)],)],[0,1,2]),
    ]


def continuity():
    return [
        make("sum_band_cross_positions", "left, right, lower, upper", "indexed_pair", "continuity",
             "Count indexed pairs (i,j), with i from left and j from right, satisfying lower <= left[i]+right[j] <= upper "
             "and with i+j odd. Indices start at zero. Equal labels at different indices are separate choices.",
             '''
             return sum(lower<=a+b<=upper and (i+j)%2==1 for i,a in enumerate(left) for j,b in enumerate(right))
             ''',
             [([1,1],[1,1],2,2),([],[3],0,99),([3],[],0,99),([-2,4,4],[3,-1],1,3),([0,0,0],[0,0,0],0,0),
              ([5],[3,3,3],8,8),([1,1],[3,3],5,8),([1,-1,1,-1],[2,-2,2,-2],-6,6)],2),
        make("inventory_disjoint_channel_capacity", "left, right, capacity", "pair_matching", "continuity",
             "Each entry in left or right is (channel, setting). A pair takes one entry from each list, with equal channel "
             "and settings whose sum is at most capacity. Each physical entry may occur in at most one pair. Return the "
             "maximum number of disjoint valid pairs, including duplicates as separate entries.",
             '''
             def match(i, used):
                 if i==len(left): return 0
                 key,value=left[i]
                 best=match(i+1,used)
                 for j,(other,amount) in enumerate(right):
                     if key==other and value+amount<=capacity and j not in used:
                         best=max(best,1+match(i+1,used|{j}))
                 return best
             return match(0,set())
             ''',
             [([('r',3),('r',7)],[('r',3),('r',6)],10),([],[(0,3)],10),([(0,3)],[],10),([(1,0)],[(2,0)],1),
              ([('x',-4),('x',0),('y',3)],[('x',1),('x',1),('y',0)],0),([(0,3),(0,3),(0,3)],[(0,3)],6),
              ([('x',3),('y',2)],[('x',3),('y',3)],5),([('x',3),('x',6),('x',4)],[('x',0),('x',3),('x',6)],8)],2),
        make("longest_periodic_slice_with_losses", "values, period, marker, losses", "modular_interval", "continuity",
             "Choose a nonempty contiguous slice whose sum minus marker is divisible by positive period and that contains "
             "at most losses negative entries. Return (start,length) for the longest eligible slice, breaking ties by the "
             "earliest zero-based start. If no such slice exists return (-1,0). Zero is nonnegative.",
             '''
             best=(-1,0)
             for i in range(len(values)):
                 for j in range(i+1,len(values)+1):
                     chunk=values[i:j]
                     if sum(x<0 for x in chunk)<=losses and (sum(chunk)-marker)%period==0 and j-i>best[1]:
                         best=(i,j-i)
             return best
             ''',
             [([2,-1,3,-1],3,1,1),([],3,1,2),([-1,-1],1,0,0),([0,0],1,0,0),([4,4],3,0,4),
              ([1,1,1],2,0,0),([1,-2,3,4],3,-1,1),([-2,4,4,-3,1],5,1,2)],(0,3)),
        make("weighted_window_nearest_target", "values, weights, target", "window", "continuity",
             "A window is contiguous and has exactly len(weights) entries. Its score is the sum of the entry times the "
             "corresponding weight, in order within the window. Return the start index whose score is nearest to target. "
             "Use the earliest index on ties. Return -1 when weights is empty or no window fits.",
             '''
             w=len(weights)
             if not w or w>len(values): return -1
             return min(range(len(values)-w+1),key=lambda i:(abs(sum(a*b for a,b in zip(values[i:i+w],weights))-target),i))
             ''',
             [([2,4,1],[3,1],12),([],[],0),([2],[],0),([2],[1,2],2),([1,3,1,3],[1,1],4),
              ([1,-1,2],[-1,2],3),([0,0,0],[7],-10),([-1,6,3,9],[-1,1],0)],1),
        make("gapped_tag_inventory_counts", "left, right, lower, upper", "tag_pair", "continuity",
             "Each indexed entry is (tag, integer quantity). For each tag count all pairs taking one entry of that tag "
             "from each list such that right quantity minus left quantity lies in the inclusive range lower through upper. "
             "Return a dictionary containing nonzero counts only. Repeated entries count separately.",
             '''
             counts={}
             for tag,a in left:
                 for other,b in right:
                     if other==tag and lower<=b-a<=upper:
                         counts[tag]=counts.get(tag,0)+1
             return counts
             ''',
             [([('a',1),('a',1)],[('a',2),('b',2)],1,1),([],[],0,10),([('a',1)],[('b',1)],0,0),
              ([('x',3),('x',3)],[('x',2),('x',3)],-1,0),([(7,0),(2,8)],[(7,10),(2,8)],0,0),
              ([('x',10),('y',0)],[('x',-2),('y',5)],-20,-1),([('x',0),('y',1)],[('x',1),('y',2)],1,5),
              ([(2,-1),(2,-1)],[(2,-1),(2,-1)],0,0)],{'a':2}),
        make("bounded_sum_separated_pair", "left, right, gap, bound", "indexed_pair_optimum", "continuity",
             "Choose one zero-based index i from left and one j from right. Require abs(i-j) >= gap and left[i]+right[j] <= bound. "
             "Return the pair (i,j) with the largest qualifying sum, breaking ties lexicographically by the pair. "
             "Return (-1,-1) if no pair qualifies. Values can be negative.",
             '''
             options=[(-(a+b),i,j) for i,a in enumerate(left) for j,b in enumerate(right) if abs(i-j)>=gap and a+b<=bound]
             return min(options)[1:] if options else (-1,-1)
             ''',
             [([3,5],[3,2],1,6),([],[1],0,2),([1],[],0,2),([3],[3],1,8),([1,1],[2,2],0,3),
              ([-4,-2],[0,-7,8],1,-3),([4,5,6],[4,5,6],2,100),([0,4,6],[6,4,0],2,7)],(0,1)),
    ]


def inventory():
    diverse, related = structural(), continuity()
    # One control in each physical group, with a second control in the first group.
    order = [related[0],diverse[0],related[1],diverse[1]]
    for i in range(4):
        j=2+3*i
        order.extend((diverse[j],related[2+i],diverse[j+1],diverse[j+2]))
    return order

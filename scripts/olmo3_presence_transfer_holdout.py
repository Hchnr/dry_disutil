"""Prospective closed-function presence cases and algorithmically unrelated controls."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def item(name, args, family, stratum, question, body, examples, first):
    row = program(name, args, family, stratum, question, body, examples, first)
    return row | {"id": f"presence-transfer-{name}"}


def presence_cases():
    def make(name, args, family, question, body, examples, first):
        return item(name, args, family, "presence", question, body, examples, first)

    return [
        make("resolve_present_setting", "layers, key", "precedence",
             "Search the dictionaries in layers from last to first for key. Return (True, value) from its "
             "first containing dictionary, including False, None, zero and empty values, or (False, None).",
             """
             for layer in reversed(layers):
                 if key in layer:
                     return (True, layer[key])
             return (False, None)
             """,
             [([{'x': 9}, {'x': 0}], 'x'), ([], 'x'), ([{'x': None}], 'x'), ([{}, {'x': False}], 'x'),
              ([{'x': 2}, {'x': ''}], 'x'), ([{'x': []}], 'x'), ([{'x': 2}, {'y': 4}], 'x'),
              ([{'y': 3}, {'z': 5}], 'x')], (True, 0)),
        make("stored_snapshot_diff", "old, new", "version_diff",
             "Return a sorted list of string keys whose presence changed or whose values changed according "
             "to Python equality between old and new. A missing key and a key stored as None differ.",
             """
             return sorted(k for k in old.keys() | new.keys() if k not in old or k not in new or old[k] != new[k])
             """,
             [({'a': None, 'b': 0}, {'b': 0, 'c': ''}), ({}, {}), ({'x': None}, {}),
              ({}, {'x': False}), ({'p': []}, {'p': []}), ({'p': ''}, {'p': None}),
              ({'b': 1, 'a': 0}, {'b': 0, 'a': 0}), ({'a': 4}, {'a': 4})], ['a', 'c']),
        make("first_free_sparse_slot", "width, occupied", "sparse_index",
             "The keys of occupied are stored zero-based slots, regardless of stored value. "
             "Return the smallest missing index in range(width), or -1 when no slot is missing.",
             """
             return next((i for i in range(width) if i not in occupied), -1)
             """,
             [(4, {0: 0, 1: None, 3: ''}), (0, {}), (1, {}), (1, {0: False}),
              (3, {0: '', 1: [], 2: None}), (2, {1: None}), (2, {0: None}), (5, {})], 2),
        make("complete_leaf_routes", "edges, leaves, queries", "graph_terminal",
             "edges maps a node to its sole successor. For each query, follow successors until a node stored "
             "in leaves is reached, including a leaf whose value is empty. Return (True, leaf value) for success "
             "or (False, None) upon a missing successor or a cycle. Check leaf membership before edges.",
             """
             answers = []
             for node in queries:
                 visited = set()
                 while node not in leaves and node in edges and node not in visited:
                     visited.add(node)
                     node = edges[node]
                 answers.append((True, leaves[node]) if node in leaves else (False, None))
             return answers
             """,
             [({'a': 'b'}, {'b': ''}, ['a', 'c']), ({}, {}, []), ({}, {'a': None}, ['a']),
              ({'a':'a'}, {}, ['a']), ({'a':'b','b':'a'}, {}, ['a','b']),
              ({'a':'b'}, {'a':0,'b':6}, ['a']), ({'a':'b','b':'c'}, {'c':False}, ['a','c']),
              ({'a':'b'}, {}, ['a','b'])], [(True, ''), (False, None)]),
        make("scoped_slot_restore", "events", "state_restore",
             "Replay (action, key, value) tuples. 'set' stores value, 'save' pushes whether key is present "
             "and its current value onto that key's own stack, and 'restore' pops that key's prior snapshot, "
             "restoring its value or removing the key if absent. Ignore empty-stack restore. Return the final map.",
             """
             state = {}
             saved = {}
             for action, key, value in events:
                 if action == 'set':
                     state[key] = value
                 elif action == 'save':
                     saved.setdefault(key, []).append((key in state, state.get(key)))
                 elif saved.get(key):
                     present, value = saved[key].pop()
                     if present:
                         state[key] = value
                     else:
                         state.pop(key, None)
             return state
             """,
             [([('set','x',None),('save','x',0),('set','x',4),('restore','x',0)],), ([],),
              ([('save','x',0),('set','x',4),('restore','x',0)],), ([('restore','x',0)],),
              ([('set','x',False)],), ([('set','a',''),('save','a',0),('set','b',0),('restore','a',0)],),
              ([('save','a',0),('set','a',0),('save','a',0),('set','a',2),('restore','a',0)],),
              ([('set','b',None),('save','a',0),('set','a',[]),('restore','a',0)],)], {'x': None}),
        make("first_present_prefix_value", "labels, keys", "prefix_index",
             "For each string in keys, find its longest prefix stored as a key in labels. Include the empty "
             "prefix if stored. Return (prefix, its value) or (None, None) for unmatched strings.",
             """
             answers = []
             for key in keys:
                 found = [key[:i] for i in range(len(key) + 1) if key[:i] in labels]
                 answers.append((found[-1], labels[found[-1]]) if found else (None, None))
             return answers
             """,
             [({'': 7, 'a': None, 'ab': 0}, ['aba','az','x']), ({}, ['']), ({'':None}, ['']),
              ({'a':0}, ['b']), ({'ab':False}, ['abc','ab']), ({'q':[]}, ['q']), ({}, []),
              ({'z':'','zz':4}, ['za','zz','x'])], [('ab', 0), ('a', None), ('', 7)]),
        make("compact_stored_span", "slots, left, right", "span_projection",
             "Return values of stored integer positions in the inclusive interval [left,right], in increasing "
             "index order. Missing positions contribute no items. Falsy stored values contribute their value.",
             """
             return [slots[i] for i in sorted(slots) if left <= i <= right]
             """,
             [({0:None,1:'',3:0},0,3), ({},0,5), ({0:False},1,2), ({2:False},2,2),
              ({0:5,1:0},2,1), ({-2:[],2:6},-2,0), ({2:None,0:'x'},0,2), ({1:0},0,0)],
             [None, '', 0]),
        make("merge_without_erasing_slots", "left, right", "map_product",
             "Return values for keys stored in either dictionary. If a key is in both, store its tuple "
             "(left value, right value). If present in only one store that dictionary's value unchanged.",
             """
             result = dict(left)
             for key, value in right.items():
                 result[key] = (left[key], value) if key in left else value
             return result
             """,
             [({'a':None,'x':0},{'a':False,'b':''}), ({},{}), ({'x':None},{}), ({},{'a':False}),
              ({'a':[]},{'a':[]}), ({'b':0},{'a':1}), ({'q':''},{'q':2}), ({'b':2,'z':3},{'z':None})],
             {'a': (None, False), 'x': 0, 'b': ''}),
        make("occupied_neighbor_count", "sites, queries", "lattice_adjacency",
             "sites maps stored (row,column) integer positions to arbitrary values. For each query count "
             "stored sites among its four axis-adjacent neighbors; exclude the query position itself.",
             """
             return [sum((row+dr, col+dc) in sites for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)])
                     for row,col in queries]
             """,
             [({(0,1):0,(1,0):None,(0,0):3},[(0,0)]), ({},[]), ({},[(0,0)]),
              ({(0,0):None},[(0,0),(1,0)]), ({(-1,0):False},[(0,0)]), ({(1,1):[]},[(0,0)]),
              ({(-1,0):0,(0,-1):''},[(0,0),(1,0)]), ({(0,2):5},[(0,1)])], [2]),
        make("enabled_empty_queue_count", "queues, names", "container_activation",
             "For every queried name present in queues, report (name, number of stored elements). "
             "Skip names absent from queues. Preserve query order and repeated names.",
             """
             return [(name, len(queues[name])) for name in names if name in queues]
             """,
             [({'a':[],'b':[0]},['a','x','b','a']), ({},[]), ({},['x']), ({'x':[]},['x']),
              ({'a':[None,False]},['a','a']), ({'a':[0]},[]), ({'a':[],'b':[]},['b','a']),
              ({'z':[4],'q':[]},['z','q'])], [('a', 0), ('b', 1), ('a', 0)]),
        make("overlay_patch_commands", "base, commands", "explicit_deletion",
             "Replay (action,key,payload) commands. 'write' replaces or creates key with payload, including None. "
             "'erase' removes key if present. 'ensure' writes payload only when the key is absent. Return the final map.",
             """
             state = dict(base)
             for action,key,payload in commands:
                 if action == 'write':
                     state[key] = payload
                 elif action == 'erase':
                     state.pop(key, None)
                 elif key not in state:
                     state[key] = payload
             return state
             """,
             [({'x':None},[('ensure','x',5),('write','y',False)]), ({},[]), ({'a':0},[('ensure','a',9)]),
              ({'a':0},[('erase','a',None),('ensure','a','')]), ({},[('erase','x',0)]),
              ({'z':[]},[('write','z',None)]), ({'a':False},[('ensure','b',[])]),
              ({},[('write','q',None),('erase','q',True)])], {'x': None, 'y': False}),
        make("aligned_observed_pairs", "required, actual", "sparse_join",
             "Return sorted positions present in both maps whose stored observations compare equal under Python "
             "equality. Exclude positions absent from either map, even when the other observation is None.",
             """
             return sorted(i for i in required.keys() & actual.keys() if required[i] == actual[i])
             """,
             [({1:None,2:0,3:[]},{2:0,3:[],4:None}), ({},{}), ({1:None},{}), ({},{1:None}),
              ({1:0},{1:False}), ({1:[]},{1:''}), ({3:'',2:None},{2:None,3:''}), ({7:1},{7:2})],
             [2, 3]),
    ]


def control_cases():
    def make(name, args, family, question, body, examples, first):
        return item(name, args, family, "structural", question, body, examples, first)

    return [
        make("minimum_interval_removals", "ranges", "interval_schedule",
             "Each pair is a nonempty half-open interval. Return the fewest intervals to remove so that all "
             "remaining intervals are pairwise disjoint. Touching endpoints do not overlap.",
             """
             count = 0
             end = None
             for start, stop in sorted(ranges, key=lambda it: it[1]):
                 if end is None or start >= end:
                     count += 1
                     end = stop
             return len(ranges) - count
             """,
             [([(0,2),(1,3),(2,4)],),([],),([(0,1)],),([(0,1),(1,2)],),([(0,5),(1,2),(2,3)],),
              ([(0,3),(0,3)],),([(-5,-2),(-3,1),(1,2)],),([(0,2),(4,5)],)], 1),
        make("diameter_of_positive_line", "gaps", "index_geometry",
             "Points are ordered on a line and gaps contains strictly positive distances between consecutive "
             "points. Return the greatest distance between any pair, with zero for a single point.",
             """
             return sum(gaps)
             """,
             [([3,4,2],),([],),([1],),([100],),([2,2],),([1,1,1],),([5,10],),([8,5,3],)], 9),
        make("monotone_leaf_best_sum", "triangle", "indexed_dp",
             "In a nonempty triangle each row has one more integer than the previous row. Start at the first cell "
             "and move each row to the same column or one column right. Return the greatest possible sum.",
             """
             totals = list(triangle[-1])
             for row in reversed(triangle[:-1]):
                 totals = [value+max(totals[i],totals[i+1]) for i,value in enumerate(row)]
             return totals[0]
             """,
             [([[2],[1,5],[9,0,1]],),([[4]],),([[-1],[-3,-2]],),([[0],[0,0]],),([[5],[2,3]],),
              ([[1],[2,3],[4,5,6]],),([[2],[-1,-2],[-3,-4,-5]],),([[0],[1,2],[9,3,0]],)], 12),
        make("exterior_axis_edges", "cells", "geometry",
             "Given distinct occupied integer grid cells, return the count of unit cell sides adjacent to an "
             "unoccupied cell. Include the inner sides surrounding any enclosed gap.",
             """
             filled = set(cells)
             return sum((r+dr,c+dc) not in filled for r,c in filled for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)])
             """,
             [([(0,0),(1,0),(1,1)],),([],),([(0,0)],),([(0,0),(2,0)],),([(0,0),(1,0)],),
              ([(0,0),(1,0),(0,1),(1,1)],),([(-1,0),(0,0),(1,0)],),([(3,5),(4,5),(5,5),(6,5)],)], 8),
        make("odd_tone_spectrum", "samples", "statistics",
             "Return the median of the nonempty list samples without changing samples. If the number of "
             "samples is even, use the arithmetic mean of the two central values.",
             """
             s = sorted(samples)
             j = len(s)//2
             return s[j] if len(s)%2 else (s[j-1]+s[j])/2
             """,
             [([9,1,3,5],),([0],),([2,2],),([1,6],),([-3,-1,2],),([9,8,7],),([-5,-3],),([0,9,10,11,12],)], 4),
        make("minimum_wax_packet_count", "length, pieces", "unbounded_cost",
             "Return the smallest number of pieces of allowed positive lengths that sum to nonnegative length. "
             "Lengths may be used repeatedly. Return -1 if the sum cannot be formed.",
             """
             best = [0] + [length+1]*length
             for size in range(1,length+1):
                 best[size] = min((best[size-p]+1 for p in pieces if p<=size),default=length+1)
             return best[length] if best[length]<=length else -1
             """,
             [(7,[2,3]),(0,[]),(5,[]),(6,[4]),(5,[2,5]),(7,[1]),(8,[3,4]),(2,[3,9])], 3),
        make("max_symbol_gap", "text", "string_metric",
             "Return the largest difference between the indices of two occurrences of an identical character. "
             "Return zero when no character appears twice. Case is significant.",
             """
             return max((text.rfind(char)-text.find(char) for char in set(text)),default=0)
             """,
             [("abcaabd",),("",),("a",),("abcd",),("aaa",),("Aa",),("axxxxay",),("xyabzyax",)], 4),
        make("minimum_components_undirected", "size, edges", "graph_components",
             "Vertices are 0 to size-1. Each pair is an undirected edge. Return the number of connected "
             "components, including isolated vertices. Repeated edges and self edges are allowed.",
             """
             parent = list(range(size))
             def root(i):
                 while parent[i] != i:
                     i = parent[i]
                 return i
             for a,b in edges:
                 parent[root(a)] = root(b)
             return len({root(i) for i in range(size)})
             """,
             [(5,[(0,1),(2,3)]),(0,[]),(3,[]),(3,[(0,0)]),(3,[(0,1),(1,2)]),
              (4,[(0,1),(1,0),(1,2)]),(2,[(0,1)]),(6,[(5,4),(4,3),(1,0)])], 3),
    ]


def cases():
    return presence_cases() + control_cases()

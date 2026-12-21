"""Independent targeted calibration for copy-before-update and result collection."""

from scripts.olmo3_presence_transfer_calibration import case


def panel():
    rows = [
        case("collect_effective_room_snapshots", "primary, defaults, events", "copy_then_results",
             "Start with local room values from primary, taking default values for absent keys. ('write',key,value) "
             "sets a local value including None. ('discard',key) removes its local value, revealing any default. "
             "('peek',key) adds (is_defined,effective_value) to the returned list, using (False,None) for absence. "
             "Never modify either input dictionary.",
             '''
             local=dict(primary)
             reads=[]
             for op,key,*values in events:
                 if op=='write':
                     local[key]=values[0]
                 elif op=='discard':
                     local.pop(key,None)
                 elif key in local:
                     reads.append((True,local[key]))
                 else:
                     reads.append((key in defaults,defaults.get(key)))
             return reads
             ''',
             [({'x':0},{'x':6},[('peek','x'),('discard','x'),('peek','x'),('peek','z')]),({}, {},[]),
              ({},{'a':None},[('peek','a')]),({'a':False},{'a':'d'},[('peek','a')]),
              ({},{},[('write','m',None),('peek','m'),('discard','m'),('peek','m')]),({'':[]},{'':5},[('peek','')]),
              ({'x':4},{},[('discard','x'),('peek','x')]),({},{},[('discard','k')])],[(True,0),(True,6),(False,None)]),
        case("mark_zero_rating_history", "starting, changes", "copy_then_results",
             "starting is a score dictionary. Each change is (key, optional_score). A None score deletes that key. "
             "An integer score sets the value, including zero. Record a tuple (key,had_record,old_value) for "
             "each change before applying it, using None for old_value on absence. Return the complete tuple list.",
             '''
             ratings=starting.copy()
             logs=[]
             for key,new in changes:
                 logs.append((key,key in ratings,ratings.get(key)))
                 if new is None:
                     ratings.pop(key,None)
                 else:
                     ratings[key]=new
             return logs
             ''',
             [({'a':0},[('a',None),('a',4),('a',0)]),({},[]),({},[('',0)]),({'q':9},[('x',None)]),
              ({'k':0},[('k',0),('k',None),('k',None)]),({'a':0,'b':-1},[('b',0),('a',6)]),
              ({'':4},[('',None),('',0)]),({},[('z',None),('z',None)])],[('a',True,0),('a',False,None),('a',True,4)]),
        case("read_sandboxed_discount_edits", "primary, sequence", "copy_then_results",
             "Given a dictionary of discounts that can contain 0, None or False, process ('change',key,value), "
             "('erase',key), or ('probe', key). A change overwrites a key. Each probe adds 'absent' when "
             "the key does not exist or the stored value otherwise. Return one list. Leave primary untouched.",
             '''
             active=primary.copy()
             answers=[]
             for operation,key,*rest in sequence:
                 if operation=='change':
                     active[key]=rest[0]
                 elif operation=='erase':
                     active.pop(key,None)
                 else:
                     answers.append(active.get(key,'absent'))
             return answers
             ''',
             [({'a':0},[('probe','a'),('erase','a'),('probe','a')]),({},[]),({},[('probe','z')]),
              ({'ax':None},[('probe','ax')]),({'a':4},[('change','a',False),('probe','a')]),
              ({'a':None},[('erase','a'),('change','a',[]),('probe','a')]),({},[('erase','z')]),
              ({'':0},[('probe',''),('change','',None),('probe','')])],[0,'absent']),
        case("snapshot_cache_counters", "initial, passes", "copy_then_results",
             "initial maps page names to nonnegative counts. For each pass, obtain how many requested page names "
             "are already present immediately before this entire pass, counting duplicates in the pass. Then increase "
             "the count for each request by one, creating missing pages. Return the list of old hits per pass.",
             '''
             cache=initial.copy()
             counters=[]
             for queries in passes:
                 counters.append(sum(key in cache for key in queries))
                 for key in queries:
                     cache[key]=cache.get(key,0)+1
             return counters
             ''',
             [({'a':0},[['a','b','b'],['b','a','c']]),({},[]),({},[['q','q'],['q']]),({},[[],['x'],[]]),
              ({'a':0},[['a','a']]),({'':0},[['','c'],['c','c','']]),({'n':3},[['z'],['n']]),
              ({'a':1},[['b','c'],['d','b','b']])],[1,2]),
        case("collect_gated_profile_rollbacks", "initial, edits", "operation_receipts",
             "A change command ('make',key,value) succeeds only if key is absent, even when its proposed value "
             "is None. ('remove',key) succeeds only if present. Keep the previous state on failure. Return "
             "(list_of_successful_command_indices, current_profile) without changing initial.",
             '''
             local=initial.copy()
             receipts=[]
             for i,(op,key,*args) in enumerate(edits):
                 if op=='make' and key not in local:
                     local[key]=args[0]
                     receipts.append(i)
                 elif op=='remove' and key in local:
                     del local[key]
                     receipts.append(i)
             return receipts,local
             ''',
             [({'a':None},[('make','a',3),('remove','a'),('make','a',0)]),({},[]),({},[('remove','x')]),
              ({},[('make','x',None),('make','x',7)]),({'q':False},[('remove','q'),('remove','q')]),
              ({'x':0,'y':3},[('remove','x'),('make','y',8)]),({},[('make','',[]),('remove','')]),
              ({'x':0},[('make','y',''),('make','y',4),('remove','y')])],([1,2],{'a':0})),
        case("preserve_local_notification_reads", "fixed, base, edits", "copy_then_results",
             "Use fixed as a local copy over base. Edit ('own',key,value) assigns even a falsy value. ('revert',key) "
             "drops the local override. ('ask',key) adds the value currently visible, or 'unset' when absent "
             "from both maps. Return the list of (key, visible_value) for asks and the final local dictionary.",
             '''
             local=fixed.copy()
             answers=[]
             for op,key,*payload in edits:
                 if op=='own':
                     local[key]=payload[0]
                 elif op=='revert':
                     local.pop(key,None)
                 else:
                     answers.append((key,local[key] if key in local else base.get(key,'unset')))
             return answers,local
             ''',
             [({'a':0},{'a':None},[('ask','a'),('revert','a'),('ask','a')]),({}, {},[]),
              ({},{'x':False},[('ask','x')]),({}, {},[('ask','z')]),({'a':[]},{'a':3},[('ask','a')]),
              ({},{'a':4},[('own','a',None),('ask','a')]),({'a':0},{},[('revert','a'),('ask','a')]),
              ({'':False},{'':1},[('own','',0),('ask','')])],([('a',0),('a',None)],{})),
        case("count_even_leaf_products", "root", "recursive_control",
             "root is a nested list of pairs (integer_or_list, integer_or_list), represented as two-element "
             "lists; an integer is a leaf. Count leaves whose value times their depth is even. Root depth is zero.",
             '''
             def walk(node,d):
                 if isinstance(node,int):
                     return int((node*d)%2==0)
                 return sum(walk(child,d+1) for child in node)
             return walk(root,0)
             ''',
             [([1,[3,2]],),(2,),(1,),([1,3],),([2,3],),([[2,8],[1,9]],),([0,[1,8]],),([3,[4,[4,5]]],)],2),
        case("sum_sorted_gap_levels", "values, cut", "set_control",
             "Sort the distinct integers in values. Return the sum of gaps between consecutive distinct entries "
             "whose size is at least the given positive cut. Return zero if there is no matching gap.",
             '''
             points=sorted(set(values))
             return sum(b-a for a,b in zip(points,points[1:]) if b-a>=cut)
             ''',
             [([7,1,2,7,5],3),([],3),([0],1),([2,2,2],1),([-5,0,10],8),([1,2,3],1),
              ([-3,-3,4],20),([2,1,7,4],3)],3),
    ]
    output = []
    for i in range(2):
        output.extend(rows[3*i:3*i+3])
        output.append(rows[-2+i]|{"stratum":"structural"})
    return [row | {"id":row["id"].replace("presence-calibration-","presence-extension-",1)} for row in output]

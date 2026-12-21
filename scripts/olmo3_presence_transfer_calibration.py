"""Old-style code prompts with explicit presence/value counterexamples."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def case(name, args, family, question, body, samples, anchor):
    row = program(name, args, family, "presence", question, body, samples, anchor)
    return row | {"id":f"presence-calibration-{name}"}


def presence_cases():
    return [
        case("audit_opening_balances", "events", "registration",
             "Accounts start absent. ('open',name,balance) creates an account only if absent. ('add',name,n) "
             "adds n only to an existing account. ('close',name) removes the account if present. Return "
             "(ignored_count, balances), counting every open on an existing account or add to an absent account. "
             "Closing an absent account is allowed and does not increase the count.",
             '''
             balances = {}
             ignored = 0
             for action,name,*amount in events:
                 if action=='open' and name not in balances:
                     balances[name]=amount[0]
                 elif action=='add' and name in balances:
                     balances[name]+=amount[0]
                 elif action=='close':
                     balances.pop(name,None)
                 else:
                     ignored+=1
             return ignored,balances
             ''',
             [([('open','a',0),('open','a',9),('add','a',2),('add','b',0)],),([],),([('close','q')],),
              ([('open','a',-2),('add','a',2),('add','a',9)],),([('open','x',3),('close','x'),('add','x',4)],),
              ([('open','a',5),('close','a'),('open','a',0)],),([('add','q',0)],),
              ([('open','',0),('add','',-7),('open','b',5),('close','b')],)],(2,{'a':2})),
        case("tentative_label_edits", "initial, edits", "transaction",
             "Start from an initial dictionary. Each edit is (key, old, new). Apply an edit only if key exists "
             "and its current value equals old. On acceptance replace it with new, including None. "
             "Return (updated_dictionary, indices_of_rejected_edits). The original dictionary must stay untouched.",
             '''
             result = initial.copy()
             rejected = []
             for i,(key,old,new) in enumerate(edits):
                 if key in result and result[key]==old:
                     result[key]=new
                 else:
                     rejected.append(i)
             return result,rejected
             ''',
             [({'a':None},[('b',None,5),('a',None,0),('a',0,7)]),({},[]),({},[('x',None,None)]),
              ({'x':0},[('x',None,3),('x',0,None)]),({'':False},[('',False,'')]),({'a':3},[('a',4,5)]),
              ({'x':''},[('x','',''),('x','',False)]),({'a':1},[('a',1,None),('a',None,None)])],({'a':7},[0])),
        case("drop_joint_warehouse_claims", "claims, releases", "transaction",
             "claims maps station names to integer quotas, including zero. Each requested release consists of two names. "
             "It succeeds only if both are currently present, and deletes both names. Equal names require just one "
             "existing record. Failed requests change nothing. Return (flags, remaining_claims), leaving claims untouched.",
             '''
             left=claims.copy()
             flags=[]
             for a,b in releases:
                 success=a in left and b in left
                 flags.append(success)
                 if success:
                     for key in {a,b}:
                         del left[key]
             return flags,left
             ''',
             [({'a':0,'b':0},[('a','z'),('a','b'),('a','a')]),({},[]),({},[('','')]),({'a':0},[('a','a')]),
              ({'a':0,'b':1},[('b','a')]),({'a':4,'b':-1},[('a','z')]),({'x':2},[('x','y'),('x','x')]),
              ({'x':3,'a':0,'b':0},[('a','b'),('x','x')])],([False,True,False],{})),
        case("register_once_per_lifetime", "events", "registration",
             "A desk handles ('join',person,level), ('clear',person), and ('read',person). The first join since "
             "the last clear records a level, any subsequent join while present is ignored. clear only discards "
             "the record. Return a list of (person, level) for reads of existing people. Missing reads produce no entry.",
             '''
             current={}
             found=[]
             for op,p,*fields in events:
                 if op=='join':
                     current.setdefault(p,fields[0])
                 elif op=='clear':
                     current.pop(p,None)
                 elif p in current:
                     found.append((p,current[p]))
             return found
             ''',
             [([('join','a',None),('join','a',3),('read','a'),('clear','a'),('read','a')],),([],),
              ([('read','a')],),([('join','q',0),('read','q'),('read','q')],),
              ([('join','q',''),('clear','q'),('join','q',2),('read','q')],),
              ([('clear','a'),('join','b',False),('read','b')],),([('join','a',1),('join','b',4),('read','a')],),
              ([('join','',[]),('join','',8),('read','')],)], [('a',None)]),
        case("copy_effective_display_settings", "fallback, local, updates", "precedence",
             "Start from a local mapping and a fallback mapping. Each update is ('set',key,value), ('clear',key) "
             "which removes only the local setting, or ('get',key). For each get return the effective value, local "
             "when explicitly set, otherwise fallback, otherwise the string 'unknown'. Return only the list of gets.",
             '''
             overlay=dict(local)
             answers=[]
             for op,key,*values in updates:
                 if op=='set':
                     overlay[key]=values[0]
                 elif op=='clear':
                     overlay.pop(key,None)
                 else:
                     answers.append(overlay[key] if key in overlay else fallback.get(key,'unknown'))
             return answers
             ''',
             [({'a':3},{'a':0},[('get','a'),('clear','a'),('get','a')]),({}, {},[('get','b')]),({}, {},[]),
              ({'a':None},{},[('get','a')]),({}, {},[('set','a',None),('get','a')]),({'':7},{'':''},[('get','')]),
              ({'key':False},{'key':[]},[('clear','key'),('get','key')]),
              ({'a':3},{},[('clear','a'),('set','a',None),('get','a')])],[0,3]),
        case("track_backup_slot_fill", "commands", "installation",
             "The registry begins empty. ('slot',key) installs a blank slot only if that key does not exist. "
             "('fill',key,value) changes a slot only if it exists, regardless of its payload. ('remove',key) deletes it. "
             "Use None for each new blank slot. Return (number_of_failed_fills, registry).",
             '''
             slots={}
             misses=0
             for op,key,*fields in commands:
                 if op=='slot':
                     slots.setdefault(key,None)
                 elif op=='remove':
                     slots.pop(key,None)
                 elif key in slots:
                     slots[key]=fields[0]
                 else:
                     misses+=1
             return misses,slots
             ''',
             [([('slot','a'),('fill','a',0),('slot','a'),('fill','x',7)],),([],),([('fill','a',None)],),
              ([('slot','a'),('fill','a',False),('fill','a','')],),([('slot',''),('remove',''),('fill','',2)],),
              ([('slot','a'),('fill','a',3),('remove','a'),('slot','a')],),([('remove','z')],),
              ([('slot','a'),('slot','b'),('fill','b',None),('fill','a',3)],)],(1,{'a':0})),
        case("exchange_prepaid_cell_values", "board, commands", "transaction",
             "board maps cells to values, which can be zero or None. Each command names two cells. Swap the values "
             "only if both entries exist, including a cell named twice. Return (result_dictionary, skipped_count).",
             '''
             result=board.copy()
             skipped=0
             for a,b in commands:
                 if a in result and b in result:
                     result[a],result[b]=result[b],result[a]
                 else:
                     skipped+=1
             return result,skipped
             ''',
             [({'a':None,'b':4},[('a','b'),('q','a'),('a','a')]),({},[]),({},[('a','a')]),({'a':0},[('a','a')]),
              ({'a':0,'b':0},[('a','b')]),({'a':3,'b':False},[('a','b'),('a','b')]),
              ({'b':False},[('a','b'),('b','b')]),({'a':[],'b':{}},[('a','b')])],({'a':4,'b':None},1)),
        case("install_defaults_without_overwrite", "initial, batches", "precedence",
             "Given a dictionary and batches of pairs (key,value), install each entry only when key is absent. "
             "Return a pair of the final dictionary and a list with the number newly installed in each batch. "
             "Process each batch in given order, including duplicates within the batch.",
             '''
             result=initial.copy()
             counts=[]
             for batch in batches:
                 n=0
                 for key,value in batch:
                     if key not in result:
                         result[key]=value
                         n+=1
                 counts.append(n)
             return result,counts
             ''',
             [({'a':0},[[('a',9),('b',None),('b',2)],[],[('c',False)]]),({},[]),({},[[]]),
              ({},[[('a',0)],[('a',3)]]),({'a':None},[[('b',3),('a','')]]),({},[[('',False),('',7)]]),
              ({'x':[]},[[('x',9),('y',8)],[('z',7),('y',6)]]),({'k':9},[[],[('k',4)]])],
             ({'a':0,'b':None,'c':False},[1,0,1])),
        case("resolve_disjoint_toggle_registry", "events", "state",
             "Start empty. ('store',key,value) always writes a value. ('toggle',key) deletes an existing key "
             "or creates a key with value False if absent. ('invert',key) logically negates an existing bool "
             "but does nothing for an absent key. Return the resulting dictionary. All stored values are bool.",
             '''
             out={}
             for op,key,*values in events:
                 if op=='store':
                     out[key]=values[0]
                 elif op=='toggle':
                     if key in out:
                         del out[key]
                     else:
                         out[key]=False
                 elif key in out:
                     out[key]=not out[key]
             return out
             ''',
             [([('store','x',False),('toggle','x'),('invert','x'),('toggle','y'),('invert','y')],),([],),
              ([('toggle','a'),('toggle','a')],),([('invert','a')],),([('store','a',True),('invert','a')],),
              ([('store','a',False),('invert','a')],),([('toggle',''),('invert',''),('toggle','')],),
              ([('store','x',True),('toggle','q'),('store','q',True)],)],{'y':True}),
        case("apply_guarded_counter_moves", "initial, moves", "transaction",
             "initial maps existing names to nonnegative balances. Move (a,b,k) transfers k units from a to b "
             "only if both names exist and a has at least k. Names survive zero balance. Valid equal-name or "
             "zero-unit moves are successful no-ops. Return (accepted_count, final_dict).",
             '''
             balances=initial.copy()
             accepted=0
             for a,b,k in moves:
                 if a in balances and b in balances and balances[a]>=k:
                     balances[a]-=k
                     balances[b]+=k
                     accepted+=1
             return accepted,balances
             ''',
             [({'a':3,'b':0},[('a','b',3),('a','b',0),('a','z',0)]),({},[]),({},[('a','a',0)]),
              ({'a':0},[('a','a',1),('a','a',0)]),({'a':7},[('a','a',4)]),
              ({'a':4,'b':8},[('b','a',3),('a','b',10)]),({'x':1,'q':0},[('q','x',1)]),
              ({'a':0,'b':4},[('b','a',1),('a','b',1),('a','b',0)])],(2,{'a':0,'b':3})),
        case("drop_mismatched_parameter_values", "stored, expected", "comparison",
             "Return (missing, unequal, retained), all as lists of keys in expected's insertion order. "
             "A key in expected but absent from stored is missing. A present key is retained when current "
             "and expected values are equal, otherwise unequal. Values can be zero, empty strings, or None.",
             '''
             missing,unequal,retained=[],[],[]
             for key,value in expected.items():
                 if key not in stored:
                     missing.append(key)
                 elif stored[key]!=value:
                     unequal.append(key)
                 else:
                     retained.append(key)
             return missing,unequal,retained
             ''',
             [({'a':None,'b':0},{'a':None,'b':7,'c':None}),({},{}),({}, {'':0}),({'a':0},{'a':0}),
              ({'a':'','b':None},{'a':None,'b':''}),({'a':7,'b':0},{'b':0,'a':0}),
              ({'q':7},{'a':None,'b':0}),({'a':[],'b':{}},{'b':{},'a':[]})],(['c'],['b'],['a'])),
        case("reapply_pending_latch_defaults", "default, changes", "precedence",
             "A change (key,value) adds or replaces a local override, including None. A one-element tuple "
             "(key,) clears that override and exposes the original default again. After each change return "
             "the number of keys with effective value exactly None. Absent keys do not count.",
             '''
             local={}
             answer=[]
             for key,*values in changes:
                 if values:
                     local[key]=values[0]
                 else:
                     local.pop(key,None)
                 state=default|local
                 answer.append(sum(value is None for value in state.values()))
             return answer
             ''',
             [({'a':None},[('a',0),('b',None),('a',),('c',)]),({},[]),({},[('a',),('a',None)]),
              ({'x':0},[('x',None),('x',),('x',)]),({'q':None},[('other',False)]),
              ({'x':False},[('x',None),('x',''),('x',)]),
              ({'a':None,'b':None},[('a',2),('a',None),('b',3)]),({}, [('q',None),('q',None),('q',)])],[0,1,2,2]),
    ]


def structural_cases():
    return [
        case("furthest_binary_maze_cell", "maze, start", "grid",
             "From an open starting cell, move by shared sides between zero-valued cells of a rectangular binary "
             "maze. Return the largest shortest-path distance to a reachable cell. An empty maze or blocked start "
             "returns -1. A starting cell alone has distance zero.",
             '''
             if not maze or not maze[0] or maze[start[0]][start[1]]:
                 return -1
             frontier=[start]
             seen={start}
             level=-1
             while frontier:
                 following=[]
                 for a,b in frontier:
                     for i,j in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                         if 0<=i<len(maze) and 0<=j<len(maze[0]) and not maze[i][j] and (i,j) not in seen:
                             seen.add((i,j))
                             following.append((i,j))
                 level+=1
                 frontier=following
             return level
             ''',
             [([[0,0,1],[0,0,0]],(0,0)),([], (0,0)),([[]],(0,0)),([[1]],(0,0)),([[0]],(0,0)),
              ([[0,1,0]],(0,0)),([[0],[0],[0]],(2,0)),([[0,1],[0,0]],(1,0))],3),
        case("smallest_full_cost_for_split", "values", "partition",
             "Split values into two nonempty contiguous groups. Return the minimum absolute difference between "
             "their sums. Return None if there are fewer than two entries.",
             '''
             return min((abs(sum(values[:i])-sum(values[i:])) for i in range(1,len(values))),default=None)
             ''',
             [([1,4,2],),([],),([8],),([0,0],),([-2,7],),([-3,-4,-5],),([1,2,3],),([9,-8,7,-6],)],3),
        case("trim_balanced_perimeter", "text", "strings",
             "While a string has at least two characters and its first and last characters are equal, remove "
             "exactly those two characters. Return the remaining string.",
             '''
             lo,hi=0,len(text)
             while hi-lo>=2 and text[lo]==text[hi-1]:
                 lo+=1
                 hi-=1
             return text[lo:hi]
             ''',
             [("abbaca",),("",),("x",),("aa",),("aabbaa",),("ab",),("abbbcba",),("abca",)],"bbac"),
        case("total_first_run_lengths_per_height", "heights", "scan",
             "For each distinct height, record the length of its first contiguous run in heights. "
             "Return a mapping from height to that first run's length. Ignore later runs of the same height.",
             '''
             from itertools import groupby
             out={}
             for height,run in groupby(heights):
                 count=sum(1 for _ in run)
                 out.setdefault(height,count)
             return out
             ''',
             [([1,1,2,1,1,1],),([],),([0],),([-1,-1],),([4,2,2,4],),([3,3,3,3],),
              ([1,2,3,4],),([1,1,2,2,1,0,0],)],{1:2,2:1}),
    ]


def panel():
    presence = presence_cases()
    controls = [case | {"stratum":"structural"} for case in structural_cases()]
    return [case for group in zip(presence[::3],presence[1::3],presence[2::3],controls,strict=True) for case in group]

"""Held prospective control-flow programs and independently authored neutral guards."""

from scripts.olmo3_alternate_zone_transfer_programs import program
from scripts.olmo3_presence_transfer_holdout import control_cases


def item(name,args,family,mode,question,body,examples,anchor):
    row=program(name,args,family,mode,question,body,examples,anchor)
    return row|{"id":f"control-check-{name}","pair":name,"mode":mode,"author_group":"reentry_program_author"}


def prospective():
    values=[
        item("visible_drift_checkpoint_pairs","moves, radius","drift","reentry",
             "Start at coordinates (0,0). Every pair (dx,dy) changes both signed coordinates. Return the "
             "pairs (1-based step, x+y) from all positions whose Manhattan distance from zero is at most radius, "
             "in chronological order. Distance is abs(x)+abs(y).",
             '''
             out=[]
             x=y=0
             for i,(dx,dy) in enumerate(moves,1):
                 x,y=x+dx,y+dy
                 if abs(x)+abs(y)<=radius:
                     out.append((i,x+y))
             return out
             ''',
             [([(5,0),(-5,1),(4,0),(-4,-1)],2),([],0),([(1,0)],0),([(2,1)],3),
              ([(-3,4),(2,-4),(1,0)],1),([(0,0),(0,-3),(0,3)],0),
              ([(2,2),(-1,0),(-1,0)],3),([(0,5),(0,-2)],2)],[(2,1),(4,0)]),
        item("resettable_checkpoint_counts","events, limit","reset","reentry",
             "Maintain a running total initially zero. Each integer event is added to the total. A None event "
             "resets it to zero and is not itself a checkpoint. Return all original zero-based indices of integer "
             "checkpoints at which the resulting total is at most limit.",
             '''
             total=0
             accepted=[]
             for i,event in enumerate(events):
                 if event is None:
                     total=0
                 else:
                     total+=event
                     if total<=limit:
                         accepted.append(i)
             return accepted
             ''',
             [([5,None,1,8,-9],2),([],0),([None],0),([0,None,0],-1),
              ([4,None,-1,-3],0),([2,1,2,None,2],2),([None,4,-6,None,1],0),([1,2,None],1)],[2,4]),
        item("per_route_fee_checks","charges, ceiling","per_key","reentry",
             "Each entry (route, amount) adds a signed amount to that route's own balance from zero. "
             "An entry qualifies if its route's balance after the change is at most ceiling. Return a "
             "list of the route names for all qualifying entries, keeping duplicates and order.",
             '''
             balances={}
             answer=[]
             for name,delta in charges:
                 balances[name]=balances.get(name,0)+delta
                 if balances[name]<=ceiling:
                     answer.append(name)
             return answer
             ''',
             [([('a',5),('b',1),('a',-8),('b',7)],2),([],0),([('a',0)],-1),([('b',9),('b',-9)],0),
              ([('a',0),('a',0)],0),([('x',3),('q',-2),('x',-4)],-1),
              ([('',5),('',-3),('',-2)],1),([('a',1),('b',1)],0)],['b','a']),
        item("longest_prefix_inside_band","values, lower, upper","interval_prefix","reentry",
             "After each signed value, form the cumulative sum including that value. Return the largest nonempty "
             "prefix length whose cumulative sum lies in the inclusive interval from lower to upper, or zero "
             "if there is no qualifying prefix.",
             '''
             total=longest=0
             for i,value in enumerate(values,1):
                 total+=value
                 if lower<=total<=upper:
                     longest=i
             return longest
             ''',
             [([4,-3,6,-5],0,2),([],0,1),([0],1,7),([8],8,8),([-2,6,-1],1,4),
              ([3,3,3],4,7),([-2,-3,4,2],-1,0),([1,-1,1,-1],0,0)],4),
        item("overload_streak_ends","values, limit","range_streak","reentry",
             "A zero-based position is good if its running total including the current signed value is at most "
             "limit. Return the last index of every maximal contiguous run of good positions in their original order.",
             '''
             good=[]
             total=0
             for i,value in enumerate(values):
                 total+=value
                 good.append(total<=limit)
             return [i for i in range(len(good)) if good[i] and (i==len(good)-1 or not good[i+1])]
             ''',
             [([1,2,-3,1,9,-10],2),([],0),([3],4),([4],3),([1,1,1],2),
              ([-3,5,-2,5,-7],0),([0,0,1,-1],0),([1,-1,1,-1],0)],[0,3,5]),
        item("eligible_wave_offsets","positions, maximum","alternating_state","reentry",
             "Scan the integers in order. Start total at zero and alternately add and subtract each value, "
             "starting with addition. Return all one-based positions where the absolute total is at most maximum.",
             '''
             total=0
             answer=[]
             for i,value in enumerate(positions,1):
                 total+=value if i%2 else -value
                 if abs(total)<=maximum:
                     answer.append(i)
             return answer
             ''',
             [([5,4,9,10],2),([],0),([7],6),([6],6),([0,9,-9,-18],0),
              ([2,2,2,2],1),([-3,-4,0,-3],2),([1,1,1],0)],[2,4]),
        item("terminate_coupled_battery_scan","load, heat, limit","first_bad","halt",
             "Scan paired load and heat contributions in order. Add both to their running totals before checking. "
             "Once their sum first exceeds limit, stop immediately. Return the number of positions accepted before "
             "that point. Both sequences have equal length and entries can be signed.",
             '''
             balance=matched=0
             for a,b in zip(load,heat):
                 balance+=a+b
                 if balance>limit:
                     break
                 matched+=1
             return matched
             ''',
             [([1,5,-9],[1,0,0],4),([],[],2),([1],[2],3),([8],[0],2),([2,-2],[2,-1],4),
              ([4,-6],[0,0],3),([-1,-2],[3,0],2),([1,3,-4],[2,0,0],5)],1),
        item("longest_unbroken_pressure_run","counts, ceiling","first_gap","halt",
             "As long as the prefix pressure stays at or below ceiling, report each cumulative pressure after "
             "adding the current signed amount. The first pressure above ceiling ends reporting even when "
             "later pressure would drop. Return the reported list.",
             '''
             total=0
             result=[]
             for count in counts:
                 total+=count
                 if total>ceiling:
                     break
                 result.append(total)
             return result
             ''',
             [([1,2,-3,1],2),([],2),([3],2),([3],3),([-1,0,2],0),([0,0,0],0),
              ([2,-3,3,3],2),([1,-4,2,3],1)],[1]),
    ]
    control=control_cases()
    values.extend({**control[i],"author_group":"independent_previous_author","pair":control[i]["function"],
                   "mode":"neutral"} for i in (0,3,4,7))
    return values

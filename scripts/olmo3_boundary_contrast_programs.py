"""Paired arithmetic eligibility and independent execution-preservation programs."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def pair(split,name,args,family,description,body,samples,anchors):
    output=[]
    for i,(variant,relation,op) in enumerate((("inclusive","at most","<="),("strict","strictly less than","<"))):
        item=program(name,args,family,"boundary",description.replace("@RELATION@",relation),
                     body.replace("@OP@",op),samples,anchors[i])
        output.append(item|{"id":f"boundary-{split}-{name}-{variant}","pair":name,"side":variant})
    return output


def training():
    return [
        *pair("train","step_meter_range_sum","values, limit","adjacent_arithmetic",
              "Add values[i] over all indices i greater than zero such that the absolute difference "
              "between values[i] and values[i-1] is @RELATION@ limit. Return the sum.",
              '''
              return sum(b for a,b in zip(values,values[1:]) if abs(b-a) @OP@ limit)
              ''',
              [([2,4,7,5],2),([],1),([3],0),([4,4,4],0),([-5,-2,-4,0],3),
               ([2,4,6,8],2),([1,9,2],1),([7,6,8],2)],(9,0)),
        *pair("train","book_room_overflow_checks","charges, limit","stateful_arithmetic",
              "Start spent at zero. Process charges in order. Accept a charge only if "
              "spent plus this charge is @RELATION@ limit. A rejected charge changes nothing. "
              "Return (the list of acceptance booleans, final spent). Charges may be negative.",
              '''
              spent=0
              flags=[]
              for charge in charges:
                  keep=spent+charge @OP@ limit
                  flags.append(keep)
                  if keep:
                      spent+=charge
              return flags,spent
              ''',
              [([2,3,-2,2],5),([],0),([0],0),([2,2,2],2),([-1,1,1],0),
               ([5,0,-3,3],5),([9,-1,3],4),([1,1,-2,2,2],2)],
              (([True,True,True,True],5),([True,False,True,True],2))),
        *pair("train","gauge_triple_count_first","values, limit","window_arithmetic",
              "For each contiguous window of exactly three elements, the numeric spread is largest minus smallest. "
              "Count windows whose spread is @RELATION@ limit. Return (count, earliest starting index), using "
              "-1 for the starting index if no window qualifies.",
              '''
              indices=[i for i in range(len(values)-2)
                       if max(values[i:i+3])-min(values[i:i+3]) @OP@ limit]
              return len(indices),indices[0] if indices else -1
              ''',
              [([0,3,1,4,2],3),([],1),([2,2],0),([2,2,2],0),([-3,-1,-2,-3],2),
               ([2,0,1,0],2),([2,5,2],1),([3,1,4,4,3],3)],((3,0),(0,-1))),
        *pair("train","split_consecutive_loads","values, limit","adjacent_state",
              "Split values into contiguous runs. Two neighboring values belong to the same run "
              "exactly when their absolute difference is @RELATION@ limit. Return the run lengths in order.",
              '''
              if not values:
                  return []
              out=[1]
              for a,b in zip(values,values[1:]):
                  if abs(a-b) @OP@ limit:
                      out[-1]+=1
                  else:
                      out.append(1)
              return out
              ''',
              [([2,4,3,8],2),([],2),([5],9),([1,1,1],0),([2,4,6,4],2),
               ([-1,0,-1,0],1),([1,0,1],2),([1,1,3,2],0)],([3,1],[1,2,1])),
    ]


def prospective():
    return [
        *pair("check","eligible_cable_reach","n, connections, origin, limit","graph",
              "There are nodes numbered 0 through n-1. Every connection is an undirected edge (a,b,weight). "
              "An edge may be used if its weight is @RELATION@ limit. Return how many nodes can be "
              "reached from origin using only usable edges, including origin.",
              '''
              seen={origin}
              frontier=[origin]
              for u in frontier:
                  for a,b,w in connections:
                      if w @OP@ limit and u in (a,b):
                          v=b if u==a else a
                          if v not in seen:
                              seen.add(v)
                              frontier.append(v)
              return len(seen)
              ''',
              [(4,[(0,1,4),(1,2,3),(2,3,4)],0,4),(1,[],0,1),(3,[],1,0),
               (3,[(0,1,0),(1,2,0)],0,0),(4,[(0,2,9),(1,2,3),(2,3,1)],1,3),
               (3,[(0,1,3),(0,2,1)],0,3),(3,[(0,0,0),(1,2,1)],0,1),
               (3,[(0,1,-1),(1,2,0)],0,0)],(4,1)),
        *pair("check","count_small_positive_pair_sums","values, limit","pairs",
              "Count index pairs i < j whose sum is positive and @RELATION@ limit. Equal values at "
              "different indices contribute distinct pairs.",
              '''
              from itertools import combinations
              return sum(0<a+b and a+b @OP@ limit for a,b in combinations(values,2))
              ''',
              [([1,2,3,3],4),([],0),([1],3),([0,0,0],0),([-2,0,2,4],2),
               ([-1,-1,2,2],1),([4,4,4],8),([2,2,2,2],3)],(3,1)),
        *pair("check","quantized_total_prefixes","values, limit","prefix",
              "Keep a running sum of values in order. Return prefix lengths 1,2,... whose running sum "
              "is @RELATION@ limit. Include the full length when appropriate and omit the empty prefix.",
              '''
              result=[]
              total=0
              for i,x in enumerate(values,1):
                  total+=x
                  if total @OP@ limit:
                      result.append(i)
              return result
              ''',
              [([2,-1,1,2],2),([],0),([0],0),([3,0,0],3),([-3,-4,6],-1),
               ([2,1,-4,3],0),([4,2,6],1),([-4,2,2,8],0)],([1,2,3],[2])),
        *pair("check","alternating_tile_weight_border","board, limit","grid_arithmetic",
              "For each side-adjacent pair of cells in a rectangular integer matrix, count the pair once "
              "if one value is odd and the other is even and their absolute difference is @RELATION@ limit. "
              "Return zero on an empty matrix.",
              '''
              hits=0
              for r,row in enumerate(board):
                  for c,value in enumerate(row):
                      for i,j in ((r+1,c),(r,c+1)):
                          if i<len(board) and j<len(row):
                              other=board[i][j]
                              hits+=value%2!=other%2 and abs(value-other) @OP@ limit
              return hits
              ''',
              [([[0,1],[4,1]],3),([],0),([[]],1),([[2]],0),([[0,1,0]],1),
               ([[-4,-1],[-3,2]],3),([[0,0],[1,1]],2),([[1,8],[3,5]],4)],(2,1)),
        program("paint_stacked_shields","commands","containers","control",
                "Start with an empty list. Each ('put',v) appends v and each ('pull',) removes the last "
                "entry if one exists. Return the remaining list.",
                '''
                result=[]
                for op,*parts in commands:
                    if op=='put':
                        result.append(parts[0])
                    elif result:
                        result.pop()
                return result
                ''',
                [([('put',0),('put',None),('pull',)],),([],),([('pull',)],),([('put',4)],),
                 ([('put',3),('pull',),('pull',)],),([('put',[]),('put',False)],),
                 ([('pull',),('put',0),('pull',)],),([('put',9),('put',1)],)],[0]),
        program("multiply_alternating_triangle_arms","edge","arithmetic","control",
                "Return the product of all positive odd integers up to and including edge. If no such "
                "integer exists return one.",
                '''
                answer=1
                for i in range(1,edge+1,2):
                    answer*=i
                return answer
                ''',[(5,),(0,),(-2,),(1,),(2,),(3,),(8,),(9,)],15),
        program("root_shared_leaf_counts","children","trees","control",
                "Tree vertices are indexed by children, starting with the root at zero. Return the number "
                "of leaves reachable from the root, or zero for an empty tree.",
                '''
                if not children:
                    return 0
                def walk(root):
                    return sum(walk(v) for v in children[root]) if children[root] else 1
                return walk(0)
                ''',
                [([[1,2],[3],[],[]],),([],),([[]],),([[1],[2],[]],),([[1,2],[],[]],),
                 ([[1,2,3],[],[],[]],),([[1],[2,3],[],[]],),([[1,3],[2],[],[4],[]],)],2),
        program("fractional_change_components","left, right","arithmetic","control",
                "Return the numerator and positive denominator of the reduced rational left divided by right. "
                "right is a nonzero integer.",
                '''
                from math import gcd
                g=gcd(left,right)
                sign=1 if right>0 else -1
                return sign*left//g,abs(right)//g
                ''',[(6,8),(0,4),(1,-2),(-4,-6),(2,2),(-3,9),(20,4),(2,7)],(3,4)),
    ]

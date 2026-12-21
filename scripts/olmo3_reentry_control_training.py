"""Training-only reciprocal control-flow contracts for nonmonotone arithmetic loops."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def pair(name,args,family,question,body,examples,anchors):
    outputs=[]
    for i,(mode,clause,command) in enumerate((
        ("reentry","Return results for all qualifying positions.","continue"),
        ("halt","Stop the scan at the first unqualified position and omit it and all later positions.","break"))):
        record=program(name,args,family,mode,question.replace("@RULE@",clause),
                       body.replace("@SKIP@",command),examples,anchors[i])
        outputs.append(record|{"id":f"control-train-{name}-{mode}","pair":name,"mode":mode})
    return outputs


def training():
    return [
        *pair("track_archive_charge_prefixes","charges, ceiling","charge_prefix",
              "Scan signed charges in order. Each position has a 1-based index and a cumulative total "
              "including every charge examined. A position qualifies when its total is at most ceiling. "
              "@RULE@ The function returns the qualifying indices in scan order.",
              '''
              positions=[]
              total=0
              for i,value in enumerate(charges,1):
                  total+=value
                  if total>ceiling:
                      @SKIP@
                  positions.append(i)
              return positions
              ''',
              [([4,-4,1,8,-9],2),([],1),([5],2),([1],2),([2,3,-7,2],2),([-2,7,-5],-1),
               ([4,-4,4,-4],0),([2,2,2],4)],([2,3,5],[])),
        *pair("measure_open_credit_lengths","deltas, floor","credit_recovery",
              "Starting at balance zero, add each signed delta before testing that position. Qualifying "
              "positions have balance at least floor. @RULE@ Return the sum of the 1-based lengths of "
              "the qualifying prefixes, with zero if none qualify.",
              '''
              total=0
              answer=0
              for i,delta in enumerate(deltas,1):
                  total+=delta
                  if total<floor:
                      @SKIP@
                  answer+=i
              return answer
              ''',
              [([-3,5,-8,10],1),([],0),([8],8),([-1],1),([0,0,0],0),([1,-2,4],1),
               ([-3,-1,2,5,-9],-2),([4,-2,3],3)],(6,0)),
        *pair("weighted_voltage_prefix_codes","pairs, limit","weighted_prefix",
              "Scan pairs (reading, multiplier) in order, adding their product to a signed running total. "
              "A position qualifies if the absolute running total is at most limit. @RULE@ Return the actual "
              "running totals at qualifying positions in scan order.",
              '''
              total=0
              out=[]
              for reading,weight in pairs:
                  total+=reading*weight
                  if abs(total)>limit:
                      @SKIP@
                  out.append(total)
              return out
              ''',
              [([(3,3),(-2,4),(5,2),(-6,2)],2),([],0),([(3,2)],5),([(1,-2)],2),
               ([(0,8),(8,-1),(8,1)],0),([(-4,2),(5,2),(-2,1)],3),
               ([(3,1),(4,1),(8,-1),(1,1)],4),([(2,0),(2,1)],1)],([1,-1],[])),
        *pair("sample_mirrored_debt_slots","fees, maximum","reverse_balance",
              "Starting at zero, scan fees from right to left and add each fee before checking its original "
              "position. A position qualifies when the resulting balance is at most maximum. @RULE@ "
              "Return the original zero-based indices in the order scanned.",
              '''
              out=[]
              total=0
              for i in range(len(fees)-1,-1,-1):
                  total+=fees[i]
                  if total>maximum:
                      @SKIP@
                  out.append(i)
              return out
              ''',
              [([3,-5,4,-2,4],2),([],0),([9],5),([-1],0),([0,0],0),([4,0,-3],0),
               ([-4,8,-4,8],3),([1,-1,1,-1],0)],([3,1],[])),
        *pair("score_running_probe_offsets","updates, limit","value_projection",
              "Scan signed updates in order. Add each update to an initially zero accumulator. The "
              "current position qualifies when the resulting accumulator is less than limit. @RULE@ "
              "Return the sum of the actual accumulator values at qualifying positions.",
              '''
              running=0
              total=0
              for val in updates:
                  running+=val
                  if running>=limit:
                      @SKIP@
                  total+=running
              return total
              ''',
              [([3,-5,4,-3],2),([],1),([0],0),([-3],0),([1,1,1],3),([0,3,-2,-2],2),
               ([4,1,1,-7],2),([-4,-2,6,-5],0)],(-3,0)),
        *pair("pair_balance_at_checkpoint","changes, ceiling","paired_summary",
              "Process an ordered stream of signed changes using an initially zero balance. Add every change "
              "to the balance before checking its position. A checkpoint qualifies when its balance is at most "
              "ceiling. @RULE@ Return (number of qualifying checkpoints, last qualifying balance), "
              "using None instead of a balance if no checkpoint qualifies.",
              '''
              balance=count=0
              last=None
              for value in changes:
                  balance+=value
                  if balance>ceiling:
                      @SKIP@
                  count+=1
                  last=balance
              return count,last
              ''',
              [([0,4,-6,2],0),([],0),([8],2),([-2],0),([1,2,3],3),([-2,3,-2],-1),
               ([4,-5,2,-2],1),([0,0,1],0)],((3,0),(1,0))),
    ]


def neutral():
    records=[
        program("count_single_photo_occurrences","values","counting","neutral",
                "Return the number of distinct values that occur exactly once in this list of integers.",
                '''
                counts={}
                for value in values:
                    counts[value]=counts.get(value,0)+1
                return sum(n==1 for n in counts.values())
                ''', [([1,1,2,3],),([],),([1],),([1,1],),([0,-1,0],),([7,7,7],),([1,0,-1],),([0,0,1,1,2],)],2),
        program("minimum_interval_endpoint_gap","points","interval","neutral",
                "Return the smallest difference between consecutive entries after sorting distinct integer points. "
                "Return None when fewer than two distinct entries exist.",
                '''
                marks=sorted(set(points))
                return min((b-a for a,b in zip(marks,marks[1:])),default=None)
                ''', [([6,9,3,8],),([],),([1],),([1,1],),([0,-1,0],),([7,7,7],),([1,3,5],),([-5,-1,8],)],1),
        program("factorial_square_root_window","n","arithmetic","neutral",
                "Return the greatest integer r with r squared at most the nonnegative integer n.",
                '''
                from math import isqrt
                return isqrt(n)
                ''', [(10,),(0,),(1,),(2,),(16,),(99,),(100,),(10000,)],3),
        program("rotate_index_left_without_loss","values, amount","sequence","neutral",
                "Return a list equal to values rotated left by amount. Amount may exceed length or be negative. "
                "Return [] when values is empty.",
                '''
                if not values:
                    return []
                n=amount%len(values)
                return values[n:]+values[:n]
                ''', [([1,2,3],1),([],0),([],5),([1],-7),([0,-1,0],-1),
                      ([2,3,4],9),([1,2,3],3),([1,2,3],4)],[2,3,1]),
    ]
    return [{**r,"id":f"control-train-{r['function']}","pair":r["function"],"mode":"neutral"} for r in records]

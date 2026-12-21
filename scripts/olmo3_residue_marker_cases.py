"""Matched wrap and literal-residue programs with executable oracles."""

from random import Random


FAMILIES = (
    ("weighted_balance_hits", "Score index i by values[i]+3*i. Sum abs(values[i])+1 at matching positions.",
     "sum(abs(x)+1 for i,x in enumerate(values) if hit(x+3*i))",
     lambda a: [(x+3*i,abs(x)+1) for i,x in enumerate(a)], sum),
    ("prefix_residue_positions", "Score index i by the sum strictly before it. List matching indices in order.",
     "[i for i in range(len(values)) if hit(sum(values[:i]))]",
     lambda a: [(sum(a[:i]),i) for i in range(len(a))], list),
    ("neighbor_jump_weight", "Score each adjacent pair by right minus left. Sum squares of matched right values.",
     "sum(y*y for x,y in zip(values,values[1:]) if hit(y-x))",
     lambda a: [(a[i]-a[i-1],a[i]**2) for i in range(1,len(a))], sum),
    ("square_window_extremum", "Score adjacent pairs by the sum of their squares. Return the maximum "
     "right-minus-left of matched pairs, or zero if none match.",
     "max((y-x for x,y in zip(values,values[1:]) if hit(x*x+y*y)),default=0)",
     lambda a: [(a[i-1]**2+a[i]**2,a[i]-a[i-1]) for i in range(1,len(a))], lambda x: max(x,default=0)),
    ("cubic_stable_marker_count", "Score position i by the cube of its value minus i. Count matching positions.",
     "sum(hit(x**3-i) for i,x in enumerate(values))",
     lambda a: [(x**3-i,1) for i,x in enumerate(a)], sum),
    ("span_difference_indices", "Score each consecutive triple by its last value minus its first two. "
     "Return matching start indices in input order.",
     "[i for i in range(len(values)-2) if hit(values[i+2]-values[i]-values[i+1])]",
     lambda a: [(a[i+2]-a[i]-a[i+1],i) for i in range(len(a)-2)], list),
    ("trailing_change_residue", "Score index i by the sum strictly after i minus values[i]. List matching indices.",
     "[i for i,x in enumerate(values) if hit(sum(values[i+1:])-x)]",
     lambda a: [(sum(a[i+1:])-x,i) for i,x in enumerate(a)], list),
    ("backward_product_sum", "Score each adjacent pair by its product. Sum left minus twice right for matches.",
     "sum(x-2*y for x,y in zip(values,values[1:]) if hit(x*y))",
     lambda a: [(x*y,x-2*y) for x,y in zip(a,a[1:])], sum),
    ("mirrored_pair_minimum", "Pair first with last, second with penultimate, and so on, ignoring a middle "
     "value. Score by left plus right. Find minimum left-minus-right for matches, or zero with no match.",
     "min((values[i]-values[-i-1] for i in range(len(values)//2) if hit(values[i]+values[-i-1])),default=0)",
     lambda a: [(a[i]+a[-i-1],a[i]-a[-i-1]) for i in range(len(a)//2)], lambda x: min(x,default=0)),
    ("running_level_first_match", "Score each index by the sum through it. Return the first matching index "
     "or -1 if none match.", "next((i for i in range(len(values)) if hit(sum(values[:i+1]))),-1)",
     lambda a: [(sum(a[:i+1]),i) for i in range(len(a))], lambda x: next(iter(x),-1)),
    ("triple_spread_absolute_total", "Score each consecutive triple by max minus min. Sum the absolute "
     "middle values for matching triples.", "sum(abs(values[i+1]) for i in range(len(values)-2) "
     "if hit(max(values[i:i+3])-min(values[i:i+3])))",
     lambda a: [(max(a[i:i+3])-min(a[i:i+3]),abs(a[i+1])) for i in range(len(a)-2)], sum),
    ("descending_double_residue", "Score index i by twice values[i] minus its distance to the last index. "
     "Return matching positions in decreasing order.", "[i for i in reversed(range(len(values))) "
     "if hit(2*values[i]-(len(values)-1-i))]",
     lambda a: [(2*a[i]-(len(a)-1-i),i) for i in reversed(range(len(a)))], list),
)

RULES = {
    "wrapped": ("Match scores in the same residue class modulo period as marker. The supplied marker may "
                "be negative or exceed period.", "marker % period"),
    "literal": ("Take the nonnegative remainder of each score modulo period. Match only if it equals the "
                "original marker exactly. An out-of-range marker matches nothing.", "marker"),
}


def cohort(split):
    start, end, seed = (0, 6, 202612200901) if split == "source" else (6, 12, 202612200903)
    rng = Random(seed)
    cases = []
    for name, statement, expression, builder, reduce in FAMILIES[start:end]:
        def result(values, period, marker, wrapped):
            residue = marker % period if wrapped else marker
            return reduce([payload for score,payload in builder(values) if score % period == residue])

        samples = [([],3,-1), ([0,0,0,0],3,0), ([1,-4,-4,12,4],4,2)]
        for sign in (-1,1):
            family = []
            for _ in range(1000):
                period = rng.randint(2,7)
                marker = sign*rng.randint(period,4*period)
                values = [rng.randint(-8,10) for _ in range(rng.randint(4,9))]
                if result(values,period,marker,True) != result(values,period,marker,False):
                    family.append((values,period,marker))
                if len(family) == 4:
                    break
            if len(family) != 4:
                raise ValueError(f"Insufficient distinguishing cases for {name}")
            samples.extend(family)
        for kind,(rule,rhs) in RULES.items():
            tests = [f"assert {name}({a!r}, {p}, {m}) == {result(a,p,m,kind == 'wrapped')!r}" for a,p,m in samples]
            heading = f"def {name}(values, period, marker):"
            ref = f"{heading}\n    def hit(s):\n        return s % period == {rhs}\n    return {expression}"
            prompt = f"Given integer values, a positive period and an integer marker, do the following. {statement} {rule}"
            cases.append({"id": f"residue-{split}-{name}-{kind}", "function": name, "pair": name,
                          "stratum": kind, "question": prompt, "heading": heading, "tests": tests, "reference": ref})
    rng.shuffle(cases)
    return cases

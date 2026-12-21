"""Transport Math3.1 FFN function differences on observed Code3.1 branch states."""

import argparse
import json
import time
from contextlib import ExitStack
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, ffn_keys
from drydistill.generation import early_stop, prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_math500_teacher_complementarity as m500
from scripts import olmo_code_revision_branch_preference as physical
from scripts import olmo_code_revision_paired_subspace as native
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer


REPORT = REPORTS / "olmo_math_code_middle_transport"
WORK = Path("results/ifeval_fusion/olmo_math_code_middle_transport")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_math_code_middle_transport")
PLAN, FIT = REPORT / "plan.json", REPORT / "fit.json"
MODELS = {"code31": m500.MODELS["code31"], "math31": m500.MODELS["math31"],
          "repair": CACHE / "repair", "control": CACHE / "control"}
LAYERS = (7, 15, 23)
KEYS = {i: ffn_keys(i)[-1] for i in LAYERS}
SEED = 20261219
RANK = 16
SCALE = 1.8
NORM_CAP = 0.65

PROGRAMS = (
    ("overlap_minutes(avail,needed)", "Sum the lengths of pairwise intersections between two lists of nonoverlapping half-open time intervals.", "sum(max(0,min(b,d)-max(a,c)) for a,b in avail for c,d in needed)", ("[(1,4),(7,9)],[(2,8)]",3),("[(0,1)],[(1,4)]",0),("[(0,5)],[(1,2),(3,5)]",3)),
    ("coverage_gaps(windows,begin,end)", "Return the number of integer points in the half-open interval from begin to end not covered by any half-open window.", "sum(not any(a<=i<b for a,b in windows) for i in range(begin,end))", ("[(0,3),(2,5)],0,7",2),("[],2,5",3),("[(2,8)],4,4",0)),
    ("exclusive_stock(first,second)", "Return keys appearing in just one stock dictionary, in sorted order, even if a present key has value zero.", "sorted(first.keys() ^ second.keys())", ("{'a':0,'b':1},{'b':4,'c':1}",["a","c"]),("['x'] if False else {},{}",[]),("{'x':0},{}",["x"])),
    ("peak_queue(events)", "Given positive enqueues and negative dequeues of a queue that starts empty, return its highest size. Inputs never make the size negative.", "max([0]+[sum(events[:i]) for i in range(1,len(events)+1)])", ("[2,1,-2,4,-5]",5),("[]",0),("[1,-1,1,-1]",1)),
    ("covered_prices(prices,ranges)", "Return the sum of prices whose zero-based index belongs to at least one closed interval. Count each index at most once.", "sum(p for i,p in enumerate(prices) if any(a<=i<=b for a,b in ranges))", ("[2,3,5,7],[(0,2),(1,3)]",17),("[8,9],[(1,4)]",9),("[],[(1,9)]",0)),
    ("latest_labels(rows)", "For each pair of a label and time, retain the greatest time seen for that label. Return pairs sorted by label.", "[(k,max(t for a,t in rows if a==k)) for k in sorted({k for k,_ in rows})]", ("[('b',3),('a',1),('b',2)]",[("a",1),("b",3)]),("[]",[]),("[('x',-2),('x',-4)]",[("x",-2)])),
    ("cycle_shares(total,weights)", "Allocate total integer units to positive weights. First take each exact share rounded down, then give remaining units to the earliest entries one each. Empty weights gives an empty list.", "[(total*w)//sum(weights)+(i<total-sum((total*x)//sum(weights) for x in weights)) for i,w in enumerate(weights)]", ("5,[1,1,1]",[2,2,1]),("8,[1,3,3]",[2,3,3]),("0,[]",[])),
    ("common_suffix(a,b)", "Return the longest common suffix of two case-sensitive strings.", "next((a[-i:] for i in range(min(len(a),len(b)),0,-1) if a[-i:]==b[-i:]),'')", ("'left-end','right-end'","t-end"),("'one','two'",""),("'a','a'","a")),
    ("first_missing_scale(xs,start)", "Return the least integer of the form start plus twice a nonnegative integer which does not appear in xs.", "next(i for i in range(start,start+2*(len(xs)+1),2) if i not in xs)", ("[1,3,6],1",5),("[],-2",-2),("[0,0,2,2,4],0",6)),
    ("positive_blocks(xs)", "Return the sum of each maximal contiguous block of positive integers, in sequence order.", "[sum(g) for keep,g in __import__('itertools').groupby(xs,key=lambda x:x>0) if keep]", ("[1,2,0,3,-4,5,6]",[3,3,11]),("[0,-2]",[]),("[1,0,0,1]",[1,1])),
    ("spread_ids(rows)", "Return sorted IDs occurring in at least two distinct inner lists. Duplicates within an inner list count once.", "sorted(x for x in {x for row in rows for x in row} if sum(x in row for row in rows)>=2)", ("[[1,1,3],[2,3],[2,7]]",[2,3]),("[[1,1],[2]]",[]),("[]",[])),
    ("balance_changes(a,b)", "Return a list of indices where the running difference between corresponding entries of equal-length integer lists changes from zero to nonzero or from nonzero to zero.", "[i for i in range(len(a)) if (sum(a[:i])-sum(b[:i])==0)!=(sum(a[:i+1])-sum(b[:i+1])==0)]", ("[1,3,1],[2,2,1]",[0,1]),("[3,3],[3,3]",[]),("[1,2,3],[0,3,2]",[0,1,2])),
    ("signed_tally(labels)", "Treat a string starting with minus as decrementing its remaining name and any other string as incrementing its entire name. Return nonzero name totals in a dictionary.", "{n:v for n in {x.removeprefix('-') for x in labels} if (v:=sum((1 if x==n else -1 if x=='-'+n else 0) for x in labels))}", ("['x','-x','y','-z']",{"y":1,"z":-1}),("['z','z','-z']",{"z":1}),("[]",{})),
    ("nearest_previous(records,width)", "For each integer, return its distance to the same integer among the previous width entries if found, else zero. Never count the current entry.", "[next((d for d in range(1,min(i,width)+1) if records[i-d]==x),0) for i,x in enumerate(records)]", ("[2,3,2,2,3],2",[0,0,2,1,0]),("[5,5],0",[0,0]),("[0,0,0],5",[0,1,1])),
    ("token_chain(edges,origin,steps)", "Follow the dictionary from origin for at most steps transitions and return visited items including origin. Stop at an item with no outgoing entry or just before visiting a repeated item.", "__import__('functools').reduce(lambda p,_: p+[edges[p[-1]]] if p[-1] in edges and edges[p[-1]] not in p else p, range(steps),[origin])", ("{'a':'b','b':'a'},'a',5",["a","b"]),("{'a':'b','b':'c'},'a',1",["a","b"]),("{},'c',2",["c"])),
    ("middle_unique(items)", "Remove every item except its middle occurrence. For even frequency retain the earlier of the two middle occurrences. Keep order by the retained indices.", "[x for i,x in enumerate(items) if items[:i].count(x)==(items.count(x)-1)//2]", ("[1,2,1,3,1,2]",[2,1,3]),("[]",[]),("[2,1,2,1]",[2,1])),
    ("stable_signed_sort(xs)", "Return the integers in ascending order of absolute magnitude, keeping the original order among equal magnitudes.", "sorted(xs,key=abs)", ("[-2,2,-1,0,1]",[0,-1,1,-2,2]),("[]",[]),("[1,-1,1]",[1,-1,1])),
    ("trimmed_row_sums(rows)", "For each row sorted by numerical value, remove the largest and smallest value once each and return the sum of what remains. Rows shorter than three contribute zero.", "[sum(sorted(r)[1:-1]) for r in rows]", ("[[1,1,10],[8],[1,2,3,3]]",[1,0,5]),("[[],[0,-2,-1]]",[0,-1]),("[]",[])),
    ("anchored_pair_total(items,anchor)", "Add the distance between any two successive occurrences of anchor. Indices are zero-based and a distance of one represents adjacent occurrences.", "(max(i for i,x in enumerate(items) if x==anchor)-min(i for i,x in enumerate(items) if x==anchor)) if anchor in items else 0", ("[9,0,9,9,0,9],9",5),("[],1",0),("[0,8,0],8",0)),
    ("plateau_edges(values)", "For every maximal run of equal adjacent integers with length at least two, return the start and end index inclusive, ordered from left to right.", "[(a,b-1) for a,b in zip([0]+[i for i in range(1,len(values)) if values[i]!=values[i-1]],[i for i in range(1,len(values)) if values[i]!=values[i-1]]+[len(values)]) if b-a>=2]", ("[1,1,2,3,3,3]",[(0,1),(3,5)]),("[]",[]),("[3,3]",[(0,1)])),
)


def read(path):
    return json.loads(path.read_text())


def hash_key(label, key):
    return sha256(f"olmo-math-code-middle-transport-v1/{label}/{key}".encode()).digest()


def records(path, plan, checkpoint, plan_field, model_field):
    item = read(path)
    verify(plan, item[plan_field])
    verify(checkpoint, item[model_field])
    if not all(item["preflight"]["top1"]):
        raise ValueError(f"Unverified source trajectories in {path}")
    by_id = {r["id"]: r for r in item["rows"]}
    if len(by_id) != len(item["rows"]):
        raise ValueError(f"Duplicate archived identifiers in {path}")
    return by_id


def sources():
    notes, results = REPORTS, WORK.parent
    code, math = (MODELS[k] / "source.json" for k in ("code31", "math31"))
    old, files = [], []
    long_plan = m500.LOCK
    math_gold = {x["row"]["id"]: x for x in read(long_plan)["cohort"]}
    long_scores = m500.REPORT / "scores.json"
    marks = read(long_scores)
    verify(long_plan, marks["plan_sha256"])
    annotations = marks["per_question"]["1536"]
    long_raw = []
    for role, cp in (("code31", code), ("math31", math)):
        path = m500.result_path(role)
        verify(path, marks["trajectory_sources"][role]["sha256"])
        long_raw.append(records(path, long_plan, cp, "plan_sha256", "teacher_manifest_sha256"))
        files.append(path)
    for key, case in math_gold.items():
        c, m = long_raw[0][key] | annotations["code31"][key], long_raw[1][key] | annotations["math31"][key]
        if c["prefix_reserved_alias_tokens"] or m["prefix_reserved_alias_tokens"]:
            continue
        old.append(("long", case, c | {"correct": c["eos_explicit_correct"], "raw_correct": c["raw_correct"]},
                    m | {"correct": m["eos_explicit_correct"], "raw_correct": m["raw_correct"]}))
    od = notes / "tf_opd_code31_reference/plan.json"
    rd = notes / "math_revision_trajectory/protocol.json"
    old_raw = [(od, results/"tf_opd_code31_reference/develop_code.json", results/"tf_opd_code31_reference/develop_math31.json",
                read(od)["development"], "plan_sha256", "checkpoint_sha256")]
    for cohort in ("development", "reserve"):
        folder = results / "math_revision_trajectory"
        old_raw.append((rd, folder/f"{cohort}_code.json", folder/f"{cohort}_math.json",
                        read(rd)["cohorts"][cohort], "protocol_sha256", "model_sha256"))
    for plan, cfile, mfile, cases, plan_field, model_field in old_raw:
        c = records(cfile, plan, code, plan_field, model_field)
        m = records(mfile, plan, math, plan_field, model_field)
        for case in cases:
            name = case["row"]["id"]
            old.append(("short", case, c[name] | {"raw_correct": bool(c[name]["correct"])},
                        m[name] | {"raw_correct": bool(m[name]["correct"])}))
        files.extend((plan,cfile,mfile))
    return old, [long_plan, long_scores, code, math, *files], read(od)["settings"]


def training(history, aliases):
    positives, code_guard, math_guard = [], [], []
    for origin, case, code, math in history:
        item = case["row"]
        a, b = code["generated"], math["generated"]
        if aliases.intersection(case["input"]+a+b):
            continue
        pivot = next((i for i, (aa, bb) in enumerate(zip(a,b)) if aa!=bb),min(len(a),len(b)))
        if item["task"] == "mbpp_diag":
            if code["correct"] and code["finish"] != "length":
                code_guard.append((case,code,bool(math["correct"])))
        elif math["correct"] and math["finish"]=="eos" and (not code["correct"] or code["finish"]=="length") and min(len(a),len(b))-pivot >= 24:
            positives.append((origin,case,code,math,pivot))
        elif code["correct"] and code["finish"]=="eos":
            math_guard.append((case,code))
    positives.sort(key=lambda x:(x[0]!="long",x[2]["raw_correct"],hash_key("positive",x[1]["row"]["id"])))
    selected, guard = [], []
    domains = {"long":0, "short":0}
    for origin, case, code, math, pivot in positives:
        if domains[origin] >= 4:
            continue
        domains[origin] += 1
        prompt_ids = case["input"]
        a, b = code["generated"], math["generated"]
        # Include the causal state which predicts the first disjoint token only on the positive side.
        end = min(len(b)-1,pivot+511)
        keep = list(range(pivot,pivot+8))+np.linspace(pivot+8,end,8,dtype=int).tolist()
        drop = np.linspace(pivot+1,min(len(a)-1,pivot+511),8,dtype=int).tolist()
        name = case["row"]["id"]
        positions = lambda ids: [len(prompt_ids)+i-1 for i in ids]
        selected.append({"id":name,"origin":origin,"input":prompt_ids+b[:end],"positions":positions(keep),
                         "common_prefix":prompt_ids+b[:pivot],"fork_offset":pivot,"desired":b[pivot],"observed":a[pivot],
                         "code_raw_correct":code["raw_correct"],"code_finish":code["finish"],"math_finish":math["finish"]})
        guard.append({"id":name,"kind":"rejected_math","input":prompt_ids+a[:drop[-1]],"positions":positions(drop)})
    for kind,pool,limit in (("verified_code",code_guard,8),("correct_code_math",[(a,b,False) for a,b in math_guard],4)):
        group = sorted(pool,key=lambda row: (row[2],hash_key(kind,row[0]["row"]["id"])))
        for case, run, math_correct in group[:limit]:
            text = run["generated"]
            chosen = sorted(set(np.linspace(0,len(text),12,dtype=int).tolist()))
            guard.append({"id":case["row"]["id"],"kind":kind,"also_passed_by_math":math_correct if kind=="verified_code" else None,"input":case["input"]+text,
                          "positions":[len(case["input"])+i-1 for i in chosen]})
    if min(domains.values())<2 or sum(g["kind"]=="verified_code" for g in guard)<4:
        raise ValueError(f"Insufficient verified trajectory coverage: {domains}")
    return selected,guard


def freeze():
    if PLAN.exists():
        return checked()
    verify(m500.DATA,m500.DATA_SHA256)
    history, files, settings = sources()
    tokenizers = [Tokenizer.from_file(str(MODELS[k]/"tokenizer.json")) for k in ("code31","math31")]
    if tokenizers[0].get_vocab_size()!=tokenizers[1].get_vocab_size() or tokenizers[0].get_vocab_size()!=100_278:
        raise ValueError("Native vocabulary sizes differ")
    aliases = {i for i in range(100_278) if tokenizers[0].id_to_token(i)!=tokenizers[1].id_to_token(i)}
    if len(aliases)!=11 or aliases.intersection(settings["stops"]):
        raise ValueError("Ordinary input or EOS coordinate mismatch")
    pos, guard = training(history,aliases)
    blocked, known = pools.banned_rows()
    more = [path for path in REPORTS.glob("*/*.json") if path.parent!=REPORT and
            (path.name=="plan.json" or path.name.endswith("protocol.json"))]
    for path in sorted(set(more+files)):
        blocked.extend(pools.row_fields(read(path)))
    blocked.extend(case["row"]["question"] for _,case,_,_ in history)
    math_pool = []
    for line in m500.DATA.read_text().splitlines():
        row = json.loads(line)
        answer = row["answer"].strip()
        box = m500.REFERENCE_BOX.match(row["solution"],row["solution"].rfind(r"\boxed{"))
        if row["level"] in (3,4,5) and m500.LABEL.fullmatch(answer) and box and Fraction(
                box.group("value").replace(",",""))==Fraction(answer.replace(",","")):
            math_pool.append({"id":row["unique_id"],"task":"gsm_diag","question":row["problem"],
                              "answer":answer,"level":row["level"],"subject":row["subject"]})
    math = pools.take("middle-transport-math500",math_pool,40,blocked)
    blocked.extend(x["question"] for x in math)
    code = pools.take("middle-transport-fresh-code",native.authored(PROGRAMS,"middle-blind"),20,blocked,check_ref=True)
    blind = []
    for row in math+code:
        text, limit = prompt(row,settings)
        enc = [t.encode(text,add_special_tokens=False).ids for t in tokenizers]
        if enc[0]!=enc[1] or aliases.intersection(enc[0]):
            raise ValueError(f"Ambiguous prompt IDs on {row['id']}")
        blind.append({"row":row,"input":enc[0],"limit":1536 if row["task"]=="gsm_diag" else limit})
    fixed = [Path(__file__),Path(physical.__file__),Path(native.__file__),Path(m500.__file__),Path(pools.__file__),
             Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_rope.py"),m500.DATA,*files,*known,*more,
             *(MODELS[k]/"tokenizer.json" for k in ("code31","math31"))]
    plan = {"files":{str(x):sha(x) for x in sorted(set(fixed))},"layers":list(LAYERS),"rank":RANK,
            "target_scale":SCALE,"frobenius_cap_per_layer":NORM_CAP,"ridge_relative":0.025,
            "positive":pos,"guards":guard,"blind":blind,"settings":settings | {"batch_size":12},
            "metric":"correct EOS and strict final scalar on old-unseen MATH-500; native execution on fresh unit tests",
            "admission":"Primary macro strictly above both teachers and equal-dose control; paired delta lower 95% over resample-best teacher >0 and code count at least Code3.1",
            "control":"Cyclic derangement by whole prompt, preserving donor target multiset by response position; match actual BF16 squared dose per matrix within 0.1%."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,plan)
    print(sha(PLAN),[(x["origin"],x["id"]) for x in pos], "guards",len(guard),"blind",len(blind),flush=True)
    return plan


def checked():
    locked = read(PLAN)
    for name,digest in locked["files"].items():
        verify(Path(name),digest)
    return locked


def model(role):
    native.MODELS = {**native.MODELS,"new":MODELS[role]}
    if role in ("repair","control"):
        native.MODELS[role] = MODELS[role]
        return native.load(role)
    return native.load("new")


@torch.inference_mode()
def capture(net,plan):
    features = {layer:{"positive":[],"x":[],"g":[]} for layer in LAYERS}
    state = {}

    def hook(layer, key):
        def record(_module,args):
            features[layer][key if state["positive"] else "g"].append(args[0][0,state["positions"]].clone())
        return record

    with olmo_layer_rope(net),ExitStack() as stack:
        for layer in LAYERS:
            mlp = net.model.layers[layer].mlp
            stack.callback(mlp.down_proj.register_forward_pre_hook(hook(layer,"x")).remove)

            def common(_module,args,i=layer):
                if state["positive"]:
                    features[i]["positive"].append(args[0][0,state["positions"]].clone())

            stack.callback(mlp.register_forward_pre_hook(common).remove)
        for yes,group in ((True,plan["positive"]),(False,plan["guards"])):
            for item in group:
                state.update(positive=yes,positions=item["positions"])
                net.model(torch.tensor([item["input"]],device=net.device),use_cache=False)
    return features


def solve(x,y,guards):
    _,s,v = torch.linalg.svd(guards,full_matrices=False)
    protected = v[s > s[0]*1e-5]
    clean = x-(x@protected.T)@protected
    u,s,_ = torch.linalg.svd(y,full_matrices=False)
    basis = u[:,:RANK]
    rank_y = (basis@basis.T)@y
    kernel = clean@clean.T
    ridge = 0.025*kernel.diag().mean()
    operator = torch.linalg.solve(kernel+ridge*torch.eye(len(kernel),device=x.device),clean)
    delta = rank_y.T@operator
    return delta,len(protected),float(s[:RANK].square().sum()/s.square().sum())


def write_and_measure(weight, delta, scale):
    actual = (weight.float()+delta*scale).bfloat16()
    shift = actual.float()-weight.float()
    return actual,float(shift.square().sum(dtype=torch.float64)),shift


def matched(weight,delta,energy):
    low,high = 0.,2.
    while write_and_measure(weight,delta,high)[1] < energy:
        high *= 2
    best = None
    for _ in range(23):
        step = (low+high)/2
        candidate = write_and_measure(weight,delta,step)
        if best is None or abs(candidate[1]-energy)<abs(best[1]-energy):
            best = candidate
        if candidate[1] < energy:
            low = step
        else:
            high = step
    return best


@torch.inference_mode()
def fork_replay(net, plan):
    with olmo_layer_rope(net):
        result = []
        for item in plan["positive"]:
            hidden = net.model(torch.tensor([item["common_prefix"]],device=net.device),use_cache=False).last_hidden_state
            logits = net.lm_head(hidden[0,-1]).float()
            result.append(float(logits[item["desired"]]-logits[item["observed"]]))
    return result


@torch.inference_mode()
def fit():
    plan = checked()
    if FIT.exists():
        raise FileExistsError(FIT)
    net = model("code31")
    donor = Weights(MODELS["math31"])
    for name,digest in donor.source["weights"].items():
        verify(donor.path/name,digest)
    states = capture(net,plan)
    base = fork_replay(net,plan)
    edits = {"repair":{},"control":{}}
    layer_report = {}
    for layer in LAYERS:
        mlp = net.model.layers[layer].mlp
        code_weight = mlp.down_proj.weight
        gate,up,down = (donor.tensor(key,net.device) for key in ffn_keys(layer))
        z = torch.cat(states[layer]["positive"])
        x = torch.cat(states[layer]["x"])
        teacher = F.linear(F.silu(F.linear(z,gate))*F.linear(z,up),down)
        y = teacher.float()-F.linear(x,code_weight).float()
        guards = torch.cat(states[layer]["g"]).float()
        fit_delta,guard_rank,target_rank_fraction = solve(x.float(),y*SCALE,guards)
        perm = torch.roll(y.view(len(plan["positive"]),16,-1),1,0).reshape_as(y)
        random_delta,_,_ = solve(x.float(),perm*SCALE,guards)
        scale = min(1.,NORM_CAP/float(fit_delta.norm()))
        best, energy, actual = write_and_measure(code_weight,fit_delta,scale)
        if not 0 < energy or random_delta.norm()==0:
            raise ValueError("A conditional physical update vanished")
        placebo, dose, other = matched(code_weight,random_delta,energy)
        if abs(dose/energy-1)>1.e-3:
            raise ValueError("Actual per-matrix intervention budget differs")
        edits["repair"][KEYS[layer]],edits["control"][KEYS[layer]] = best,placebo
        proposal = x.float()@actual.T
        control = x.float()@other.T
        layer_report[layer] = {"protected_rank":guard_rank,"truncated_target_energy_fraction":target_rank_fraction,
            "fit_sq":energy,"control_sq":dose,"candidate_cap_scale":scale,
            "donor_response_rms":float(y.square().mean().sqrt()),
            "fit_response_cos":float(F.cosine_similarity(proposal.flatten(),y.flatten(),dim=0)),
            "control_response_cos":float(F.cosine_similarity(control.flatten(),y.flatten(),dim=0)),
            "fit_guard_rms":float((guards@actual.T).square().mean().sqrt()),
            "control_guard_rms":float((guards@other.T).square().mean().sqrt()),
            "fit_changed_coordinates":int(torch.count_nonzero(actual)),
            "control_changed_coordinates":int(torch.count_nonzero(other))}
    CACHE.mkdir(parents=True,exist_ok=True)
    receipts = {}
    for role,matrices in edits.items():
        for layer in LAYERS:
            net.model.layers[layer].mlp.down_proj.weight.copy_(matrices[KEYS[layer]])
        file = CACHE/f"{role}_down.safetensors"
        save_file({k:v.cpu() for k,v in matrices.items()},file)
        receipts[role] = {"sha256":sha(file),"bf16_squared_displacement":sum(x["fit_sq" if role=="repair" else "control_sq"] for x in layer_report.values()),
                          "first_fork_margin_after":fork_replay(net,plan)}
    stats = {"plan_sha256":sha(PLAN),"edits":receipts,"layers":layer_report,"code_first_fork_margin":base,
             "capture_tokens":sum(len(x["input"]) for x in plan["positive"]+plan["guards"]),
             "capture_sequences":len(plan["positive"]+plan["guards"]),
             "fork_replay_input_tokens_each_pass":sum(len(x["common_prefix"]) for x in plan["positive"]),
             "supervised_positions":sum(len(x["positions"]) for x in plan["positive"]),
             "protected_positions":sum(len(x["positions"]) for x in plan["guards"]),"model_vjps":0}
    write_json(FIT,stats)
    print(stats,flush=True)


def export():
    physical.REPORT,physical.CACHE,physical.PLAN,physical.FIT,physical.KEYS = REPORT,CACHE,PLAN,FIT,KEYS
    physical.export()


def manifest(role):
    return MODELS[role]/("source.json" if role in ("code31","math31") else "fusion.json")


def raw(role):
    return WORK/f"blind_{role}.json"


@torch.inference_mode()
def evaluate(role):
    plan = checked()
    if raw(role).exists():
        raise FileExistsError(raw(role))
    for name in ("repair","control"):
        m = read(manifest(name))
        verify(PLAN,m["plan_sha256"])
        verify(FIT,m["fit_sha256"])
    net = model(role)
    start = time.perf_counter()
    tokenizer = WitnessTokenizer(Tokenizer.from_file(plan["settings"]["tokenizer"]))
    rows, items = [], [(c["row"],c["input"],c["limit"]) for c in plan["blind"]]
    context = ((max(len(ids)+limit for _,ids,limit in items)+63)//64)*64
    with decoder_layer_rope():
        dec = Decoder(net,batch=plan["settings"]["batch_size"],context=context)
        verification = dec.verify(items[0][1][:40])
        for row,text,n,finish in dec.generate(items,plan["settings"]["stops"],tokenizer,
                        lambda r,t: r["task"]=="mbpp_diag" and early_stop(r,t)):
            out = score(row,text)
            if row["task"]=="gsm_diag":
                out["explicit_correct"] = m500.explicit_answer(text,finish=="eos")==Fraction(row["answer"].replace(",",""))
            if len(tokenizer.ids)!=n:
                raise ValueError("Native witness does not reflect all emitted tokens")
            rows.append({"id":row["id"],"task":row["task"],"text":text,"generated":list(tokenizer.ids),"finish":finish,"total_new":n} | out)
    if not all(verification["top1"]) or {r["id"] for r in rows}!={r["id"] for r,_,_ in items} or len(rows)!=len(items):
        raise ValueError("Native paired generation preflight or coverage failed")
    WORK.mkdir(parents=True,exist_ok=True)
    write_json(raw(role),{"plan_sha256":sha(PLAN),"checkpoint_sha256":sha(manifest(role)),"preflight":verification,
                          "rows":rows,"wall_seconds":time.perf_counter()-start})
    print(role,len(rows),sha(raw(role)),flush=True)


def summarize():
    plan = checked()
    names = tuple(MODELS)
    arms = {r: records(raw(r),PLAN,manifest(r),"plan_sha256","checkpoint_sha256") for r in names}
    math = [c["row"]["id"] for c in plan["blind"] if c["row"]["task"]=="gsm_diag"]
    code = [c["row"]["id"] for c in plan["blind"] if c["row"]["task"]=="mbpp_diag"]
    scores = {}
    for kind in ("explicit_eos","raw","explicit"):
        criterion = lambda x: bool(x["correct"]) if kind=="raw" else bool(x["explicit_correct"] and (kind=="explicit" or x["finish"]=="eos"))
        outcome = {"math":np.asarray([[criterion(arm[j]) for j in math] for arm in arms.values()],dtype=float),
                   "code":np.asarray([[bool(arm[j]["correct"]) for j in code] for arm in arms.values()],dtype=float)}
        p,q = bootstrap(outcome,10_000,SEED)
        point,draws = p["specialty"],q["specialty"]
        interval = lambda x: np.quantile(x,[.025,.975]).tolist()
        scores[kind] = {"counts":{t:dict(zip(names,a.sum(1).astype(int).tolist(),strict=True)) for t,a in outcome.items()},
            "macro_percent":dict(zip(names,point.tolist(),strict=True)),
            "vs_best_teacher":{"point":float(point[2]-point[:2].max()),"paired_95":interval(draws[2]-draws[:2].max(axis=0))},
            "vs_control":{"point":float(point[2]-point[3]),"paired_95":interval(draws[2]-draws[3])},
            "vs_code31":{"point":float(point[2]-point[0]),"paired_95":interval(draws[2]-draws[0])},
            "math_wins_losses_vs_code31":[int((outcome["math"][2]>outcome["math"][0]).sum()),
                                          int((outcome["math"][2]<outcome["math"][0]).sum())]}
    s = scores["explicit_eos"]
    eligible = (s["vs_best_teacher"]["paired_95"][0]>0 and s["vs_control"]["point"]>0 and s["counts"]["code"]["repair"]>=s["counts"]["code"]["code31"])
    results = {"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),"scores":scores,"admitted":eligible,
               "records":{r:sha(raw(r)) for r in names}}
    write_json(REPORT/"scores.json",results)
    print(results,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","fit","export","blind","score"))
    p.add_argument("--role",choices=tuple(MODELS))
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
    elif a.action == "fit":
        fit()
    elif a.action == "export":
        export()
    elif a.action == "score":
        summarize()
    elif a.role:
        evaluate(a.role)
    else:
        p.error("blind requires --role")

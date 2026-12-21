"""A finite pairwise-logprob fit in the old/new Code down-projection span."""

import argparse
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import prompt
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo_code_revision_paired_subspace as paired
from scripts import screen_olmo_code_revision_disjoint as disjoint
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json


REPORT = REPORTS / "olmo_code_revision_branch_preference"
WORK = Path("results/ifeval_fusion/olmo_code_revision_branch_preference")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_code_revision_branch_preference")
PLAN = REPORT / "plan.json"
FIT = REPORT / "fit.json"
LAYERS = (28, 29, 30, 31)
KEYS = {i: f"model.layers.{i}.mlp.down_proj.weight" for i in LAYERS}
FRO_LIMIT = 0.40
TARGET = 0.65
RANK = 6
WIDTH = 16
SEED = 20261219


PROGRAMS = (
    ("span_crossings(xs,k)", "Define span_crossings. Count neighbors lying on opposite sides of the boundary k. Values equal to k are on the upper side.", "sum((a>=k)!=(b>=k) for a,b in zip(xs,xs[1:]))", ("[1,5,4,6,7],5",3),("[0,1,2],5",0),("[],0",0)),
    ("kept_caps(words)", "kept_caps takes nonempty ASCII strings and returns the ones whose first character is uppercase, preserving order.", "[w for w in words if w[0].isupper()]", ("['Ada','bob','Eve']",["Ada","Eve"]),("['x','y']",[]),("[]",[])),
    ("gap_ends(xs)", "Implement gap_ends, the signed last minus first integer of a nonempty list. Use zero if the list has zero or one element.", "xs[-1]-xs[0] if xs else 0", ("[4,8,0]",-4),("[2]",0),("[]",0)),
    ("suffix_bundles(s,n)", "suffix_bundles returns the trailing n characters reversed. Use an empty result at n equal to zero. n is nonnegative and may exceed length.", "s[-n:][::-1] if n else ''", ("'abcde',2","ed"),("'ab',9","ba"),("'q',0","")),
    ("zip_offsets(a,b)", "zip_offsets subtracts the second list from the first elementwise, ignoring extras from the longer list.", "[x-y for x,y in zip(a,b)]", ("[4,2,0],[1,8]",[3,-6]),("[2],[8,9]",[-6]),("[],[1]",[])),
    ("named_counts(s,n)", "Implement named_counts by returning the count of underscore-delimited components in s that have length at least n. Empty components contribute zero.", "sum(bool(x) and len(x)>=n for x in s.split('_'))", ("'x_alpha_beta_',3",2),("'_a__',0",1),("'',0",0)),
    ("sum_five_band(xs)", "sum_five_band adds integers with a remainder of exactly two after division by five using Python's nonnegative remainder.", "sum(x for x in xs if x%5==2)", ("[-3,2,7,10]",6),("[0,1]",0),("[12]",12)),
    ("have_gap(a,b,n)", "have_gap is true if the absolute difference of the two integers is strictly less than n.", "abs(a-b)<n", ("1,5,4",False),("1,5,5",True),("-3,-3,0",False)),
    ("reverse_words_even(words)", "For reverse_words_even return a new list, reverse the characters of strings at even zero-based positions and retain all other strings.", "[w[::-1] if i%2==0 else w for i,w in enumerate(words)]", ("['sun','moon','star']",["nus","moon","rats"]),("['ab']",["ba"]),("[]",[])),
    ("run_spans(s)", "Return the lengths of maximal consecutive runs of identical characters in s, in their order. Empty input produces an empty list.", "[b-a for a,b in zip([0]+[i for i in range(1,len(s)) if s[i]!=s[i-1]], [i for i in range(1,len(s)) if s[i]!=s[i-1]]+[len(s)])] if s else []", ("'aabbba'",[2,3,1]),("'x'",[1]),("''",[])),
    ("sign_receipt(xs)", "Return a tuple containing the number of strictly negative integers followed by the number of strictly positive integers.", "(sum(x<0 for x in xs),sum(x>0 for x in xs))", ("[0,1,-1,-4]",(2,1)),("[0]",(0,0)),("[2,3]",(0,2))),
    ("compact_periods(s)", "compact_periods removes leading and trailing period characters only, preserving spaces and any interior punctuation.", "s.strip('.')", ("'...a.b..'","a.b"),("'. x . ' "," x . "),("'...'","")),
    ("mirror_pairs(xs)", "mirror_pairs compares opposite ends and returns the number of matching mirror pairs. Ignore the central unpaired item.", "sum(xs[i]==xs[-1-i] for i in range(len(xs)//2))", ("[1,2,9,2,1]",2),("[1,2,1,8]",0),("[4]",0)),
    ("bucket_index(xs)", "Define bucket_index mapping each distinct integer to the zero-based index of its last occurrence.", "{v:i for i,v in enumerate(xs)}", ("[3,2,3]",{3:2,2:1}),("[]",{}),("[0,0,1]",{0:1,1:2})),
    ("masked_head(s,k)", "masked_head replaces at most the first k characters with asterisks, keeping the same total string length. k is nonnegative.", "'*'*min(len(s),k)+s[k:]", ("'abcd',2","**cd"),("'x',8","*"),("'abc',0","abc")),
    ("dot_triples(xs)", "Implement dot_triples to return the maximum of sums of nonoverlapping triples starting at index zero. Ignore incomplete trailing items and return zero if no full triple exists.", "max((sum(xs[i:i+3]) for i in range(0,len(xs)-2,3)),default=0)", ("[1,2,3,4,5,1,80]",10),("[1,2]",0),("[-4,-2,-2]",-8)),
    ("rotate_front(xs,k)", "rotate_front rotates a list to the left by k positions. The empty list is unchanged and large k wraps.", "xs[k%len(xs):]+xs[:k%len(xs)] if xs else []", ("[1,2,3],4",[2,3,1]),("[],1",[]),("[3,4],2",[3,4])),
    ("repeat_centers(xs,n)", "repeat_centers yields a list containing each integer x as many times as max(0,n minus x), maintaining the order.", "[x for x in xs for _ in range(max(0,n-x))]", ("[2,1,3],3",[2,1,1]),("[2],0",[]),("[],9",[])),
    ("trim_last_word(s)", "trim_last_word returns all whitespace-separated words except the last, joined with exactly one ordinary space.", "' '.join(s.split()[:-1])", ("'a b  c'","a b"),("' x '",""),("''","")),
    ("index_batches(xs,n)", "index_batches returns a list of chunks of size n (positive), keeping any shorter final chunk and the original order.", "[xs[i:i+n] for i in range(0,len(xs),n)]", ("[1,2,3,4,5],2",[[1,2],[3,4],[5]]),("[],3",[]),("[7],4",[[7]])),
    ("keep_in_band(words,a,b)", "keep_in_band keeps strings whose lengths lie in the closed interval from a to b. Preserve duplicates and ordering.", "[w for w in words if a<=len(w)<=b]", ("['','a','ab','abc','ab'],1,2",["a","ab","ab"]),("['a'],0,0",[]),("[''],0,1",[""])),
    ("accent_mask(s)", "Return a string where ASCII vowels in either case are replaced with exclamation marks. All other characters are preserved.", "''.join('!' if c.lower() in 'aeiou' else c for c in s)", ("'aBEx'","!B!x"),("'my'","my"),("'OO!'","!!!")),
    ("sum_until_zero(xs)", "sum_until_zero sums the initial list prefix before the first zero. If the list has no zero, sum all its items.", "sum(xs[:xs.index(0)]) if 0 in xs else sum(xs)", ("[3,-1,0,8]",2),("[2,4]",6),("[0,1]",0)),
    ("smallest_repeat(xs)", "Return the smallest integer occurring at least twice in xs, or None if all entries are distinct.", "min((x for x in xs if xs.count(x)>=2),default=None)", ("[4,2,4,2]",2),("[]",None),("[1,2]",None)),
)


def read(path):
    return json.loads(path.read_text())


def load_development():
    prior = paired.registered()
    older = disjoint.checked()
    all_math, code = [], []
    for label, cases, new_rows, old_rows in (
        ("trace", prior["math_trace"], paired.records("new", "trace", prior["math_trace"]+prior["code_trace"]),
         paired.records("old", "trace", prior["math_trace"])),
        ("subspace_screen", prior["blind"], paired.records("new", "blind", prior["blind"]), paired.records("old", "blind", prior["blind"])),
        ("disjoint_screen", older["cohort"], checked_archive(disjoint.output("code31"), disjoint.LOCK, disjoint.receipt("code31")),
         checked_archive(disjoint.output("code"), disjoint.LOCK, disjoint.receipt("code"))),
    ):
        for case in cases:
            row = case["row"]
            key = row["id"]
            n, o = new_rows[key], old_rows[key]
            if row["task"] == "gsm_diag":
                all_math.append((label, case, n, o))
            elif n["correct"]:
                code.append((label, case, n))
    rows = paired.records("new", "trace", prior["math_trace"]+prior["code_trace"])
    code.extend(("trace_program", case, rows[case["row"]["id"]]) for case in prior["code_trace"] if rows[case["row"]["id"]]["correct"])
    return all_math, code, prior["settings"]


def checked_archive(path, lock, model):
    raw = read(path)
    verify(lock, raw["plan_sha256"])
    verify(model, raw["checkpoint_sha256"])
    return {r["id"]:r for r in raw["rows"]}


def ranking(prefix, key):
    return sha256(f"code-revision-branch-preference-v1/{prefix}/{key}".encode()).digest()


def training_specs(all_math, code, eos):
    candidates = [(tag, x, n, o) for tag,x,n,o in all_math if o["correct"] and o["finish"] == "eos"
                  and (not n["correct"] or n["finish"] == "length")]
    selected = sorted(candidates,key=lambda t: (bool(t[2]["correct"]), ranking("pair",t[1]["row"]["id"])))[:8]
    pairs = []
    for tag, x, n, o in selected:
        new = n["generated"] + ([eos] if n["finish"] == "eos" else [])
        old = o["generated"] + [eos]
        pivot = next((j for j,(a,b) in enumerate(zip(new,old)) if a != b),min(len(new),len(old)))
        if len(old) == pivot or len(new) == pivot:
            continue

        def spec(full):
            end = min(len(full),pivot+WIDTH)
            return {"tokens":x["input"]+full[:end],"positions":list(range(len(x["input"])+pivot-1,len(x["input"])+end-1)),
                    "targets":full[pivot:end]}

        pairs.append({"id":x["row"]["id"],"development_source":tag,"old_finish":o["finish"],"new_finish":n["finish"],
                      "new_correct":n["correct"],"shared_generated_tokens":pivot,"desired":spec(old),"observed":spec(new)})
    selected_code = sorted(code,key=lambda t:(t[0] != "disjoint_screen",ranking("protect-code",t[1]["row"]["id"])))[:6]
    support_math = [(tag,x,n) for tag,x,n,_ in all_math if n["correct"] and n["finish"] == "eos"]
    selected_math = sorted(support_math,key=lambda t:ranking("protect-math",t[1]["row"]["id"]))[:4]
    guards = []
    for kind, inputs in (("code",selected_code),("math",selected_math)):
        for tag,case,row in inputs:
            rr = row["generated"] + ([eos] if row["finish"] == "eos" else [])
            if not rr:
                continue
            new_positions = sorted(set(np.linspace(0,len(rr)-1,12,dtype=int).tolist()))
            guards.append({"id":case["row"]["id"],"kind":kind,"development_source":tag,
                "tokens":case["input"]+rr[:new_positions[-1]+1],
                "positions":[len(case["input"])+i-1 for i in new_positions],"targets":[rr[i] for i in new_positions]})
    if len(pairs) < 3 or sum(g["kind"] == "code" for g in guards) < 4:
        raise ValueError("Paired finite supervision or code execution guard coverage is too small")
    return pairs, guards, len(candidates)


def freeze():
    if PLAN.exists():
        return checked()
    all_math, code, settings = load_development()
    pairs, guards, eligible = training_specs(all_math,code,settings["stops"][0])
    blocked, history = pools.banned_rows()
    prior_files = [paired.PLAN,disjoint.LOCK,disjoint.CONCURRENT_LOCK,Path("reports/delta_geometry/tf_opd_code31_reference/plan.json"),
        Path("reports/delta_geometry/math_revision_trajectory/protocol.json"),
        Path("reports/delta_geometry/math500_teacher_complementarity/plan.json"),
        Path("reports/delta_geometry/math_delta_gsm1k/plan.json")]
    for path in prior_files:
        blocked.extend(pools.row_fields(read(path)))
    arithmetic = pools.take("code-revision-branch-preference-svamp", pools.svamp_rows(), 40, blocked)
    blocked += [x["question"] for x in arithmetic]
    sibling_ids = {disjoint.code_index(x["row"]) for group in read(disjoint.CONCURRENT_LOCK)["cohorts"].values()
                   for x in group if x["row"]["task"] == "mbpp_diag"}
    official = disjoint.choose_code("train_reserve", (x for x in pools.mbpp_rows(601,974,"train")
        if disjoint.code_index(x) not in sibling_ids), blocked, 6)
    custom = pools.take("code-revision-branch-preference-authored",paired.authored(PROGRAMS,"branch-blind"),
         24-len(official),blocked+[x["question"] for x in official],check_ref=True)
    tok = Tokenizer.from_file(settings["tokenizer"])

    def pack(row):
        text, limit = prompt(row,settings)
        return {"row":row,"input":tok.encode(text,add_special_tokens=False).ids,"limit":limit}

    refs = [Path(__file__),Path(paired.__file__),Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),Path(settings["tokenizer"]),
        paired.manifest("new"),paired.manifest("old"),pools.SVAMP,pools.source_math.old_mbpp.CORPUS,
        *history,*prior_files,paired.raw_file("trace","old"),paired.raw_file("trace","new"),
        paired.raw_file("blind","old"),paired.raw_file("blind","new"),disjoint.output("code31"),disjoint.output("code")]
    plan = {"files":{str(x):sha(x) for x in refs},"settings":settings,"blind":[pack(x) for x in arithmetic+official+custom],
            "development_pairs":pairs,"guard_trajectories":guards,"eligible_positive_pairs":eligible,
            "layers":list(LAYERS),"rank_per_layer":RANK,"preference_shift_nats_per_token":TARGET,
            "coefficient_frobenius_budget":FRO_LIMIT,"first_branch_tokens":WIDTH,"seed":SEED,
            "dose_control":"Seeded coefficient vector in the same measured guard null space and perpendicular to preference rowspace; match exact total BF16 squared displacement.",
            "admit":"Repair raw macro above both teachers and matched control with paired lower bound versus Code3.1 above zero; completed math and execution retain Code3.1."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,plan)
    print(sha(PLAN),"pairs",len(pairs),"eligible",eligible,"guards",len(guards),"blind",len(plan["blind"]),"official code",len(official),flush=True)
    return plan


def checked():
    plan = read(PLAN)
    for path,digest in plan["files"].items():
        verify(Path(path),digest)
    return plan


def feature_bases(model, pairs, guards):
    features = {}
    dev = [y for x in pairs for y in (x["desired"],x["observed"])]
    for layer in LAYERS:
        features[layer] = {"dev":[],"guard":[]}
    active = {}

    def capture(layer):
        def hook(_module,args):
            features[layer][active["kind"]].append(args[0][0,active["positions"]].float().clone())
        return hook

    with torch.no_grad(), ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        for layer in LAYERS:
            stack.callback(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(capture(layer)).remove)
        for kind,items in (("dev",dev),("guard",guards)):
            for spec in items:
                active.update(kind=kind,positions=spec["positions"])
                model.model(torch.tensor([spec["tokens"]],device=model.device),use_cache=False)
    mapping = {}
    old = Weights(paired.MODELS["old"])
    for layer in LAYERS:
        guards_ = torch.cat(features[layer]["guard"])
        dev_ = torch.cat(features[layer]["dev"])
        _,s,Vh = torch.linalg.svd(guards_,full_matrices=False)
        protected = Vh[s>s[0]*1e-5].T
        clean = dev_ - (dev_@protected)@protected.T
        _,s,Vh = torch.linalg.svd(clean,full_matrices=False)
        right = Vh[:min(RANK,int((s>s[0]*1e-5).sum()))].T.contiguous()
        original = model.model.layers[layer].mlp.down_proj.weight.detach()
        key = KEYS[layer]
        leaf = old.mapping[key]
        verify(old.path/leaf,old.source["weights"][leaf])
        left = (old.tensor(key,model.device).float()-original.float()) @ right
        if not right.shape[1] or bool((left.norm(dim=0)<1.e-8).any()):
            raise ValueError("Native supported task-vector directions vanish")
        mapping[layer] = {"left":left/left.norm(dim=0),"right":right,"anchor":original,
                          "protected_rank":int(protected.shape[1]),"donor_direction_norms":left.norm(dim=0).tolist()}
    return mapping


def sequence_score(model,spec):
    state = model.model(torch.tensor([spec["tokens"]],device=model.device),use_cache=False).last_hidden_state
    values = model.lm_head(state[0,spec["positions"]]).float()
    targets = torch.tensor(spec["targets"],device=model.device)
    return F.log_softmax(values,dim=-1).gather(1,targets[:,None]).mean()


def score_geometry(model, plan, mapping):
    indices, width = {}, 0
    for layer, matrices in mapping.items():
        count = matrices["right"].shape[1]
        indices[layer] = slice(width,width+count)
        width += count
    coefficients = torch.zeros(width,device=model.device,requires_grad=True)

    def projected(layer):
        def hook(_module,args,out):
            info = mapping[layer]
            x = args[0].float() @ info["right"]
            delta = (x*coefficients[indices[layer]]) @ info["left"].T
            return (out.float()+delta).to(out.dtype)
        return hook

    def derivative(spec):
        value = sequence_score(model,spec)
        gradient = torch.autograd.grad(value,coefficients)[0].detach()
        return float(value.detach()),gradient

    scores, pair_rows, guard_rows = [], [], []
    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        for layer in LAYERS:
            stack.callback(model.model.layers[layer].mlp.down_proj.register_forward_hook(projected(layer)).remove)
        for record in plan["development_pairs"]:
            a, da = derivative(record["desired"])
            b, db = derivative(record["observed"])
            pair_rows.append(da-db)
            scores.append(a-b)
        for guard in plan["guard_trajectories"]:
            _, d = derivative(guard)
            guard_rows.append(d)
    return indices, torch.stack(pair_rows), torch.stack(guard_rows),scores


def coefficients(D,P):
    _,s,Vh = torch.linalg.svd(P,full_matrices=True)
    rank = int((s>s[0]*1e-5).sum())
    null = Vh[rank:].T
    effective = D@null
    Q = effective.T@effective
    mu = float(effective.square().sum(1).median().clamp_min(1.e-8))*.08
    goal = torch.full((len(D),),TARGET,device=D.device)
    fitted = null @ torch.linalg.solve(Q + mu*torch.eye(len(Q),device=D.device),effective.T@goal)
    fitted = fitted * min(1., FRO_LIMIT / float(fitted.norm().clamp_min(1.e-12)))
    _,s,Vh = torch.linalg.svd(effective,full_matrices=True)
    preference_rank = int((s>s[0]*1e-5).sum())
    rest = Vh[preference_rank:].T
    if rest.shape[1] == 0 or fitted.norm() == 0:
        raise ValueError("No distinct dose-matched null control or no fitted movement")
    seed = torch.Generator().manual_seed(SEED)
    control = null @ rest @ torch.randn(rest.shape[1],generator=seed).to(D.device)
    control = control * fitted.norm()/control.norm()
    return fitted,control,{"rights":D.shape[1],"guard_rank":rank,"preference_rank":preference_rank,"ridge":mu}


def physically(mapping, indices, vector, scale=1.):
    edited, total = {}, 0.
    for layer,m in mapping.items():
        delta = (m["left"]*vector[indices[layer]]*scale)@m["right"].T
        fresh = (m["anchor"].float()+delta).bfloat16()
        total += float((fresh.float()-m["anchor"].float()).square().sum(dtype=torch.float64))
        edited[KEYS[layer]] = fresh
    return edited,total


def matched(mapping,indices,control,energy):
    low, high = 0., 2.
    while physically(mapping,indices,control,high)[1] < energy:
        high *= 2
    best = None
    for _ in range(23):
        step = (low+high)/2
        matrices,value = physically(mapping,indices,control,step)
        if best is None or abs(value-energy)<abs(best[1]-energy):
            best = matrices,value,step
        if value < energy:
            low = step
        else:
            high = step
    return best


@torch.no_grad()
def exact(model,plan):
    with olmo_layer_rope(model):
        wins = [float(sequence_score(model,x["desired"])-sequence_score(model,x["observed"])) for x in plan["development_pairs"]]
        guards = [float(sequence_score(model,x)) for x in plan["guard_trajectories"]]
    return wins,guards


def fit():
    plan = checked()
    if FIT.exists():
        raise FileExistsError(FIT)
    model = paired.load("new")
    model.requires_grad_(False)
    mapping = feature_bases(model,plan["development_pairs"],plan["guard_trajectories"])
    indices,D,P,linear_baseline = score_geometry(model,plan,mapping)
    direction,control,metadata = coefficients(D,P)
    repair,energy = physically(mapping,indices,direction)
    compare,control_energy,scale = matched(mapping,indices,control,energy)
    if energy == 0 or abs(control_energy/energy-1)>1e-3:
        raise ValueError("BF16 physical intervention dose has no matching control")
    before,before_guard = exact(model,plan)
    CACHE.mkdir(parents=True,exist_ok=True)
    out = {}
    for name,matrices,value,vector,ratio in (("repair",repair,energy,direction,1.),("control",compare,control_energy,control,scale)):
        with torch.no_grad():
            for layer in LAYERS:
                model.model.layers[layer].mlp.down_proj.weight.copy_(matrices[KEYS[layer]])
        after,guards = exact(model,plan)
        path = CACHE/f"{name}_down.safetensors"
        save_file({k:v.cpu() for k,v in matrices.items()},path)
        out[name] = {"sha256":sha(path),"bf16_squared_displacement":value,"scale":ratio,
            "predicted_pair_shift":(D@vector*ratio).tolist(),"actual_pair_shift":[b-a for a,b in zip(before,after,strict=True)],
            "pair_margin_after":after,"actual_guard_shift":[b-a for a,b in zip(before_guard,guards,strict=True)]}
    specs = [y for x in plan["development_pairs"] for y in (x["desired"],x["observed"])] + plan["guard_trajectories"]
    report = {"plan_sha256":sha(PLAN),"development_rows":len(plan["development_pairs"]),
        "guard_rows":len(plan["guard_trajectories"]),"model_input_tokens_per_pass":sum(len(x["tokens"]) for x in specs),
        "forward_passes_over_rows":5,"coefficient_only_vjp_rows":len(specs),"metadata":metadata,
        "pair_margin_before":before,"linear_baseline_margin":linear_baseline,"guard_before":before_guard,"edits":out,
        "layers":{i:{k:v for k,v in d.items() if k in ("protected_rank","donor_direction_norms")} for i,d in mapping.items()}}
    write_json(FIT,report)
    print(sha(FIT),metadata,{k:(v["bf16_squared_displacement"],v["actual_pair_shift"]) for k,v in out.items()},flush=True)


def export():
    checked()
    fit_record = read(FIT)
    verify(PLAN,fit_record["plan_sha256"])
    base = Weights(paired.MODELS["new"])
    torch.set_num_threads(6)
    for role in ("repair","control"):
        folder = CACHE/role
        folder.mkdir(exist_ok=True,parents=True)
        file = CACHE/f"{role}_down.safetensors"
        verify(file,fit_record["edits"][role]["sha256"])
        record = {"method":role,"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),
                  "projections":list(KEYS.values()),"dose_squared":fit_record["edits"][role]["bf16_squared_displacement"],
                  "index":{"weight_map":{},"metadata":{"total_parameters":0,"total_size":0}},"shards":{}}
        with safe_open(file,framework="pt",device="cpu") as edit:
            for shard,digest in base.source["weights"].items():
                original = base.path/shard
                verify(original,digest)
                with safe_open(original,framework="pt",device="cpu") as a:
                    result = {k:(edit.get_tensor(k) if k in KEYS.values() else a.get_tensor(k)) for k in a.keys()}
                    written,_ = _serialize(folder,shard,result,record,shared=None if set(a.keys())&set(KEYS.values()) else (original,digest))
                    if set(a.keys())&set(KEYS.values()):
                        with safe_open(written,framework="pt",device="cpu") as actual:
                            if any(not torch.equal(r.view(torch.int16),actual.get_tensor(k).view(torch.int16)) for k,r in result.items()):
                                raise ValueError("Physical checkpoint differs from the fitted BF16 intervention")
        if record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
            raise ValueError("Equal physical budget violated")
        finalize(role,base,folder,{"results":REPORT},record)
        print(role,sha(folder/"fusion.json"),flush=True)


def bind_blind():
    checked()
    fit_record = read(FIT)
    verify(PLAN,fit_record["plan_sha256"])
    for role in ("repair","control"):
        item = read(CACHE/role/"fusion.json")
        verify(FIT,item["fit_sha256"])
        verify(PLAN,item["plan_sha256"])
    paired.PLAN,paired.REPORT,paired.FIT,paired.WORK = PLAN,REPORT,FIT,WORK
    paired.MODELS = {**paired.MODELS,"repair":CACHE/"repair","control":CACHE/"control"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","fit","export","blind","score"))
    p.add_argument("--role",choices=paired.ROLE_NAMES)
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "fit":
        fit()
    elif args.action == "export":
        export()
    else:
        bind_blind()
        if args.action == "blind" and args.role:
            paired.generate(args.role,"blind")
        elif args.action == "score":
            paired.score()
        else:
            p.error("blind requires --role")

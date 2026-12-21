"""Fold a task-conditioned archive action update into one native OLMo FFN matrix."""

import argparse
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_archived_math_ffn_route as earlier
from scripts import olmo3_phase_arithmetic_memo as memo
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH, PANEL = memo.PREVIOUS, memo.BENCH, memo.BENCH.panel
REPORT = TRIAL.REPORT / "verified_math_low_rank_branch"
WORK = TRIAL.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
RESULT = REPORT / "paired.json"
PREP = WORK / "merged_rows.safetensors"
LAYER, RANK, TRAIN_MATH, TEST_MATH, TRAIN_CODE, TEST_CODE = 31, 8, 12, 16, 4, 8
TARGET_RELATIVE = 0.004
MATH_CAP, CODE_CAP = 384, 512
ARMS = ("native", "math", "scrambled")
RUN_LIMIT = 8
NUM_TEXT = re.compile(r"^[0-9]+$")


def digest_order(group,key):
    return sha256(f"drydistill/verified-low-rank-v1/{group}/{key}".encode()).digest()


def proof_marks(tok,tokens,gold,stop_ids):
    text = tok.decode(tokens,skip_special_tokens=False)
    prefix_lengths = [len(tok.decode(tokens[:i],skip_special_tokens=False)) for i in range(len(tokens)+1)]
    found = {}
    normalized = text
    for name,symbol in memo.proof.ALIASES.items():
        normalized = normalized.replace(name,symbol.ljust(len(name)))
    inspected = 0
    for line in normalized.splitlines(keepends=True):
        cursor = 0
        while hit := memo.proof.EQUATION.search(line,cursor):
            cursor = hit.start("b")
            try:
                a,b,c = [memo.proof.number(hit[x]) for x in ("a","b","c")]
                if memo.proof.OPS[hit["op"]](a,b)!=c:
                    continue
            except (ValueError,ZeroDivisionError):
                continue
            for label in ("a","b","c"):
                start,end = hit.span(label)
                start += inspected
                end += inspected
                for i,tid in enumerate(tokens):
                    lo,hi=prefix_lengths[i:i+2]
                    if lo<start or hi>end or not NUM_TEXT.fullmatch(tok.decode([tid],skip_special_tokens=False)):
                        continue
                    found.setdefault(i,{"offset":i,"token":tid,"kind":f"proof_{label}","equation":[str(a),hit["op"],str(b),str(c)]})
        inspected += len(line)
    for event in TRIAL.MATH.DECLARATION.finditer(text):
        next_line = text.find("\n",event.end())
        stop = next_line if next_line>=0 else len(text)
        candidate = TRIAL.MATH.final_rational(text[event.start():stop])
        if str(candidate)!=gold:
            continue
        for i,tid in enumerate(tokens):
            lo,hi = prefix_lengths[i:i+2]
            if event.end()<=lo<hi<=stop and NUM_TEXT.fullmatch(tok.decode([tid],skip_special_tokens=False)):
                found.setdefault(i,{"offset":i,"token":tid,"kind":"verified_answer_digit","equation":None})
    return [m for i,m in sorted(found.items()) if i<704 and m["token"] not in stop_ids][:60]


def choose_eval(tok,prior_cases):
    files,keys,shapes,grams = BENCH.history()
    retained = set()
    for q in prior_cases:
        normalized = BENCH.gsm.rate.diag.words(q["question"])
        keys.add(normalized)
        shapes.add(BENCH.gsm.template(normalized))
        grams.update(BENCH.gsm.rate.diag.grams(normalized))
        if "author_row_index" in q:
            retained.add(q["author_row_index"])
    available = []
    for index,item in enumerate(BENCH.gsm.author_train()):
        if index in retained:
            continue
        steps = len(BENCH.gsm.verified_steps(item["answer"]))
        if steps<2:
            continue
        try:
            gold = str(Fraction(item["answer"].rpartition("####")[2].strip().replace(",","")))
        except (ValueError,ZeroDivisionError):
            continue
        available.append({"id":f"ffn-branch-math-fresh-{index}","author_row_index":index,"question":item["question"],
                          "gold":gold,"stratum":"two" if steps==2 else "three_plus"})
    selected,_ = BENCH.select(available,{"two":TEST_MATH//2,"three_plus":TEST_MATH//2},"stratum",keys,shapes,grams,
                              "archived-direct-math-branch-v1-fresh")
    for q in selected:
        q["prompt"] = TRIAL.PROMPT+q["question"].strip()+"\n\nSolution:\n"
        q["input_ids"] = tok.encode(q["prompt"],add_special_tokens=False).ids
    return selected,[Path(f) for f in files if REPORT not in Path(f).parents]


def freeze():
    if LOCK.exists():
        config = BENCH.read(LOCK)
        for file,digest in config["pins"].items():
            verify(Path(file),digest)
        return config
    receiver = BENCH.read(BENCH.JOINT)
    tok_path = Path(receiver["path"])/"tokenizer.json"
    verify(tok_path,receiver["files"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tok_path))
    cohort = BENCH.read(TRIAL.LOCK)
    phase = BENCH.read(memo.LOCK)
    ffn = BENCH.read(earlier.LOCK)
    archive = BENCH.read(memo.ARCHIVE)
    raw = BENCH.read(memo.SOURCE)
    verify(memo.ARCHIVE,raw["protocol_sha256"])
    previous_support = cohort["support"]+[x["case"] for x in phase["supports"]]+ffn["cases"]
    blocked = {BENCH.gsm.rate.diag.words(q["question"]) for q in previous_support}
    source = {r["id"]:r for r in raw["rows"] if r["strict"] and r["finish"]=="eos"}
    math_fit = []
    for q in sorted(archive["cases"],key=lambda x:digest_order("train-archive",x["id"])):
        key = q["id"]
        if key not in source or BENCH.gsm.rate.diag.words(q["question"]) in blocked:
            continue
        donor = source[key]
        if str(donor["answer"])!=q["gold"] or tok.encode(q["prompt"],add_special_tokens=False).ids!=q["input_ids"]:
            continue
        positions = proof_marks(tok,donor["tokens"],q["gold"],BENCH.STOPS)
        if len(positions)<4 or not any(p["kind"].startswith("proof_") for p in positions):
            continue
        math_fit.append({"id":key,"question":q["question"],"author_row_index":q["author_row_index"],"gold":q["gold"],
                         "input_ids":q["input_ids"],"reference_tokens":donor["tokens"][:705],"marks":positions})
        if len(math_fit)==TRAIN_MATH:
            break
    if len(math_fit)!=TRAIN_MATH:
        raise ValueError(f"Only {len(math_fit)} native proofs have exact token-level arithmetic anchors")
    math_eval,history_files = choose_eval(tok,previous_support+archive["cases"])
    code = PANEL.freeze()
    code_raw_path = BENCH.WORK.parent/"joint_teacher_readout_adapt.json"
    code_raw = BENCH.read(code_raw_path)
    if code_raw["role"]!="joint_teacher_readout" or code_raw["split"]!="adapt":
        raise ValueError("Expected the existing joint-student code adaptation tape")
    raw_code = {row["id"]:row for row in code_raw["rows"] if row["strict"]}
    code_fit = []
    for x in sorted(code["cases"]["adapt"],key=lambda q:digest_order("code-guard",q["id"])):
        if x["id"] not in raw_code:
            continue
        r = raw_code[x["id"]]
        sequence = r["tokens"]+[r["terminal"]]
        offsets = sorted({round(i*(len(sequence)-1)/(RUN_LIMIT-1)) for i in range(RUN_LIMIT)})
        marks = [{"offset":i,"token":sequence[i],"kind":"code_guard","equation":None} for i in offsets]
        code_fit.append(x|{"reference_tokens":sequence,"marks":marks})
        if len(code_fit)==TRAIN_CODE:
            break
    if len(code_fit)!=TRAIN_CODE:
        raise ValueError("No enough independent archived guard paths for fixed quota")
    code_eval = sorted(code["cases"]["check"],key=lambda q:digest_order("code-evaluate",q["id"]))[:TEST_CODE]
    if {q["id"] for q in code_fit}&{q["id"] for q in code_eval}:
        raise ValueError("Fit and code evaluation overlap")
    deps = (Path(__file__),Path(memo.argument.__file__),Path(TRIAL.__file__),Path(PANEL.__file__),Path("src/drydistill/olmo_rope.py"),
            memo.ARCHIVE,memo.SOURCE,TRIAL.LOCK,memo.LOCK,earlier.LOCK,PANEL.LOCK,BENCH.JOINT,tok_path,code_raw_path,
            BENCH.TRAIN,*history_files)
    plan = {"pins":{str(p):sha(p) for p in sorted(set(deps),key=str)},"receiver":receiver,"math_fit":math_fit,"code_fit":code_fit,
            "math_eval":math_eval,"code_eval":code_eval,"layer":LAYER,"rank":RANK,"relative_weight_limit":TARGET_RELATIVE,
            "max_action_gap":6.0,"required_logit_gain_above_rival":0.375,"max_target_raw_fraction":0.15,
            "math_cap":MATH_CAP,"code_cap":CODE_CAP,"math_batch":8,"code_batch":4,"stops":BENCH.STOPS,
            "fixed_56_opened":False,"math_evaluation_outcomes_opened_at_freeze":False,
            "fit":"Archive source native paths only. Fit changes to non-EOS operand/result/answer digits in exactly verified math proofs. "
                  "On the same receiver prefix at each selected action, use the native full-vocabulary target/rival margin and the exact "
                  "local backward linearization through the two RMS norms and fixed LM head. Ridge fit a rank-8 correction from receiver "
                  "gated FFN features to those minimal local action residuals. Code source states target zero shift. A cyclic permutation "
                  "of arithmetic correction targets on identical inputs is the equal-weight-dose control. All edits are merged BF16 "
                  "weights in one unchanged-shape down_proj matrix, without extra parameters or decoder-time modifications.",
            "candidate_gate":"At least 2 net strict math examples over native and scrambled at native EOS and unchanged cap, with "
                             "no lost native strict code example, same planned model size and one merged weight matrix only."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("frozen",len(math_fit),len(math_eval),len(code_eval),"math positions",sum(len(q["marks"]) for q in math_fit),sha(LOCK),flush=True)
    return plan


@contextmanager
def capture_at(net,layer,positions):
    seen = {}
    down = net.model.layers[layer].mlp.down_proj

    def mlp(_module,args,output):
        seen["z"] = args[0][0,positions,:].float().cpu()
        seen["raw"] = output[0,positions,:].float().cpu()

    def final(_module,args):
        seen["hidden"] = args[0][0,positions,:].float().cpu()

    handles = (down.register_forward_hook(mlp),net.model.norm.register_forward_pre_hook(final))
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def norm_backprop(vector,scale,input_,eps):
    valued = vector*scale
    variance = input_.square().mean()+eps
    return (valued-input_*(input_*valued).mean()/variance)*variance.rsqrt()


def branch_features(net,plan,q):
    offset = len(q["input_ids"])-1
    positions = torch.tensor([offset+m["offset"] for m in q["marks"]],device=net.device)
    ids = torch.tensor([q["input_ids"]+q["reference_tokens"][:-1]],device=net.device)
    with capture_at(net,plan["layer"],positions) as captured, olmo_layer_rope(net):
        scores = net(input_ids=ids,logits_to_keep=positions,use_cache=False).logits[0].float().cpu()
    return scores,captured


def prepare(net,plan):
    code,positive = [],[]
    post_norm = net.model.layers[plan["layer"]].post_feedforward_layernorm.weight.detach().float().cpu()
    final_norm = net.model.norm.weight.detach().float().cpu()
    eps = net.config.rms_norm_eps
    for q in plan["math_fit"]:
        scores,states = branch_features(net,plan,q)
        samples = []
        for i,mark in enumerate(q["marks"]):
            scores_i = scores[i]
            desired = mark["token"]
            native = int(scores_i.argmax())
            gap = float(scores_i[native]-scores_i[desired])
            if native==desired or not 0.125<=gap<=plan["max_action_gap"]:
                continue
            difference = (net.lm_head.weight[desired].float()-net.lm_head.weight[native].float()).cpu()
            mapped = norm_backprop(difference,final_norm,states["hidden"][i],eps)
            jacobian = norm_backprop(mapped,post_norm,states["raw"][i],eps)
            change = jacobian*((gap+plan["required_logit_gain_above_rival"])/jacobian.square().sum().clamp_min(1e-12))
            raw_norm = states["raw"][i].norm()
            bound = plan["max_target_raw_fraction"]*raw_norm
            change *= min(1.0,float(bound/change.norm().clamp_min(1e-12)))
            samples.append((states["z"][i],change,{"case":q["id"],"mark":i,"offset":mark["offset"],"kind":mark["kind"],
                                                   "target":desired,"prior_rival":native,"native_gap":gap}))
        positive.extend(samples[:RUN_LIMIT])
        print("fit archive",q["id"],len(samples[:RUN_LIMIT]),flush=True)
    for q in plan["code_fit"]:
        _,states = branch_features(net,plan,q)
        code.extend(states["z"])
    return positive,code


def ridge(x,y,r):
    z = x.double()
    covariance = z@z.T
    scale = covariance.diag().median().clamp_min(1e-8)
    randomized = y.double()
    _,_,basis = torch.linalg.svd(randomized,full_matrices=False)
    direction = basis[:r].T.contiguous()
    stages = torch.linalg.solve(covariance+torch.eye(len(z),dtype=z.dtype)*(.075*scale),z)
    left = (randomized@direction).T@stages
    return (direction@left).float()


def equalize(base,first,second,relative):
    b = base.float()
    original = b.norm()
    limit = relative*original
    targets = [direction*(limit/direction.norm().clamp_min(1e-12)) for direction in (first,second)]
    native = [(b+vec).bfloat16() for vec in targets]
    actual = [float((w.float()-b).norm()/original) for w in native]
    if not all(x>0 for x in actual) or max(actual)/min(actual)>1.03 or max(actual)>relative*1.03:
        raise ValueError(f"The two BF16 controls are not equal-dose: {actual}")
    return native,actual


def after_support(net,plan,selection):
    values,self_wins = [],0
    active = defaultdict(list)
    for mark in selection:
        active[mark["case"]].append(mark)
    for q in plan["math_fit"]:
        if q["id"] not in active:
            continue
        logits,_ = branch_features(net,plan,q)
        for mark in active[q["id"]]:
            at = logits[mark["mark"]]
            target = mark["target"]
            rival = mark["prior_rival"]
            values.append(float(at[target]-at[rival])+mark["native_gap"])
            self_wins += int(int(at.argmax())==target)
    return {"target_top1":self_wins,"named_rival_gain_mean":sum(values)/len(values),"positive_gain":sum(x>0 for x in values)}


@torch.inference_mode()
def build(net,plan):
    down = net.model.layers[plan["layer"]].mlp.down_proj.weight
    original = down.detach().cpu().clone()
    positive,code = prepare(net,plan)
    evidence = {"protocol_sha256":sha(LOCK),"active_math_states":len(positive),"code_guard_states":len(code),
                "frozen_evaluation_opened":False,"outcome":"insufficient competitive verified source actions"}
    selected = [meta for _,_,meta in positive]
    if len(positive)<12 or len({m["case"] for m in selected})<4:
        write_json(FIT,evidence)
        print(evidence,flush=True)
        return None
    X = torch.stack([z for z,_,_ in positive]+[x*2 for x in code])
    target = torch.stack([d for _,d,_ in positive])
    zeros = torch.zeros(len(code),target.shape[-1],dtype=target.dtype)
    order = sorted(range(len(positive)),key=lambda k:digest_order("scramble-math-state",str(k)))
    permutation = torch.empty(len(order),dtype=torch.long)
    permutation[order] = torch.tensor(order[1:]+order[:1])
    first = ridge(X,torch.cat([target,zeros]),plan["rank"])
    second = ridge(X,torch.cat([target[permutation],zeros]),plan["rank"])
    values,actual = equalize(original,first,second,plan["relative_weight_limit"])
    merged = {"native":original,"math":values[0],"scrambled":values[1]}
    reports = {}
    for arm in ("math","scrambled"):
        down.copy_(merged[arm].to(down.device))
        reports[arm] = after_support(net,plan,selected)
        print("archive after",arm,reports[arm],flush=True)
    down.copy_(original.to(down.device))
    save_file(merged,PREP,metadata={"matrix":f"model.layers.{plan['layer']}.mlp.down_proj.weight","protocol_sha256":sha(LOCK)})
    evidence.update(outcome="BF16 merged matrix ready",matrix_sha256=sha(PREP),fit_action_rows=selected,
                    actual_relative_weight_doses=dict(zip(("math","scrambled"),actual,strict=True)),archive=reports)
    write_json(FIT,evidence)
    return merged


@torch.inference_mode()
def evaluate(net,tok,plan,merged):
    before = net.model.layers[plan["layer"]].mlp.down_proj.weight.detach().cpu().clone()
    down = net.model.layers[plan["layer"]].mlp.down_proj.weight
    for arm in ARMS:
        destination = WORK/f"evaluation_{arm}.json"
        if destination.exists():
            verify(FIT,BENCH.read(destination)["fit_sha256"])
            continue
        down.copy_(merged[arm].to(down.device))
        if not torch.equal(down.detach().cpu(),merged[arm]):
            raise ValueError("The merged BF16 model does not match the sealed physical matrix")
        math = []
        with olmo_layer_rope(net):
            for i in range(0,len(plan["math_eval"]),plan["math_batch"]):
                part = plan["math_eval"][i:i+plan["math_batch"]]
                math.extend(TRIAL.run_batch(net,tok,part,{"cap":plan["math_cap"],"stops":plan["stops"]}))
                print("native math",arm,len(math),sum(r["strict"] for r in math),flush=True)
        code = PANEL.generate(net,tok,plan["code_eval"],{"cap":plan["code_cap"],"stops":plan["stops"],"batch":plan["code_batch"]})
        write_json(destination,{"fit_sha256":sha(FIT),"role":arm,"math":math,"code":code})
    down.copy_(before.to(down.device))


def report(plan):
    fit = BENCH.read(FIT)
    verify(LOCK,fit["protocol_sha256"])
    if fit["outcome"]!="BF16 merged matrix ready":
        write_json(RESULT,{"fit_sha256":sha(FIT),"outcome":fit["outcome"],"eval_opened":False,"fixed_56_opened":False})
        return
    data,hashes = {},{}
    for role in ARMS:
        p = WORK/f"evaluation_{role}.json"
        data[role] = BENCH.read(p)
        verify(FIT,data[role]["fit_sha256"])
        hashes[str(p)] = sha(p)
    counts = {role:{task:{"strict":sum(x["strict"] for x in d[task]),"n":len(d[task]),
                         "correct":sum(x["correct"] for x in d[task]),"eos":sum(x["terminal"] is not None for x in d[task])}
                    for task in ("math","code")} for role,d in data.items()}
    comparisons = {}
    for role in ("native","scrambled"):
        pairs = {task:list(zip(data["math"][task],data[role][task],strict=True)) for task in ("math","code")}
        comparisons[role] = {task:{"wins":[a["id"] for a,b in q if a["strict"] and not b["strict"]],
                                   "losses":[b["id"] for a,b in q if b["strict"] and not a["strict"]],
                                   "identical_tokens":sum(a["tokens"]==b["tokens"] and a["terminal"]==b["terminal"] for a,b in q)}
                             for task,q in pairs.items()}
    enough = (all(len(x["math"]["wins"])-len(x["math"]["losses"])>=2 for x in comparisons.values())
              and not comparisons["native"]["code"]["losses"])
    result = {"fit_sha256":sha(FIT),"raw_sha256":hashes,"outcome":"archive gate passed" if enough else "archive gate failed",
              "eval_opened":True,"fixed_56_opened":False,"counts":counts,"math_against":comparisons,
              "by_id":{role:{task:[{k:x[k] for k in ("id","strict","correct","terminal")} for x in d[task]]
                             for task in ("math","code")} for role,d in data.items()}}
    write_json(RESULT,result)
    print({k:v for k,v in result.items() if k!="by_id"},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run","report"))
    args = parser.parse_args()
    plan = freeze()
    if args.mode=="freeze":
        return
    if args.mode=="report":
        report(plan)
        return
    with TRIAL.device_lease(3):
        net,tok = TRIAL.open_role({"models":{"student":plan["receiver"]}},"student",torch.device("cuda:3"))
        if FIT.exists():
            verify(LOCK,BENCH.read(FIT)["protocol_sha256"])
            if PREP.exists():
                from safetensors.torch import load_file
                verify(PREP,BENCH.read(FIT)["matrix_sha256"])
                merged = load_file(PREP)
            else:
                merged = None
        else:
            merged = build(net,plan)
        if merged is not None:
            evaluate(net,tok,plan,merged)
    report(plan)


if __name__ == "__main__":
    main()

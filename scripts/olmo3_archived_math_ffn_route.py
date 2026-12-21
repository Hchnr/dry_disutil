"""Route zero-gradient teacher FFN features at exact cached arithmetic answer states."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from scripts import olmo3_phase_arithmetic_memo as memo
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH = memo.PREVIOUS, memo.BENCH
PANEL = TRIAL.bench.panel
REPORT = TRIAL.REPORT / "archived_math_ffn_route"
WORK = TRIAL.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
OUTPUT = REPORT / "paired.json"
LAYERS = (24,28)
CAP = 32
DOSE = 0.10
QUOTA = 5
ROLES = ("native","math","code","scrambled_math")
TEACHERS = ("math31","code31","think")
PROMPT = ("Complete only the calculation on the last line. Give its exact numerical result and stop.\n\n"
          "Context: {question}\n\nCalculation: {a} {op} {b} = ")


def freeze():
    if LOCK.exists():
        document = BENCH.read(LOCK)
        for name,digest in document["pins"].items():
            verify(Path(name),digest)
        return document
    main = BENCH.read(TRIAL.LOCK)
    panel = PANEL.freeze()
    archive = BENCH.read(memo.ARCHIVE)
    sources = BENCH.read(memo.SOURCE)
    verify(memo.ARCHIVE,sources["protocol_sha256"])
    receiver = main["models"]["student"]
    tok_path = Path(receiver["path"])/"tokenizer.json"
    verify(tok_path,receiver["files"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tok_path))
    exclusions = {BENCH.gsm.rate.diag.words(q["question"]) for q in main["support"]}
    exclusions.update(BENCH.gsm.rate.diag.words(x["case"]["question"]) for x in BENCH.read(memo.LOCK)["supports"])
    source = {row["id"]:row for row in sources["rows"] if row["strict"]}
    eligible = []
    for q in archive["cases"]:
        key = q["id"]
        if key not in source or BENCH.gsm.rate.diag.words(q["question"]) in exclusions:
            continue
        if str(source[key]["answer"])!=q["gold"]:
            raise ValueError(f"Verified source outcome changed for {key}")
        for equation in memo.argument.indexed_equations(source[key]["text"]):
            a,b,c,op = (equation[k] for k in ("a","b","c","op"))
            if str(c)==q["gold"] or not 0<c<=1_000_000 or any(x<=0 or x.denominator>24 or x>1_000_000 for x in (a,b,c)):
                continue
            if op in ("*","/") and min(a,b)==1:
                continue
            prompt = PROMPT.format(question=q["question"].strip(),a=a,b=b,op=op)
            ids = tok.encode(prompt,add_special_tokens=False).ids
            truth = tok.encode(str(c),add_special_tokens=False).ids
            joint = tok.encode(prompt+str(c),add_special_tokens=False).ids
            if not truth or joint != ids+truth or not tok.decode([truth[0]],skip_special_tokens=False)[:1].isdigit():
                continue
            eligible.append({"id":key,"question":q["question"],"a":str(a),"b":str(b),"gold":str(c),"op":op,
                             "question_gold":q["gold"],"prompt":prompt,"input_ids":ids,"gold_ids":truth})
    group, seen, used = Counter(), set(), set()
    cases = []
    order = sorted(eligible,key=lambda q:sha256(f"drydistill/archived-ffn-route-v1/{q['id']}/{q['a']}/{q['op']}/{q['b']}".encode()).digest())
    for x in order:
        op = x["op"]
        a,b = (sorted((x["a"],x["b"])) if op in "+*" else (x["a"],x["b"]))
        stamp = (a,op,b)
        if group[op]>=QUOTA or x["id"] in seen or stamp in used:
            continue
        cases.append(x)
        seen.add(x["id"])
        used.add(stamp)
        group[op] += 1
    if len(cases)!=4*QUOTA:
        raise ValueError(f"Exact aligned archive cannot fill the chosen operation strata: {dict(group)}; pool {Counter(x['op'] for x in eligible)}")
    source_spec = {role:panel["models"][role] for role in TEACHERS}
    deps = [Path(__file__),memo.ARCHIVE,memo.SOURCE,TRIAL.LOCK,memo.LOCK,PANEL.LOCK,Path(memo.argument.__file__),
            Path(memo.__file__),Path(TRIAL.MATH.__file__),Path("src/drydistill/olmo_rope.py"),tok_path]
    for item in source_spec.values():
        root = Path(item["path"])
        deps.extend((root/"config.json",root/"model.safetensors.index.json"))
    plan = {"pins":{str(p):sha(p) for p in deps},"receiver":receiver,"teachers":source_spec,"roles":ROLES,
            "cases":cases,"layers":LAYERS,"cap":CAP,"dose_fraction":DOSE,"stops":main["stops"],
            "operation_counts":dict(group),"opening_56":False,
            "semantics":"Only an exact intermediate operation in a strict native Math3.1 proof. Omit its result from the "
                        "shared prompt and independently score receiver numeric value and natural EOS. Prohibit using already "
                        "studied short or phase support questions. Interpreter lookup, no demonstrations, no weight training.",
            "intervention":"Clone the exact student cache immediately before the last separator token of the RHS decision. "
                           "On only that token, apply a teacher-minus-Think normalized FFN direction at fixed residual layers, "
                           "using the exact student MLP input in each arm. Scale the injected FP32 vector to a fixed fraction of "
                           "the native unperturbed normalized FFN norm at that site; use equal magnitude Code-minus-Think and "
                           "fixed sign-scrambled math directions. No teacher token, answer or stop forcing. Release the hook "
                           "before all generated tokens. Each branch runs under the original BF16 decoder and native EOS.",
            "decision":"A promising semantic donor effect requires at least +2 net strict examples over native AND "
                       "each norm-matched negative control, plus a positive median canonical first-token full-vocabulary margin "
                       "difference versus each negative control. No 56-partition access or physical portability claim."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("frozen",len(cases),group,sha(LOCK),flush=True)
    return plan


def names_for(layer):
    prefix = f"model.layers.{layer}"
    return tuple(f"{prefix}.{suffix}.weight" for suffix in ("mlp.gate_proj","mlp.up_proj","mlp.down_proj","post_feedforward_layernorm"))


def source_weights(plan,device):
    sources = {}
    for role,spec in plan["teachers"].items():
        home = Path(spec["path"])
        cfg = BENCH.read(home/"config.json")
        if cfg["hidden_act"]!="silu" or cfg["hidden_size"]!=4096:
            raise ValueError(f"Source MLP family changed for {role}")
        index = BENCH.read(home/"model.safetensors.index.json")["weight_map"]
        names = {name for layer in plan["layers"] for name in names_for(layer)}
        loaded = {}
        for file in sorted({index[name] for name in names}):
            verify(home/file,spec["shards"][file])
            with safe_open(home/file,framework="pt",device="cpu") as reader:
                for name in sorted(n for n in names if index[n]==file):
                    loaded[name] = reader.get_tensor(name).to(device)
        sources[role] = {layer:(tuple(loaded[n] for n in names_for(layer)),cfg["rms_norm_eps"]) for layer in plan["layers"]}
    return sources


def post_ffn(weights,x):
    (wg,wu,wd,scale),eps = weights
    gate = F.silu(F.linear(x,wg))
    raw = F.linear(gate*F.linear(x,wu),wd).float()
    normalized = raw*raw.square().mean(-1,keepdim=True).add(eps).rsqrt()
    return normalized.to(x.dtype).mul(scale).float()


def squared_norm(vector):
    return vector.float().square().sum().sqrt()


class Route:
    def __init__(self,net,plan,sources):
        self.net = net
        self.plan = plan
        self.sources = sources
        self.inputs = {}
        self.reference = {}
        self.stats = {}
        self.signs = {}
        for layer in plan["layers"]:
            sign = torch.ones(4096)
            order = torch.randperm(4096,generator=torch.Generator().manual_seed(39171+layer))
            sign[order[:2048]] = -1
            self.signs[layer] = sign.to(net.device)

    def capture(self,layer):
        def tap(_module,args):
            self.inputs[layer] = args[0][:,-1:,:].detach()
        return tap

    def replace(self,layer,role):
        def tap(_module,_args,result):
            if result.shape[:2]!=(1,1):
                raise ValueError("Routing must touch the single archived decision token")
            if role=="native":
                self.reference[layer] = squared_norm(result)
                return result
            current = self.inputs[layer]
            branch = post_ffn(self.sources["code31" if role=="code" else "math31"][layer],current)
            think = post_ffn(self.sources["think"][layer],current)
            direction = branch-think
            if role=="scrambled_math":
                direction = direction*self.signs[layer]
            native_norm = self.reference[layer]
            raw_norm = squared_norm(direction)
            dose = self.plan["dose_fraction"]*native_norm
            routed = (result.float()+direction*(dose/raw_norm.clamp_min(1e-12))).to(result.dtype)
            achieved = squared_norm(routed.float()-result.float())
            self.stats[layer] = {"native_norm":float(native_norm),"direction_bf16_readback_norm":float(raw_norm),
                                 "requested_injected_norm":float(dose),"achieved_injected_norm":float(achieved)}
            return routed
        return tap

    @contextmanager
    def on(self,role):
        self.stats = {}
        handles = []
        for index in self.plan["layers"]:
            layer = self.net.model.layers[index]
            if role!="native":
                handles.append(layer.mlp.register_forward_pre_hook(self.capture(index)))
            handles.append(layer.post_feedforward_layernorm.register_forward_hook(self.replace(index,role)))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.inputs.clear()


def margin(scores,target):
    top = int(scores.argmax())
    competitor = scores.clone()
    competitor[target] = -torch.inf
    return {"canonical_target":target,"native_top":top,"rank":1+int((scores>scores[target]).sum()),
            "full_vocab_margin":float(scores[target]-competitor.max()),"target_top1":top==target}


def decode(step,tok,q,state,plan):
    tokens = []
    terminal = None
    for _ in range(plan["cap"]):
        result = int(state.logits[0,-1].argmax())
        if result in plan["stops"]:
            terminal = result
            break
        tokens.append(result)
        if len(tokens)==plan["cap"]:
            break
        state = step([result],state.past_key_values)
    text = tok.decode(tokens,skip_special_tokens=False).rsplit("</think>",1)[-1]
    value = TRIAL.MATH.final_rational(text)
    if value is None:
        value = TRIAL.MATH.rational(text)
    exact = value is not None and str(value)==q["gold"]
    return {"tokens":tokens,"terminal":terminal,"exact":exact,"strict":exact and terminal is not None,
            "parsed":None if value is None else str(value),"text":text}


@torch.inference_mode()
def test(plan,gpu):
    output = WORK/f"cases_gpu{gpu}.json"
    if output.exists():
        verify(LOCK,BENCH.read(output)["protocol_sha256"])
        return
    device = torch.device(f"cuda:{gpu}")
    net,tok = TRIAL.open_role({"models":{"student":plan["receiver"]}},"student",device)
    sources = source_weights(plan,device)
    router = Route(net,plan,sources)
    results = []
    with memo.proof.action.steppable(net) as step:
        for case in plan["cases"][gpu-3::2]:
            prompt = case["input_ids"]
            prefix = step(prompt[:-1]).past_key_values
            entry = {"id":case["id"],"op":case["op"],"gold":case["gold"],"branches":{}}
            for role in plan["roles"]:
                with router.on(role):
                    state = step(prompt[-1:],deepcopy(prefix))
                    decision = margin(state.logits[0,-1].float(),case["gold_ids"][0])
                    trace = dict(router.stats)
                branch = decode(step,tok,case,state,plan)
                branch.update(decision=decision,routing=trace)
                entry["branches"][role] = branch
            first = entry["branches"]["native"]
            repeated = decode(step,tok,case,step(prompt[-1:],deepcopy(prefix)),plan)
            entry["native_replay_exact"] = all(first[k]==repeated[k] for k in ("tokens","terminal"))
            results.append(entry)
            print(case["id"],case["op"],[(r,entry["branches"][r]["strict"],round(entry["branches"][r]["decision"]["full_vocab_margin"],3))
                                             for r in plan["roles"]],"native_exact",entry["native_replay_exact"],flush=True)
    write_json(output,{"protocol_sha256":sha(LOCK),"gpu":gpu,"rows":results})


def report(plan):
    rows,pins = [],{}
    for gpu in (3,4):
        path = WORK/f"cases_gpu{gpu}.json"
        data = BENCH.read(path)
        verify(LOCK,data["protocol_sha256"])
        if data["gpu"]!=gpu or [r["id"] for r in data["rows"]]!=[q["id"] for q in plan["cases"][gpu-3::2]]:
            raise ValueError("The archived matched cohort changed")
        rows.extend(data["rows"])
        pins[str(path)] = sha(path)
    outcomes,against = {},{}
    for role in plan["roles"]:
        here = [row["branches"][role] for row in rows]
        outcomes[role] = {"exact":sum(r["exact"] for r in here),"strict":sum(r["strict"] for r in here),
                          "natural_eos":sum(r["terminal"] is not None for r in here),
                          "first_canonical_top1":sum(r["decision"]["target_top1"] for r in here)}
        if role=="math":
            continue
        deltas = [row["branches"]["math"]["decision"]["full_vocab_margin"]-
                  row["branches"][role]["decision"]["full_vocab_margin"] for row in rows]
        outcomes_role = [(row["branches"]["math"]["strict"],row["branches"][role]["strict"]) for row in rows]
        against[role] = {"strict_gains":sum(m and not c for m,c in outcomes_role),
                         "strict_losses":sum(c and not m for m,c in outcomes_role),
                         "median_canonical_first_margin_change":median(deltas),
                         "mean_canonical_first_margin_change":sum(deltas)/len(deltas),
                         "examples_math_margin_higher":sum(d>0 for d in deltas)}
    passes = (all(x["strict_gains"]-x["strict_losses"]>=2 for x in against.values()) and
              all(against[r]["median_canonical_first_margin_change"]>0 for r in ("code","scrambled_math")))
    result = {"protocol_sha256":sha(LOCK),"raw_sha256":pins,"n_pairs":len(rows),"native_cache_replay_exact":sum(r["native_replay_exact"] for r in rows),
              "outcomes":outcomes,"math_against":against,"fixed_gate_passed":passes,"holdout_opened":False,
              "source_injected_ratio_range": {role:[min(v),max(v)] for role in plan["roles"] if role!="native"
                  and (v:=[m["achieved_injected_norm"]/m["native_norm"] for r in rows for m in r["branches"][role]["routing"].values()])},
              "individual": [{"id":r["id"],"op":r["op"],"gold":r["gold"],"native_replay_exact":r["native_replay_exact"],
                              "arms":{role:{k:x[k] for k in ("exact","strict","parsed","terminal","decision")} for role,x in r["branches"].items()}}
                             for r in rows]}
    write_json(OUTPUT,result)
    print({k:v for k,v in result.items() if k!="individual"},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","report"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args = parser.parse_args()
    plan = freeze()
    if args.mode=="freeze":
        return
    if args.mode=="report":
        report(plan)
        return
    if args.gpu is None:
        parser.error("Probe requires --gpu")
    with TRIAL.device_lease(args.gpu):
        test(plan,args.gpu)


if __name__ == "__main__":
    main()

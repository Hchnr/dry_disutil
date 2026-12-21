"""Test question-role steering with arithmetic facts held fixed across paired prompts."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import probe_olmo31_unit_semantics as data
from scripts.ifeval_run import sha, verify, write_json

BASE, TRIAL = data.original, data.original.prior.TRIAL
REPORT = BASE.REPORT / "question_role_pair_geometry"
WORK = BASE.WORK / "question_role_pair_geometry"
LOCK, SOURCE_GATE = REPORT/"protocol.json", REPORT/"source_geometry.json"
LAYERS = (16,20,24,28)
QUERIES = ("base","net","base_reworded")
MODELS = ("fixed_masked","math31","code31")
GROUPS = {
    "source": (
        ("school-desk","a class supply desk","tickets","How many tickets were recorded before the change?",
         "What is the number of tickets after the correction?","In the opening record, what ticket count was listed?"),
        ("market-credit","a market booth","dollars","What was the booth's original amount?",
         "How much did the booth have once the correction was applied?","Give only the booth amount prior to the adjustment."),
        ("practice-points","a practice league","points","How many points did the first tally show?",
         "How many points does the updated tally show?","Give the points figure from the tally as originally written."),
        ("parcel-count","a parcel counter","boxes","How many boxes were entered initially?",
         "How many boxes were counted at the end?","What number of boxes appears in the pre-correction record?")),
    "holdout": (
        ("library-returns","a library stock clerk","books","What book quantity belongs to the unamended list?",
         "What quantity of books should the clerk file now?","How many books does the starting inventory specify?"),
        ("ferry-reservations","a ferry reservation desk","seats","How many seats are shown on the opening sheet?",
         "How many seats belong on the sheet that reflects the revision?","What seat quantity was on the sheet before revision?"),
        ("orchard-crates","an orchard shipment ledger","crates","What is the shipment count as first logged?",
         "What is the corrected number of crates in the shipment?","Read out the crate quantity in the initial entry."),
        ("fuel-tank","a depot fuel record","liters","What volume does the earlier entry document?",
         "What is the volume implied by the completed entry?","Give the liters listed before recording the correction.")),
}


def ordering(text):
    return sha256(text.encode()).digest()


def numeric_bins():
    pairs = [(lo,hi) for lo in range(2,10) for hi in range(lo+1,min(lo+5,10))]
    pairs.sort(key=lambda q:ordering(f"question-role-numeric-v1:{q}"))
    return {"source":pairs[:len(pairs)//2],"holdout":pairs[len(pairs)//2:]}


def freeze():
    if LOCK.exists():
        protocol = data.read(LOCK)
        for file,digest in protocol["pins"].items():
            verify(Path(file),digest)
        return protocol
    previous = BASE.freeze()
    checkpoints = previous["models"]
    tokenizer_path = {role:Path(checkpoints[role]["path"])/"tokenizer.json" for role in MODELS}
    tokenizers = {role:Tokenizer.from_file(str(path)) for role,path in tokenizer_path.items()}
    tok = tokenizers["fixed_masked"]
    numeric = numeric_bins()
    splits = {}
    for split, families in GROUPS.items():
        cases = []
        for family, place, unit, base_q, net_q, reworded_q in families:
            values = sorted(numeric[split],key=lambda q:ordering(f"question-role-v1:{family}:{q}"))[:(6 if split=="source" else 8)]
            for i,(lo,hi) in enumerate(values):
                base,net = (lo,hi) if i%2==0 else (hi,lo)
                adjustment = net-base
                blocks = [f"The untouched entry records {base} {unit}.",
                          f"The signed correction is {adjustment:+d} {unit}.",
                          f"The arithmetic check is {base} {adjustment:+d} = {net}, in {unit}.",
                          f"The amended entry records {net} {unit}."]
                if i%4 in (2,3):
                    blocks = [blocks[3],blocks[1],blocks[2],blocks[0]]
                memo = f"The following are notes from {place}. " + " ".join(blocks)
                request = {"base":base_q,"net":net_q,"base_reworded":reworded_q}
                item = {"id":f"{family}-{i}","family":family,"base":base,"net":net,"adjustment":adjustment,
                        "ledger":memo,"role_inputs":{}}
                for role,question in request.items():
                    prompt = f"Read the question first, then consult the notes.\nQuestion: {question}\n\n{memo}\n\n"
                    prompt += "Give only the requested numeric value.\nRequested value:"
                    ids = tok.encode(prompt,add_special_tokens=False).ids
                    # Last-token unembedding predicts digit or separator; append a single normal space identically.
                    separator = tok.encode(" ",add_special_tokens=False).ids
                    candidates = {k:tok.encode(str(v),add_special_tokens=False).ids
                                  for k,v in (("base",base),("net",net))}
                    if any(len(v)!=1 for v in candidates.values()) or any(
                        t.encode(prompt,add_special_tokens=False).ids!=ids or
                        t.encode(" ",add_special_tokens=False).ids!=separator or any(
                            t.encode(prompt+" "+str(v),add_special_tokens=False).ids!=ids+separator+candidates[k]
                            for k,v in (("base",base),("net",net))) for t in tokenizers.values()
                    ):
                        raise ValueError("Shared tokenizer mismatch on query or candidate value")
                    item["role_inputs"][role] = {"question":question,"input_ids":ids+separator,
                                                  "target_id":candidates["net" if role=="net" else "base"][0],
                                                  "foil_id":candidates["base" if role=="net" else "net"][0]}
                cases.append(item)
        splits[split] = sorted(cases,key=lambda q:ordering(f"question-role-batches:{q['id']}"))
    files = [Path(__file__),BASE.LOCK,*tokenizer_path.values()]
    protocol = {"pins":{str(p):sha(p) for p in files},"models":checkpoints,"stops":previous["stops"],
                "layers":list(LAYERS),"batch":6,"cap":64,"splits":splits,
                "candidate_gate":{"minimum_teacher_pair_gains":2,"maximum_mapped_pair_losses":0,
                                  "minimum_mapped_pair_gains":2},
                "scope":"Paired counterfactual questions share signed arithmetic facts, ledger order and "
                        "terminal answer slot. Left/right target magnitudes exchange with positive versus "
                        "negative correction. Compare a same-role paraphrase to the question-role swap. "
                        "Lexical families and unordered candidate-value pairs are disjoint between splits. "
                        "No generated answer cue is inserted; the scores are natural-model logits from a "
                        "numeric-answer prompt. Reproduce initial-space role signal on held only after sealing "
                        "teacher eligibility. Qualify native BF16 physical maps if gains exist, never assume "
                        "the logits or activation covariance establish native reasoning generalization."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,protocol)
    print("role pair freeze", {k:len(v) for k,v in splits.items()},sha(LOCK),flush=True)
    return protocol


def records(plan,split):
    return [
        {"id":f"{case['id']}/{role}","pair_id":case["id"],"family":case["family"],"role":role,
         "sign":1 if case["adjustment"]>0 else -1,
         "gold":str(case["net"] if role=="net" else case["base"])} | case["role_inputs"][role]
        for case in plan["splits"][split] for role in QUERIES
    ]


def hook_capture(model,layers):
    stash, hooks = {}, []
    for n in layers:
        module = model.model.layers[n].self_attn.o_proj
        def collect(_module,args,layer=n):
            stash[layer] = args[0][:,-1,:].detach().float().cpu()
        hooks.append(module.register_forward_pre_hook(collect))
    return stash,hooks


def batch_forward(model,rows):
    pad = model.config.pad_token_id
    width = max(len(q["input_ids"]) for q in rows)
    inputs = [[pad]*(width-len(q["input_ids"]))+q["input_ids"] for q in rows]
    masks = [[0]*(width-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q in rows]
    seq = torch.tensor(inputs,device=model.device)
    mask = torch.tensor(masks,device=model.device)
    return model(input_ids=seq,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,0].float()


def op_scores(logits,rows):
    result = []
    for scores,q in zip(logits,rows,strict=True):
        target,foil = q["target_id"],q["foil_id"]
        guessed = int(scores.argmax())
        result.append({k:q[k] for k in ("id","pair_id","family","role","sign","gold")} |
                      {"target_foil_margin":float(scores[target]-scores[foil]),
                       "exact_top1":guessed==target,"winner_id":guessed,
                       "target_rank":int((scores>scores[target]).sum())+1})
    return result


@torch.inference_mode()
def capture(plan,role,split,gpu):
    path = REPORT/f"{split}_{role}.json"
    binary = WORK/f"{split}_{role}.pt"
    if path.exists():
        report = data.read(path)
        verify(LOCK,report["protocol_sha256"])
        verify(binary,report["tensor_sha256"])
        return report
    if split=="holdout":
        sealed = data.read(SOURCE_GATE)
        verify(LOCK,sealed["protocol_sha256"])
        if sealed["static_candidate_eligible"]:
            raise ValueError("Complete or formally reject physical fit before held capture")
    complete, matrices = [], {i:[] for i in plan["layers"]}
    with BASE.models.leases.gpu_lease(gpu) as device:
        model,_ = BASE.models.open_role(plan,role,device)
        stash,hooks = hook_capture(model,plan["layers"])
        rows = records(plan,split)
        try:
            with olmo_layer_rope(model):
                for at in range(0,len(rows),plan["batch"]):
                    group = rows[at:at+plan["batch"]]
                    logit = batch_forward(model,group)
                    complete.extend(op_scores(logit,group))
                    for i, values in matrices.items():
                        values.append(stash[i])
        finally:
            for hook in hooks:
                hook.remove()
    torch.save({layer:torch.cat(x) for layer,x in matrices.items()},binary)
    report = {"protocol_sha256":sha(LOCK),"tensor_sha256":sha(binary),"role":role,"split":split,"gpu":gpu,
              "rows":complete}
    write_json(path,report)
    print("role pair capture",role,split,len(complete),sha(path),flush=True)
    return report


def read_role(split,role):
    path = REPORT/f"{split}_{role}.json"
    data_ = data.read(path)
    verify(LOCK,data_["protocol_sha256"])
    return path,data_["rows"]


def pairs(rows):
    by_id = {}
    for row in rows:
        by_id.setdefault(row["pair_id"],{})[row["role"]] = row
    return {k:{role:v[role] for role in QUERIES} for k,v in by_id.items()}


def paired_metrics(rows):
    values = pairs(rows)
    full = [k for k,v in values.items() if v["base"]["target_foil_margin"]>0 and v["net"]["target_foil_margin"]>0]
    logits = [sum(v[k]["target_foil_margin"] for k in ("base","net")) for v in values.values()]
    target = {v:sum(r[v]["target_foil_margin"]>0 for r in values.values()) for v in QUERIES}
    return {"both_roles":len(full),"pairs":len(values),"both_role_ids":full,
            "role_correct":target,"target_exact_argmax":sum(q["exact_top1"] for q in rows),
            "mean_paired_role_contrast":sum(logits)/len(logits),
            "direction_tied_or_wrong":Counter(row["role"] for row in rows if row["target_foil_margin"]<=0)}


def geometric(held):
    measures = {}
    for role in MODELS:
        paths = {name:WORK/f"{name}_{role}.pt" for name in ("source","holdout") if name=="source" or held}
        matrices = {name:torch.load(path,weights_only=True) for name,path in paths.items()}
        role_stats = {}
        for layer,m in matrices["source"].items():
            a,b,c = m.reshape(-1,3,m.shape[-1]).unbind(1)
            motion, nuisance = b-a,c-a
            normalized = motion/motion.norm(dim=1,keepdim=True).clamp_min(1e-12)
            prototype = normalized.mean(dim=0)
            prototype /= prototype.norm().clamp_min(1e-12)
            current = matrices.get("holdout",matrices["source"])[layer]
            x,y,z = current.reshape(-1,3,current.shape[-1]).unbind(1)
            role_move, wording = y-x,z-x
            norm_delta = lambda vec:vec / vec.norm(dim=1,keepdim=True).clamp_min(1e-12)
            similarity = norm_delta(role_move)@prototype
            control = norm_delta(wording)@prototype
            role_stats[layer] = {"role_direction_mean_cosine":float(similarity.mean()),
                                 "same_role_paraphrase_mean_cosine":float(control.mean()),
                                 "role_sign_agreement":int((similarity>0).sum()),
                                 "num_pairs":similarity.numel(),
                                 "source_role_to_wording_norm_ratio":float(motion.norm()/nuisance.norm())}
        measures[role]=role_stats
    return measures


def summarize(plan,split):
    raw, stats = {}, {}
    for role in MODELS:
        path,rows = read_role(split,role)
        if [q["id"] for q in rows] != [q["id"] for q in records(plan,split)]:
            raise ValueError("Role capture order drifted")
        raw[role] = sha(path)
        stats[role] = paired_metrics(rows)
    fixed = set(stats["fixed_masked"]["both_role_ids"])
    support = {role:sorted(set(stats[role]["both_role_ids"])-fixed) for role in MODELS[1:]}
    result = {"protocol_sha256":sha(LOCK),"raw_sha256":raw,"metrics":stats,"teacher_only_pairs":support,
              "geometric":geometric(held=split=="holdout"),
              "static_candidate_eligible": max(map(len,support.values()))>=plan["candidate_gate"]["minimum_teacher_pair_gains"]}
    path = REPORT/f"{split}_geometry.json"
    write_json(path,result)
    print(split,{k:v["both_roles"] for k,v in stats.items()},support,result["static_candidate_eligible"],flush=True)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","capture","summarize"))
    parser.add_argument("--role",choices=MODELS,default="fixed_masked")
    parser.add_argument("--split",choices=GROUPS,default="source")
    parser.add_argument("--gpu",type=int,default=2)
    args=parser.parse_args()
    p=freeze()
    if args.stage=="capture":
        capture(p,args.role,args.split,args.gpu)
    elif args.stage=="summarize":
        summarize(p,args.split)

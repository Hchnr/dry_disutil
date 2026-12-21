"""Measure identical-readout Base/Math backbone forks on released fourth arithmetic."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import audit_olmo31_projected_earlier_arithmetic_forks as old_fork
from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_margin_transport_larger_fourth as large
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_larger_fourth as old_large
from scripts import eval_olmo31_tail5098_head_pair as tail
from scripts import olmo31_donor_ffn_native as features
from scripts import olmo31_static_body_compact_overlay as compact
from scripts.ifeval_run import sha, verify, write_json


REPORT = tail.exports.REPORT / "cross_backbone_forks"
WORK = tail.exports.WORK / "cross_backbone_forks"
LOCK = REPORT / "protocol.json"
HEADS = ("two_line", "margin")
BODIES = ("compact_base", "compact_math", "dense_base", "dense_math")
READ = large.READ
KEY, SHARD = compact.KEY, compact.MODEL


def dense_spec(name):
    root = Path("data/models") / name
    manifest = READ(root / "source.json")
    return {
        "path":str(root),"parameters":7_298_011_136,"source_revision":manifest["revision"],
        "shards":{r["path"]:r["lfs"]["oid"] for r in manifest["entries"] if r["path"].endswith(".safetensors")},
        "metadata":{f:sha(root/f) for f in ("config.json","tokenizer.json","model.safetensors.index.json","source.json")},
    }


def regimes():
    bp = tail.exports.REPORT / "fourth"
    bw = tail.exports.WORK / "fourth"
    return {"two_line":{"compact_base":(tail.exports.BASE,bp,bw),
                         "compact_math":(old_large.BASE,old_large.REPORT,old_large.WORK)},
            "margin":{"compact_base":(tail.exports.TARGET,bp,bw),
                       "compact_math":(large.ROLE,large.REPORT,large.WORK)}}


def frozen_models():
    receipt = READ(tail.exports.RECEIPT)
    verify(tail.exports.LOCK,receipt["protocol_sha256"])
    original = READ(fourth.LOCK)
    verify(fourth.ROWS,original["rows_sha256"])
    configs = ("batch","shape","groups","stops","rows_sha256")
    policies = {}
    models = {}
    for head, bodies in regimes().items():
        models[head] = {}
        for body,(role,report,_) in bodies.items():
            lock = report / "protocol.json"
            plan = READ(lock)
            if any(plan[k]!=original[k] for k in configs):
                raise ValueError("The historical fourth packet did not use an exact frozen policy")
            if plan["models"][role]["metadata"]["tokenizer.json"] != original["models"]["math_forward"]["metadata"]["tokenizer.json"]:
                raise ValueError("A cross-backbone prompt tokenizer differs")
            policies[str(lock)] = sha(lock)
            models[head][body] = plan["models"][role]
    for compact_body in BODIES[:2]:
        if len({models[head][compact_body]["metadata"]["config.json"] for head in HEADS})!=1:
            raise ValueError("The two readout swaps change the compact backbone topology")
    for head,role in zip(HEADS,tail.exports.ROLES,strict=True):
        donor = READ(tail.exports.LOCK)["donors"][role]
        if native.model_record(donor)!=models[head]["compact_math"]:
            raise ValueError("The matched Math compact is not precisely the actual complete head donor")
        if native.model_record(receipt["models"][role])!=models[head]["compact_base"]:
            raise ValueError("The matched Base compact is not the exact transferred physical artifact")
    dense = {k:dense_spec(n) for k,n in (("dense_base","olmo-base"),("dense_math","olmo-math31"))}
    base,math = (READ(Path(r["path"])/"config.json") for r in dense.values())
    for config in (base,math):
        config.pop("transformers_version")
        config.pop("use_cache")
    if base != math or any(s["metadata"]["tokenizer.json"]!=models["margin"]["compact_base"]["metadata"]["tokenizer.json"]
                           for s in dense.values()):
        raise ValueError("The optional raw dense pair is not a same-architecture tokenizer match")
    paths = (fourth.LOCK,fourth.ROWS,tail.exports.LOCK,tail.exports.RECEIPT,Path(__file__),
             Path(native.__file__),Path(features.__file__),Path("src/drydistill/olmo_fixed_shape_decode.py"),
             Path("src/drydistill/olmo_decode.py"))
    return original,models,dense,policies | {str(path):sha(path) for path in paths}


def archives(plan):
    cases = READ(fourth.ROWS)
    bundles, pins, outcomes = {},{},{}
    for track,bodies in regimes().items():
        states, whole = defaultdict_counts(), {}
        for group in plan["groups"]:
            for start in range(0,len(cases[group]),plan["batch"]):
                rows = cases[group][start:start+plan["batch"]]
                ids = [r["id"] for r in rows]
                archived = {}
                for body,(role,report,work) in bodies.items():
                    lock = report / "protocol.json"
                    with patch.multiple(native,REPORT=report,WORK=work,LOCK=lock,ROWS=fourth.ROWS):
                        card,_ = native.packet_paths(role,group,start)
                        a = native.read_result(role,group,start,sha(lock),ids)
                        state = READ(card)
                    pins.update({str(card):sha(card),state["raw"]:state["sha256"]})
                    archive = {r["id"]:r for r in a}
                    archived[body] = [archive[i] for i in ids]
                    states[group][body]["strict"] += sum(x["strict"] for x in a)
                    states[group][body]["eos"] += sum(x["finish"]=="eos" for x in a)
                    states[group][body]["marked_correct"] += sum(x["correct"] for x in a)
                events = []
                for lane,row in enumerate(rows):
                    left,right = [archived[b][lane] for b in BODIES[:2]]
                    a,b = left["tokens"],right["tokens"]
                    if (a,left["finish"]) == (b,right["finish"]):
                        continue
                    step, u, v = old_fork.published.first_fork(a,b)
                    choices = dict(zip(BODIES[:2],(u,v),strict=True))
                    for body,value in choices.items():
                        if value=="termination" and archived[body][lane]["finish"]!="eos":
                            raise ValueError("A missing archived token is not an identifiable EOS fork")
                    idx = f"{track}/{group}/{start}/{lane}"
                    whole[idx] = step
                    events.append({"event":idx,"lane":lane,"step":step,"choice":choices,
                                   "strict":{k:archived[k][lane]["strict"] for k in BODIES[:2]}})
                if events:
                    bundles[f"{track}/{group}/{start}"] = {"track":track,"group":group,"start":start,
                                                              "input_ids":[r["input_ids"] for r in rows],
                                                              "archive":archived,"events":events}
        outcomes[track] = {"counts":states,"fork_offsets_zero_based":dict(sorted(Counter(whole.values()).items())),
                           "total_forks":len(whole)}
    return bundles,pins,outcomes


def defaultdict_counts():
    return {g:{body:Counter() for body in BODIES[:2]} for g in native.GROUPS}


def freeze():
    original,models,dense,pins = frozen_models()
    bundles,archives_pins,outcomes = archives(original)
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    private = WORK / "archived_packets.json"
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if private.exists():
            if READ(private)!=bundles or private.stat().st_mode & 0o777 != 0o600:
                raise ValueError("Released archived packet details changed")
        else:
            with patch.object(old_fork,"WORK",WORK):
                old_fork.private_write(private,bundles)
        plan = {
            "pins":pins|archives_pins,"private_packets_sha256":sha(private),"models":models,"dense":dense,
            "geometry":{k:original[k] for k in ("batch","shape","groups","stops")},
            "archive_summary":outcomes,"head_sha256":dict(zip(HEADS,
                [READ(tail.exports.LOCK)["head_sha256"][role] for role in tail.exports.ROLES],strict=True)),
            "scope":"Released fourth arithmetic only. Both identical native heads crossed with compact Base 5.098% "
                    "and compact Math3.1 1.612%. Capture the first free choice fork on the actual shared history "
                    "in its original fixed B8 packet. Dense Base/Math3.1 replay the same histories with the same "
                    "heads at equal dense topology, without asserting their own free-generation forks. "
                    "Measure pre/post final RMS and exact pair logit decomposition, no fit or materialization.",
        }
        if LOCK.exists() and READ(LOCK)!=plan:
            raise ValueError("Frozen cross-backbone replay changed")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print("freeze",sha(LOCK),outcomes,flush=True)


def locked():
    p = READ(LOCK)
    for path,digest in p["pins"].items():
        verify(path,digest)
    private = WORK/"archived_packets.json"
    verify(private,p["private_packets_sha256"])
    return p,READ(private)


def source_files(plan):
    body_specs = {k:plan["models"]["margin"][k] for k in BODIES[:2]} | plan["dense"]
    files = {}
    for source in [*body_specs.values(),*plan["models"]["two_line"].values()]:
        files.update({Path(source["path"])/k:v for k,v in (source["metadata"]|source["shards"]).items()})
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda pair:verify(*pair),files.items()))
    return body_specs


def whole_heads(plan,device):
    readouts = {}
    for head in HEADS:
        file = {body:Path(plan["models"][head][body]["path"])/SHARD for body in BODIES[:2]}
        extents = {body:compact.head_extent(path)[:3] for body,path in file.items()}
        a,b = BODIES[:2]
        lo,hi,shape = extents[a]
        start,end,other = extents[b]
        if shape != other or hi-lo!=end-start or compact.verify_heads(file[a],lo,file[b],start,hi-lo)!=plan["head_sha256"][head]:
            raise ValueError("The two tested bodies do not carry byte-identical complete native readouts")
        with safe_open(file[b],framework="pt",device="cpu") as f:
            readouts[head] = f.get_tensor(KEY).to(device)
    return readouts


def capture_packet(model,plan,packet,body):
    prompts, events = packet["input_ids"],packet["events"]
    b,n = plan["geometry"]["batch"],len(prompts)
    group = packet["group"]
    is_compact = body in BODIES[:2]
    observed = packet["archive"][body if is_compact else "compact_math"]
    choices = {}
    for ev in events:
        choices.setdefault(ev["step"],[]).append(ev)
    stops = set(plan["geometry"]["stops"])
    captured, snapshots = {"pre":[],"post":[]}, {}
    with (decoder_layer_rope(),
          model.model.norm.register_forward_pre_hook(lambda _,args:captured["pre"].append(args[0])),
          model.lm_head.register_forward_pre_hook(lambda _,args:captured["post"].append(args[0]))):
        dec = old_fork.new_decoder(model,plan["geometry"],plan["geometry"]["shape"][group])
        graph = {k:page[-1].reshape(b,-1) for k,page in captured.items()}
        for page in captured.values():
            page.clear()
        logits = dec.prefill(prompts,list(range(n)))
        state = features.prefill_states(captured,prompts)
        for step in range(max(choices)+1):
            winner = logits.argmax(-1).tolist()
            moves,positions = [0]*b,[0]*b
            for lane,r in enumerate(observed):
                seq = r["tokens"]
                if step<len(seq):
                    if is_compact and winner[lane]!=seq[step]:
                        raise ValueError("Compact replay differed from archived native history before comparison")
                    moves[lane],positions[lane] = seq[step],len(prompts[lane])+step
                elif is_compact and step==len(seq) and r["finish"]=="eos" and winner[lane] not in stops:
                    raise ValueError("Archived EOS competitor did not replay")
            for ev in choices.get(step,[]):
                lane = ev["lane"]
                expected = ev["choice"].get(body)
                if is_compact and ((expected=="termination" and winner[lane] not in stops) or
                                   (expected!="termination" and winner[lane]!=expected)):
                    raise ValueError("Actual compact native first-fork winner did not reproduce")
                tokens = sorted(stops | {k for k in ev["choice"].values() if isinstance(k,int)})
                snapshots[ev["event"]] = {
                    "winner":winner[lane], "native_scores":{i:float(logits[lane,i]) for i in tokens},
                    "pre":state["pre"][lane].detach().cpu().clone(),
                    "post":state["post"][lane].detach().cpu().clone(),
                }
            if step<max(choices):
                dec.step(moves,positions)
                logits,state = dec.decode_logits[:n],graph
    return snapshots


def pack_scores(left,right,weight,chosen_left,chosen_right):
    a,b = left["post"].double(),right["post"].double()
    h,r = float(a.norm()),float(b.norm())
    v = (weight[chosen_right].double()-weight[chosen_left].double()).cpu()
    ma,mb = float(v@a),float(v@b)
    native_left = left["native_scores"][chosen_right]-left["native_scores"][chosen_left]
    native_right = right["native_scores"][chosen_right]-right["native_scores"][chosen_left]
    mul = (r-h)*(ma/h+mb/r)/2
    angle = (h+r)*(mb/r-ma/h)/2
    if abs(float(v@(b-a))-mul-angle)>1e-9:
        raise ValueError("Exact pair logit mediation did not close")
    return {
        "pre_final_rms_ratio_math_over_base":float(right["pre"].double().norm()/left["pre"].double().norm()),
        "post_final_norm_ratio_math_over_base":r/h,
        "post_final_state_cosine":float((a@b)/(h*r)),
        "native_margin_base":native_left,"native_margin_math":native_right,
        "native_margin_change":native_right-native_left,
        "fp64_margin_base":ma,"fp64_margin_math":mb,"fp64_margin_change":mb-ma,
        "fp64_norm_term":mul,"fp64_direction_term":angle,
        "base_pick_agrees_with_compact":left["winner"]==chosen_left,
        "math_pick_agrees_with_compact":right["winner"]==chosen_right,
    }


def interval(x):
    a = torch.tensor(x,dtype=torch.float64)
    return {"min":float(a.min()),"median":float(a.quantile(.5)),"max":float(a.max())}


def summarize(events):
    info = {"forks":len(events)}
    for key in events[0]:
        values = [r[key] for r in events]
        info[key] = sum(values) if isinstance(values[0],bool) else interval(values)
    info["direction_dominates_norm_term"] = sum(abs(r["fp64_direction_term"])>abs(r["fp64_norm_term"]) for r in events)
    info["positive_math_negative_base_native_margin"] = sum(r["native_margin_math"]>0>r["native_margin_base"] for r in events)
    info["positive_math_negative_base_fp64_margin"] = sum(r["fp64_margin_math"]>0>r["fp64_margin_base"] for r in events)
    return info


@torch.inference_mode()
def run(candidate):
    plan,bundles = locked()
    torch.set_num_threads(4)
    sources = source_files(plan)
    device = torch.device("cuda:6")
    outputs = {}
    lease = native.native.official.linear.WORK.parent / "cuda6.lease"
    with lease.open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        weights = whole_heads(plan,device)
        for body in BODIES:
            if (candidate=="compact" and body in BODIES[2:]) or (candidate=="dense" and body in BODIES[:2]):
                continue
            spec = sources[body]
            root = Path(spec["path"])
            loader = load_variable if body in BODIES[:2] else native.native.official.BASE.common.load_model
            model = loader(root,device)
            if sum(p.numel() for p in model.parameters())!=spec["parameters"]:
                raise ValueError("Physical parameter count drifted while loading base comparison")
            out = {}
            for head in HEADS:
                model.lm_head.weight.copy_(weights[head])
                for packet in bundles.values():
                    if packet["track"]==head:
                        out.update(capture_packet(model,plan,packet,body))
                print(body,head,"captured",sum(key.startswith(head+"/") for key in out),flush=True)
            outputs[body] = out
            del model
            torch.cuda.empty_cache()
        if candidate=="compact":
            score_roles = BODIES[:2]
            native_choices = {k:[outputs[body][k]["winner"] for body in score_roles] for k in outputs[score_roles[0]]}
            temporary = WORK/"verified_choices.json"
            with patch.object(old_fork,"WORK",WORK):
                old_fork.private_write(temporary,native_choices)
        else:
            score_roles = BODIES[2:]
            temporary = WORK/"verified_choices.json"
            checksum = READ(REPORT/"compact.json")["private_compact_choices_sha256"]
            verify(temporary,checksum)
            native_choices = READ(temporary)
        summary = {}
        for head in HEADS:
            all_events = []
            for packet in bundles.values():
                if packet["track"]!=head:
                    continue
                for ev in packet["events"]:
                    key = ev["event"]
                    x,y = (outputs[body][key] for body in score_roles)
                    a,b = native_choices[key]
                    if a==b:
                        raise ValueError("The validated compact choices do not diverge")
                    all_events.append(pack_scores(x,y,weights[head],a,b))
            summary[head] = summarize(all_events)
        result = {"protocol_sha256":sha(LOCK),"bodies":list(score_roles),"same_head_common_history":summary,
                  "private_compact_choices_sha256":sha(temporary)}
        out = REPORT/f"{candidate}.json"
        write_json(out,result)
        print(out,sha(out),{k:(v["forks"],v["direction_dominates_norm_term"]) for k,v in summary.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","compact","dense"))
    args = parser.parse_args()
    if args.stage=="freeze":
        freeze()
    else:
        run(args.stage)

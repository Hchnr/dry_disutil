"""Restore selected full Q/K blocks at the released Fifth arithmetic forks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch import nn

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import audit_olmo31_projected_earlier_arithmetic_forks as replay
from scripts import eval_olmo31_margin_5098_fifth as prior
from scripts import olmo31_donor_ffn_native as capture
from scripts import olmo31_static_body_compact_overlay as bytes_audit
from scripts.ifeval_run import sha, verify, write_json


REPORT = prior.REPORT / "qk_restore_diagnostic"
WORK = prior.WORK / "qk_restore_diagnostic"
LOCK, INPUT = REPORT / "protocol.json", WORK / "packets.json"
READ = prior.READ
BLOCKS = {"last_layer":[31],"early_8":list(range(8)),"late_8":list(range(24,32)),
          "all_32":list(range(32))}
SIDES = ("q", "k")
MODES = ("reference", "compact", *BLOCKS)


def roster():
    original, hi = READ(prior.fifth.LOCK), READ(prior.LOCK)
    score_receipt = prior.REPORT / "comparison.json"
    summary = READ(score_receipt)
    verify(prior.LOCK,summary["protocol_sha256"])
    verify(prior.fifth.LOCK,prior.ORIGINAL_SHA)
    verify(prior.fifth.ROWS,original["rows_sha256"])
    for k in ("batch","shape","groups","stops","rows_sha256"):
        if hi[k]!=original[k]:
            raise ValueError("The Fifth same-head bodies did not use identical native geometry")
    reference_receipt = prior.fifth.REPORT/prior.BASE/"model.json"
    verify(reference_receipt,prior.BASE_ROLE_SHA)
    high_meta = prior.source.REGISTRY
    verify(high_meta,prior.REG_SHA)
    high_source = prior.source.STRUCTURAL
    verify(high_source,READ(high_meta)["receipt_sha256"])
    high_proof = READ(high_source)
    mask_plan = high_source.with_name("protocol.json")
    verify(mask_plan,high_proof["protocol_sha256"])
    source = READ(mask_plan)["dense_math_parent"]
    endpoints = {
        "reference":READ(reference_receipt)["model"],"compact":hi["models"][prior.ROLE],
    }
    if (endpoints["compact"]!=READ(high_meta)["models"]["margin"] or
            len({item["metadata"]["tokenizer.json"] for item in (*endpoints.values(),source)})!=1):
        raise ValueError("Unexpected dense origin or native tokenizer")
    old_cases = READ(prior.fifth.ROWS)
    view_paths = {"reference":(prior.fifth.REPORT,prior.fifth.WORK,prior.fifth.LOCK,prior.BASE,sha(reference_receipt)),
                  "compact":(prior.REPORT,prior.WORK,prior.LOCK,prior.ROLE,sha(prior.LOCK))}
    data,pins,diagnostic = [],{},{}
    for domain in original["groups"]:
        offsets = []
        rows = old_cases[domain]
        if len(rows)!=36:
            raise ValueError("The historical Fifth wording lane order changed")
        for start in range(0,len(rows),original["batch"]):
            packet = rows[start:start+original["batch"]]
            ids = [r["id"] for r in packet]
            archives = {}
            for role,(report,work,lock,old_role,registration) in view_paths.items():
                with patch.multiple(prior.native,REPORT=report,WORK=work,LOCK=lock,ROWS=prior.fifth.ROWS):
                    r,raw = prior.native.packet_paths(old_role,domain,start)
                    verify(r,summary["packets"][str(r)])
                    provenance = READ(r)
                    observed = prior.native.read_result(old_role,domain,start,registration,ids)
                pins.update({str(r):sha(r),str(raw):provenance["sha256"]})
                by_id = {x["id"]:x for x in observed}
                archives[role] = [by_id[key] for key in ids]
            events = []
            for i in range(len(packet)):
                a,b = (archives[k][i] for k in ("reference","compact"))
                if not a["strict"] or b["strict"]:
                    continue
                t,u,v = replay.published.first_fork(a["tokens"],b["tokens"])
                if t>=len(a["tokens"]) or t>=len(b["tokens"]) or not isinstance(u,int) or not isinstance(v,int):
                    raise ValueError("A selected first fork does not have two actual competing tokens")
                offsets.append(t)
                events.append({"lane":i,"step":t,"reference":u,"compact":v})
            if events:
                data.append({"group":domain,"start":start,"prompts":[x["input_ids"] for x in packet],
                             "archives":archives,"events":events})
        diagnostic[domain] = sorted(offsets)
    if sum(map(len,diagnostic.values()))!=9 or summary["paired"]["all"]["losses"]!=9:
        raise ValueError("Exactly the nine published retrospective losses are required")
    paths = (Path(__file__),prior.LOCK,prior.fifth.LOCK,prior.fifth.ROWS,score_receipt,reference_receipt,
             high_meta,high_source,mask_plan,Path(prior.__file__),Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_fixed_shape_decode.py"),Path("src/drydistill/query_compact.py"))
    return data,pins|{str(p):sha(p) for p in paths},original,endpoints,source,diagnostic


def freeze():
    data,pins,original,endpoints,source,hist = roster()
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if INPUT.exists():
            if READ(INPUT)!=data or INPUT.stat().st_mode & 0o777 != 0o600:
                raise ValueError("Private frozen retrospective packet order changed")
        else:
            with patch.object(replay,"WORK",WORK):
                replay.private_write(INPUT,data)
        plan = {"pins":pins,"packets_sha256":sha(INPUT),"endpoints":endpoints,"dense_qk_source":source,
                "geometry":{k:original[k] for k in ("groups","shape","stops","batch")},
                "restore_zero_based_layers":BLOCKS,"nine_first_fork_indices_zero_based":hist,
                "scope":"Released Fifth 1.612%/5.098% Math3.1 margin contrast, same full BF16 head. "
                        "Only the nine strict losses. Both native endpoints replay the original fixed B8 packets "
                        "through their first shared-history fork. For each predetermined restored block, fully "
                        "restore the dense source query/key projections and q/k normalization gains for the "
                        "original prompt and common generated history, keeping the same compact FFN, V/O, "
                        "residual norms and head. Record the old parent token's rank and native margin without "
                        "free generation after the fork. No fitting, model export or candidate selection."}
        if LOCK.exists() and READ(LOCK)!=plan:
            raise ValueError("Retrospective first-fork intervention plan changed")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print("frozen",sha(LOCK),hist,"affected packets",len(data),flush=True)


def locked():
    p = READ(LOCK)
    for path,digest in p["pins"].items():
        verify(path,digest)
    verify(INPUT,p["packets_sha256"])
    return p,READ(INPUT)


def full_pairs(spec,device):
    path = Path(spec["path"])
    index = READ(path/"model.safetensors.index.json")["weight_map"]
    pairs = {}
    with ExitStack() as handles:
        shards = {f:handles.enter_context(safe_open(path/f,framework="pt",device="cpu")) for f in spec["shards"]}
        for layer in range(32):
            for side in SIDES:
                stem = f"model.layers.{layer}.self_attn.{side}"
                weight,gains = (shards[index[key]].get_tensor(key).to(device)
                                for key in (stem+"_proj.weight",stem+"_norm.weight"))
                if weight.shape!=(4096,4096) or gains.shape!=(4096,) or weight.dtype!=torch.bfloat16:
                    raise ValueError("Expected the dense authentic Math3.1 Q/K shapes and dtype")
                proj = nn.Linear(4096,4096,bias=False,device="meta")
                proj.weight = nn.Parameter(weight,requires_grad=False)
                pairs[layer,side] = proj,nn.Parameter(gains,requires_grad=False)
    return pairs


@contextmanager
def restore(net,dense,layers):
    compact = {}
    untouched = [tuple(id(p) for p in layer.mlp.parameters()) for layer in net.model.layers]
    try:
        for i in layers:
            attn = net.model.layers[i].self_attn
            for s in SIDES:
                project,norm = f"{s}_proj",f"{s}_norm"
                compact[i,s] = getattr(attn,project),getattr(attn,norm).weight
                setattr(attn,project,dense[i,s][0])
                getattr(attn,norm).weight = dense[i,s][1]
        if untouched != [tuple(id(p) for p in layer.mlp.parameters()) for layer in net.model.layers]:
            raise ValueError("A locality intervention modified FFN identity")
        yield
    finally:
        for (i,s),(old_projection,old_norm_gain) in compact.items():
            attn = net.model.layers[i].self_attn
            setattr(attn,f"{s}_proj",old_projection)
            getattr(attn,f"{s}_norm").weight = old_norm_gain


def packet_score(model,packet,layout,mode):
    group = packet["group"]
    prompts,shape = packet["prompts"],layout["shape"][group]
    n,batch = len(prompts),layout["batch"]
    original = packet["archives"][mode if mode in ("reference","compact") else "reference"]
    events = {}
    for entry in packet["events"]:
        events.setdefault(entry["step"],[]).append(entry)
    stops = set(layout["stops"])
    seen, collected = [],[]
    earliest = [None]*n
    with decoder_layer_rope(),model.lm_head.register_forward_pre_hook(lambda _,args:seen.append(args[0])):
        decoder = replay.new_decoder(model,layout,shape)
        cache = seen[-1].reshape(batch,-1)
        seen.clear()
        score = decoder.prefill(prompts,list(range(n)))
        h = capture.prefill_states({"head":seen},prompts)["head"]
        for step in range(max(events)+1):
            native = score.argmax(-1).tolist()
            moves,positions = [0]*batch,[0]*batch
            for i,r in enumerate(original):
                seq = r["tokens"]
                if step<len(seq):
                    if native[i]!=seq[step]:
                        if mode in ("reference","compact"):
                            raise ValueError("The archived native path did not reproduce through the first fork")
                        if earliest[i] is None:
                            earliest[i] = step
                    moves[i],positions[i] = seq[step],len(prompts[i])+step
                elif step==len(seq) and r["finish"]=="eos" and native[i] not in stops and mode in ("reference","compact"):
                    raise ValueError("An earlier EOS in the unchanged packet did not replay")
            for entry in events.get(step,[]):
                i,p,q = (entry[k] for k in ("lane","reference","compact"))
                if mode in ("reference","compact") and native[i]!=entry[mode]:
                    raise ValueError("The native first-fork winner did not match the released archive")
                logits = score[i].float()
                p_rank = int((logits>logits[p]).sum()+(logits[:p]==logits[p]).sum())+1
                target = h[i].detach().cpu().double()
                pair = (model.lm_head.weight[p].double()-model.lm_head.weight[q].double()).cpu()
                collected.append({
                    "identity":f"{group}/{packet['start']}/{i}","step":step,
                    "parent_winner_restored":native[i]==p,"same_compact_winner":native[i]==q,
                    "parent_rank":p_rank,"native_pair_margin":float(logits[p]-logits[q]),
                    "fp64_pair_margin":float(target@pair),
                    "before_old_fork_first_departure":earliest[i] if earliest[i] is not None and earliest[i]<step else None,
                    "hidden":target,
                })
            if step<max(events):
                decoder.step(moves,positions)
                score,h = decoder.decode_logits[:n],cache
    return collected


def stats(rows):
    history = [r["before_old_fork_first_departure"] for r in rows if r["before_old_fork_first_departure"] is not None]
    keys = ("parent_rank","native_pair_margin","fp64_pair_margin",
            "rounding_residual","head_state_relative_l2_from_reference","head_state_cosine_from_reference")
    summaries = {}
    for key in keys:
        arr = torch.tensor([r[key] for r in rows],dtype=torch.float64)
        summaries[key] = {"min":float(arr.min()),"median":float(arr.quantile(.5)),"max":float(arr.max())}
    return {"states":len(rows),"reference_winners":sum(r["parent_winner_restored"] for r in rows),
            "original_compact_winners":sum(r["same_compact_winner"] for r in rows),
            "earlier_departures":len(history),"first_earlier_departure_offsets":sorted(history),
            "reference_winner_restorations_without_earlier_departure":sum(
                r["parent_winner_restored"] and r["before_old_fork_first_departure"] is None for r in rows),
            "bf16_pair_ties":sum(r["native_pair_margin"]==0. for r in rows),"summaries":summaries}


@torch.inference_mode()
def run():
    plan,packets = locked()
    reports = {}
    torch.set_num_threads(4)
    checks = {Path(spec["path"])/name:digest for spec in (*plan["endpoints"].values(),plan["dense_qk_source"])
              for name,digest in (spec["shards"]|spec["metadata"]).items()}
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda x:verify(*x),checks.items()))
    endpoints = {k:Path(v["path"])/bytes_audit.MODEL for k,v in plan["endpoints"].items()}
    a,b = (endpoints[k] for k in ("reference","compact"))
    lo,hi,shape,_ = bytes_audit.head_extent(a)
    start,stop,other,_ = bytes_audit.head_extent(b)
    if shape!=other or hi-lo!=stop-start:
        raise ValueError("The frozen endpoint readouts differ in shape")
    head_digest = bytes_audit.verify_heads(a,lo,b,start,hi-lo)
    device = torch.device("cuda:6")
    geometry = plan["geometry"]
    lease = prior.native.native.official.linear.WORK.parent/"cuda6.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        reference_states = {}
        for period in ("reference","compact"):
            source = plan["endpoints"][period]
            model = load_variable(Path(source["path"]),device)
            if sum(p.numel() for p in model.parameters())!=source["parameters"]:
                raise ValueError("Wrong physical checkpoint at native load")
            model.eval()
            modes = ("reference",) if period=="reference" else MODES[1:]
            original_full_qk = {} if period=="reference" else full_pairs(plan["dense_qk_source"],device)
            for mode in modes:
                result = []
                with restore(model,original_full_qk,plan["restore_zero_based_layers"].get(mode,[])):
                    for packet in packets:
                        result.extend(packet_score(model,packet,geometry,mode))
                if len(result)!=9:
                    raise ValueError("The nine old strict loss histories were not completely covered")
                for r in result:
                    key,h = r.pop("identity"),r.pop("hidden")
                    if mode=="reference":
                        reference_states[key]=h
                    a = reference_states[key]
                    r.update({"rounding_residual":r["native_pair_margin"]-r["fp64_pair_margin"],
                              "head_state_relative_l2_from_reference":float((h-a).norm()/a.norm()),
                              "head_state_cosine_from_reference":float((h@a)/(h.norm()*a.norm()))})
                reports[mode] = stats(result)
                print(mode,reports[mode],flush=True)
            del model,original_full_qk
            torch.cuda.empty_cache()
    result = {"protocol_sha256":sha(LOCK),"common_complete_head_sha256":head_digest,
              "nine_first_forks":plan["nine_first_fork_indices_zero_based"],"by_mode":reports}
    output = REPORT/"result.json"
    write_json(output,result)
    print(output,sha(output),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    if parser.parse_args().stage=="freeze":
        freeze()
    else:
        run()

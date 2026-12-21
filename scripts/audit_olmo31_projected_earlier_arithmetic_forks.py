"""Verify six historical strict losses with native one-token counterfactuals."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.width_search import load_variable
from scripts import audit_olmo31_projected_math_losses as published
from scripts import eval_olmo31_native_math_holdout as math
from scripts.ifeval_run import sha, verify, write_json


READ = published.READ
BANKS = published.report.REGISTRIES
PARENT, PROJECTED = published.PARENT, published.ROLE
REPORT = published.fit.REPORT / "fork_diagnostic"
WORK = published.fit.WORK / "fork_diagnostic"
LOCK, CASES = REPORT / "protocol.json", WORK / "packets.json"
DIVERGENCES = published.fit.REPORT / "matched_earlier_divergences.json"


def private_write(path, value):
    if path.parent != WORK or WORK.stat().st_mode & 0o777 != 0o700:
        raise ValueError("Private branch packets must be written to the locked path")
    with NamedTemporaryFile(mode="w",encoding="utf-8",dir=WORK,delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
    temporary.replace(path)


def roster():
    prior = READ(DIVERGENCES)
    physical = published.fit.REPORT / published.fit.ROLE / "physical_audit.json"
    verify(physical, prior["physical_sha256"])
    verify(published.fit.LOCK, prior["fit_protocol_sha256"])
    changed = {x["row"] for x in READ(physical)["exact_changed_rows"] if x["changed"]}
    receipts = prior["receipts_sha256"]
    pinned = {str(f):sha(f) for f in (DIVERGENCES,physical,published.fit.LOCK,Path(__file__),
              Path(published.__file__),Path(math.__file__),
              Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"),
              Path("src/drydistill/width_search.py"),Path(math.native.official.__file__),
              Path(math.native.official.BASE.scoring.__file__))}
    bodies, plans = {}, {}
    for name, bank in BANKS.items():
        earlier = published.fit.REPORT / f"matched_earlier_{name}.json"
        old = READ(earlier)
        verify(bank.LOCK, old["source_protocol_sha256"])
        plan = READ(bank.LOCK)
        verify(bank.ROWS, plan["rows_sha256"])
        pinned.update({str(earlier):sha(earlier),str(bank.LOCK):sha(bank.LOCK),str(bank.ROWS):plan["rows_sha256"]})
        ordered = READ(bank.ROWS)
        models, model_hashes = {}, {}
        with patch.multiple(math,REPORT=bank.REPORT,WORK=bank.WORK,LOCK=bank.LOCK,ROWS=bank.ROWS):
            for role in (PARENT,PROJECTED):
                models[role], model_hashes[role] = math.model_for(plan,role)
                model_pin = bank.REPORT / role / "model.json"
                if model_pin.exists():
                    check = READ(model_pin)
                    verify(model_pin,model_hashes[role])
                    verify(check["external_receipt"],check["external_sha256"])
                    pinned.update({str(model_pin):model_hashes[role],check["external_receipt"]:check["external_sha256"]})
        if (plan["batch"] != 8 or models[PARENT]["metadata"]["tokenizer.json"] != models[PROJECTED]["metadata"]["tokenizer.json"]
                or models[PARENT]["parameters"] != models[PROJECTED]["parameters"]):
            raise ValueError("The locked fork comparison requires exact original B8 and compatible physical endpoints")
        plans[name] = {"models":models,"shapes":plan["shape"],"stops":plan["stops"],"batch":plan["batch"]}
        packets, offsets = [], []
        for group in math.GROUPS:
            rows = ordered[group]
            if len(rows) != old["n_tasks"]:
                raise ValueError("A frozen bank has changed its size")
            for start in range(0,len(rows),plan["batch"]):
                part, archived = rows[start:start+plan["batch"]], {}
                keys = [q["id"] for q in part]
                with patch.multiple(math,REPORT=bank.REPORT,WORK=bank.WORK,LOCK=bank.LOCK,ROWS=bank.ROWS):
                    for role in (PARENT,PROJECTED):
                        proof_path, raw = math.packet_paths(role,group,start)
                        verify(proof_path,receipts[str(proof_path)])
                        proof = READ(proof_path)
                        pinned.update({str(proof_path):receipts[str(proof_path)],str(raw):proof["sha256"]})
                        payload = math.read_result(role,group,start,model_hashes[role],keys)
                        archived[role] = {x["id"]:x for x in payload}
                forks = []
                for lane, key in enumerate(keys):
                    parent, projected = (archived[role][key] for role in (PARENT,PROJECTED))
                    if not (parent["strict"] and not projected["strict"]):
                        continue
                    step, before, after = published.first_fork(parent["tokens"],projected["tokens"])
                    if (not isinstance(before,int) or not isinstance(after,int) or before in plan["stops"] or
                            after in plan["stops"] or (before in changed)+(after in changed) != 1
                            or parent["finish"] != "eos" or projected["finish"] != "length"):
                        raise ValueError("The released strict-loss evidence is not the frozen shared-history fork")
                    offsets.append(step)
                    forks.append({"lane":lane,"step":step,"parent":before,"projected":after,
                                  "modified_side":"parent" if before in changed else "projected"})
                if forks:
                    packets.append({"group":group,"start":start,"cases":part,"original":archived,"forks":forks})
        expected = prior["summaries"][name]["zero_based_first_fork_positions_sorted"]
        if sorted(offsets) != expected or len(offsets) != prior["summaries"][name]["losses"]:
            raise ValueError("The historical loss population differs from the released audit")
        if len(packets) == 0:
            raise ValueError("No packet contained the registered diagnostic cases")
        bodies[name] = packets
    if sum(len(x["forks"]) for bank in bodies.values() for x in bank) != 6:
        raise ValueError("This diagnostic requires all six earlier strict losses")
    return plans,bodies,pinned


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    plans, evidence, pins = roster()
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if CASES.exists():
            if CASES.stat().st_mode & 0o777 != 0o600 or READ(CASES) != evidence:
                raise ValueError("Private frozen packet order changed")
        else:
            private_write(CASES,evidence)
        plan = {
            "pins":pins,"private_packets_sha256":sha(CASES),"models_and_geometry":plans,
            "cases_by_bank":{bank:sum(len(x["forks"]) for x in packs) for bank,packs in evidence.items()},
            "affected_packets":{bank:len(packs) for bank,packs in evidence.items()},
            "arms":["original_parent","native_noop","parent_token"],
            "scope":"Post-hoc diagnosis of the six released strict losses across the first two arithmetic banks. "
                    "The original complete packet, lane order, physical B8, stop IDs and cap are reused. "
                    "Cold parent and projected noop must both exactly reproduce all original packet lanes. "
                    "At the archived first common-history fork, noop selects the actual native projected top1 "
                    "and the intervention selects the original parent winner once. All other actions are "
                    "greedy and the original stop logic applies. This is not construction or selection evidence.",
        }
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The first-fork diagnostic plan changed")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print("frozen",sha(LOCK),plan["cases_by_bank"],plan["affected_packets"],flush=True)
    return plan


def load():
    plan = READ(LOCK)
    for path,digest in plan["pins"].items():
        verify(path,digest)
    verify(CASES,plan["private_packets_sha256"])
    return plan,READ(CASES)


def new_decoder(model,layout,shape):
    return FixedShapeDecoder(model,batch=layout["batch"],physical_batch=layout["batch"],
                             context=shape["context"],max_prompt=shape["prompt_width"])


def generate(decoder,layout,packet,arm):
    group, cases = packet["group"],packet["cases"]
    shape = layout["shapes"][group]
    prompts = [row["input_ids"] for row in cases]
    n, batch = len(prompts),layout["batch"]
    logits = decoder.prefill(prompts,list(range(n)))
    output, finish = [[] for _ in cases],[None]*n
    forks = {point["lane"]:point for point in packet["forks"]}
    actions = {}
    stops = set(layout["stops"])
    for step in range(shape["cap"]):
        winner = logits.argmax(-1).tolist()
        moves, positions = [0]*batch,[0]*batch
        for lane, row in enumerate(cases):
            if finish[lane] is not None:
                continue
            proposed = winner[lane]
            chosen = proposed
            point = forks.get(lane)
            if point is not None and step == point["step"]:
                key = row["id"]
                before = packet["original"][PARENT][key]["tokens"]
                expected = point["parent"] if arm == "original_parent" else point["projected"]
                if output[lane] != before[:step] or proposed != expected:
                    raise ValueError("Native replay did not reach the registered shared prefix and actual winner")
                if arm == "parent_token":
                    chosen = point["parent"]
                actions[lane] = {"step":step,"native":proposed,"selected":chosen,
                                 "parent_minus_projected_margin":float(logits[lane,point["parent"]])
                                                                 -float(logits[lane,point["projected"]])}
            if chosen in stops:
                finish[lane] = "eos"
            else:
                output[lane].append(chosen)
                if step+1 == shape["cap"]:
                    finish[lane] = "length"
                else:
                    moves[lane],positions[lane] = chosen,len(prompts[lane])+step
        if all(finish):
            if actions.keys() != forks.keys():
                raise ValueError("A registered fork was never reached")
            return [{"id":r["id"],"tokens":answer,"finish":stop,"action":actions.get(i)}
                    for i,(r,answer,stop) in enumerate(zip(cases,output,finish,strict=True))]
        decoder.step(moves,positions)
        logits = decoder.decode_logits[:n]
    raise ValueError("The original cap did not close all lanes")


def assess(group,tokenizer,cases,outputs):
    results = []
    for row,out in zip(cases,outputs,strict=True):
        if row["id"] != out["id"]:
            raise ValueError("Original replay lanes changed")
        text = tokenizer.decode(out["tokens"],skip_special_tokens=False)
        scores = math.native.official.judge(group,row,text)
        results.append(out | scores | {"strict":scores["correct"] and out["finish"]=="eos"})
    return results


def check_original(packet,data,role,control_neutral_only=False):
    edited = {x["lane"] for x in packet["forks"]}
    original = packet["original"][role]
    for i,new in enumerate(data):
        if control_neutral_only and i in edited:
            continue
        old = original[new["id"]]
        if any(old[k] != new[k] for k in ("tokens","finish","correct","raw_correct","explicit_answer","strict")):
            raise ValueError("Cold native replay differs from the whole archived trajectory or scorer")
    return len(data)-len(edited) if control_neutral_only else len(data)


@torch.inference_mode()
def run(plan, packets, bank, gpu):
    assert bank in BANKS
    layout = plan["models_and_geometry"][bank]
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu_lease = math.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with gpu_lease.open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        for role,arms in ((PARENT,("original_parent",)),(PROJECTED,("native_noop","parent_token"))):
            spec = layout["models"][role]
            checkpoint = Path(spec["path"])
            tokenizer_filename = checkpoint / "tokenizer.json"
            verify(tokenizer_filename,spec["metadata"]["tokenizer.json"])
            tok = Tokenizer.from_file(str(tokenizer_filename))
            for name,digest in spec["shards"].items():
                verify(checkpoint / name,digest)
            model = load_variable(checkpoint,device)
            if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
                raise ValueError("Wrong loaded compact parameter count")
            for packet in packets[bank]:
                group, start = packet["group"],packet["start"]
                if any(tok.encode(r["prompt"],add_special_tokens=False).ids != r["input_ids"] for r in packet["cases"]):
                    raise ValueError("A prompt no longer matches its original native input IDs")
                shape = layout["shapes"][group]
                with decoder_layer_rope():
                    decoder = new_decoder(model,layout,shape)
                    for arm in arms:
                        raw = WORK / f"{bank}_{group}_{start:02d}_{arm}.json"
                        receipt = REPORT / raw.name
                        if receipt.exists():
                            saved = READ(receipt)
                            verify(LOCK,saved["protocol_sha256"])
                            verify(raw,saved["raw_sha256"])
                            continue
                        output = assess(group,tok,packet["cases"],generate(decoder,layout,packet,arm))
                        checked = check_original(packet,output,role,control_neutral_only=arm=="parent_token")
                        private_write(raw,output)
                        by_lane = [output[f["lane"]] for f in packet["forks"]]
                        write_json(receipt,{"protocol_sha256":sha(LOCK),"raw":str(raw),"raw_sha256":sha(raw),
                                           "bank":bank,"group":group,"arm":arm,"exact_expected_lanes":checked,
                                           "target_lanes":len(by_lane),
                                           "target_strict":sum(x["strict"] for x in by_lane),
                                           "target_eos":sum(x["finish"]=="eos" for x in by_lane),
                                           "target_marked_correct":sum(x["correct"] for x in by_lane)})
                        print(bank,group,start,arm,"verified",checked,"strict targets",
                              sum(x["strict"] for x in by_lane),flush=True)
                    del decoder
            del model
            torch.cuda.empty_cache()


def compare(plan,packets):
    totals, pins = {arm:Counter() for arm in plan["arms"]}, {}
    exact_by_bank, modes = {}, Counter()
    physical_parent, physical_projected = [], []
    offsets = []
    for bank,data in packets.items():
        count = Counter()
        for pack in data:
            seen = {}
            for arm in plan["arms"]:
                key = f"{bank}_{pack['group']}_{pack['start']:02d}_{arm}.json"
                path = REPORT / key
                receipt = READ(path)
                verify(LOCK,receipt["protocol_sha256"])
                verify(receipt["raw"],receipt["raw_sha256"])
                pins[str(path)] = sha(path)
                seen[arm] = READ(receipt["raw"])
                count[f"{arm}_exact_required_lanes"] += receipt["exact_expected_lanes"]
            for point in pack["forks"]:
                i = point["lane"]
                parent, base, fixed = [seen[arm][i] for arm in plan["arms"]]
                events = [row["action"] for row in (parent,base,fixed)]
                if ([a["step"] for a in events] != [point["step"]]*3 or
                        events[0]["selected"] != point["parent"] or
                        events[1]["selected"] != point["projected"] or
                        events[2]["selected"] != point["parent"] or events[2]["native"] != point["projected"] or
                        events[1]["parent_minus_projected_margin"] != events[2]["parent_minus_projected_margin"]):
                    raise ValueError("Noop and intended single action do not share an exact native logit comparison")
                for arm,row in zip(plan["arms"],(parent,base,fixed),strict=True):
                    totals[arm].update({"n":1,"strict":int(row["strict"]),"native_eos":int(row["finish"]=="eos"),
                                        "marked_exact":int(row["correct"]),"raw_numeric":int(row["raw_correct"])})
                same_parent = (parent["tokens"],parent["finish"]) == (fixed["tokens"],fixed["finish"])
                count["fixed_complete_parent_trace"] += same_parent
                if not same_parent:
                    pos,_,_ = published.first_fork(parent["tokens"],fixed["tokens"])
                    offsets.append(pos-point["step"])
                count["target_requests"] += 1
                modes[(point["modified_side"],"strict" if fixed["strict"] else "non_strict")] += 1
                physical_parent.append(events[0]["parent_minus_projected_margin"])
                physical_projected.append(events[1]["parent_minus_projected_margin"])
        exact_by_bank[bank] = dict(count)
    out = {"protocol_sha256":sha(LOCK),"packet_receipts":pins,"counts":{k:dict(v) for k,v in totals.items()},
           "whole_trajectory_by_bank":exact_by_bank,"next_parent_divergence_distance_sorted":sorted(offsets),
           "margin_ranges_parent_minus_projected_at_shared_fork":{"parent":[min(physical_parent),max(physical_parent)],
                                                                 "projected":[min(physical_projected),max(physical_projected)]},
           "patched_first_fork_outcomes_by_changed_side":{"/".join(k):v for k,v in sorted(modes.items())}}
    write_json(REPORT/"result.json",out)
    print("summary",out["counts"],out["whole_trajectory_by_bank"],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage",required=True)
    sub.add_parser("freeze")
    probe = sub.add_parser("run")
    probe.add_argument("bank",choices=tuple(BANKS))
    probe.add_argument("--gpu",type=int,required=True)
    sub.add_parser("compare")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(*load(),args.bank,args.gpu)
    else:
        compare(*load())


if __name__ == "__main__":
    main()

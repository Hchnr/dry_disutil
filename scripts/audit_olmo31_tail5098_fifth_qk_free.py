"""Free-decode the single all-Q/K in-memory restoration on nine old fork cases."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import time
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.width_search import load_variable
from scripts import audit_olmo31_tail5098_fifth_qk_restore as diagnostic
from scripts.ifeval_run import sha, verify, write_json


REPORT, WORK = diagnostic.REPORT/"free_all_qk", diagnostic.WORK/"free_all_qk"
LOCK = REPORT/"protocol.json"
OLD_RESULT = diagnostic.REPORT/"result.json"
NATIVE = diagnostic.prior.native.native
READ = diagnostic.READ


def freeze():
    parent, packets = diagnostic.locked()
    result = READ(OLD_RESULT)
    verify(diagnostic.LOCK,result["protocol_sha256"])
    prior_result = result["by_mode"]["all_32"]
    if (prior_result["states"],prior_result["reference_winners"])!=(9,6):
        raise ValueError("The archived single checked restoration differs from the registered retrospective scope")
    verify(diagnostic.prior.fifth.ROWS,parent["pins"][str(diagnostic.prior.fifth.ROWS)])
    groups = READ(diagnostic.prior.fifth.ROWS)
    inventory = []
    for packet in packets:
        group,start = packet["group"],packet["start"]
        rows = groups[group][start:start+parent["geometry"]["batch"]]
        if ([q["input_ids"] for q in rows] != packet["prompts"] or
                [q["id"] for q in rows] != [r["id"] for r in packet["archives"]["compact"]]):
            raise ValueError("The archived packet does not preserve the frozen identifiers and prompt token order")
        inventory.append({"group":group,"first":start,"lanes":len(rows),"old_losses":len(packet["events"])})
    if (len(inventory),sum(p["lanes"] for p in inventory),sum(p["old_losses"] for p in inventory))!=(6,48,9):
        raise ValueError("Expected six original full B8 packets, nine old failures and 39 unchanged lanes")
    pin_paths = (Path(__file__),diagnostic.LOCK,OLD_RESULT,diagnostic.INPUT,Path(diagnostic.__file__),
                 Path(NATIVE.__file__),Path(NATIVE.official.__file__),
                 Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"))
    plan = {
        "pins":{str(p):sha(p) for p in pin_paths},"packets":inventory,"native_geometry":parent["geometry"],
        "restore_layers":parent["restore_zero_based_layers"]["all_32"],
        "single_arm":"all dense Q/K and Q/K normalization gains restored in memory on exact 5.098% Math3.1 body",
        "scope":"Retrospective nine previously released strict losses on the fifth arithmetic bank and the "
                "other 39 original same-packet lanes. Use original prompts, lane order, native B8, greedy "
                "generation, natural EOS and original 2,048-token cap from the first new token. No token "
                "forcing, no reranking, no new model export or fit. Compare with both archived complete native "
                "reference and compact generations; old forced-history evidence is diagnostic only.",
    }
    if any(x["cap"]!=2048 for x in plan["native_geometry"]["shape"].values()):
        raise ValueError("Restored free generation must preserve the original cap")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK)!=plan:
            raise ValueError("The one-arm free-generation scope changed")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print("frozen",sha(LOCK),inventory,flush=True)


def locked():
    plan = READ(LOCK)
    for p,digest in plan["pins"].items():
        verify(p,digest)
    parent,packets = diagnostic.locked()
    return plan,parent,packets,READ(diagnostic.prior.fifth.ROWS)


def read_packet(packet):
    tag = f"{packet['group']}_{packet['start']:02d}.json"
    receipt = REPORT/tag
    proof = READ(receipt)
    verify(LOCK,proof["protocol_sha256"])
    raw_path = WORK/tag
    if str(raw_path)!=proof["private_output"] or raw_path.stat().st_mode & 0o777 != 0o600:
        raise ValueError("A restored-output packet is outside locked private storage")
    verify(raw_path,proof["raw_sha256"])
    rows = READ(raw_path)
    if [q["id"] for q in rows]!=[r["id"] for r in packet["archives"]["compact"]]:
        raise ValueError("Free-generation output lane order differs from archived order")
    return proof,rows


@torch.inference_mode()
def run():
    plan,parent,packets,groups = locked()
    spec = parent["endpoints"]["compact"]
    dense = parent["dense_qk_source"]
    checks = {Path(s["path"])/k:v for s in (spec,dense) for k,v in (s["shards"]|s["metadata"]).items()}
    timer = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x:verify(*x),checks.items()))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:6")
    lease = NATIVE.official.linear.WORK.parent/"cuda6.lease"
    seconds = []
    with lease.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        model = load_variable(Path(spec["path"]),device)
        if sum(x.numel() for x in model.parameters())!=spec["parameters"]:
            raise ValueError("The compact physical checkpoint did not load exactly")
        tok = Tokenizer.from_file(str(Path(spec["path"])/"tokenizer.json"))
        dense_qk = diagnostic.full_pairs(dense,device)
        with diagnostic.restore(model,dense_qk,plan["restore_layers"]):
            for j,packet in enumerate(packets):
                group,start = packet["group"],packet["start"]
                tag = f"{group}_{start:02d}.json"
                if (REPORT/tag).exists():
                    read_packet(packet)
                    continue
                source_rows = groups[group][start:start+parent["geometry"]["batch"]]
                if any(tok.encode(r["prompt"],add_special_tokens=False).ids!=r["input_ids"] for r in source_rows):
                    raise ValueError("A frozen prompt no longer matches its native input tokenization")
                t0 = time.monotonic()
                raw = NATIVE.packet(model,tok,source_rows,plan["native_geometry"],group)
                rows = {r["id"]:r for r in raw}
                archived = packet["archives"]["compact"]
                result = [rows[r["id"]] for r in archived]
                if len(result)!=len(rows) or any(
                    (len(r["tokens"])>2048 or r["finish"] not in ("eos","length") or
                     (r["finish"]=="length" and len(r["tokens"])!=2048)) for r in result):
                    raise ValueError("Restored generation did not use the original B8 roster and cap")
                output = WORK/tag
                with patch.object(diagnostic.replay,"WORK",WORK):
                    diagnostic.replay.private_write(output,result)
                wall = time.monotonic()-t0
                seconds.append(wall)
                write_json(REPORT/tag,{"protocol_sha256":sha(LOCK),"private_output":str(output),
                                       "raw_sha256":sha(output),"wall_seconds":wall,
                                       "group":group,"packet_start":start,"lanes":len(result)})
                elapsed = time.monotonic()-timer
                estimate = elapsed + (len(packets)-j-1)*sum(seconds)/len(seconds)
                print("free packets completed",j+1,"/",len(packets),"seconds_packet",round(wall,1),
                      "estimated_total",round(estimate,1),flush=True)
    print("native free generation terminal, GPU6 released",flush=True)


def compare():
    plan,parent,packets,_ = locked()
    buckets = {group:{r:Counter() for r in ("reference","compact","restored")}
               for group in ("old_losses","other_lanes","all_lanes")}
    paired = {group:{r:Counter() for r in ("reference","compact")} for group in buckets}
    receipts = {}
    for packet in packets:
        proof,new = read_packet(packet)
        path = REPORT / f"{proof['group']}_{proof['packet_start']:02d}.json"
        receipts[str(path)] = sha(path)
        old_losses = {i["lane"] for i in packet["events"]}
        for i,restored in enumerate(new):
            use = "old_losses" if i in old_losses else "other_lanes"
            previous = {arm:packet["archives"][arm][i] for arm in ("reference","compact")}
            for group in (use,"all_lanes"):
                for role,r in (previous|{"restored":restored}).items():
                    buckets[group][role].update({
                        "n":1,"strict":int(r["strict"]),"exact_marked":int(r["correct"]),
                        "raw_numeric":int(r["raw_correct"]),"natural_eos":int(r["finish"]=="eos"),
                    })
                for role,old in previous.items():
                    agrees = (old["tokens"],old["finish"])==(restored["tokens"],restored["finish"])
                    paired[group][role].update({
                        "strict_gains":int(restored["strict"] and not old["strict"]),
                        "strict_losses":int(old["strict"] and not restored["strict"]),
                        "marked_exact_gains":int(restored["correct"] and not old["correct"]),
                        "marked_exact_losses":int(old["correct"] and not restored["correct"]),
                        "natural_eos_gains":int(restored["finish"]=="eos" and old["finish"]!="eos"),
                        "natural_eos_losses":int(old["finish"]=="eos" and restored["finish"]!="eos"),
                        "complete_tokens_and_finish_equal":int(agrees),
                    })
    out = {"protocol_sha256":sha(LOCK),"original_first_fork_audit_sha256":sha(OLD_RESULT),
           "per_packet_sha256":receipts,"free_generation_counts":buckets,
           "restored_vs_archived_paired":paired,
           "packet_wall_seconds":sum(READ(path)["wall_seconds"] for path in receipts)}
    path = REPORT/"result.json"
    write_json(path,out)
    print(path,sha(path),buckets,paired,flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage",choices=("freeze","run","compare"))
    stage = args.parse_args().stage
    if stage=="freeze":
        freeze()
    elif stage=="run":
        run()
    else:
        compare()

"""Shard the sealed independent repeat-completion replay without changing row isolation."""

import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

from scripts import audit_olmo31_repeat_completion_isolated as isolated
from scripts.ifeval_run import sha, verify, write_json

REPORT = isolated.REPORT / "holdout_shards"
LOCK, MERGED = REPORT / "protocol.json", REPORT / "paired.json"
DEVICES = (2, 3, 0, 1, 4, 7)


def freeze():
    if LOCK.exists():
        plan = isolated.original.data.read(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path),digest)
        return plan
    source = isolated.freeze()
    cases = source["holdout"]
    ids = [row["id"] for row in cases]
    if len(ids)!=len(set(ids)) or len(ids)%len(DEVICES):
        raise ValueError("The locked held cases must partition uniquely across devices")
    plan = {"pins":{str(p):sha(p) for p in (Path(__file__),isolated.LOCK,Path(isolated.__file__))},
            "original_order":ids,"shards":{str(gpu):ids[i::len(DEVICES)] for i,gpu in enumerate(DEVICES)},
            "scope":"Assign consecutive locked case indices to devices modulo shard count. Retain row-isolated "
                    "cache cloning in each shard and restore exact original order on merge. No case, gate, "
                    "scoring threshold or token action changes. Decode only after the frozen source gate passes."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    print("prospective independent shards",sha(LOCK),{gpu:len(rows) for gpu,rows in plan["shards"].items()},flush=True)
    return plan


def accepted_source():
    receipt = isolated.REPORT/"source_paired.json"
    result = isolated.original.data.read(receipt)
    verify(isolated.LOCK,result["protocol_sha256"])
    if not result["admitted"]:
        raise ValueError("The isolated source gate rejected holdout access")
    for path,digest in result["raw_receipts"].items():
        verify(Path(path),digest)
    return receipt


def run(plan,gpu):
    original = isolated.freeze()
    source = accepted_source()
    scoped = REPORT/f"gpu{gpu}"
    scoped.mkdir(parents=True,exist_ok=True)
    expected = plan["shards"][str(gpu)]
    cases = {q["id"]:q for q in original["holdout"]}
    assigned = original | {"holdout":[cases[key] for key in expected]}
    source_copy = scoped/"source_paired.json"
    if not source_copy.exists():
        copyfile(source,source_copy)
    verify(source_copy,sha(source))
    with patch.object(isolated,"REPORT",scoped):
        isolated.run(assigned,"holdout",gpu)
    paired = scoped/"holdout_paired.json"
    result = isolated.original.data.read(paired)
    verify(isolated.LOCK,result["protocol_sha256"])
    if result["n"] != len(expected) or result["futility_stop"]:
        raise ValueError("An expected shard case is absent")
    record = {"sharding_protocol_sha256":sha(LOCK),"admitted_source_sha256":sha(source),"paired_sha256":sha(paired),
              "ids_in_shard_order":expected,"gpu":gpu}
    write_json(scoped/"shard.json",record)
    return record


def merge(plan):
    source = accepted_source()
    read = isolated.original.data.read
    rows, receipts = {}, {}
    for gpu in DEVICES:
        root = REPORT/f"gpu{gpu}"
        path = root/"shard.json"
        shard = read(path)
        verify(LOCK,shard["sharding_protocol_sha256"])
        verify(source,shard["admitted_source_sha256"])
        paired = root/"holdout_paired.json"
        verify(paired,shard["paired_sha256"])
        result = read(paired)
        order = plan["shards"][str(gpu)]
        if shard["ids_in_shard_order"]!=order:
            raise ValueError("Shard case order drifted")
        if set(order)&rows.keys() or len(result["raw_receipts"])!=len(order):
            raise ValueError("Overlapping or incomplete shards")
        for identifier in order:
            target = root/"holdout_cases"/f"{identifier}.json"
            verify(target,result["raw_receipts"][str(target)])
            row = read(target)
            if row["id"]!=identifier or row["gpu"]!=gpu:
                raise ValueError("Shard case identity drifted")
            rows[identifier] = row
        receipts[str(gpu)] = {"sha256":sha(path),"path":str(path)}
    ordered = [rows[key] for key in plan["original_order"]]
    comparisons = {name:{"strict_gains":[q["id"] for q in ordered if not q["baseline"]["strict"] and
                                          q["arm"][name]["strict"]],
                         "strict_losses":[q["id"] for q in ordered if q["baseline"]["strict"] and
                                           not q["arm"][name]["strict"]]}
                   for name in ("completion","verification")}
    summary = isolated.original.paired(ordered,"holdout")
    result = summary | {"sharding_protocol_sha256":sha(LOCK),"admitted_source_sha256":sha(source),
                        "shards":receipts,"comparisons":comparisons,"rows":ordered}
    write_json(MERGED,result)
    print(summary,comparisons,flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","merge"))
    parser.add_argument("--gpu",type=int,choices=DEVICES,default=2)
    args = parser.parse_args()
    plan = freeze()
    if args.stage=="run":
        run(plan,args.gpu)
    elif args.stage=="merge":
        merge(plan)

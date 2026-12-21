"""Place the verified program head into the unchanged 0.466% physical Q/K body."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import fit_olmo31_program_margins as fit
from scripts import olmo31_role_readout_fit_compact as parent
from scripts import olmo31_static_body_compact_overlay as native
from scripts.ifeval_run import sha, verify, write_json

ROLE = "program_body_compact"
REPORT, WORK = fit.REPORT/"compact", fit.WORK/"compact"
LOCK, DEST, RECEIPT = REPORT/"protocol.json", WORK/ROLE, REPORT/"checkpoints.json"
READ = fit.READ


def freeze():
    proof = READ(fit.PHYSICAL)
    verify(fit.LOCK, proof["protocol_sha256"])
    verify(fit.BUILD, proof["construction_sha256"])
    artifact = READ(parent.REPORT/"physical_audit.json")
    verify(parent.LOCK, artifact["protocol_sha256"])
    dense_parent = READ(fit.branch.fitted.SOURCE)
    source = proof["models"][fit.ROLES[0]] | {"source_path": dense_parent["path"]}
    if any(dense_parent["shards"].get(name) != digest
           for name,digest in source["source_shards_and_sidecars"].items() if name.endswith(".safetensors")):
        raise ValueError("The recorded dense program parent does not match the fitted reference head")
    files = (Path(__file__), fit.LOCK, fit.PHYSICAL, fit.branch.fitted.SOURCE, parent.LOCK, parent.REPORT/"physical_audit.json",
             Path(native.__file__))
    plan = {"pins": {str(p):sha(p) for p in files},
            "old_compact": {"checkpoint": artifact["checkpoint"], "model_sha256": artifact["model_sha256"],
                            "physical_parameters": artifact["physical_parameters"],
                            "files": artifact["model_and_tokenizer_files"]},
            "dense_static": source, "row_ids": source["registered_rows"],
            "tokenizer_sha256": source["sidecars"]["tokenizer.json"],
            "scope": "Copy the already accepted dense program readout into the pre-existing 0.466% body. "
                     "Exact whole-head bytes and every other model byte audited. No fitted compact "
                     "parameters or evaluation-case adaptation."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("The frozen program transfer identity changed")
    if not LOCK.exists():
        write_json(LOCK, plan)
    return plan


def export(plan):
    with patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, DEST=DEST):
        native.materialize(plan)
    path = REPORT/"physical_audit.json"
    material = READ(path)
    volume = DEST/native.MODEL
    dense = Path(plan["dense_static"]["path"])/plan["dense_static"]["rewritten_shard"]
    i, j, shape, _ = native.head_extent(volume)
    start, end, other, _ = native.head_extent(dense)
    if shape != other or j-i != end-start:
        raise ValueError("The compressed program readout shape differs")
    digest = native.verify_heads(volume, i, dense, start, j-i)
    material |= {"whole_dense_program_head_sha256": digest, "whole_dense_program_head_bytes": j-i}
    write_json(path, material)
    evidence = {"protocol_sha256": sha(LOCK), "models": {ROLE: {
        "path": str(DEST), "parameters": material["physical_parameters"],
        "shards": {native.MODEL: material["model_sha256"]}, "physical_audit_sha256": sha(path)}}}
    if RECEIPT.exists() and READ(RECEIPT) != evidence:
        raise ValueError("The admitted program overlay changed")
    write_json(RECEIPT, evidence)
    print(RECEIPT, sha(RECEIPT), "whole output head", digest, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "export"))
    args = cli.parse_args()
    p = freeze()
    if args.action == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        export(p)

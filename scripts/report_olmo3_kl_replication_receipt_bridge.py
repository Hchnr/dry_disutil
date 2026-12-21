"""Resolve the original dense receipt for the first replication cohort."""

from pathlib import Path
import numpy as np
from unittest.mock import patch

import report_olmo3_kl_replication as original

FIRST=original.COHORTS["76"]
NATIVE=original.ROOT/"physical_compression_transfer_qk_restored_holdout"
ARCHIVE=FIRST/"paired.json"
original_pair=original.pair


def resolve(plan,label,domain):
    if label!="76":
        return original_pair(plan,label,domain)
    verified=original.read(ARCHIVE)
    if verified["protocol_sha256"]!=original.sha(FIRST/"protocol.json"):
        raise ValueError("Earlier paired output refers to another experiment")
    rows,hashes={},{}
    for role,source in (("kl_budget",FIRST),("interp75",NATIVE)):
        meta=original.read(source/f"{role}_{domain}_completion.json")
        raw=Path(meta["raw_path"])
        if (meta!=verified["domains"][domain]["verified_raw_receipts"][role] or
            original.sha(raw)!=meta["raw_sha256"] or
            original.sha(source/"protocol.json")!=meta["protocol_sha256"]):
            raise ValueError("Incorrect original first-cohort receipt")
        rows[role]={r["id"]:r for r in original.read(raw)["rows"]}
        if len(rows[role])!=meta["n"]:
            raise ValueError("Incomplete first-cohort scores")
        hashes[role]=meta["raw_sha256"]
    ids=sorted(rows["kl_budget"])
    if ids!=sorted(rows["interp75"]):
        raise ValueError("First-cohort identities differ")
    a,b=[np.array([int(rows[r][k]["strict"]) for k in ids]) for r in original.ROLES]
    return ids,a,b,hashes


if __name__=="__main__":
    plan=original.freeze()
    with patch.object(original,"pair",resolve):
        original.report(plan)
    original.write(original.REPORT/"receipt_bridge.json",{"protocol_sha256":original.sha(original.LOCK),
                   "original_paired_sha256":original.sha(ARCHIVE),"native_protocol_sha256":original.sha(NATIVE/"protocol.json"),
                   "pooled_sha256":original.sha(original.REPORT/"pooled.json"),"script_sha256":original.sha(Path(__file__)),
                   "scope":"Locate the reused dense receipt in its original trial. The original pairing and estimator are unchanged."})

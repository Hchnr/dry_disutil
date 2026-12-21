"""Transfer the two exact BF16 role-readout corrections to the preregistered compact25."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_native_math_holdout as held
from scripts import olmo31_static_body_compact_overlay as sparse
from scripts.ifeval_run import sha, verify, write_json


ROLE = "role_readout_fit_compact"
REPORT = sparse.REPORT.with_name(ROLE)
WORK = sparse.WORK.with_name(ROLE)
LOCK, DEST, REGISTER = REPORT / "protocol.json", WORK / ROLE, REPORT / "native_registration.json"
SOURCE = sparse.PUBLIC_LOCK.parents[2] / "shared_row_modes/static_readout/native/physical_fit.json"
ROWS = [369, 422]


def freeze():
    if LOCK.exists():
        p = sparse.READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    old_file = sparse.REPORT / "physical_audit.json"
    old = sparse.READ(old_file)
    verify(sparse.LOCK, old["protocol_sha256"])
    fit = sparse.READ(SOURCE)
    source_protocol = SOURCE.with_name("protocol.json")
    verify(source_protocol, fit["protocol_sha256"])
    if fit["changed_keys"] != ["lm_head.weight"] or fit["registered_rows"] != ROWS or fit["changed_rows"] != ROWS:
        raise ValueError("The selected physical dense artifact must edit only the two preregistered rows")
    author_plan = held.freeze()
    candidate, _ = held.model_for(author_plan, "role_readout_fit")
    if candidate["shards"] != fit["shards"] or candidate["path"] != fit["path"]:
        raise ValueError("Physical dense fit differs from its author registration")
    original = author_plan["models"]["compact25"]
    if original["path"] != old["checkpoint"] or original["shards"]["model.safetensors"] != old["model_sha256"]:
        raise ValueError("Expected the frozen original 25-row compact body")
    if original["metadata"]["tokenizer.json"] != fit["sidecars"]["tokenizer.json"]:
        raise ValueError("The original tokenizer coordinates differ")
    pins = (Path(__file__), Path(sparse.__file__), SOURCE, source_protocol, old_file, sparse.LOCK, held.LOCK,
            held.REPORT / "role_readout_fit" / "model.json")
    p = {"pins": {str(f): sha(f) for f in pins}, "row_ids": ROWS, "dense_static": fit | {"source_path": fit["dense_parent"]},
         "old_compact": {"checkpoint": old["checkpoint"], "model_sha256": old["model_sha256"],
                         "physical_parameters": old["physical_parameters"], "files": old["model_and_tokenizer_files"]},
         "tokenizer_sha256": original["metadata"]["tokenizer.json"], "author_roles": ["role_readout_fit", ROLE],
         "scope": "Mechanically apply the two already physically frozen dense role-readout rows to the frozen original "
                  "compact25. Verify source head lineage, independent flat files, every unchanged byte, and full "
                  "BF16 readout identity to the fitted dense model. This transfer can be scored on previously recorded "
                  "author panels, whose existing dense results informed the request for transfer. Those panels are "
                  "transfer comparisons rather than a new independent selection or qualification of compact choice."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def publish(plan):
    with patch.multiple(sparse, REPORT=REPORT, WORK=WORK, DEST=DEST, LOCK=LOCK):
        sparse.materialize(plan)
    f = REPORT / "physical_audit.json"
    p = sparse.READ(f)
    p["same_bytes_outside_two_rows"] = p.pop("same_bytes_outside_25_rows")
    this_head, peer = DEST / "model.safetensors", Path(plan["dense_static"]["path"]) / plan["dense_static"]["rewritten_shard"]
    offset, stop, shape, _ = sparse.head_extent(this_head)
    other, end, shape_other, _ = sparse.head_extent(peer)
    if shape != shape_other or stop - offset != end - other:
        raise ValueError("Dense fitted and newly registered output head shapes disagree")
    full = sparse.verify_heads(this_head, offset, peer, other, stop - offset)
    prev_mapping = sparse.READ(Path(plan["old_compact"]["checkpoint"]) / "mapping.json")
    map_file = DEST / "mapping.json"
    meta = sparse.READ(map_file) | {"static_body_overlay_rows": prev_mapping["static_body_overlay_rows"],
              "role_readout_native_fit_rows": ROWS, "role_readout_fit_transfer_protocol_sha256": sha(LOCK),
              "whole_output_head_sha256_after_two_row_fit": full}
    write_json(map_file, meta)
    p["model_and_tokenizer_files"]["mapping.json"] = {"sha256": sha(map_file), "bytes": map_file.stat().st_size}
    p["directory_bytes"] = sum(v["bytes"] for v in p["model_and_tokenizer_files"].values())
    p |= {"matched_full_dense_fit_head_sha256": full, "matched_full_dense_fit_head_bytes": stop - offset,
          "source_static_body_rows": prev_mapping["static_body_overlay_rows"], "role_readout_fit_rows": ROWS}
    write_json(f, p)
    receipt = {"protocol_sha256": sha(LOCK), "models": {ROLE: {"path": str(DEST), "parameters": p["physical_parameters"],
               "shards": {"model.safetensors": p["model_sha256"]}, "physical_audit_sha256": sha(f)}}}
    if REGISTER.exists() and sparse.READ(REGISTER) != receipt:
        raise ValueError("The registered physical transfer cannot change")
    if not REGISTER.exists():
        write_json(REGISTER, receipt)
    held.register(held.freeze(), ROLE, REGISTER, sha(REGISTER), ROLE, p["physical_parameters"])
    print("Physical role transfer", ROLE, p["model_sha256"], "full readout", full, "registry", sha(REGISTER), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build"))
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "build":
        publish(plan)
    else:
        print(sha(LOCK), flush=True)

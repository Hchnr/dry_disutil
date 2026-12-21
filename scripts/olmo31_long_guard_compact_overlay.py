"""Port the frozen long-guard rows into the previously qualified narrow layout."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import eval_olmo31_native_math_holdout as held
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts.ifeval_run import sha, verify, write_json


ROLE = "long_guard_compact"
REPORT = overlay.REPORT.with_name("long_guard_compact_overlay")
WORK = overlay.WORK.with_name(REPORT.name)
LOCK, DEST = REPORT / "protocol.json", WORK / ROLE
SOURCE = overlay.PUBLIC_LOCK.parent.parent / "long_math_guard" / "physical.json"
REGISTER = REPORT / "native_registration.json"


def freeze():
    if LOCK.exists():
        p = overlay.READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    artifact = overlay.READ(SOURCE)
    source_plan = SOURCE.with_name("protocol.json")
    fit_plan = SOURCE.with_name("fit_protocol.json")
    source_build = SOURCE.with_name("construction.json")
    verify(fit_plan, artifact["protocol_sha256"])
    verify(source_plan, overlay.READ(fit_plan)["pins"][str(source_plan)])
    verify(source_build, artifact["construction_sha256"])
    guard = artifact["models"]["long_guard"].copy()
    parent = overlay.READ(source_plan)["source"]
    guard["source_path"] = parent["path"]
    old = overlay.READ(overlay.compact.REPORT / "package_inventory.json")
    compact_proof = overlay.READ(overlay.compact.REPORT / "public_quality.json")
    if not compact_proof["qualified_public"] or compact_proof["model_sha256"] != old["model_sha256"]:
        raise ValueError("The original physically qualified compact checkpoint changed")
    if guard["registered_rows"] != guard["changed_rows"] or len(guard["changed_rows"]) != 25:
        raise ValueError("Expected exactly the prior admitted long-guard readout rows")
    frozen = held.freeze()
    token = old["files"]["tokenizer.json"]["sha256"]
    if token != guard["sidecars"]["tokenizer.json"] or token != frozen["models"][held.BASE]["metadata"]["tokenizer.json"]:
        raise ValueError("The common tokenizer differs between the selected weights and native holdout")
    public_setup = overlay.public.freeze()[1]
    files = (Path(__file__), SOURCE, source_plan, fit_plan, source_build, held.LOCK, held.ROWS,
             overlay.compact.REPORT / "package_inventory.json", overlay.compact.REPORT / "public_quality.json",
             Path(overlay.__file__), overlay.PUBLIC_LOCK, Path(public_setup["code_cases"]))
    p = {"pins": {str(f): sha(f) for f in files}, "old_compact": old, "dense_static": guard,
         "row_ids": guard["changed_rows"], "tokenizer_sha256": token, "public_batch": frozen["batch"],
         "native_holdout_protocol_sha256": sha(held.LOCK), "native_authored_formats": list(held.GROUPS),
         "math_gate_lower_pp": frozen["noninferiority_lower_pp"], "new_threshold_or_shape_choices": False,
         "scope": "Before reading author outcomes place the exact frozen dense long_guard 25 BF16 readout rows "
                  "onto the single already-qualified 0.466061% narrow body; compare all unchanged weights as bytes. "
                  "Register exactly one standalone checkpoint in the existing independent author math scorer. "
                  "Only report the original held exact-answer natural-EOS criteria and separately scored original code. "
                  "No shape, dose, fitting, or selection based on author data."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def pack(plan):
    with patch.multiple(overlay, REPORT=REPORT, WORK=WORK, DEST=DEST, LOCK=LOCK):
        overlay.materialize(plan)
    receipt = overlay.READ(REPORT / "physical_audit.json")
    verify(LOCK, receipt["protocol_sha256"])
    artifact = {"path": receipt["checkpoint"], "parameters": receipt["physical_parameters"],
                "shards": {"model.safetensors": receipt["model_sha256"]},
                "physical_audit_sha256": sha(REPORT / "physical_audit.json")}
    value = {"protocol_sha256": sha(LOCK), "models": {ROLE: artifact}}
    if REGISTER.exists() and overlay.READ(REGISTER) != value:
        raise ValueError("The authored evaluation registration for this role cannot change")
    if not REGISTER.exists():
        write_json(REGISTER, value)
    held.register(held.freeze(), ROLE, REGISTER, sha(REGISTER), ROLE, artifact["parameters"])
    print("Frozen independent author registration", ROLE, sha(REGISTER), flush=True)


def complete(plan, role):
    folder = held.REPORT / role
    if role not in plan["models"] and not (folder / "model.json").is_file():
        return False
    cases = held.read(held.ROWS)
    return all(held.packet_paths(role, group, n)[0].is_file() for group in held.GROUPS
               for n in range(0, len(cases[group]), plan["batch"]))


def compare(plan):
    held_plan = held.freeze()
    frozen = held.read(held.ROWS)
    ids = [x["id"] for x in frozen[held.GROUPS[0]]]
    if not complete(held_plan, ROLE):
        raise ValueError("Both authored wordings must finish before comparison")
    authority = held.read(REGISTER)["models"][ROLE]
    audit = held.read(REPORT / "physical_audit.json")
    files, scores, rows = {}, {}, {}
    roles = [r for r in (held.BASE, "compact25", "long_guard", ROLE) if complete(held_plan, r)]
    for role in roles:
        model, receipt = held.model_for(held_plan, role)
        if role == ROLE and model["shards"] != authority["shards"]:
            raise ValueError("The compact long guard role does not match the predeclared artifact")
        if role == "long_guard" and model["shards"] != plan["dense_static"]["shards"]:
            raise ValueError("Unexpected dense long guard checkpoint")
        rows[role] = {}
        for g in held.GROUPS:
            group = frozen[g]
            result = {}
            for start in range(0, len(group), held_plan["batch"]):
                part = held.read_result(role, g, start, receipt, [q["id"] for q in group[start:start + held_plan["batch"]]])
                result.update((r["id"], r) for r in part)
                path, _ = held.packet_paths(role, g, start)
                files[str(path)] = sha(path)
            rows[role][g] = result
        scores[role] = np.array([[rows[role][g][i]["strict"] for i in ids] for g in held.GROUPS], dtype=np.int8)
    target = scores[ROLE]
    draw = np.random.default_rng(held_plan["seed"]).integers(len(ids), size=(held_plan["draws"], len(ids)))
    results = {}
    for role in roles:
        v = scores[role]
        delta = 100 * (target - v).mean(0)
        interval = np.quantile(delta[draw].mean(1), [.025, .975]).tolist()
        results[role] = {"strict_counts": {g: int(v[i].sum()) for i, g in enumerate(held.GROUPS)},
                         "both_strict": int(v.all(0).sum()), "compact_vs_role_pp": float(delta.mean()),
                         "paired_95_pp": interval, "passes_original_floor": interval[0] >= plan["math_gate_lower_pp"],
                         "compact_token_and_finish_parity": {g: sum((rows[ROLE][g][i]["tokens"], rows[ROLE][g][i]["finish"]) ==
                                  (rows[role][g][i]["tokens"], rows[role][g][i]["finish"]) for i in ids) for g in held.GROUPS}}
    absent = [r for r in (held.BASE, "compact25", "long_guard") if r not in roles]
    write_json(REPORT / "author_math_comparison.json", {"protocol_sha256": sha(LOCK),
               "native_author_protocol_sha256": sha(held.LOCK), "model_sha256": audit["model_sha256"],
               "n_unique_questions": len(ids), "references_not_complete": absent, "raw_packet_sha256": files,
               "scores": results})
    print(results, "not yet complete", absent, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "compare", "code", *held.GROUPS))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "build":
        pack(plan)
    elif args.stage == "compare":
        compare(plan)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.device)
        lease = held.native.official.linear.WORK.parent / f"cuda{args.device}.lease"
        with lease.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "code":
                with patch.multiple(overlay, REPORT=REPORT, WORK=WORK, DEST=DEST, LOCK=LOCK):
                    overlay.official(plan, device, "code")
            else:
                held.run(held.freeze(), ROLE, args.stage, args.device)

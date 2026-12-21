"""Isolated same-topology diagnostic for the admitted hard-only transport."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_structured_arithmetic_holdout as arithmetic
from scripts import eval_olmo31_teacher_donor_ffn_joint_gate as io
from scripts import eval_olmo31_transport_validation as code
from scripts import fit_olmo31_projected_math_margin_transport as fit
from scripts import olmo31_role_readout_fit_compact as compact
from scripts.ifeval_run import sha, verify, write_json


REPORT, WORK = fit.REPORT / "hard_fifth", fit.WORK / "hard_fifth"
LOCK, REGISTRY = REPORT / "protocol.json", REPORT / "model.json"
HARD, MARGIN = fit.ROLES[1], fit.ROLES[0]
ROLE, PARENT = f"{HARD}_compact", arithmetic.SMALL
PANELS = {
    "math": (arithmetic, "509886a16a329720848f5cd925d4335209fc0c737709b4f734938de536b6fcbd", 36),
    "code24": (code, "2d3aab52fc81231d9c7d428c6d4fb597de0593768818c23233c8a00d4296418d", 24),
}
READ = native.read


def sealed_inputs():
    settings, pins, baseline = {}, {}, None
    for kind, (module, expected, n) in PANELS.items():
        verify(module.LOCK, expected)
        original = READ(module.LOCK)
        verify(module.ROWS, original["rows_sha256"])
        parent = original["models"][PARENT]
        if original["batch"] != 8 or (baseline is not None and parent != baseline):
            raise ValueError("The original banks do not share exactly the same fixed B8 compact parent")
        baseline = parent
        test = {key:original[key] for key in ("batch","stops","shape","groups","seed","draws","rows_sha256")}
        settings[kind] = test | {"underlying_tasks":n,"original_protocol":str(module.LOCK),
                                  "original_protocol_sha256":expected,
                                  "strict_field":"strict" if kind == "math" else "joint"}
        pins.update({str(module.LOCK):expected,str(module.ROWS):original["rows_sha256"],
                     str(Path(module.__file__)):sha(Path(module.__file__))})
    return settings, pins, baseline


def freeze():
    settings, pins, parent = sealed_inputs()
    physical = compact.REPORT / "physical_audit.json"
    parent_audit = READ(physical)
    verify(compact.LOCK,parent_audit["protocol_sha256"])
    if (parent["parameters"] != 7_263_997_952 or parent["parameters"] != parent_audit["physical_parameters"]
            or parent["path"] != parent_audit["checkpoint"]
            or parent["shards"] != {"model.safetensors":parent_audit["model_sha256"]}):
        raise ValueError("The original 0.466% compact parent does not match the original physical audit")
    evidence = (Path(__file__),fit.LOCK,physical,compact.LOCK,Path(native.__file__),
                Path(code.previous.__file__),Path(native.native.__file__),
                Path(native.native.official.__file__),Path("src/drydistill/olmo_fixed_shape_decode.py"),
                Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"))
    pins.update({str(p):sha(p) for p in evidence})
    if READ(fit.LOCK)["roles"] != [MARGIN,HARD]:
        raise ValueError("Unexpected names of the two prospective transport arms")
    plan = {"pins":pins,"parent":parent,"parent_full_head_sha256":parent_audit["matched_full_dense_fit_head_sha256"],
            "panels":settings,"role":ROLE,"margin_role_key":f"{MARGIN}_compact",
            "math_margin_registered_role":"candidate_compact",
            "code_margin_role_rule":"Explicit native role name whose original immutable registry identifies exactly "
                                    "the admitted 0.466% margin export, checked before opening role packets.",
            "scope":"Diagnostic hard-only comparison. Same original B8, input bytes, lane order, generation and "
                    "scorers; paired comparisons to the preexisting two-line parent and fixed near-margin arm. "
                    "Bootstrap underlying functions within each bank with its original draw count and seed, "
                    "keeping both wordings together. Isolated role and outputs; no primary slot or fitting access."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The paired diagnostic scope has changed")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print(LOCK,sha(LOCK),flush=True)
    return plan


def locked():
    plan = READ(LOCK)
    for path,digest in plan["pins"].items():
        verify(path,digest)
    return plan


def physical_model(plan,arm,verify_shards):
    construction = fit.REPORT / f"{arm}.json"
    source = READ(construction)
    verify(fit.LOCK,source["protocol_sha256"])
    if (source["role"] != arm or source["admitted"] is not True or source["source_lost_previous_projected"] != 0
            or (source["retained_near_margin_pairs"] == 0) != (arm == HARD)):
        raise ValueError("The expected immutable hard-only or margin development gate did not admit this arm")
    verify(source["weights"],source["weights_sha256"])
    receipt = fit.REPORT / arm / "checkpoints.json"
    export = READ(receipt)
    verify(fit.LOCK,export["protocol_sha256"])
    verify(construction,export["construction_sha256"])
    physical = receipt.with_name("physical_audit.json")
    audit = READ(physical)
    verify(fit.LOCK,audit["protocol_sha256"])
    spec = native.model_record(export["models"][f"{arm}_compact"])
    if (spec["parameters"] != plan["parent"]["parameters"] or spec["metadata"] != plan["parent"]["metadata"]
            or spec["path"] != audit["checkpoint"] or audit["physical_parameters"] != spec["parameters"]
            or audit["standalone"] is not True or audit["changed_tensor"] != "lm_head.weight"
            or spec["shards"] != {"model.safetensors":audit["model_sha256"]}
            or audit["matched_full_pre_overlay_head_sha256"] != plan["parent_full_head_sha256"]
            or [x["row"] for x in audit["exact_changed_rows"]] != source["support"]):
        raise ValueError("Transport changes topology, physical parent identity or admitted output-row support")
    if verify_shards:
        native.verify_model(spec,{"models":{native.BASE:plan["parent"]}})
    return spec,{str(p):sha(p) for p in (construction,receipt,physical)}


def register(plan):
    spec,pins = physical_model(plan,HARD,verify_shards=True)
    native.verify_model(plan["parent"],{"models":{native.BASE:plan["parent"]}})
    entry = {"protocol_sha256":sha(LOCK),"role":ROLE,"model":spec,"source_receipts":pins}
    with (WORK/"register.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if REGISTRY.exists() and READ(REGISTRY) != entry:
            raise ValueError("The physical hard-only diagnostic slot is immutable")
        if not REGISTRY.exists():
            write_json(REGISTRY,entry)
    print(REGISTRY,sha(REGISTRY),flush=True)
    return entry


def registered(plan):
    entry = READ(REGISTRY)
    verify(LOCK,entry["protocol_sha256"])
    for path,digest in entry["source_receipts"].items():
        verify(path,digest)
    if entry["role"] != ROLE or entry["model"]["metadata"] != plan["parent"]["metadata"]:
        raise ValueError("The isolated hard-only physical choice changed")
    return entry["model"]


def run(plan,kind,group,gpu):
    module = PANELS[kind][0]
    original = READ(module.LOCK)
    model = registered(plan)
    fixed = original | {"models":original["models"] | {ROLE:model}}
    if group not in fixed["groups"]:
        raise ValueError("Unknown frozen wording")
    report, work = REPORT/kind, WORK/kind
    report.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True,mode=0o700)
    if kind == "code24":
        with patch.multiple(code,REPORT=report,WORK=work,LOCK=LOCK):
            code.run(fixed,ROLE,group,gpu)
    else:
        device_lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (device_lease.open("a") as lease,
              patch.multiple(native,REPORT=report,WORK=work,LOCK=LOCK,ROWS=module.ROWS,
                             model_for=lambda _plan,_role:(model,sha(REGISTRY)))):
            fcntl.flock(lease,fcntl.LOCK_EX)
            native.run(fixed,ROLE,group,gpu)


def compare(plan, kind, code_margin_role):
    module, _, n = PANELS[kind]
    original = READ(module.LOCK)
    entry = registered(plan)
    margin, provenance = physical_model(plan,MARGIN,verify_shards=False)
    margin_role = plan["math_margin_registered_role"] if kind == "math" else code_margin_role
    if not margin_role or not native.ROLE_NAME.fullmatch(margin_role) or margin_role in (PARENT,ROLE):
        raise ValueError("An explicit original Code24 registry role for the admitted margin arm is required")
    margin_registry = module.REPORT / margin_role / "model.json"
    expected_receipt = fit.REPORT / MARGIN / "checkpoints.json"
    proof = READ(margin_registry)
    verify(module.LOCK,proof["protocol_sha256"])
    verify(expected_receipt,proof["external_sha256"])
    verify(proof["external_receipt"],proof["external_sha256"])
    if (proof["external_key"] != f"{MARGIN}_compact" or proof["model"] != margin
            or Path(proof["external_receipt"]).resolve() != expected_receipt.resolve()):
        raise ValueError("The supplied margin slot does not identify the exact admitted margin compact")
    source_ids = io.project(module.ROWS,"with_entries(.value |= map(.id))")
    groups = original["groups"]
    ids = source_ids[groups[0]]
    if len(ids) != n or len(set(ids)) != n or any(source_ids[g] != ids for g in groups):
        raise ValueError("The original task pairing or packet order changed")
    packets = {str(REGISTRY):sha(REGISTRY),str(margin_registry):sha(margin_registry),**provenance}
    book = {}
    for role, spec, reg_sha in ((ROLE,entry,sha(REGISTRY)),(PARENT,plan["parent"],sha(module.LOCK)),
                                (margin_role,margin,sha(margin_registry))):
        local = role == ROLE
        report,work,lock = (REPORT/kind,WORK/kind,LOCK) if local else (module.REPORT,module.WORK,module.LOCK)
        book[role] = {}
        for group in groups:
            collected = {}
            for start in range(0,n,original["batch"]):
                item = ids[start:start+original["batch"]]
                if kind == "code24":
                    with patch.multiple(code.previous,REPORT=report,WORK=work,LOCK=lock,ROWS=module.ROWS):
                        path,_ = code.previous.packet(role,group,start)
                        rows = code.previous.read_packet({"models":{role:spec}},role,group,start,item)
                else:
                    with patch.multiple(native,REPORT=report,WORK=work,LOCK=lock,ROWS=module.ROWS):
                        path,_ = native.packet_paths(role,group,start)
                        rows = native.read_result(role,group,start,reg_sha,item)
                collected.update({r["id"]:r for r in rows})
                packets[str(path)] = sha(path)
            book[role][group] = collected
    strict_key = plan["panels"][kind]["strict_field"]
    vals = {arm:np.array([[r[group][i][strict_key] for i in ids] for group in groups],dtype=int)
            for arm,r in book.items()}
    rng = np.random.default_rng(original["seed"])
    draws = rng.integers(n,size=(original["draws"],n))
    counts, paired = {}, {}
    for arm, score in vals.items():
        counts[arm] = {"strict_total":int(score.sum()),"both_strict":int(score.all(0).sum()),
                       "by_wording":{g:{"strict":int(score[j].sum()),
                                       "execution_or_marked_exact":sum(r["correct"] for r in book[arm][g].values()),
                                       "native_eos":sum(r["finish"]=="eos" for r in book[arm][g].values())}
                                     for j,g in enumerate(groups)}}
    for left,right in ((ROLE,PARENT),(ROLE,margin_role),(margin_role,PARENT)):
        delta = vals[left]-vals[right]
        both = 100*(vals[left].all(0).astype(int)-vals[right].all(0).astype(int))
        effect = 100*delta.mean(0)
        paired[f"{left}_minus_{right}"] = {
            "delta_pp":float(effect.mean()),"ci95_pp":np.quantile(effect[draws].mean(1),[.025,.975]).tolist(),
            "both_wordings_delta_pp":float(both.mean()),
            "both_wordings_ci95_pp":np.quantile(both[draws].mean(1),[.025,.975]).tolist(),
            "gains_by_wording":{g:int((delta[j]>0).sum()) for j,g in enumerate(groups)},
            "losses_by_wording":{g:int((delta[j]<0).sum()) for j,g in enumerate(groups)},
            "same_tokens_and_finish":sum((book[left][g][i]["tokens"],book[left][g][i]["finish"])
                                        == (book[right][g][i]["tokens"],book[right][g][i]["finish"])
                                        for g in groups for i in ids),
        }
    out = {"protocol_sha256":sha(LOCK),"registry_sha256":sha(REGISTRY),"underlying_tasks":n,
           "seed":original["seed"],"draws":original["draws"],"counts":counts,"paired":paired,"packets":packets}
    result = REPORT/kind/"comparison.json"
    write_json(result,out)
    print(result,sha(result),counts,paired,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage",required=True)
    sub.add_parser("freeze")
    sub.add_parser("register")
    launch = sub.add_parser("run")
    evaluate = sub.add_parser("compare")
    for parser in (launch,evaluate):
        parser.add_argument("kind",choices=tuple(PANELS))
    launch.add_argument("group")
    launch.add_argument("--gpu",type=int,required=True)
    evaluate.add_argument("--code-margin-role")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "register":
        register(locked())
    elif args.stage == "run":
        run(locked(),args.kind,args.group,args.gpu)
    else:
        compare(locked(),args.kind,args.code_margin_role)


if __name__ == "__main__":
    main()

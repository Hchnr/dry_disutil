"""Verify the frozen two-row fit and equal-dose control with the exact native BF16 head."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from scripts import fit_olmo31_shared_row_final_grid as grid
from scripts import fit_olmo31_shared_row_modes as fit
from scripts.export_olmo31_sparse_body_transport import PARAMETERS, publish_sparse
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = fit.REPORT / "native"
WORK = fit.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = fit.ROWS
ROLES = ("fit", "control")
SOURCE_NAMES = ("base", "dense")
RMS_RATIO = 0.10
BATCH = 8
PUBLIC = fit.modes.public


def read_source():
    build = fit.modes.READ(grid.REPORT / "construction.json")
    verify(grid.LOCK, build["protocol_sha256"])
    if not all(all(row["gates"].values()) for row in build["rows"].values()) or not build["artifact"]:
        raise ValueError("The frozen CPU construction was not admitted")
    frozen = Path(build["artifact"]["path"])
    verify(frozen, build["artifact"]["sha256"])
    physical = PUBLIC.hold.REPORT.parent / "observed_competitors" / "physical_checkpoints.json"
    receipts = fit.modes.READ(physical)
    dense = receipts["models"]["forward"]
    states = fit.modes.READ(fit.modes.LOCK)
    if dense["shards"] != states["models"]["forward"]:
        raise ValueError("The dense physical source differs from the mode-study source")
    base = {"path": receipts["source_path"], "shards": states["models"]["math_forward"]}
    return build, frozen, physical, base, dense


def freeze():
    build, frozen, physical, base, dense = read_source()
    evidence = (Path(__file__).resolve(), grid.LOCK, grid.REPORT / "construction.json",
                fit.LOCK, fit.modes.LOCK, physical, PUBLIC.LOCK,
                PUBLIC.REPORT / "math.json", PUBLIC.REPORT / "code.json",
                *[fit.modes.REPORT / f"{name}.json" for name in fit.VIEWS])
    protocol = {
        "pins": {str(p): sha(p) for p in evidence},
        "row_bundle": str(frozen), "row_bundle_sha256": build["artifact"]["sha256"],
        "base": base, "dense": dense, "roles": list(ROLES), "rows": list(ROWS),
        "batch": BATCH, "parameters": PARAMETERS, "gap_max": fit.NEAR,
        "old_dev_views": fit.VIEWS, "fit_to_control_math_rms_max": RMS_RATIO,
        "guard": "Require exact previous source winners, gap and deltas at all saved original "
                 "development events. Require both arms to preserve all dense code top-one actions, "
                 "including the first recorded changed dense action in each case and view. Report "
                 "exact native affected-row scores and every unequal cell independently of discrete guard.",
        "arithmetic_gate": "Fit RMS <=10% of the control for each updated row at registered near-"
                           "competition positions. Restore the native baseline winner at all "
                           "captured arithmetic positions where a fitted row caused a dense fork.",
        "source_free_generation": "Use both original formats for every old code or math development "
                                  "case in deterministic task-ID partition. Reuse original strict "
                                  "grading, archived baseline and dense rows. Use the cold physical arms.",
        "scope": "No teacher/new-author holdout used for fitting or construction. No row retuning "
                 "after observing native or free-generation results.",
    }
    if LOCK.exists():
        if fit.modes.READ(LOCK) != protocol:
            raise ValueError("Native validation protocol changed")
    else:
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, protocol)
    return protocol


def bank(plan):
    f = Path(plan["row_bundle"])
    verify(f, plan["row_bundle_sha256"])
    data = load_file(f)
    expected = {"fit", "control", "before", "row_ids"}
    if set(data) != expected or data["row_ids"].tolist() != plan["rows"]:
        raise ValueError("Frozen row bank has a different key or row inventory")
    for key in ("fit", "control", "before"):
        if tuple(data[key].shape) != (len(ROWS), 4096) or data[key].dtype != torch.bfloat16:
            raise ValueError("Frozen rows have incompatible BF16 dimensions")
    return data


def export(plan, role):
    dense = plan["dense"]
    data = bank(plan)
    path = Path(dense["path"])
    destination = WORK / f"{role}_standalone"
    original = dense["shards"] | dense["sidecars"]
    receipt = publish_sparse(path, destination, original, data["row_ids"], data[role], PARAMETERS)
    if receipt["changed_rows"] != list(ROWS) or receipt["changed_keys"] != ["lm_head.weight"]:
        raise ValueError("An exported role changed an extra or missing BF16 row")
    evidence = {**receipt, "protocol_sha256": sha(LOCK), "role": role,
                "bundle_sha256": plan["row_bundle_sha256"], "dense_parent": str(path)}
    write_json(REPORT / f"physical_{role}.json", evidence)
    print(role, receipt["path"], receipt["changed_rows"], flush=True)


def captures():
    out = []
    for name, group in fit.collect().items():
        for (ident, view, step, role), (h, events) in group.items():
            out.append({"id": ident, "view": view, "step": step, "source_role": role,
                        "group": name, "h": h.to(torch.bfloat16), "archived": events})
    if len(out) != 488:
        raise ValueError("The frozen native state inventory changed")
    return out


def full_head(plan, roles, states, device):
    data = bank(plan)
    x = torch.stack([q["h"] for q in states]).to(device)
    row_idx = list(fit.modes.TARGET)
    record = {}
    with ExitStack() as stack:
        base = Checkpoint(stack, plan["base"]).tensor("lm_head.weight").to(device)
        dense = Checkpoint(stack, plan["dense"]).tensor("lm_head.weight").to(device)
        if dense[ROWS[0]:ROWS[0]+1].dtype != torch.bfloat16 or not torch.equal(dense[list(ROWS)].cpu(), data["before"]):
            raise ValueError("Frozen row bank is not anchored in the exact native BF16 dense rows")
        for role in roles:
            if role in ROLES:
                dense[list(ROWS)] = data[role].to(device)
            weights = base if role == "base" else dense
            decisions = []
            for pack in x.split(plan["batch"]):
                n = len(pack)
                logits = F.linear(F.pad(pack, (0, 0, 0, plan["batch"] - n)), weights)[:n]
                high, ids = logits.max(-1)
                decisions.extend(zip(ids.tolist(), high.float().tolist(),
                                     logits[:, row_idx].float().tolist(), strict=True))
            record[role] = decisions
    return record


def equal_cell(role, ref, token):
    return role[2][token] == ref[2][token]


def pair_audit(plan, physical, keys):
    index = {t: j for j, t in enumerate(fit.modes.TARGET)}
    rows = []
    parity = []
    for k, q in enumerate(keys):
        r = {role: physical[role][k] for role in (*SOURCE_NAMES, *ROLES)}
        base, dense = r["base"], r["dense"]
        for a in q["archived"]:
            tid = index[a["row"]]
            gap = base[2][tid] - base[1]
            delta = dense[2][tid] - base[2][tid]
            if (base[0], dense[0], gap, delta) != (a["old"], a["new"], a["gap"], a["delta"]):
                parity.append({"id": q["id"], "view": q["view"], "step": q["step"],
                               "row": a["row"], "recorded": [a["old"], a["new"], a["gap"], a["delta"]],
                               "actual": [base[0], dense[0], gap, delta]})
        rows.append({key: value for key, value in q.items() if key != "h"} | {
            "winners": {name: act[0] for name, act in r.items()},
            "max_scores": {name: act[1] for name, act in r.items()},
            "row_scores": {name: dict(zip(index, act[2], strict=True)) for name, act in r.items()},
        })

    code = [i for i, q in enumerate(keys) if q["group"] == "code_dev"]
    math = [i for i, q in enumerate(keys) if q["group"] == "math_dev"]
    first = {}
    for i in sorted(code, key=lambda v: (keys[v]["id"], keys[v]["view"], keys[v]["step"])):
        q = keys[i]
        base, dense = (physical[r][i] for r in SOURCE_NAMES)
        if base[0] != dense[0]:
            first.setdefault((q["id"], q["view"]), i)
    guards, math_summary, exact_failures = {}, {}, []
    for role in ROLES:
        compare = physical[role]
        source = physical["dense"]
        code_result = {"states": len(code),
                       "exact_top_one": sum(compare[i][0] == source[i][0] for i in code),
                       "first_registrations": len(first),
                       "kept_first_registrations": sum(compare[i][0] == source[i][0] for i in first.values()),
                       "first_keys": [{k: keys[i][k] for k in ("id", "view", "step")}
                                      for i in first.values()],
                       "exact_logits_by_row": {t: sum(equal_cell(compare[i], source[i], index[t])
                                                     for i in code) for t in ROWS}}
        guards[role] = code_result
        for i in code:
            for t in ROWS:
                if not equal_cell(compare[i], source[i], index[t]):
                    exact_failures.append({"role": role, "group": "code_dev", "row": t,
                                           **{k: keys[i][k] for k in ("id", "view", "step")},
                                           "reference": source[i][2][index[t]], "actual": compare[i][2][index[t]]})
    for t in ROWS:
        j = index[t]
        old, edited = physical["base"], physical["dense"]
        relevant = [i for i in math if old[i][2][j] - old[i][1] >= -plan["gap_max"]
                    or t in (old[i][0], edited[i][0])]
        disputed = [i for i in relevant if old[i][0] != edited[i][0] and t in (old[i][0], edited[i][0])]
        math_summary[t] = {"near_positions": len(relevant), "old_forks": len(disputed), "roles": {}}
        for role in ("dense", *ROLES):
            other = physical[role]
            values = [other[i][2][j] - old[i][2][j] for i in relevant]
            exact = sum(v == 0 for v in values)
            rms = (sum(v*v for v in values)/len(values))**.5
            restored = sum(old[i][0] == other[i][0] for i in disputed)
            math_summary[t]["roles"][role] = {"exact_base_scores": exact, "rms_delta": rms,
                                             "old_forks_restored": restored}
            if role == "fit":
                for i in relevant:
                    if old[i][2][j] != other[i][2][j]:
                        exact_failures.append({"role": role, "group": "math_dev", "row": t,
                                               **{k: keys[i][k] for k in ("id", "view", "step")},
                                               "reference": old[i][2][j], "actual": other[i][2][j]})
    gates = {"native_archive_parity": not parity,
             "no_code_top1_losses": all(q["exact_top_one"] == len(code) and
                                        q["kept_first_registrations"] == len(first) for q in guards.values()),
             "math_relative_shift": all(q["roles"]["fit"]["rms_delta"] <=
                                        plan["fit_to_control_math_rms_max"] * q["roles"]["control"]["rms_delta"]
                                        for q in math_summary.values()),
             "arithmetic_winners_restored": all(q["roles"]["fit"]["old_forks_restored"] == q["old_forks"]
                                                for q in math_summary.values())}
    return rows, {"protocol_sha256": sha(LOCK), "native_archive_states": len(keys),
                  "archive_mismatches": parity, "rows": list(ROWS), "code": guards,
                  "math": math_summary, "nonexact_bf16_scores": exact_failures,
                  "gates": gates, "admitted_to_source_generation": all(gates.values())}


@torch.inference_mode()
def audit(plan, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    keys = captures()
    physical = full_head(plan, (*SOURCE_NAMES, *ROLES), keys, device)
    rows, result = pair_audit(plan, physical, keys)
    file = WORK / "decisions.json"
    write_json(file, rows)
    result["raw"] = str(file)
    result["sha256"] = sha(file)
    write_json(REPORT / "native.json", result)
    print(result["gates"], result["code"], result["math"], flush=True)


@torch.inference_mode()
def source_generate(plan, role, gpu):
    evidence = fit.modes.READ(REPORT / "native.json")
    verify(LOCK, evidence["protocol_sha256"])
    verify(evidence["raw"], evidence["sha256"])
    if not evidence["admitted_to_source_generation"]:
        raise ValueError("Frozen native guard did not admit source generation")
    receipt = fit.modes.READ(REPORT / f"physical_{role}.json")
    verify(LOCK, receipt["protocol_sha256"])
    base, prior, archive = PUBLIC.freeze()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = PUBLIC.study.load(base, receipt, device)
    data, metrics = {}, {}
    for part in ("code", "math"):
        prior_edit = fit.modes.read_receipt(PUBLIC.REPORT / f"{part}.json", PUBLIC.LOCK)
        for view, (questions, shape, kind, old, grade) in PUBLIC.cases(prior, archive, part).items():
            new = {r["id"]: r for r in prior_edit[view]}
            selected = [q for q in questions if q["id"] != fit.modes.REGRESSION and not fit.modes.held_task(q["id"])]
            p = base | {"shape": {kind: shape}}
            if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in selected):
                raise ValueError("Native source prompt tokens changed")
            rows = [r for start in range(0, len(selected), BATCH)
                    for r in PUBLIC.public_math.evaluation.native.packet(
                        model, tok, selected[start:start+BATCH], p, kind)]
            if set(r["id"] for r in rows) != set(q["id"] for q in selected) or len(rows) != len(selected):
                raise ValueError("Source generation is not complete")
            info = {"cases": len(rows), "baseline": sum(old[r["id"]][grade] for r in rows),
                    "dense": sum(new[r["id"]][grade] for r in rows),
                    "pass": sum(r[grade] for r in rows)}
            for ref_name, table in (("baseline", old), ("dense", new)):
                info[f"exact_vs_{ref_name}"] = sum((r["tokens"], r["finish"]) ==
                    (table[r["id"]]["tokens"], table[r["id"]]["finish"]) for r in rows)
                for change, matched in (("gains", True), ("losses", False)):
                    info[f"{change}_vs_{ref_name}"] = [r["id"] for r in rows
                        if (r[grade] != table[r["id"]][grade]) and (r[grade] == matched)]
            data[view] = rows
            metrics[view] = info
            print(role, view, info, flush=True)
    raw = WORK / f"source_{role}.json"
    PUBLIC.phase.SAVE(raw, data)
    write_json(REPORT / f"source_{role}.json", {"protocol_sha256": sha(LOCK), "role": role,
               "shards": receipt["shards"], "native_sha256": sha(REPORT / "native.json"),
               "raw": str(raw), "sha256": sha(raw), "counts": metrics})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "audit", "export_fit", "export_control",
                                      "source_fit", "source_control"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.mode == "freeze":
        print(sha(LOCK), flush=True)
    elif args.mode.startswith("export_"):
        export(plan, args.mode.split("_", 1)[1])
    else:
        lease = PUBLIC.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.mode == "audit":
                audit(plan, args.gpu)
            else:
                source_generate(plan, args.mode.split("_", 1)[1], args.gpu)

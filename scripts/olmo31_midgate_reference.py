"""Test the frozen gate adjoint with validated early author-reference actions."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_midgate_adjoint as engine
from scripts.ifeval_run import sha, verify, write_json

REPORT = engine.REPORT / "reference_arithmetic"
WORK = engine.WORK / "reference_arithmetic"
LOCK = REPORT / "protocol.json"
SOURCE = engine.prior.BASE / "branch_transport/math_margin_ffn/all_math_suffix"
RAW = engine.prior.ROOT / "olmo31_fusion_branch_transport/math_margin_ffn/all_math_suffix"
read = engine.read


def freeze():
    plan, old = engine.freeze()
    if LOCK.exists():
        rule = read(LOCK)
        for path, digest in rule["pins"].items():
            verify(Path(path), digest)
        return plan, rule
    proof = (SOURCE / "cases.json", SOURCE / "protocol.json", *(SOURCE / f"{r}_capture.json" for r in ("fusion", "code", "math")))
    for role in ("fusion", "code", "math"):
        receipt = read(SOURCE / f"{role}_capture.json")
        verify(SOURCE / "protocol.json", receipt["protocol_sha256"])
        verify(RAW / f"{role}.pt", receipt["capture_sha256"])
    cases = read(SOURCE / "cases.json")["cases"]["math"]
    exposed = {r["id"]: r["question"] for r in cases}
    for domain, ids in old["screen_ids"].items():
        if any(q["id"] in ids and (q["id"] in exposed or q["question"] in set(exposed.values())) for q in plan["dataset"][domain]):
            raise ValueError("The archived author reference intersects the external screen")
    paths = (Path(__file__), Path(engine.__file__), engine.LOCK, engine.REPORT / "selection.json", *proof)
    rule = dict(old)
    rule["pins"] = {str(p): sha(p) for p in paths}
    rule["source"] = {"mode": "Previously captured teacher logits on exact authored solutions, not natural rollouts; choose earliest qualifying arithmetic target per author reference.",
                      "cases": str(SOURCE / "cases.json"), "capture": str(RAW), "reference_limit_after_first_arithmetic": 96,
                      "advantage_over_both_teachers": .125, "max_anchor_deficit": 2.25, "max_teacher_rank": 8,
                      "strict_native_max_deficit": 2.5}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, rule)
    return plan, rule


def begin(rule):
    cases = read(Path(rule["source"]["cases"]))["cases"]["math"]
    records = {role: torch.load(RAW / f"{role}.pt", map_location="cpu", weights_only=True)["records"]
               for role in ("fusion", "code", "math")}
    tokens = set(read(SOURCE / "protocol.json")["semantic_math_ids"])
    selected = {"fit": [], "shadow": []}
    for item in cases:
        name, positions = item["id"], item["positions"]
        archived = [records[r][name] for r in ("fusion", "code", "math")]
        for j, p in enumerate(positions):
            if p - positions[0] > rule["source"]["reference_limit_after_first_arithmetic"]:
                break
            want = item["input"][p+1]
            if want not in tokens or any(int(r["targets"][j]) != want for r in archived):
                continue
            base, code, math = [r["logits"][j].float() for r in archived]
            avoid = int(base.argmax())
            if want == avoid:
                continue
            before, alternative, donor = [float(r[want] - r[avoid]) for r in (base, code, math)]
            if before < -rule["source"]["max_anchor_deficit"] or donor - max(before, alternative) < rule["source"]["advantage_over_both_teachers"]:
                continue
            if int((math > math[want]).sum()) >= rule["source"]["max_teacher_rank"]:
                continue
            selected[item["subset"]].append({"id": name, "domain": "math", "input": item["input"][:p+1],
                                            "want": want, "avoid": avoid, "base": before,
                                            "archived_feasible_margin": donor, "generated_before": p-positions[0]})
            break
    return selected


@torch.no_grad()
def recheck(model, rows, max_deficit):
    active, failed = [], []
    for row in rows:
        scores = engine.trace(model, row["input"], [-1])[0]
        now = float(scores[row["want"]] - scores[row["avoid"]])
        if int(scores.argmax()) != row["avoid"] or now < -max_deficit or row["want"] == row["avoid"]:
            failed.append(row | {"observed_top1": int(scores.argmax()), "observed_margin": now})
        else:
            active.append(row | {"base": now})
    return active, failed


def run(plan, rule):
    torch.set_float32_matmul_precision("highest")
    picks = begin(rule)
    model = engine.get_model(rule["anchor"])
    protections = {split: {d: r[split] for d, r in rule["protection"].items()} for split in ("fit", "shadow")}
    config, criteria = rule["fit"], rule["gate"]
    with olmo_layer_rope(model):
        lhs, excluded_fit = recheck(model, picks["fit"], rule["source"]["strict_native_max_deficit"])
        rhs, excluded_shadow = recheck(model, picks["shadow"], rule["source"]["strict_native_max_deficit"])
        programs = engine.select_code(model, rule["code_fit"])
        train = lhs[:config["max_math_forks"]] + programs
        write_json(REPORT / "selection.json", {"fit": lhs, "shadow": rhs, "code": programs,
                                                 "excluded_fit": excluded_fit, "excluded_shadow": excluded_shadow,
                                                 "protocol_sha256": sha(LOCK)})
        print("author reference positions retained", len(lhs), len(rhs), len(programs), flush=True)
        if len(lhs) < config["min_math_forks"] or len(programs) < config["min_code_forks"]:
            return
        protected, _ = engine.guard_states(model, protections["fit"])
        _, reference = engine.guard_states(model, protections["shadow"])
        left, right, proof = engine.proposal(model, train, protected, config)
        param = engine.gate(model).weight
        anchor = param.detach().clone()
        displacement = left @ right
        cap = config["max_relative_weight_norm"] * anchor.float().norm()
        scale = float((cap / displacement.norm()).clamp(max=1))
        displacement *= scale
        directed = (anchor.float() + displacement).to(torch.bfloat16)
        target = engine.energy(directed, anchor)
        if target <= 0:
            raise ValueError("The physical math-reference edit is zero")
        permutation = torch.randperm(len(left), generator=torch.Generator().manual_seed(2026121917)).to(engine.prior.GPU)
        error, strength, dose, control = engine.dose_match(anchor, displacement[permutation], target)
        probe = {"protocol_sha256": sha(LOCK), "method": proof, "target_dose": target, "control_dose": dose,
                 "bounded_scale": scale, "control_multiplier": strength, "relative_dose_error": error / target,
                 "backward_calls": len(train), "backward_positions": sum(len(r["input"]) for r in train)}
        write_json(REPORT / "fit.json", probe)
        if error / target > criteria["max_relative_bf16_dose_difference"]:
            raise ValueError("The BF16 reference control could not match the original physical dose tolerance")
        results = {}
        actual_before, _ = engine.measurements(model, train + rhs, protections["shadow"])
        for name, tensor, value in zip(engine.ROLES, (directed, control), (target, dose), strict=True):
            with torch.no_grad():
                param.copy_(tensor)
            observations, post = engine.measurements(model, train + rhs, protections["shadow"])
            results[name] = {"train": observations[:len(train)], "shadow": observations[len(train):],
                             "protected": engine.guard_report(reference, post)}
            original = (engine.REPORT, engine.WORK, engine.LOCK)
            try:
                engine.REPORT, engine.WORK, engine.LOCK = REPORT, WORK, LOCK
                engine.publish(model, rule, name, plan["parameters"], value)
            finally:
                engine.REPORT, engine.WORK, engine.LOCK = original
        main, counter = map(results.__getitem__, engine.ROLES)
        successful = lambda arm, d: sum(not a["top1_target"] and b["top1_target"] and b["domain"] == d
                                       for a, b in zip(actual_before, arm["train"], strict=False))
        shadow_successful = lambda arm: sum(not a["top1_target"] and b["top1_target"]
                                           for a, b in zip(actual_before[len(train):], arm["shadow"], strict=True))
        math, code, shadow, counter_shadow = successful(main, "math"), successful(main, "code"), shadow_successful(main), shadow_successful(counter)
        passes = bool(math >= criteria["min_train_math_flips"] and code >= criteria["min_train_code_flips"]
                      and len(rhs) >= criteria["min_independent_math_actions"] and shadow >= criteria["min_independent_math_flips"]
                      and shadow > counter_shadow and sum(r["top1_changed"] for r in main["protected"]) <= criteria["max_independent_guard_top1_changes"]
                      and float(np.mean([r["mean_loss"] for r in main["protected"]])) <= criteria["max_independent_guard_loss_nats"])
        write_json(REPORT / "physical_gate.json", {"protocol_sha256": sha(LOCK), "passes": passes,
                                                   "anchor": actual_before, "results": results, "fit_math_flips": math,
                                                   "fit_code_flips": code, "shadow_math_flips": shadow,
                                                   "control_shadow_math_flips": counter_shadow})
        print("reference BF16 gate", passes, math, code, shadow, counter_shadow, flush=True)


def postfit(plan, rules):
    if not (REPORT / "physical_gate.json").exists():
        return
    if read(REPORT / "physical_gate.json")["passes"]:
        from scripts import eval_olmo31_midgate_adjoint as external

        engine.REPORT, engine.WORK, engine.LOCK = REPORT, WORK, LOCK
        engine.freeze = lambda: (plan, rules)
        external.EVALUATION = REPORT / "evaluation_protocol.json"
        external.main()
    else:
        from scripts import probe_olmo31_midgate_natural as probe

        diagnostics = probe.freeze()
        with engine.prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            engine.REPORT, engine.WORK = REPORT, WORK
            probe.run(diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    p, rule = freeze()
    print("midgate reference freeze", sha(LOCK), flush=True)
    if args.action == "run":
        with engine.prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(engine.prior.GPU)
            run(p, rule)
        postfit(p, rule)

"""Reproduce verified offline code choices with a small static readout update."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import export_olmo31_sparse_body_transport as sparse
from scripts import fit_olmo31_long_math_guard as guard
from scripts import olmo31_minimum_shared_readout as solver
from scripts import olmo31_verified_program_branch as branch
from scripts import olmo31_verified_stub_branch as dev
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = dev.REPORT/"readout", dev.WORK/"readout"
LOCK, BUILD = REPORT/"protocol.json", REPORT/"construction.json"
PHYSICAL, WEIGHTS = REPORT/"checkpoints.json", WORK/"weights.safetensors"
ROLES = ("program_body", "program_body_reverse")
READ, SAVE = branch.READ, branch.SAVE


def source_records():
    cases = READ(branch.old.ROWS)
    folder = branch.fitted.SOURCE.parent/"author_code"/"role_readout_fit"
    evidence = [branch.old.LOCK, branch.old.ROWS, folder/"protocol.json", dev.CASES]
    native, proofs = {}, {}
    for view in branch.VIEWS:
        path = dev.REPORT/f"{view}.json"
        probe = READ(path)
        verify(dev.LOCK, probe["protocol_sha256"])
        verify(probe["raw"], probe["raw_sha256"])
        receipt = folder/f"role_readout_fit_{view}.json"
        score = READ(receipt)
        verify(folder/"protocol.json", score["protocol_sha256"])
        verify(score["raw"], score["sha256"])
        native[view] = {x["id"]: x for x in READ(score["raw"])}
        proofs[view] = {}
        for item in READ(probe["raw"])["results"]:
            good = [q for q in item["doses"].values() if q["strict"] and q["interventions"]]
            if good:
                chosen = min(good, key=lambda q: (len(q["interventions"]), q["interventions"][-1]["step"]))
                proofs[view][chosen["id"]] = chosen
        evidence.extend((path, Path(probe["raw"]), receipt, Path(score["raw"])))
    return cases, native, proofs, evidence


def freeze():
    source = dev.freeze()
    _, _, reference = guard.freeze()
    _, _, proofs, evidence = source_records()
    eligible = sorted(set().union(*(d.keys() for d in proofs.values())))
    order = sorted(eligible, key=lambda k: hashlib.sha256(("native-program-margins-v1/"+k).encode()).digest())
    files = [Path(__file__), dev.LOCK, dev.IDENTITY, guard.LOCK, Path(solver.__file__), branch.fitted.SOURCE, *evidence]
    plan = {"pins": {str(f): sha(f) for f in files}, "selected_ids": order[:8], "eligible_ids": eligible,
            "archived_math": reference["data"], "target_body_margin": .03125, "minimum_source_gains": 2,
            "active_code_per_round": 64, "active_math_per_round": 64, "bf16_padding": .0078125,
            "rounds": 16, "ridge": 1e-6, "max_relative_row_norm": .05, "reverse_dose_tolerance": .005,
            "scope": "Minimum-norm BF16 updates for verified body decisions on old offline functions. "
                     "Protect witnessed code and archived math choices. No new benchmark inputs. "
                     "Require two gains and zero losses in unforced development code."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("Frozen readout source changed")
    if not LOCK.exists():
        write_json(LOCK, plan)
    return source, plan


def code_targets(plan, cases, native, proofs):
    inputs, expected, edits = [], {}, {}
    for view in branch.VIEWS:
        for q in cases[view]:
            key = q["id"]
            old = native[view][key]
            proof = proofs[view].get(key) if key in plan["selected_ids"] else None
            if not (old["strict"] and old["strict_format"]) and proof is None:
                continue
            chosen = proof or old
            tokens = chosen["tokens"]
            if chosen["finish"] != "eos":
                raise ValueError("Only complete program paths may be protected")
            for step, token in enumerate(tokens):
                expected[view, key, step] = token
            expected[view, key, len(tokens)] = None
            if proof:
                for change in proof["interventions"]:
                    pos = change["step"]
                    if tokens[pos] != change["selected"]:
                        raise ValueError("An intervention token differs from the verified program")
                    edits[view, key, pos] = change
            inputs.append({"key": (view,key), "ids": q["input_ids"], "forced": tokens,
                           "record": set(range(len(tokens)+1))})
    return inputs, expected, edits


def code_states(model, source, examples, expected, edits):
    observed = guard.parent.trace_cases(model, source["shape"], source["batch"], examples)
    support, rows, target_ids, active = set(), [], [], []
    for case in examples:
        for pos in sorted(case["record"]):
            key = (*case["key"], pos)
            features, native = observed[case["key"], pos]
            target = expected[key]
            if key in edits:
                if target != edits[key]["selected"] or native != edits[key]["native"] or native == target:
                    raise ValueError(f"A verified choice did not replay: {key}")
                support.update((native, target))
            elif target is None:
                if native not in source["stops"]:
                    raise ValueError(f"An archived closure did not replay: {key}")
                target = native
            elif target != native:
                raise ValueError(f"An untouched source choice did not replay: {key}")
            rows.append(features)
            target_ids.append(target)
            active.append(key in edits)
    device = model.device
    return (torch.stack(rows), torch.tensor(target_ids, device=device),
            torch.tensor(active, device=device), sorted(support))


def evaluate_source(model, tok, source, cases, archive):
    dec = branch.construct_decoder(model, source)
    output, metrics = {}, {}
    for view in branch.VIEWS:
        feed = [{"case": q} for q in cases[view]]
        outcomes = []
        for at in range(0,len(feed),source["batch"]):
            pack = feed[at:at+source["batch"]]
            rows = branch.paths(dec, source, pack, 0)
            outcomes += [branch.stable_score(tok, x["case"], r, 3) for x,r in zip(pack,rows,strict=True)]
        old = archive[view]
        before = {k for k,x in old.items() if x["strict"] and x["strict_format"]}
        after = {x["id"] for x in outcomes if x["strict"]}
        metrics[view] = {"before": len(before), "after": len(after), "gains": sorted(after-before),
                         "losses": sorted(before-after),
                         "same_trajectories": sum((x["tokens"],x["finish"]) ==
                                                  (old[x["id"]]["tokens"],old[x["id"]]["finish"]) for x in outcomes)}
        output[view] = outcomes
    return metrics, output


def reverse_rows(old, proposed, tolerance):
    delta = proposed.float()-old.float()
    dose = float(delta.square().sum())
    scale = 1.
    for _ in range(8):
        negative = (old.float()-scale*delta).bfloat16()
        observed = float((negative.float()-old.float()).square().sum())
        if observed and abs(observed/dose-1.) <= tolerance:
            return negative, dose, observed
        if not observed:
            break
        scale *= (dose/observed)**.5
    raise ValueError("Reversed control did not match BF16 displacement")


@torch.inference_mode()
def fit(source, plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    record = {"protocol_sha256": sha(LOCK), "trials": [], "admitted": False}
    if len(plan["selected_ids"]) < plan["minimum_source_gains"]:
        write_json(BUILD, record | {"rejection": "insufficient distinct execution-verified sources"})
        return
    cases, archive, proofs, _ = source_records()
    examples, expected, edits = code_targets(plan, cases, archive, proofs)
    model, tok = branch.load(source, device)
    code, needed, changes, support = code_states(model, source, examples, expected, edits)
    math, _ = guard.load_trace({"data": plan["archived_math"]}, device)
    states = torch.cat((code, math))
    n = len(code)
    head = model.lm_head.weight
    rows = torch.tensor(support, device=device)
    baseline, ids = solver.full_competition(states, head, rows)
    winners = solver.winner_positions(baseline, ids)
    if not torch.equal(winners[:n][~changes], needed[~changes]):
        raise ValueError("Protected code outputs did not reproduce with the full BF16 head")
    desired = torch.cat((needed, winners[n:]))
    positions = ids.eq(desired[:, None]).int().argmax(1)
    if not torch.equal(ids.gather(1,positions[:,None]).flatten(), desired):
        raise ValueError("A desired choice is neither in the mutable set nor the fixed winner")
    old = head[rows].clone()
    floor = torch.zeros(len(states), device=device)
    floor[:n][changes] = plan["target_body_margin"]
    delta = torch.zeros_like(old, dtype=torch.float32)
    constraints, selected = {}, None
    slots = {token:i for i,token in enumerate(support)}
    old_norm = float(old.float().norm())
    for iteration in range(plan["rounds"]+1):
        current = (old.float()+delta).bfloat16()
        head[rows] = current
        logits = solver.shared_scores(states, head, rows, baseline)
        gap, rival, wrong = guard.competing(logits, ids, desired, positions)
        violation = wrong | (gap < floor)
        ratio = float((current.float()-old.float()).norm())/old_norm
        line = {"step": iteration, "body_not_satisfied": int(violation[:n][changes].sum()),
                "code_guard_changed": int(wrong[:n][~changes].sum()),
                "math_guard_changed": int(wrong[n:].sum()), "relative_BF16_row_norm": ratio,
                "constraints": len(constraints)}
        record["trials"].append(line)
        print(line, flush=True)
        if not violation.any():
            if ratio <= plan["max_relative_row_norm"]:
                selected = current
            break
        if iteration < plan["rounds"]:
            solver.take_constraints(constraints, violation, rival, desired, ids, slots, states,
                                    delta, floor, gap, n, plan)
            delta, _ = solver.solve(constraints, states, plan["ridge"])
    record.update(support=support, body_choices=int(changes.sum()), protected_code=int((~changes).sum()),
                  protected_math=len(math))
    if selected is not None:
        opposite, dose, negative = reverse_rows(old, selected, plan["reverse_dose_tolerance"])
        scores, raw = {}, {}
        for role, value in zip(ROLES, (selected, opposite), strict=True):
            head[rows] = value
            scores[role], raw[role] = evaluate_source(model, tok, source, cases, archive)
            print(role, scores[role], flush=True)
        history = WORK/"old_source_replay.json"
        SAVE(history, raw)
        primary = scores[ROLES[0]]
        gains = {ident for v in primary.values() for ident in v["gains"]}
        admitted = len(gains)>=plan["minimum_source_gains"] and not any(v["losses"] for v in primary.values())
        save_file({"row_ids": rows.cpu(), ROLES[0]: selected.cpu(), ROLES[1]: opposite.cpu()}, str(WEIGHTS),
                  metadata={"protocol_sha256": sha(LOCK)})
        record |= {"admitted": admitted, "source_replay": str(history), "source_replay_sha256": sha(history),
                   "source_scores": scores, "actual_BF16_squared_dose": dose,
                   "reversed_BF16_squared_dose": negative, "weights_sha256": sha(WEIGHTS)}
    write_json(BUILD, record)


def export(source):
    proof = READ(BUILD)
    verify(LOCK, proof["protocol_sha256"])
    if not proof["admitted"]:
        raise ValueError("No sparse candidate passed the unforced source gate")
    verify(WEIGHTS, proof["weights_sha256"])
    spec = READ(branch.fitted.SOURCE)
    if spec["shards"] != source["parent"]["shards"]:
        raise ValueError("Wrong physical readout parent")
    models = {}
    with safe_open(WEIGHTS, framework="pt", device="cpu") as table:
        for role in ROLES:
            models[role] = sparse.publish_sparse(
                spec["path"], WORK/f"standalone_{role}", spec["shards"]|spec["sidecars"],
                table.get_tensor("row_ids"), table.get_tensor(role), spec["parameters"])
    write_json(PHYSICAL, {"protocol_sha256": sha(LOCK), "construction_sha256": sha(BUILD), "models": models})
    print(PHYSICAL, sha(PHYSICAL), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "export"))
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    source, plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), plan["selected_ids"], flush=True)
    elif args.stage == "export":
        export(source)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.gpu)
        torch.cuda.set_device(device)
        with (dev.ROOT_WORK/f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            fit(source,plan,device)

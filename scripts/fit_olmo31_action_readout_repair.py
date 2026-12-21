"""Fit a bounded physical BF16 readout patch to causal development witnesses."""

import argparse
import fcntl
import hashlib
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import capture_olmo31_action_readout_repair as c
from scripts import eval_olmo31_native_math_holdout as native
from scripts import fit_olmo31_projected_math_margin_transport as old
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = c.REPORT, c.WORK
LOCK, FIT, RECEIPT = (REPORT / n for n in ("fit_protocol.json", "fit.json", "checkpoints.json"))
EARLIER_LOCK = REPORT / "fit_protocol_pre_device_fix.json"
ROLE = "action_5098_causal_readout"


def freeze():
    scope = c.freeze()
    histories = {}
    for domain in c.DOMAINS:
        path = REPORT / f"{domain}_capture.json"
        r = c.READ(path)
        verify(c.LOCK, r["protocol_sha256"])
        verify(r["states"], r["states_sha256"])
        verify(r["source_replay"], r["source_replay_sha256"])
        histories[domain] = r
    pins = (Path(__file__), c.LOCK, EARLIER_LOCK, Path(old.__file__), Path(old.SOLVER.__file__),
            *(REPORT / f"{d}_capture.json" for d in c.DOMAINS))
    plan = {"pins": {str(p): sha(p) for p in pins}, "histories": histories, "role": ROLE,
            "max_relative_bf16_step": scope["max_update_fraction"], "max_readout_numeric_mismatch": .001,
            "rounds": 24, "active_code": 64, "active_math": 96, "active_pairs": 96,
            "bf16_padding": .0078125, "ridge": 2e-6,
            "bounds": "Keep every captured correct native decision and three quarters of the margin for "
                      "nearby editable competitors. Include all complete witness continuation choices. "
                      "The leading witness choices must win by at least 0.03125. Admit only if full free "
                      "code replay loses no old native strict success and recovers at least two original IDs.",
            "revision": "Read CUDA safetensors with the device name string. First attempt stopped before loading "
                        "trajectory tensors; captures, support limits, solver and admission criteria are identical.",
            "selection": "Greedily include witnessed paths in increasing number of forced tokens, then weighted "
                         "gap per feature norm, then archived view/ID. Use at most 12 proofs and 24 row IDs. "
                         "Use only corrected token and its source rival rows; no body parameter changes."}
    if LOCK.exists() and c.READ(LOCK) != plan:
        raise ValueError("The causal patch specification changed after freezing")
    if not LOCK.exists():
        write_json(LOCK, plan)
    return scope, plan


def preselect(plan, scope, head):
    receipts, candidates, offset = {}, [], 0
    device = head.device
    for domain, r in plan["histories"].items():
        piece = load_file(r["states"], str(device))
        visits = []
        offset = 0
        if len(piece["hidden"]) != len(piece["target"]) or len(piece["hidden"]) != len(piece["native"]):
            raise ValueError("Decision tape arity changed")
        for path in r["paths"]:
            stop = offset + path["length"]
            loc = slice(offset, stop)
            offset = stop
            visits.append((path, loc))
            if path["kind"] != "repaired":
                continue
            edits = path["interventions"]
            relative = []
            for row in edits:
                h = piece["hidden"][loc][row["position"]].double()
                rival = head[row["native"]].double() - head[row["target"]].double()
                relative.append(float((rival @ h).clamp_min(0) / h.norm().clamp_min(1e-12)))
            candidates.append((len(edits), max(relative), path["view"], path["id"], path))
        if offset != len(piece["hidden"]):
            raise ValueError("Trajectory spans omit decisions")
        receipts[domain] = (piece, visits)
    chosen, support = [], set()
    for *_, p in sorted(candidates, key=lambda v: v[:-1]):
        rows = {x[k] for x in p["interventions"] for k in ("native", "target")}
        if len(rows | support) <= scope["max_mutable_rows"] and len(chosen) < scope["max_proofs"]:
            chosen.append(p)
            support |= rows
    top = torch.tensor(sorted(support), dtype=torch.long, device=device)
    return receipts, chosen, top


def assemble(receipts, chosen):
    selected = {(p["view"], p["id"]) for p in chosen}
    lists = {k: [] for k in ("hidden", "target", "native", "pivot", "closure")}
    proof_count = 0
    for domain in ("code", "math"):
        tape, records = receipts[domain]
        ordered = sorted(records, key=lambda item: item[0]["kind"] == "native")
        for p, loc in ordered:
            is_proof = p["kind"] == "repaired"
            if is_proof and (p["view"], p["id"]) not in selected:
                continue
            desired, original = tape["target"][loc], tape["native"][loc]
            edits = desired != original
            if bool(edits.any()) != is_proof:
                raise ValueError("An unproved history would change a required native decision")
            offset = torch.arange(len(desired), device=desired.device)
            lists["closure"].append(offset == len(desired)-1)
            lists["pivot"].append(edits)
            lists["hidden"].append(tape["hidden"][loc])
            lists["target"].append(desired)
            lists["native"].append(original)
            if is_proof:
                proof_count += len(desired)
    result = {k: torch.cat(v) for k, v in lists.items()}
    if result["pivot"][proof_count:].any():
        raise ValueError("Only the initial causally verified trajectories may require changed choices")
    return result, proof_count


def verify_code(model, tokenizer, scope, history):
    settings = scope["code"]
    rows = c.READ(scope["code_rows"])
    original = c.READ(history["source_replay"])
    success, new = {}, set()
    seen = []
    with decoder_layer_rope(), model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
        dec = c.trace.NativeTrajectoryCapture(model, settings["batch"], settings["shape"],
                                            torch.empty(0, device=model.device, dtype=torch.long), seen)
        for group in scope["views"]["code"]:
            before = {p["id"] for p in original[group] if p["strict"]}
            after = set()
            for offset in range(0, len(rows[group]), settings["batch"]):
                block = rows[group][offset:offset+settings["batch"]]
                results = c.rollout(dec, block, settings)
                after.update(p["id"] for p in (c.code.stable_score(tokenizer, row, ans, 3)
                             for row, ans in zip(block, results, strict=True)) if p["strict"])
            new |= after - before
            success[group] = {"before": len(before), "after": len(after),
                              "gains": len(after-before), "losses": len(before-after)}
    return success, new


@torch.inference_mode()
def fit(scope, plan, gpu):
    if FIT.exists():
        saved = c.READ(FIT)
        verify(LOCK, saved["protocol_sha256"])
        return saved
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    model, tokenizer = c.load_source(scope, device)
    head = model.lm_head.weight
    tapes, chosen, support = preselect(plan, scope, head)
    record = {"protocol_sha256": sha(LOCK), "proofs": len(chosen), "unique_proof_ids": len({p["id"] for p in chosen}),
              "mutable_rows": support.cpu().tolist(), "admitted": False}
    if record["unique_proof_ids"] < scope["min_distinct_rescues"]:
        write_json(FIT, record | {"result": "insufficient execution-verified causal rescues"})
        return record
    a, proof_count = assemble(tapes, chosen)
    del tapes
    reference, ids = old.SOLVER.full_competition(a["hidden"], head, support)
    predicted = old.SOLVER.winner_positions(reference, ids)
    same = predicted == a["native"]
    mismatch = int((~same).sum())
    record |= {"decision_count": len(same), "bf16_reference_mismatches": mismatch}
    if (not same[:proof_count].all() or not same[a["closure"]].all()
            or mismatch > plan["max_readout_numeric_mismatch"] * len(same)):
        write_json(FIT, record | {"result": "native compact scores did not replay on protected decisions"})
        return record
    base = head[support].clone()
    settings = plan | {"body_margin": scope["min_edit_margin"], "near_math_margin": scope["near_margin_limit"],
                       "retained_margin_fraction": scope["retain_near_margin"],
                       "maximum_total_relative_norm": plan["max_relative_bf16_step"],
                       "maximum_correction_relative_norm": plan["max_relative_bf16_step"]}
    empty_basis = torch.empty((head.shape[1], 0), dtype=torch.float64, device=device)
    candidate, rounds, guard_count = old.fit_rows(settings, old.ROLES[0], a["hidden"][same], support, base, base,
                                                 empty_basis, head, reference[same], ids[same], a["target"][same],
                                                 a["pivot"][:proof_count])
    record |= {"rounds": rounds, "protected_nonproof_decisions": int(same[proof_count:].sum()),
               "near_margin_constraints": guard_count, "interventions": int(a["pivot"].sum())}
    if candidate is not None:
        head[support] = candidate
        checks, recovered = verify_code(model, tokenizer, scope, plan["histories"]["code"])
        witnessed = {p["id"] for p in chosen}
        admitted = (len(recovered & witnessed) >= scope["min_distinct_rescues"]
                    and not any(x["losses"] for x in checks.values()))
        w = WORK / "weights.safetensors"
        save_file({"rows": support.cpu(), "weights": candidate.cpu()}, str(w), metadata={"protocol_sha256": sha(LOCK)})
        record |= {"admitted": admitted, "old_code": checks, "recovered_distinct_witness_ids": len(recovered & witnessed),
                   "weights": str(w), "weights_sha256": sha(w)}
    else:
        record["result"] = "bounded BF16 active-margin solve did not reach feasibility"
    write_json(FIT, record)
    print(FIT, record["admitted"], record.get("old_code"), flush=True)
    return record


def export(scope):
    proven = c.READ(FIT)
    verify(LOCK, proven["protocol_sha256"])
    if not proven["admitted"]:
        print("No candidate passed the development admission gate", flush=True)
        return
    verify(proven["weights"], proven["weights_sha256"])
    values = load_file(proven["weights"])
    parent = Path(scope["source"]["path"])
    name, = scope["source"]["shards"]
    origin = parent / name
    verify(origin, scope["source"]["shards"][name])
    target = WORK / ROLE
    target.mkdir(exist_ok=True, mode=0o700)
    for p in parent.iterdir():
        if p.is_file() and p.name != name:
            shutil.copyfile(p, target / p.name)
    materialized = target / name
    shutil.copyfile(origin, materialized)
    start, end, shape, _ = overlay.head_extent(origin)
    row_bytes = shape[1] * 2
    intervals = []
    with materialized.open("r+b") as out:
        for row, array in zip(values["rows"].tolist(), values["weights"], strict=True):
            body = array.view(torch.uint8).numpy().tobytes()
            lo = start + row * row_bytes
            if len(body) != row_bytes or not start <= lo < end:
                raise ValueError("A proposed row falls outside the original complete BF16 output head")
            out.seek(lo)
            out.write(body)
            intervals.append((lo, lo + row_bytes, hashlib.sha256(body).hexdigest()))
    at = 0
    with materialized.open("rb") as new:
        for lo, hi, digest in intervals:
            overlay.verify_heads(origin, at, materialized, at, lo-at)
            new.seek(lo)
            if hashlib.sha256(new.read(hi-lo)).hexdigest() != digest:
                raise ValueError("A changed head row did not round-trip")
            at = hi
    overlay.verify_heads(origin, at, materialized, at, origin.stat().st_size-at)
    check = load_variable(target, "cpu")
    size = sum(p.numel() for p in check.parameters())
    if size != scope["source"]["parameters"] or check.lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("Physical cold load changed the action budget or precision")
    exported = native.model_record({"path": target, "parameters": size, "shards": {name: sha(materialized)}})
    write_json(RECEIPT, {"protocol_sha256": sha(LOCK), "construction_sha256": sha(FIT), "models": {ROLE: exported},
                         "unchanged_bytes": origin.stat().st_size-len(intervals)*row_bytes, "body_bitwise_equal": True})
    print(RECEIPT, sha(RECEIPT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "export"))
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    scope, plan = freeze()
    if args.stage == "fit":
        lease = native.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as card:
            fcntl.flock(card, fcntl.LOCK_EX)
            fit(scope, plan, args.gpu)
    else:
        export(scope)

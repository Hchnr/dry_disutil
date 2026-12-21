"""Project two edited readout rows off the seen GSM8K regression states."""

import argparse
import fcntl
from itertools import product
from pathlib import Path
from time import perf_counter

import pynvml
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import audit_olmo31_static_body_math_rows as reversion
from scripts import export_olmo31_sparse_body_transport as physical
from scripts import fit_olmo31_sparse_body_transport as fit
from scripts.ifeval_run import sha, verify, write_json

parent = fit.parent
public = reversion.public
READ = fit.parent.READ
REPORT, WORK = fit.REPORT / "math_guard", fit.WORK / "math_guard"
LOCK, OUT = REPORT / "protocol.json", REPORT / "outcome.json"
RECEIPT, BUNDLE = REPORT / "physical.json", WORK / "guard_rows.safetensors"
CASES = {
    "math_canonical": {"id": "gsm8k-509", "position": 856, "base": 1053, "edited": 369},
    "math_reordered": {"id": "gsm8k-509", "position": 412, "base": 2533, "edited": 422},
}
MARGINS = (0.0, 0.5, 1.0, 2.0)


def freeze():
    base, public_plan, archive = public.freeze()
    source, sparse = READ(fit.LOCK), READ(fit.RESULT)
    verify(fit.LOCK, sparse["protocol_sha256"])
    if not sparse["admitted"] or len(sparse["geometry"]["rows"]) != 25:
        raise ValueError("The original 25-row sparse candidate must have passed development admission")
    physical_receipt = READ(physical.RECEIPT)
    verify(fit.RESULT, physical_receipt["construction_sha256"])
    verify(sparse["tensor_bundle"], sparse["tensor_bundle_sha256"])
    rollback, rollback_scores = READ(reversion.LOCK), READ(reversion.OUT)
    verify(reversion.LOCK, rollback_scores["protocol_sha256"])
    verify(rollback_scores["raw"], rollback_scores["sha256"])
    old_wrong = READ(public.REPORT / "math.json")
    verify(public.LOCK, old_wrong["protocol_sha256"])
    verify(old_wrong["raw"], old_wrong["sha256"])
    prior_math = READ(old_wrong["raw"])
    cases = {}
    for group, spec in CASES.items():
        items, shape, kind, anchors, criterion = public.cases(public_plan, archive, "math")[group]
        requested, = (q for q in items if q["id"] == spec["id"])
        before = anchors[spec["id"]]
        after, = (q for q in prior_math[group] if q["id"] == spec["id"])
        trace = rollback["observed"][f"{group}/{spec['id']}"]
        expected = {key: spec[key] for key in ("position", "base", "edited")} | {"editable": [spec["edited"]]}
        score = rollback_scores["results"][str(spec["edited"])][group][spec["id"]]
        k = spec["position"]
        if (criterion != "strict" or not before["strict"] or after["strict"] or not score["strict"]
                or score["length"] != len(before["tokens"]) or score["finish"] != "eos"
                or trace != expected
                or before["tokens"][:k] != after["tokens"][:k]
                or (before["tokens"][k], after["tokens"][k]) != (spec["base"], spec["edited"])):
            raise ValueError("The seen native and edited first divergence no longer matches its rollback receipt")
        cases[group] = spec | {"prompt": requested, "shape": shape, "judge": kind,
                               "history": before["tokens"][:k], "old_length": len(before["tokens"])}
    portable = fit.study.transplant.REPORT / "portable_forward.json"
    files = (Path(__file__), Path(parent.__file__), Path(fit.__file__), Path(physical.__file__),
             fit.LOCK, fit.RESULT, fit.WEIGHTS, physical.RECEIPT, portable, parent.LOCK, parent.opening.LOCK,
             parent.donor.LOCK, parent.phase.LOCK, parent.phase.ROWS, public.LOCK, public.REPORT / "math.json",
             Path(old_wrong["raw"]), reversion.LOCK, reversion.OUT, Path(rollback_scores["raw"]),
             Path(public_plan["math_cases"]), Path("src/drydistill/olmo_fixed_shape_decode.py"))
    plan = {"pins": {str(f): sha(f) for f in files}, "source": source["source"], "anchors": cases,
            "support": sparse["geometry"]["rows"], "margins_ulp": list(MARGINS),
            "bounds": {k: source[k] for k in ("relative_dose_limit", "broad_rms_limit")},
            "scope": "Seen GSM8K-509 under its two registered prompts. Use only the two implicated rows. "
                     "Orthogonally remove the B8 BF16 logit excess using the minimum Euclidean change "
                     "in the nullspace of both code-fit histories, hard code guards and original early math "
                     "guards. Try zero ULP first. If its anchor decisions do not return, use the smallest "
                     "registered combined margin at most two BF16 ULP per anchor. Select once using decisions "
                     "and protection, then free-run both seen prompts. No free generation guides the margin."}
    if LOCK.exists():
        if READ(LOCK) != plan:
            raise ValueError("The frozen candidate rule or its source evidence changed")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return base, plan


def code_states(model, base):
    _, source, decision, archived, priors = parent.freeze()
    views = READ(parent.phase.ROWS)
    items, pairs, hard, _ = parent.corpora(views, archived, decision, source["body_positions"])
    records = parent.trace_cases(model, base["shape"]["fresh"], base["batch"], items)
    if any(records[b][1] != token for _, b, token in pairs):
        raise ValueError("Original code-fit situations did not replay their frozen donor action")
    left = torch.stack([records[a][0] for a, _, _ in pairs])
    right = torch.stack([records[b][0] for _, b, _ in pairs])
    wanted = [token for _, _, token in pairs]
    first = priors["math"]
    depth = source["math_positions"]
    width = (max(len(q["input_ids"]) for q in first) + 63) // 64 * 64
    math = [{"key": q["id"], "ids": q["input_ids"], "forced": None, "record": set(range(depth))} for q in first]
    native = parent.trace_cases(model, {"prompt_width": width, "context": (width + depth + 127) // 128 * 128},
                                base["batch"], math)
    hard = torch.stack([records[k][0] for k in hard] + [a for a, _ in native.values()])
    broad = parent.opening.guard_text(model, priors["broad_guards"])[::4].contiguous()
    return torch.cat((left, right, hard)), len(pairs), wanted, broad


def solve(basis, anchors):
    anchor = anchors.double()
    directions = anchor - (anchor @ basis) @ basis.T
    denom = (directions * anchor).sum(dim=1)
    if not torch.isfinite(denom).all() or (denom <= anchor.square().sum(dim=1) * 1e-8).any():
        raise ValueError("A math state has no reliable direction in the protection nullspace")
    # Each direction is normalized so a unit coefficient changes its anchor logit by one.
    return directions / denom[:, None], denom / anchor.square().sum(dim=1)


def logits(hidden, head):
    return parent.sample_logits(hidden, head)


@torch.inference_mode()
def run(base, plan):
    if OUT.exists():
        decision = READ(OUT)
        verify(LOCK, decision["protocol_sha256"])
        return decision
    device = torch.device("cuda:3")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(3)
    if pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
        raise RuntimeError("GPU3 must be empty before creating the frozen B8 replay context")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.empty(1, device=device)
    owner = tuple(q.pid for q in pynvml.nvmlDeviceGetComputeRunningProcesses(handle))

    def exclusive():
        if len(owner) != 1 or tuple(q.pid for q in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)) != owner:
            raise RuntimeError("GPU3 is no longer exclusively owned by the repair")

    try:
        exclusive()
        start = perf_counter()
        model, tok = fit.study.load(base, plan["source"], device)
        head = model.lm_head.weight
        protected, fit_count, desired, broad = code_states(model, base)
        wanted = torch.tensor(desired, device=device)
        rows, anchor_scores = [], []
        for name, rec in plan["anchors"].items():
            item = {"key": name, "ids": rec["prompt"]["input_ids"], "forced": rec["history"],
                    "record": {rec["position"]}}
            if tok.encode(rec["prompt"]["prompt"], add_special_tokens=False).ids != item["ids"]:
                raise ValueError("The unchanged tokenizer did not reproduce the public prompt")
            state, top = parent.trace_cases(model, rec["shape"], base["batch"], [item])[(name, rec["position"])]
            if top != rec["base"]:
                raise ValueError("Frozen B8 replay did not reproduce the anchor winner")
            rows.append(state)
            anchor_scores.append(top)
        math = torch.stack(rows)
        ids = torch.tensor(plan["support"], device=device)
        edits = torch.tensor([rec["edited"] for rec in plan["anchors"].values()], device=device)
        edit_offsets = [plan["support"].index(int(i)) for i in edits]
        count = torch.arange(len(edits), device=device)
        anchor_winners = torch.tensor(anchor_scores, device=device)
        source_rows = head[ids].clone()
        source_math = logits(math, head)
        if not source_math.argmax(-1).equal(anchor_winners):
            raise ValueError("Independent B8 head readout did not reproduce original replay winners")
        source_broad = logits(broad, head)
        head_norm = sum(float(t.float().square().sum()) for t in head.split(2048)) ** 0.5
        construction = READ(fit.RESULT)
        with safe_open(fit.WEIGHTS, framework="pt", device="cpu") as tensor:
            if tensor.get_tensor("row_ids").tolist() != plan["support"]:
                raise ValueError("Sparse weights changed their registered support")
            adapted = tensor.get_tensor("forward").to(device)
        head[ids] = adapted
        original_math = logits(math, head)
        if not original_math.argmax(-1).equal(edits):
            raise ValueError("Frozen B8 replay did not reproduce the admitted sparse candidate's first divergence")
        original_protected = logits(protected, head)
        protected_winners = original_protected.argmax(-1)
        protected_rows = original_protected[:, edits].clone()
        del original_protected
        fit_agreement = int((protected_winners[:fit_count] == wanted).sum())
        fit_receipt = next(t for t in construction["attempts"] if t["scale"] == construction["scale"])
        if fit_agreement != fit_receipt["fit_agreement"]:
            raise ValueError("The source code fit decisions did not reproduce the original sparse candidate")
        basis = parent.metric_basis(protected)
        directions, relative = solve(basis, math)
        excess = original_math[count, edits] - source_math[count, edits]
        if (excess <= 0).any():
            raise ValueError("The registered regressions are not positive displacements in editable rows")
        level = source_math[count, edits].bfloat16()
        ulp = level.float() - torch.nextafter(level, torch.full_like(level, -torch.inf)).float()
        if not torch.isfinite(ulp).all() or (ulp <= 0).any():
            raise ValueError("No finite BF16 ULP is available at a public anchor")
        tries, selected = [], None
        before = {"original_winners": anchor_winners.tolist(), "sparse_winners": edits.tolist(),
                  "source_edited_row_logits": source_math[count, edits].tolist(),
                  "sparse_edited_row_logits": original_math[count, edits].tolist(),
                  "desired_logits": source_math[count, anchor_winners].tolist(),
                  "positive_bf16_excess": excess.tolist(), "bf16_ulp": ulp.tolist(),
                  "guard_rank": basis.shape[1], "protected_states": len(protected), "fit_pairs": fit_count,
                  "old_sparse_fit_agreement": fit_agreement, "broad_positions": len(broad),
                  "anchor_residual_energy_fraction": relative.tolist()}
        print("native B8 anchors reproduced", before, flush=True)
        # A tie in the continuous correction is resolved by the smaller maximum margin.
        order = sorted(product(MARGINS, repeat=len(edits)), key=lambda v: (sum(v), max(v), v))
        for margin in order:
            correction = (excess.double() + ulp.double() * torch.tensor(margin, device=device))[:, None] * directions
            updated = adapted.clone()
            updated[edit_offsets] = (adapted[edit_offsets].double() - correction).bfloat16()
            head[ids] = updated
            test = logits(math, head)
            item = {"margin_ulp": list(margin), "winners": test.argmax(-1).tolist(),
                    "edited_logits": test[count, edits].tolist(), "desired_logits": test[count, anchor_winners].tolist()}
            tries.append(item)
            if not test.argmax(-1).equal(anchor_winners):
                continue
            current = logits(protected, head)
            winners = current.argmax(-1)
            changed = int((winners != protected_winners).sum())
            broad_now = logits(broad, head)
            broad_delta = float((broad_now-source_broad).norm()/source_broad.norm())
            dose = float((updated.float()-source_rows.float()).square().sum().sqrt())/head_norm
            item |= {"protected_top1_changes": changed,
                     "protected_bf16_logit_changes_at_two_rows": int((current[:, edits] != protected_rows).sum()),
                     "protected_max_bf16_logit_delta": float((current[:, edits] - protected_rows).abs().max()),
                     "protected_max_continuous_logit_delta": float((protected.double() @ correction.T).abs().max()),
                     "fit_agreement": int((winners[:fit_count] == wanted).sum()),
                     "broad_rel_logits_rms": broad_delta, "relative_frobenius_dose": dose,
                     "repair_l2_rows": (updated[edit_offsets].float() - adapted[edit_offsets].float()).norm(dim=-1).tolist()}
            if (changed == 0 and broad_delta <= plan["bounds"]["broad_rms_limit"]
                    and dose <= plan["bounds"]["relative_dose_limit"]):
                selected = updated, item
                break
        result = {"protocol_sha256": sha(LOCK), "anchor_evidence": before, "attempts": tries, "admitted": False}
        if selected is not None:
            updated, item = selected
            result["selected"] = item
            exclusive()
            observed, timings, outcomes = {}, {}, {}
            for name, rec in plan["anchors"].items():
                t0 = perf_counter()
                p = base | {"shape": {rec["judge"]: rec["shape"]}}
                values = public.public_math.evaluation.native.packet(model, tok, [rec["prompt"]], p, rec["judge"])
                observed[name], = values
                timings[name] = perf_counter() - t0
                q = observed[name]
                outcomes[name] = {"strict": q["strict"], "finish": q["finish"], "length": len(q["tokens"]),
                                  "common_before_repaired_branch": q["tokens"][:rec["position"]] == rec["history"],
                                  "step_choice": (q["tokens"][rec["position"]]
                                                  if len(q["tokens"]) > rec["position"] else None)}
                print(name, outcomes[name], flush=True)
            raw = WORK / "math_replay.json"
            fit.parent.SAVE(raw, observed)
            result |= {"seen_math": outcomes, "raw": str(raw), "sha256": sha(raw), "free_rollout_seconds": timings}
            if all(row["strict"] for row in outcomes.values()):
                untouched = [i for i in range(len(ids)) if i not in edit_offsets]
                if not updated[untouched].view(torch.int16).equal(adapted[untouched].view(torch.int16)):
                    raise ValueError("Unregistered repair rows changed in the original sparse payload")
                stage = WORK / ".guard_rows.pending"
                save_file({"row_ids": ids.cpu(), "guard": updated.cpu()}, str(stage),
                          metadata={"protocol_sha256": sha(LOCK)})
                stage.replace(BUNDLE)
                result |= {"admitted": True, "tensor_bundle": str(BUNDLE), "tensor_bundle_sha256": sha(BUNDLE)}
        result["elapsed_seconds"] = perf_counter() - start
        write_json(OUT, result)
        return result
    finally:
        pynvml.nvmlShutdown()


def export(plan, decision):
    if not decision["admitted"]:
        return None
    verify(LOCK, decision["protocol_sha256"])
    verify(BUNDLE, decision["tensor_bundle_sha256"])
    originals = READ(fit.study.transplant.REPORT / "portable_forward.json")
    with safe_open(BUNDLE, framework="pt", device="cpu") as final:
        if final.metadata().get("protocol_sha256") != sha(LOCK):
            raise ValueError("The admitted repaired sparse bundle is not the frozen candidate")
        token_ids = final.get_tensor("row_ids")
        if token_ids.tolist() != plan["support"]:
            raise ValueError("The repaired candidate changed the source sparse support")
        standalone = physical.publish_sparse(Path(plan["source"]["path"]), WORK / "standalone",
                                             originals["shards_and_sidecars"], token_ids, final.get_tensor("guard"),
                                             physical.PARAMETERS)
    receipt = {"protocol_sha256": sha(LOCK), "outcome_sha256": sha(OUT),
               "tensor_bundle_sha256": sha(BUNDLE), "models": {"guard": standalone},
               "scope": "Repair using the same two seen public math histories. No independent confirmation."}
    if RECEIPT.exists():
        if READ(RECEIPT) != receipt:
            raise ValueError("The existing physical math guard receipt differs")
    else:
        write_json(RECEIPT, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Freeze the candidate before any GPU use")
    args = parser.parse_args()
    base, plan = freeze()
    if args.freeze:
        print(LOCK, sha(LOCK), flush=True)
    else:
        lease_path = fit.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / "cuda3.lease"
        with lease_path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = run(base, plan)
        print(RECEIPT if export(plan, result) else OUT, flush=True)

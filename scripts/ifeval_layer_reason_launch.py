"""Edit only ten readout rows to restore an independently observed reasoning onset."""

import argparse
from pathlib import Path

from drydistill.fusion_export import Weights, _serialize, finalize
from scripts import ifeval_layer_branch_graft as branch
from scripts.ifeval_format_calibration import anchored_ridge, audit_overlap
from scripts.ifeval_layer_graft import ARTIFACTS as GRAFT_ARTIFACTS
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_reason_launch"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FIT = REPORTS / f"{STEM}_fit.json"
DECISION = REPORTS / f"{STEM}_decision.json"
PREFILL = REPORTS / "graft_math_prefill"
ROOT = Path("results/ifeval_fusion/layer_reason_launch")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_reason_launch")
CAPTURE = ROOT / "launch_states.pt"
RECEIPT = REPORTS / f"{STEM}_capture.json"
HEAD = "lm_head.weight"


def frozen_prior(settings):
    verify(branch.PLAN, settings["branch_plan_sha256"])
    plan = read_json(branch.PLAN)
    branch.verify_lock(plan)
    verify(PREFILL / "protocols.json", settings["prefill_protocol_sha256"])
    verify(PREFILL / "scores.csv", settings["prefill_scores_sha256"])
    experiment = read_json(PREFILL / "protocols.json")
    reason = experiment["diagnostic32"]["protocol"]["pretokenized_prefill_ids"]["reason"]
    if (
        len(reason) != 10
        or len(set(reason)) != 10
        or reason != experiment["gsm8k128"]["protocol"]["pretokenized_prefill_ids"]["reason"]
    ):
        raise ValueError("the reasoning prefix differs from the frozen causal comparison")
    return {
        **plan,
        "candidates": [settings["candidate"]],
        "diagnostic_control": "code-if-graft-attention",
    }, reason


def verify_lock(settings):
    plan, reason = frozen_prior(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    if reason != lock["reason_token_ids"]:
        raise ValueError("calibration lock changed the causal prefix")
    return plan, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan, reason = frozen_prior(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for ref in (plan["diagnostic_control"], plan["whole_layer_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / ref, branch.ROOT / path / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(settings)
        return
    direct = read_json(DIRECT_CONFIG)
    samples = settings["samples"]
    audit_rows = [{"format": row["text"], "plain": row["text"], "response": ""} for row in samples]
    overlap = audit_overlap(audit_rows, direct)
    vocab_path = Path(direct["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab_path, direct["tokenizer"]["sha256"])
    tokenize = Tokenizer.from_file(str(vocab_path))
    instruction = [
        {"key": row["id"], "prompt": row["text"]} for row in samples if row["mode"] == "instruction"
    ]
    _, chat = branch.pinned_runner().prompts(instruction, direct["tokenizer"], direct["generation"])
    instruction_ids = {row["key"]: ids for row, ids, _ in chat}
    tail = settings["guard_tail_tokens"]
    post = tokenize.encode(settings["post_launch_guard"], add_special_tokens=False).ids
    sequences = []
    for row in samples:
        prefix = (
            instruction_ids[row["id"]]
            if row["mode"] == "instruction"
            else tokenize.encode(row["text"], add_special_tokens=False).ids
        )
        if row["mode"] == "math":
            ids = prefix + reason + post
            active = list(range(len(prefix) - 1, len(prefix) + len(reason) - 1))
            stop = len(prefix) + len(reason) - 1
            guard = list(range(stop, min(stop + tail, len(ids))))
        else:
            ids, active = prefix, []
            guard = list(range(max(0, len(ids) - tail), len(ids)))
        sequences.append(
            {
                "id": row["id"],
                "split": row["split"],
                "mode": row["mode"],
                "ids": ids,
                "active": active,
                "guard": guard,
            }
        )
    count = sum(len(row["ids"]) for row in sequences)
    if not count <= settings["calibration_tokens_max"]:
        raise ValueError(f"reasoning launch calibration exceeds its frozen input budget: {count}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "reason_token_ids": reason,
            "sequences": sequences,
            "calibration_input_tokens": count,
            "overlap": overlap,
        },
    )
    print("frozen synthetic calibration", count, "input tokens", flush=True)


def capture(settings, device):
    import torch
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_rope import olmo_layer_rope

    plan, lock = verify_lock(settings)
    if RECEIPT.exists():
        verify(CAPTURE, read_json(RECEIPT)["capture_sha256"])
        return
    model = AutoModelForCausalLM.from_pretrained(
        GRAFT_ARTIFACTS / plan["whole_layer_reference"],
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    rows = torch.tensor(lock["reason_token_ids"], device=device)
    reservation = ROOT / "launch_capture.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(
        reservation, {"lock_sha256": sha(LOCK), "reserved_input_tokens": lock["calibration_input_tokens"]}
    )
    records, count = [], 0
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["sequences"]:
            ids = torch.tensor([row["ids"]], device=device)
            hidden = model.model(ids, use_cache=False).last_hidden_state[0]
            for kind in ("active", "guard"):
                if not row[kind]:
                    continue
                states = hidden[row[kind]]
                logits = model.lm_head(states).float()
                selected = logits[:, rows].clone()
                logits[:, rows] = -torch.inf
                outside, outside_ids = logits.max(dim=-1)
                records.append(
                    {
                        "id": row["id"],
                        "split": row["split"],
                        "mode": row["mode"],
                        "kind": kind,
                        "states": states.cpu(),
                        "old_selected_logits": selected.cpu(),
                        "best_outside": outside.cpu(),
                        "best_outside_ids": outside_ids.cpu(),
                    }
                )
            count += ids.numel()
    if count != lock["calibration_input_tokens"]:
        raise ValueError("actual model forward budget differs from the sealed token count")
    temporary = CAPTURE.with_suffix(".pending")
    torch.save(records, temporary)
    temporary.replace(CAPTURE)
    write_json(
        RECEIPT,
        {
            "lock_sha256": sha(LOCK),
            "capture_sha256": sha(CAPTURE),
            "actual_input_tokens": count,
            "forward_calls": len(lock["sequences"]),
        },
    )
    print("captured", count, "input tokens", flush=True)


def margin_targets(old, outsiders, margin):
    import torch

    diagonal = torch.arange(len(old))
    others = old.clone()
    others[diagonal, diagonal] = -torch.inf
    requested = (torch.maximum(others.amax(dim=1), outsiders) + margin - old.diagonal()).clamp_min(0)
    return torch.diag(requested).double()


def replay(records, rows, proposed, actual):
    import torch

    new_rows = rows + actual
    output = []
    for record in records:
        states = record["states"]
        changed = torch.nn.functional.linear(states, new_rows.bfloat16()).float()
        old = record["old_selected_logits"]
        outside = record["best_outside"]
        old_best, old_ids = old.max(dim=1)
        new_best, new_ids = changed.max(dim=1)
        old_ids = torch.where(old_best > outside, old_ids, torch.full_like(old_ids, -1))
        new_ids = torch.where(new_best > outside, new_ids, torch.full_like(new_ids, -1))
        observed = (changed - old).double()
        fp = states.double() @ proposed.T
        rec = {key: record[key] for key in ("id", "split", "mode", "kind")}
        rec |= {
            "states": len(states),
            "changed_top1": int((old_ids != new_ids).sum()),
            "fp_update_logit_rms": float(fp.square().mean().sqrt()),
            "actual_bf16_logit_rms": float(observed.square().mean().sqrt()),
        }
        if record["kind"] == "active":
            labels = torch.arange(len(states))
            rec["target_top1_before"] = int((old_ids == labels).sum())
            rec["target_top1_after"] = int((new_ids == labels).sum())
            rec["greedy_exact_phased_prefix_after"] = bool((new_ids == labels).all())
        output.append(rec)
    return output


def export(settings):
    import torch

    plan, lock = verify_lock(settings)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    if receipt["actual_input_tokens"] != lock["calibration_input_tokens"]:
        raise ValueError("unexpected prefilling token count")
    samples = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    actives = [row for row in samples if row["split"] == "fit" and row["kind"] == "active"]
    guards = [row["states"].double() for row in samples if row["split"] == "fit" and row["kind"] == "guard"]
    active = torch.cat([row["states"].double() for row in actives])
    requests = torch.cat(
        [
            margin_targets(row["old_selected_logits"], row["best_outside"], settings["target_logit_margin"])
            for row in actives
        ]
    )
    proposed, rank, ridge = anchored_ridge(
        active,
        torch.cat(guards),
        requests,
        settings["relative_ridge"],
        settings["guard_relative_cutoff"],
    )
    source = Weights(GRAFT_ARTIFACTS / plan["whole_layer_reference"])
    head = source.tensor(HEAD, "cpu")
    token_ids = torch.tensor(lock["reason_token_ids"])
    rows = head[token_ids].double()
    limits = rows.norm(dim=1) * settings["max_relative_l2_change_per_row"]
    factor = (limits / proposed.norm(dim=1).clamp_min(1e-30)).clamp(max=1)
    proposed *= factor[:, None]
    stored = (rows + proposed).bfloat16()
    actual = stored.double() - rows
    stats = {
        "lock_sha256": sha(LOCK),
        "capture_sha256": sha(CAPTURE),
        "calibration_input_tokens": receipt["actual_input_tokens"],
        "candidate": settings["candidate"],
        "edited_token_ids": token_ids.tolist(),
        "guard_rank": rank,
        "fit_states": len(active),
        "guard_states": sum(len(row) for row in guards),
        "ridge": ridge,
        "relative_row_scales": factor.tolist(),
        "actual_bf16_squared_displacement": float(actual.square().sum()),
        "actual_changed_elements": int(actual.ne(0).sum()),
        "teacher_forced_replay": replay(samples, rows, proposed, actual),
    }
    if FIT.exists() and read_json(FIT) != stats:
        raise ValueError("recomputed launch repair differs from the sealed fit")
    write_json(FIT, stats)
    write_readout(
        source,
        head,
        token_ids,
        stored,
        settings["candidate"],
        receipt["actual_input_tokens"],
        experiment=(PLAN, FIT, ARTIFACTS),
    )


def write_readout(source, head, token_ids, stored, name, calibration_tokens, *, experiment):
    from safetensors import safe_open

    plan_path, fit_path, artifacts = experiment
    parent = read_json(source.path / "fusion.json")
    folder = artifacts / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fusion.json").exists():
        verify(fit_path, read_json(folder / "fusion.json")["branch_energy_sha256"])
        return
    remapped = head.clone()
    remapped[token_ids] = stored
    record = {
        "method": name,
        "sources": parent["sources"],
        "selection_rule_sha256": sha(plan_path),
        "branch_energy_sha256": sha(fit_path),
        "calibration_input_tokens": calibration_tokens,
        "edited_tensor": HEAD,
        "edited_token_ids": token_ids.tolist(),
        "shards": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    for shard in sorted(set(source.mapping.values())):
        with safe_open(source.path / shard, framework="pt", device="cpu") as store:
            keys = store.keys()
            if HEAD in keys:
                weights = {key: remapped if key == HEAD else store.get_tensor(key) for key in keys}
                _serialize(folder, shard, weights, record)
            else:
                target = folder / shard
                if not target.is_symlink():
                    target.symlink_to((source.path / shard).resolve())
                record["shards"][shard] = parent["shards"][shard]
                for key in keys:
                    tensor = store.get_tensor(key)
                    record["index"]["weight_map"][key] = shard
                    record["index"]["metadata"]["total_parameters"] += tensor.numel()
                    record["index"]["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
    del remapped
    finalize(name, source, folder, {"results": str(REPORTS)}, record)
    print("sealed", name, record["total_parameters"], flush=True)


def audit(settings):
    plan, lock = verify_lock(settings)
    source = Weights(GRAFT_ARTIFACTS / plan["whole_layer_reference"])
    audit_readout(
        source,
        ARTIFACTS / settings["candidate"],
        lock["reason_token_ids"],
        FIT,
        REPORTS / f"{STEM}_tensor_audit.json",
    )


def audit_readout(source, folder, token_ids, fit_path, audit_path):
    import torch
    from safetensors import safe_open

    manifest = read_json(folder / "fusion.json")
    verify(fit_path, manifest["branch_energy_sha256"])
    edited = sorted(token_ids)
    params, intact, count, energy = 0, 0, 0, 0.0
    for shard in sorted(set(source.mapping.values())):
        with (
            safe_open(folder / shard, framework="pt", device="cpu") as candidate,
            safe_open(source.path / shard, framework="pt", device="cpu") as anchor,
        ):
            keys = candidate.keys()
            if keys != anchor.keys():
                raise ValueError(f"unexpected checkpoint index change: {shard}")
            for key in keys:
                a, b = candidate.get_tensor(key), anchor.get_tensor(key)
                params += a.numel()
                if key != HEAD:
                    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        raise ValueError(f"non-readout tensor changed in launch repair: {key}")
                    intact += 1
                    continue
                starts = [0, *[row + 1 for row in edited]]
                stops = [*edited, a.shape[0]]
                for start, stop in zip(starts, stops, strict=True):
                    if not torch.equal(a[start:stop].view(torch.uint8), b[start:stop].view(torch.uint8)):
                        raise ValueError("a readout row outside the fixed prefix changed")
                diff = a[edited].double() - b[edited].double()
                count = int(diff.ne(0).any(dim=1).sum())
                energy = float(diff.square().sum())
    expected = read_json(fit_path)["actual_bf16_squared_displacement"]
    if params != manifest["total_parameters"] or abs(energy - expected) > max(1e-15, expected * 1e-9):
        raise ValueError("saved launch rows differ from the fit record")
    audit_result = {
        "parameters": params,
        "unchanged_non_readout_tensors": intact,
        "frozen_prefix_rows": edited,
        "readout_rows_actually_changed": count,
        "actual_bf16_squared_displacement": energy,
    }
    write_json(audit_path, audit_result)
    print(audit_result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "export", "audit", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument(
        "--cohort", choices=("diagnostic", "formal-generation", "holdout-ifeval"), default="diagnostic"
    )
    args = parser.parse_args()
    settings = read_json(PLAN)
    if args.action == "freeze":
        freeze(settings)
    elif args.action == "capture":
        capture(settings, args.device)
    elif args.action == "export":
        export(settings)
    elif args.action == "audit":
        audit(settings)
    else:
        plan, _ = verify_lock(settings)
        if args.action == "run":
            branch.run_verified(
                plan,
                settings["candidate"],
                args.device,
                args.cohort,
                experiment=(PLAN, FIT, ARTIFACTS, ROOT, DECISION),
            )
        else:
            from scripts.report_ifeval_layer_intermediate import report

            report(
                plan,
                settings["candidate"],
                plan["diagnostic_control"],
                (STEM, LOCK, FIT, DECISION, ROOT, ARTIFACTS),
                calibration_budget=settings["calibration_tokens_max"],
            )


if __name__ == "__main__":
    main()

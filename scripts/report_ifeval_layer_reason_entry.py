"""Diagnose the frozen launch candidate's first token on its held-out synthetic examples."""

import argparse

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_layer_reason_launch as launch
from scripts.ifeval_anchor_layer_rope import ref_model
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

ENTRY = REPORTS / "ifeval_layer_reason_launch_entry.json"


def summarize(logits, target, tokenizer):
    scores = logits.float()
    target_logit = float(scores[target])
    highest = int(scores.argmax())
    competing = scores.clone()
    competing[target] = -torch.inf
    rival = int(competing.argmax())
    return {
        "highest_id": highest,
        "highest_token": tokenizer.decode([highest], skip_special_tokens=False),
        "highest_other_id": rival,
        "highest_other_token": tokenizer.decode([rival], skip_special_tokens=False),
        "target_logit": target_logit,
        "highest_other_logit": float(scores[rival]),
        "target_margin": target_logit - float(scores[rival]),
    }


def probe_state_records(lock, records):
    by_name = {(row["id"], row["kind"]): row for row in records}
    for row in lock["sequences"]:
        if row["split"] != "probe":
            continue
        is_math = row["mode"] == "math"
        kind = "active" if is_math else "guard"
        states = by_name[row["id"], kind]["states"]
        if is_math:
            yield row, row["ids"][: row["active"][0] + 1], states[0]
        else:
            yield row, row["ids"], states[-1]


def stage_top1(records, new_rows):
    targets = torch.arange(len(new_rows), device=new_rows.device)
    outcomes = {}
    for split in ("fit", "probe"):
        active = [row for row in records if row["split"] == split and row["kind"] == "active"]
        before = torch.zeros_like(targets)
        after = torch.zeros_like(targets)
        for row in active:
            prior_scores, prior_ids = row["old_selected_logits"].to(new_rows.device).max(dim=1)
            scores, predictions = (
                torch.nn.functional.linear(row["states"].to(new_rows.device), new_rows).float().max(dim=1)
            )
            outside = row["best_outside"].to(new_rows.device)
            before += (prior_ids == targets) & (prior_scores > outside)
            after += (predictions == targets) & (scores > outside)
        outcomes[split] = {
            "prompts": len(active),
            "target_top1_before_by_stage": before.tolist(),
            "target_top1_after_by_stage": after.tolist(),
        }
    return outcomes


def guarded_geometry(records, cutoff):
    guards = torch.cat(
        [row["states"].double() for row in records if row["split"] == "fit" and row["kind"] == "guard"]
    )
    _, s, v = torch.linalg.svd(guards, full_matrices=False)
    basis = v[s > s.max() * cutoff]
    fit_starts = torch.stack(
        [row["states"][0].double() for row in records if row["split"] == "fit" and row["kind"] == "active"]
    )
    fit_ids = [row["id"] for row in records if row["split"] == "fit" and row["kind"] == "active"]
    residual = fit_starts - (fit_starts @ basis.T) @ basis
    return basis, torch.nn.functional.normalize(residual), fit_ids


def main(device):
    settings = launch.read_json(launch.PLAN)
    plan, lock = launch.verify_lock(settings)
    verify(launch.CAPTURE, launch.read_json(launch.RECEIPT)["capture_sha256"])
    records = torch.load(launch.CAPTURE, map_location="cpu", weights_only=True)
    graft = Weights(launch.GRAFT_ARTIFACTS / plan["whole_layer_reference"])
    repaired = Weights(launch.ARTIFACTS / settings["candidate"])
    verify(launch.FIT, launch.read_json(repaired.path / "fusion.json")["branch_energy_sha256"])
    code_path = ref_model(plan["anchor"])
    model = AutoModelForCausalLM.from_pretrained(
        code_path,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    tokenizer = Tokenizer.from_file(
        str(launch.read_json(DIRECT_CONFIG)["tokenizer"]["path"] + "/tokenizer.json")
    )
    active_ids = torch.tensor(lock["reason_token_ids"], device=device)
    target = lock["reason_token_ids"][0]
    code_head = model.lm_head.weight
    graft_head = graft.tensor(launch.HEAD, device)
    repair_rows = repaired.tensor(launch.HEAD, "cpu")[lock["reason_token_ids"]].to(device)
    basis, fit_residual, fit_ids = guarded_geometry(records, settings["guard_relative_cutoff"])
    outcomes, count = [], 0
    with torch.inference_mode(), olmo_layer_rope(model):
        for row, prefix, graft_hidden_cpu in probe_state_records(lock, records):
            ids = torch.tensor([prefix], device=device)
            code = model.model(ids, use_cache=False).last_hidden_state[0, -1]
            graft_hidden = graft_hidden_cpu.to(device)
            graft_logits = torch.nn.functional.linear(graft_hidden, graft_head)
            repair = graft_logits.clone()
            repair[active_ids] = torch.nn.functional.linear(graft_hidden, repair_rows)
            code_native = torch.nn.functional.linear(code, code_head)
            after_guard = graft_hidden_cpu.double()
            after_guard = after_guard - (after_guard @ basis.T) @ basis
            fit_cosines = fit_residual @ torch.nn.functional.normalize(after_guard, dim=0)
            outcomes.append(
                {
                    "id": row["id"],
                    "mode": row["mode"],
                    "input_tokens": ids.numel(),
                    "code_state_code_head": summarize(code_native, target, tokenizer),
                    "graft_state_graft_head": summarize(graft_logits, target, tokenizer),
                    "graft_state_repaired_head": summarize(repair, target, tokenizer),
                    "graft_state_code_head": summarize(
                        torch.nn.functional.linear(graft_hidden, code_head), target, tokenizer
                    ),
                    "code_state_graft_head": summarize(
                        torch.nn.functional.linear(code, graft_head), target, tokenizer
                    ),
                    "code_graft_state_cosine": float(
                        torch.nn.functional.cosine_similarity(code.float(), graft_hidden.float(), dim=0)
                    ),
                    "projected_graft_state_fraction": float(
                        after_guard.norm() / graft_hidden_cpu.double().norm()
                    ),
                    "max_similarity_to_fitted_math_state_after_guard": float(fit_cosines.max()),
                    "closest_fitted_math_prompt": fit_ids[int(fit_cosines.argmax())],
                }
            )
            count += ids.numel()
    observed_heads = {
        "code_manifest_sha256": sha(code_path / "source.json"),
        "graft_manifest_sha256": sha(graft.path / "fusion.json"),
        "launch_manifest_sha256": sha(repaired.path / "fusion.json"),
    }
    data = {
        "frozen_calibration_input_tokens": lock["calibration_input_tokens"],
        "additional_code_input_tokens_after_freeze": count,
        "additional_code_forward_calls": len(outcomes),
        "target_token_id": target,
        "target_token": tokenizer.decode([target], skip_special_tokens=False),
        "prefix_stage_top1": stage_top1(records, repair_rows),
        "synthetic_probes": outcomes,
        "manifests": observed_heads,
    }
    write_json(ENTRY, data)
    print("sealed diagnostic-only Code forward tokens", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    main(parser.parse_args().device)

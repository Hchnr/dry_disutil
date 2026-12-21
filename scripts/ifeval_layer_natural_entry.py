"""Test a two-row edit against the teacher's actual arithmetic entry margin."""

import argparse
import csv
import gc
import json
import re
from collections import Counter
from pathlib import Path

from drydistill.generation import prompt
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_reason_launch as launch
from scripts.ifeval_anchor_layer_rope import ref_model
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_natural_entry"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FEASIBILITY = REPORTS / f"{STEM}_feasibility.json"
FIT = REPORTS / f"{STEM}_fit.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_natural_entry")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_natural_entry")
CAPTURE = ROOT / "entry_states.pt"


def prior(settings):
    verify(launch.PLAN, settings["launch_plan_sha256"])
    plan, _ = launch.verify_lock(launch.read_json(launch.PLAN))
    verify(launch.DECISION, settings["launch_decision_sha256"])
    verify(REPORTS / "ifeval_layer_reason_launch_entry.json", settings["launch_entry_sha256"])
    return {**plan, "candidates": [settings["candidate"]]}


def verify_lock(settings):
    plan = prior(settings)
    lock = launch.read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify("configs/generation.json", lock["generation_config_sha256"])
    return plan, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan = prior(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for ref in (plan["diagnostic_control"], plan["whole_layer_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / ref, branch.ROOT / path / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(settings)
        return
    direct = launch.read_json(DIRECT_CONFIG)
    vocab_path = Path(direct["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab_path, direct["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab_path))
    generation = launch.read_json(Path("configs/generation.json"))
    token_ids = [
        tokenizer.encode(settings[key], add_special_tokens=False).ids
        for key in ("positive_entry_token", "answer_entry_token")
    ]
    if len({token[0] for token in token_ids if len(token) == 1}) != 2:
        raise ValueError("the two natural launch labels must map to distinct existing tokens")
    samples = settings["samples"]
    overlap = audit_overlap(
        [{"format": row["text"], "plain": row["text"], "response": ""} for row in samples], direct
    )
    query = [{"key": row["id"], "prompt": row["text"]} for row in samples if row["mode"] == "instruction"]
    _, chat = branch.pinned_runner().prompts(query, direct["tokenizer"], direct["generation"])
    chat_tokens = {row["key"]: ids for row, ids, _ in chat}
    after = tokenizer.encode(settings["math_guard_suffix"], add_special_tokens=False).ids
    tail = settings["guard_tail_tokens"]
    rows = []
    for sample in samples:
        mode = sample["mode"]
        if mode == "math":
            rendered, _ = prompt({"task": "gsm_diag", "question": sample["text"]}, generation)
            prefix = tokenizer.encode(rendered, add_special_tokens=False).ids
            ids = prefix + after
            onset = len(prefix) - 1
            later = range(len(prefix), min(len(prefix) + 4, len(ids)))
            ending = range(max(len(prefix), len(ids) - 4), len(ids))
            guarded = sorted(set(later) | set(ending))
        else:
            ids = (
                chat_tokens[sample["id"]]
                if mode == "instruction"
                else tokenizer.encode(sample["text"], add_special_tokens=False).ids
            )
            onset = None
            guarded = list(range(max(0, len(ids) - tail), len(ids)))
        rows.append(
            {
                "id": sample["id"],
                "split": sample["split"],
                "mode": mode,
                "ids": ids,
                "onset": onset,
                "guard": guarded,
            }
        )
    per_model = sum(len(row["ids"]) for row in rows)
    if 2 * per_model > settings["calibration_tokens_max"]:
        raise ValueError(f"two-teacher calibration exceeds the frozen budget: {2 * per_model}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "generation_config_sha256": sha(Path("configs/generation.json")),
            "entry_ids": [pair[0] for pair in token_ids],
            "calibration_inputs_per_model": per_model,
            "calibration_input_tokens": 2 * per_model,
            "overlap": overlap,
            "rows": rows,
        },
    )
    print("frozen combined model-input tokens", 2 * per_model, flush=True)


def capture(settings, device):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_rope import olmo_layer_rope

    plan, lock = verify_lock(settings)
    if FEASIBILITY.exists():
        verify(CAPTURE, launch.read_json(FEASIBILITY)["capture_sha256"])
        return
    config = launch.read_json(DIRECT_CONFIG)
    tokenizer = Tokenizer.from_file(str(Path(config["tokenizer"]["path"]) / "tokenizer.json"))
    entries = torch.tensor(lock["entry_ids"], device=device)
    sources = {
        "code": ref_model(plan["anchor"]),
        "graft": launch.GRAFT_ARTIFACTS / plan["whole_layer_reference"],
    }
    reservation = ROOT / "natural_entry_capture.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(reservation, {"lock_sha256": sha(LOCK), "input_ceiling": lock["calibration_input_tokens"]})
    states, tokens = {}, {}
    for name, path in sources.items():
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
            device_map={"": device},
        ).eval()
        records, seen = {}, 0
        with torch.inference_mode(), olmo_layer_rope(model):
            for row in lock["rows"]:
                ids = torch.tensor([row["ids"]], device=device)
                hidden = model.model(ids, use_cache=False).last_hidden_state[0]
                result = {"guard": hidden[row["guard"]].cpu()}
                if row["onset"] is not None:
                    active = hidden[row["onset"]]
                    scores = model.lm_head(active).float()
                    best = int(scores.argmax())
                    pair = scores[entries]
                    result |= {
                        "active": active.cpu(),
                        "highest_id": best,
                        "highest_token": tokenizer.decode([best], skip_special_tokens=False),
                        "okay_minus_answer_margin": float(pair[0] - pair[1]),
                    }
                records[row["id"]] = result
                seen += ids.numel()
        states[name], tokens[name] = records, seen
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if sum(tokens.values()) != lock["calibration_input_tokens"]:
        raise ValueError("actual capture token count differs from the pre-registered budget")
    floors = {"fit": settings["minimum_fit_split_count"], "probe": settings["minimum_probe_split_count"]}
    expected = {
        "fit": settings["expected_fit_math_prompts"],
        "probe": settings["expected_probe_math_prompts"],
    }
    math = {"fit": [], "probe": []}
    for row in lock["rows"]:
        if row["onset"] is None:
            continue
        outcomes = [states[name][row["id"]] for name in ("code", "graft")]
        detail = [
            {key: outcome[key] for key in ("highest_id", "highest_token", "okay_minus_answer_margin")}
            for outcome in outcomes
        ]
        split_observed = [outcome["highest_id"] for outcome in outcomes] == lock["entry_ids"]
        math[row["split"]].append(
            {"id": row["id"], "code": detail[0], "graft": detail[1], "split_observed": split_observed}
        )
    if {name: len(items) for name, items in math.items()} != expected:
        raise ValueError("synthetic probe counts differ from the lock")
    split_counts = {name: sum(row["split_observed"] for row in values) for name, values in math.items()}
    pass_gate = all(split_counts[name] >= count for name, count in floors.items())
    temp = CAPTURE.with_suffix(".pending")
    torch.save(states, temp)
    temp.replace(CAPTURE)
    evidence = {
        "lock_sha256": sha(LOCK),
        "capture_sha256": sha(CAPTURE),
        "actual_model_input_tokens": tokens,
        "same_prompt_code_okay_graft_answer_counts": split_counts,
        "required_counts": floors,
        "prompt_entry": math,
        "feasible_to_fit": pass_gate,
    }
    write_json(FEASIBILITY, evidence)
    print("sealed feasibility", pass_gate, split_counts, "actual model-input tokens", tokens, flush=True)


def verify_feasibility(settings):
    plan, lock = verify_lock(settings)
    data = launch.read_json(FEASIBILITY)
    verify(LOCK, data["lock_sha256"])
    verify(CAPTURE, data["capture_sha256"])
    floors = {"fit": settings["minimum_fit_split_count"], "probe": settings["minimum_probe_split_count"]}
    if (
        data["required_counts"] != floors
        or not data["feasible_to_fit"]
        or any(
            data["same_prompt_code_okay_graft_answer_counts"][side] < count for side, count in floors.items()
        )
    ):
        raise ValueError("synthetic math did not reproduce the precommitted natural-entry split")
    return plan, lock, data


def export(settings):
    import torch

    from drydistill.fusion_export import Weights

    plan, lock, feasibility = verify_feasibility(settings)
    data = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    active = [row for row in lock["rows"] if row["split"] == "fit" and row["mode"] == "math"]
    guard = [
        data[name][row["id"]]["guard"].double()
        for name in ("code", "graft")
        for row in lock["rows"]
        if row["split"] == "fit"
    ]
    states = torch.stack([data["graft"][row["id"]]["active"].double() for row in active])
    target = torch.tensor(
        [
            (
                data["code"][row["id"]]["okay_minus_answer_margin"]
                - data["graft"][row["id"]]["okay_minus_answer_margin"]
            )
            / 2
            for row in active
        ],
        dtype=torch.float64,
    )
    update, guard_rank, ridge = launch.anchored_ridge(
        states,
        torch.cat(guard),
        target[:, None],
        settings["relative_ridge"],
        settings["guard_relative_cutoff"],
    )
    source = Weights(launch.GRAFT_ARTIFACTS / plan["whole_layer_reference"])
    head = source.tensor(launch.HEAD, "cpu")
    named_rows = torch.tensor(lock["entry_ids"])
    proposed = torch.cat([update, -update], dim=0)
    original = head[named_rows].double()
    stored = (original + proposed).bfloat16()
    delta = stored.double() - original
    measured = []
    for row in lock["rows"]:
        example = data["graft"][row["id"]]
        guard_state = example["guard"].double()
        detail = {
            "id": row["id"],
            "split": row["split"],
            "mode": row["mode"],
            "guard_logit_rms_bf16": float((guard_state @ delta.T).square().mean().sqrt()),
        }
        if row["mode"] == "math":
            state = example["active"]
            logits = torch.nn.functional.linear(state, head).float()
            logits[named_rows] = torch.nn.functional.linear(state, stored).float()
            detail |= {
                "target_code_okay_minus_answer": data["code"][row["id"]]["okay_minus_answer_margin"],
                "original_graft_okay_minus_answer": example["okay_minus_answer_margin"],
                "updated_graft_okay_minus_answer": float(logits[named_rows[0]] - logits[named_rows[1]]),
                "updated_graft_top_id": int(logits.argmax()),
            }
        measured.append(detail)
    actual_tokens = sum(feasibility["actual_model_input_tokens"].values())
    if actual_tokens != lock["calibration_input_tokens"]:
        raise ValueError("capture input token count changed")
    stats = {
        "lock_sha256": sha(LOCK),
        "feasibility_sha256": sha(FEASIBILITY),
        "calibration_input_tokens": actual_tokens,
        "edited_ids": named_rows.tolist(),
        "guard_rank": guard_rank,
        "ridge": ridge,
        "actual_bf16_squared_displacement": float(delta.square().sum()),
        "per_row_relative_l2_displacement": (delta.norm(dim=1) / original.norm(dim=1)).tolist(),
        "guard_states": sum(len(row) for row in guard),
        "synthetic_margin_replay": measured,
    }
    if FIT.exists() and launch.read_json(FIT) != stats:
        raise ValueError("the natural-entry edit changed after sealing")
    write_json(FIT, stats)
    launch.write_readout(
        source,
        head,
        named_rows,
        stored,
        settings["candidate"],
        actual_tokens,
        experiment=(PLAN, FIT, ARTIFACTS),
    )


def audit_generated_mechanisms(settings, plan):
    from tokenizers import Tokenizer

    from scripts import ifeval_layer_intermediate
    from scripts.ifeval_anchor_layer_rope import ROOT as ANCHOR_ROOT
    from scripts.ifeval_layer_graft import ROOT as GRAFT_ROOT

    generator = launch.read_json(Path("configs/generation.json"))
    tokenizer = Tokenizer.from_file(generator["tokenizer"])
    whole = plan["whole_layer_reference"]
    candidate = settings["candidate"]
    attention = plan["diagnostic_control"]
    locations = {
        plan["anchor"]: ANCHOR_ROOT,
        whole: GRAFT_ROOT,
        candidate: ROOT,
        attention: branch.ROOT,
        "code-if-graft-ffn": branch.ROOT,
        "code-if-graft-attn-ffn25": ifeval_layer_intermediate.ROOT,
    }
    records = {}
    for model, folder in locations.items():
        path = folder / "results/generation" / model / "diag.jsonl"
        verify(path, launch.read_json(path.with_name("diag.done.json"))["sha256"])
        records[model] = {
            row["id"]: row for line in path.read_text().splitlines() if (row := json.loads(line))
        }

    def first(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        return tokenizer.decode(ids[:1], skip_special_tokens=False)

    all_first = {}
    for name in (plan["anchor"], whole, candidate):
        rows = [row for row in records[name].values() if row["task"] == "gsm_diag"]
        all_first[name] = dict(Counter(first(row["text"]) for row in rows))
    group = {}
    for key, row in records[whole].items():
        if row["task"] == "gsm_diag":
            counts = group.setdefault(first(row["text"]), Counter())
            counts["items"] += 1
            counts["correct_before"] += row["correct"]
            counts["correct_after"] += records[candidate][key]["correct"]
            counts["newly_correct"] += int(not row["correct"] and records[candidate][key]["correct"])
            counts["newly_wrong"] += int(row["correct"] and not records[candidate][key]["correct"])
    mbpp = [key for key, row in records[whole].items() if row["task"] == "mbpp_diag"]
    changed_tests = [
        key for key in mbpp if records[whole][key]["correct"] != records[attention][key]["correct"]
    ]
    divergence = []
    for key in changed_tests:
        evidence = {}
        for name, rows in records.items():
            row = rows[key]
            evidence[name] = {
                "verdict": row["verdict"],
                "finish": row["finish"],
                "generated_tokens": row["tokens"],
                "defines_function": bool(re.search(r"(?m)^def [A-Za-z_]", row["text"])),
                "starts_with_example_comment": row["text"].lstrip().startswith("# Example"),
                "example_comment_markers": row["text"].count("# Example"),
            }
        divergence.append({"id": key, "evidence": evidence})
    with (REPORTS / f"{STEM}_paired.csv").open() as stream:
        intervals = {
            row["task"]: {
                field: float(row[field])
                for field in ("difference_pp", "paired_95_low_pp", "paired_95_high_pp")
            }
            for row in csv.DictReader(stream)
            if row["model"] == candidate and row["reference"] == whole
        }
    instructions = {}
    for model in (whole, candidate):
        path = ROOT / "ifeval" / model / "rows.jsonl"
        verify(path, launch.read_json(path.with_name("done.json"))["sha256"])
        instructions[model] = {
            record["key"]: record for line in path.read_text().splitlines() if (record := json.loads(line))
        }
    matched_instruction_text = sum(
        record["raw_continuation"] == instructions[candidate][key]["raw_continuation"]
        for key, record in instructions[whole].items()
    )
    write_json(
        REPORTS / f"{STEM}_mechanisms.json",
        {
            "gsm_first_token_of_retokenized_generated_text": all_first,
            "gsm_outcomes_by_original_first_token": {name: dict(counts) for name, counts in group.items()},
            "paired_intervals_against_whole_graft": intervals,
            "mbpp_executable_verdicts": {
                name: dict(Counter(rows[key]["verdict"] for key in mbpp)) for name, rows in records.items()
            },
            "mbpp_exact_text_matches_between_candidate_and_full_graft": sum(
                records[whole][key]["text"] == records[candidate][key]["text"] for key in mbpp
            ),
            "ifeval_exact_raw_text_matches_between_candidate_and_full_graft": matched_instruction_text,
            "mbpp_attention_vs_whole_graft_disagreements": divergence,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "export", "audit", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument(
        "--cohort", choices=("diagnostic", "formal-generation", "holdout-ifeval"), default="diagnostic"
    )
    args = parser.parse_args()
    settings = launch.read_json(PLAN)
    if args.action == "freeze":
        freeze(settings)
    elif args.action == "capture":
        capture(settings, args.device)
    elif args.action == "export":
        export(settings)
    else:
        plan, lock, _ = verify_feasibility(settings)
        if args.action == "audit":
            from drydistill.fusion_export import Weights

            launch.audit_readout(
                Weights(launch.GRAFT_ARTIFACTS / plan["whole_layer_reference"]),
                ARTIFACTS / settings["candidate"],
                lock["entry_ids"],
                FIT,
                REPORTS / f"{STEM}_tensor_audit.json",
            )
        elif args.action == "run":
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
            audit_generated_mechanisms(settings, plan)


if __name__ == "__main__":
    main()

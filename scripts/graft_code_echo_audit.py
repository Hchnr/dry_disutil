"""Audit early example echo on fresh code and instruction prompts without editing a model."""

import argparse
import gc
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_layer_natural_entry as natural
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_anchor_layer_rope import pinned_runner, ref_model
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, final_response, sha, verify, write_json

STEM = "graft_code_echo_audit"
PLAN = Path(f"configs/{STEM}.json")
REPORT = REPORTS / STEM
LOCK = REPORT / "lock.json"
OUTCOMES = REPORT / "outcomes.json"
RESULTS = Path("results/ifeval_fusion/code_echo_audit")


def source_paths(settings):
    verify(natural.PLAN, settings["natural_settings_sha256"])
    prior_settings = natural.launch.read_json(natural.PLAN)
    plan, _, _ = natural.verify_feasibility(prior_settings)
    verify(natural.DECISION, settings["natural_decision_sha256"])
    updated = natural.ARTIFACTS / prior_settings["candidate"]
    verify(updated / "fusion.json", settings["natural_manifest_sha256"])
    return {
        "code": ref_model(plan["anchor"]),
        "whole_graft": natural.launch.GRAFT_ARTIFACTS / plan["whole_layer_reference"],
        "natural_entry_graft": updated,
    }


def freeze(settings):
    paths = source_paths(settings)
    if LOCK.exists():
        verify_lock(settings)
        return
    cfg = natural.launch.read_json(DIRECT_CONFIG)
    gen_path = Path("configs/generation.json")
    generation = natural.launch.read_json(gen_path)
    tokenize = Tokenizer.from_file(generation["tokenizer"])
    codes = [
        {
            "id": row["id"],
            "group": row["group"],
            "question": row["question"],
            "tests": [row["assertion"]],
            "task": "mbpp_diag",
        }
        for row in settings["code_samples"]
    ]
    instructions = [{"key": row["id"], **row} for row in settings["instruction_samples"]]
    disjoint = audit_overlap(
        [{"format": row["question"], "plain": row["question"], "response": row["tests"][0]} for row in codes]
        + [{"format": row["prompt"], "plain": row["prompt"], "response": ""} for row in instructions],
        cfg,
    )
    _, chats = pinned_runner().prompts(instructions, cfg["tokenizer"], cfg["generation"])
    code_items = []
    for row in codes:
        text, limit = prompt(row, generation)
        code_items.append(
            {"row": row, "ids": tokenize.encode(text, add_special_tokens=False).ids, "limit": limit}
        )
    instruction_items = [{"row": row, "ids": ids, "limit": limit} for row, ids, limit in chats]
    comment = tokenize.encode(settings["comment_prefix"], add_special_tokens=False).ids
    echo = tokenize.encode(settings["echo_token_text"], add_special_tokens=False).ids
    combined = tokenize.encode(
        settings["comment_prefix"] + settings["echo_token_text"], add_special_tokens=False
    ).ids
    if len(comment) != 1 or len(echo) != 1 or combined != comment + echo:
        raise ValueError("the preregistered comment prefix and echo must be two exact vocabulary tokens")
    items = code_items + instruction_items
    prompt_per_model = sum(len(item["ids"]) for item in items)
    conditional_items = [item for item in code_items if item["row"]["group"] == "nested"] + instruction_items
    replay_per_model = sum(len(item["ids"]) + len(comment) for item in conditional_items)
    budget = len(paths) * (prompt_per_model + replay_per_model)
    if budget > settings["total_model_input_tokens_max"]:
        raise ValueError(f"synthetic inputs total {budget}, above the predeclared ceiling")
    lock = {
        "plan_sha256": sha(PLAN),
        "generation_sha256": sha(gen_path),
        "instruction_protocol_sha256": sha(DIRECT_CONFIG),
        "tokenizer_sha256": sha(generation["tokenizer"]),
        "model_manifests": {
            name: sha(path / ("source.json" if name == "code" else "fusion.json"))
            for name, path in paths.items()
        },
        "overlap": disjoint,
        "code_items": code_items,
        "instruction_items": instruction_items,
        "conditional_items": conditional_items,
        "comment_token": comment[0],
        "echo_token": echo[0],
        "generation_prompt_tokens_per_model": prompt_per_model,
        "fixed_conditional_prompt_tokens_per_model": replay_per_model,
        "total_frozen_input_tokens": budget,
        "total_generated_token_ceiling": len(paths) * sum(item["limit"] for item in items),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    print("frozen synthetic input positions", budget, flush=True)


def verify_lock(settings):
    lock = natural.launch.read_json(LOCK)
    paths = source_paths(settings)
    verify(PLAN, lock["plan_sha256"])
    verify("configs/generation.json", lock["generation_sha256"])
    verify(DIRECT_CONFIG, lock["instruction_protocol_sha256"])
    generation = natural.launch.read_json(Path("configs/generation.json"))
    verify(generation["tokenizer"], lock["tokenizer_sha256"])
    for name, path in paths.items():
        verify(path / ("source.json" if name == "code" else "fusion.json"), lock["model_manifests"][name])
    return lock, paths, generation


def generate_rows(model, items, cfg, tokenizer, stop, negative, is_instruction=False):
    extra = cfg.get("generation", cfg)
    with decoder_layer_rope():
        decoder = Decoder(
            model,
            batch=extra["batch_size"],
            context=extra["context"] if is_instruction else extra["cache_length"],
        )
    prepared = [(item["row"], item["ids"], item["limit"]) for item in items]
    if not is_instruction:
        prepared.sort(key=lambda item: len(item[1]))
    rows = {}
    for row, text, count, finish in decoder.generate(prepared, stop, tokenizer, negative):
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if is_instruction:
            template = cfg["tokenizer"]
            final, _ = final_response(
                text,
                template["answer_marker"],
                template.get("omit_prefilled_think", False),
                template["prefill_suffix"],
            )
            rows[row["key"]] = {
                "continuation": text,
                "final": final,
                "generated_tokens": count,
                "finish": finish,
            }
        else:
            function = re.search(r"(?m)^def ", text)
            before_def = text[: function.start()] if function else text
            rows[row["id"]] = {
                "continuation": text,
                "generated_tokens": count,
                "finish": finish,
                "retokenized_first_ids": tokens[:4],
                "defines_function": bool(function),
                "example_markers_before_def": before_def.count("# Example"),
                "echo_caused_early_stop": (
                    not function and finish == "stop" and before_def.count("# Example") >= 2
                ),
            }
    return rows


def compute_prefilter(settings, lock, results):
    code, graft, natural = (results[role] for role in ("code", "whole_graft", "natural_entry_graft"))
    keys = [item["row"]["id"] for item in lock["code_items"]]
    echo = lock["echo_token"]
    reusable = [
        key
        for key in keys
        if not code["code"][key]["echo_caused_early_stop"]
        and graft["code"][key]["echo_caused_early_stop"]
        and natural["code"][key]["echo_caused_early_stop"]
    ]
    specific = [
        key
        for key in reusable
        if key in code["conditional"]
        and code["conditional"][key]["top_id"] != echo
        and graft["conditional"][key]["top_id"] == natural["conditional"][key]["top_id"] == echo
    ]
    modeled_instruction_collision = [
        item["row"]["key"]
        for item in lock["instruction_items"]
        if item["row"]["intended_example_token"]
        and any(
            "# Example" in branch["instruction"][item["row"]["key"]]["final"]
            and branch["conditional"][item["row"]["key"]]["top_id"] == echo
            for branch in results.values()
        )
    ]
    return {
        "shared_early_echo_over_code": reusable,
        "shared_early_echo_with_conditional_target_conflict": specific,
        "legitimate_instruction_states_using_same_token": modeled_instruction_collision,
        "echo_mechanism_meets_prefilter": len(reusable)
        >= settings["minimum_shared_echo_early_stops_over_code"]
        and len(specific) >= settings["minimum_shared_conditional_token_conflicts"],
    }


@torch.inference_mode()
def run(settings, device):
    lock, models, generation = verify_lock(settings)
    direct = natural.launch.read_json(DIRECT_CONFIG)
    tokenizer = Tokenizer.from_file(generation["tokenizer"])
    if OUTCOMES.exists():
        previous = natural.launch.read_json(OUTCOMES)
        verify(LOCK, previous["lock_sha256"])
        print(previous["prefilter"], flush=True)
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    measured = {}
    for name, path in models.items():
        receipt = RESULTS / f"{name}.json"
        if receipt.exists():
            cached = natural.launch.read_json(receipt)
            verify(LOCK, cached["lock_sha256"])
            measured[name] = cached["results"]
            continue
        torch.manual_seed(generation["seed"])
        model = load_checkpoint(path, device)
        code = generate_rows(
            model, lock["code_items"], generation, tokenizer, generation["stops"], early_stop
        )
        gc.collect()
        torch.cuda.empty_cache()
        instructions = generate_rows(
            model,
            lock["instruction_items"],
            direct,
            tokenizer,
            direct["generation"]["stop_ids"],
            lambda *_: False,
            is_instruction=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        conditional = {}
        with olmo_layer_rope(model):
            for item in lock["conditional_items"]:
                key = item["row"].get("key") or item["row"]["id"]
                ids = torch.tensor([item["ids"] + [lock["comment_token"]]], device=device)
                logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                top_id = int(logits.argmax())
                target = lock["echo_token"]
                others = logits.clone()
                others[target] = -torch.inf
                conditional[key] = {
                    "top_id": top_id,
                    "top_token": tokenizer.decode([top_id], skip_special_tokens=False),
                    "echo_token_margin": float(logits[target] - others.max()),
                }
        result = {"code": code, "instruction": instructions, "conditional": conditional}
        write_json(receipt, {"lock_sha256": sha(LOCK), "results": result})
        measured[name] = result
        print(name, "synthetic code+instructions audited", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    prefilter = compute_prefilter(settings, lock, measured)
    write_json(
        OUTCOMES,
        {
            "lock_sha256": sha(LOCK),
            "total_frozen_input_tokens": lock["total_frozen_input_tokens"],
            "prefilter": prefilter,
            "models": measured,
        },
    )
    print(prefilter, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    settings = natural.launch.read_json(PLAN)
    if args.action == "freeze":
        freeze(settings)
    else:
        run(settings, args.device)


if __name__ == "__main__":
    main()

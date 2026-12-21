"""Separate the effect of preserving the BPE graph from the choice of model rows."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from report_olmo_bpe_joint import scores
from report_query_frontier import save as save_table
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import sha256
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

REPORT = Path("reports/query_compact/olmo3_bpe_visibility")
ARM_NAMES = ("fixed_visibility", "flexible_visibility", "broad_visibility")
FILES = ("config.json", "generation_config.json", "mapping.json", "model.safetensors",
         "merge_graph.json", "visibility.json")


def prepare_fixed(args, plan):
    source, anchor, destination = map(Path, (plan["fixed_checkpoint"], plan["teacher"], plan["fixed_graph"]))
    leaf = json.loads((source / "mapping.json").read_text())
    if (leaf["model_sha256"] != plan["old_weight_sha256"]
            or sha256(source / "model.safetensors") != plan["old_weight_sha256"]
            or leaf["parameters"] != plan["expected_student_parameters"]):
        raise ValueError("The control is not the exact prior leaf-pruned model")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("config.json", "generation_config.json"):
        shutil.copyfile(source / name, destination / name)
    (destination / "model.safetensors").hardlink_to(source / "model.safetensors")
    shutil.copyfile(anchor / "tokenizer.json", destination / "merge_graph.json")
    dump(destination / "visibility.json", {"student_to_graph_ids": leaf["student_to_teacher_ids"]})
    dump(destination / "mapping.json", {**leaf, "arm": "fixed_visibility", "plan_sha256": sha256(args.plan),
         "tokenizer_sha256": sha256(destination / "merge_graph.json"),
         "visibility_sha256": sha256(destination / "visibility.json"), "stock_control": str(source)})
    print("fixed_visibility", leaf["parameters"], flush=True)


def validate_artifact(directory, plan_sha, graph_sha, expected_parameters):
    config = json.loads((directory / "config.json").read_text())
    receipt = json.loads((directory / "mapping.json").read_text())
    ids = json.loads((directory / "visibility.json").read_text())["student_to_graph_ids"]
    files = {name: sha256(directory / name) for name in FILES}
    if (receipt["plan_sha256"] != plan_sha or len(ids) != config["vocab_size"]
            or ids != receipt["student_to_teacher_ids"] or receipt["parameters"] != expected_parameters
            or files["merge_graph.json"] != graph_sha or graph_sha != receipt["tokenizer_sha256"]
            or files["visibility.json"] != receipt["visibility_sha256"]
            or files["model.safetensors"] != receipt["model_sha256"]):
        raise ValueError(f"The visible checkpoint has changed or is inconsistent: {directory}")
    return files, receipt


def freeze(args, plan):
    out = args.plan.parent
    plan_sha = sha256(args.plan)
    graph_sha = sha256(Path(plan["teacher"]) / "tokenizer.json")
    dense = Path(plan["dense_reference_plan"])
    precedent = Path("reports/query_compact/olmo3_bpe_joint_frontier/12288/plan.json")
    broad_path = out / "broad_plan.json"
    broad = source_plan(broad_path)
    for path in (dense, precedent, Path(plan["old_plan"])):
        registry = json.loads(path.read_text())
        if any(plan[key] != registry[key] for key in ("development", "holdout", "input_rule", "byte_limit", "context")):
            raise ValueError(f"Reference scores used a different text protocol: {path}")
    if json.loads(precedent.read_text())["teacher"] != plan["teacher"]:
        raise ValueError("The paired holdout anchor is not the same model")
    if (broad["first_rank"] >= plan["first_rank"] or any(plan[k] != broad[k] for k in (
        "teacher", "removed", "expected_student_parameters", "byte_limit", "context", "development", "holdout"
    ))):
        raise ValueError("The broader registration does not preserve physical budget and scoring inputs")
    files = [Path(__file__), Path("scripts/report_olmo_bpe_joint.py"), precedent,
             precedent.parent / "holdout_per_document.csv", dense.parent / "holdout_per_document.csv", broad_path]
    arm_records = {}
    checkpoints = {"fixed_visibility": (Path(plan["fixed_graph"]), plan_sha),
                   "flexible_visibility": (Path(plan["candidates"]["flexible"]), plan_sha),
                   "broad_visibility": (Path(broad["candidates"]["flexible"]), sha256(broad_path))}
    for name, (directory, registration_sha) in checkpoints.items():
        checkpoint_files, receipt = validate_artifact(directory, registration_sha, graph_sha, plan["expected_student_parameters"])
        if name == "fixed_visibility" and receipt["model_sha256"] != plan["old_weight_sha256"]:
            raise ValueError("The graph-only intervention changed the weights")
        arm_records[name] = {"files": checkpoint_files, "removed": receipt["removed_teacher_ids"], "path": str(directory)}
    dump(out / "evaluation_freeze.json", {"plan_sha256": plan_sha, "graph_sha256": graph_sha,
          "anchor_holdout_scores": str(precedent.parent / "holdout_per_document.csv"),
          "selection_order": broad["selection_order"], "arms": arm_records,
          "checksums": {str(path): sha256(path) for path in files}})


def protocol(args):
    frozen = source_plan(args.plan.parent / "evaluation_freeze.json")
    if frozen["plan_sha256"] != sha256(args.plan):
        raise ValueError("Construction plan changed after the evaluation freeze")
    if args.action == "holdout":
        criterion = json.loads((args.plan.parent / "development_decision.json").read_text())
        if criterion["protocol_sha256"] != sha256(args.plan.parent / "evaluation_freeze.json") or criterion["selected"] != args.arm:
            raise ValueError("This arm did not qualify under the frozen development rule")
    return frozen


@torch.inference_mode()
def evaluate(args, plan, frozen):
    destination = Path(frozen["arms"][args.arm]["path"])
    if {name: sha256(destination / name) for name in FILES} != frozen["arms"][args.arm]["files"]:
        raise ValueError("Checkpoint differs from frozen evaluation files")
    tokenizer = VisibleBPE.from_pretrained(destination)
    direct_tokenizer = Tokenizer.from_file(str(Path(plan["fixed_checkpoint"]) / "tokenizer.json"))
    direct_ids = json.loads((Path(plan["fixed_checkpoint"]) / "mapping.json").read_text())["student_to_teacher_ids"]
    config = json.loads((destination / "config.json").read_text())
    anchor_config = json.loads((Path(plan["teacher"]) / "config.json").read_text())
    if (tokenizer.student_to_graph_ids[config["eos_token_id"]] != anchor_config["eos_token_id"]
            or tokenizer.vocab_size != config["vocab_size"]):
        raise ValueError("EOS or model vocabulary does not agree with the tokenizer")
    model = load_checkpoint(destination, args.device)
    if sum(parameter.numel() for parameter in model.parameters()) != plan["expected_student_parameters"]:
        raise ValueError("Wrong number of physical model parameters")
    hidden = set(frozen["arms"][args.arm]["removed"])
    results = {}
    for cohort, path in plan[args.action].items():
        texts = normalized_inputs(Path(path), plan["byte_limit"])
        sequences, evidence = [], {}
        for doc, text in texts.items():
            original = tokenizer.graph_ids(text)
            visible = tokenizer.encode(text, add_special_tokens=False).ids
            translated = [tokenizer.student_to_graph_ids[i] for i in visible]
            if not visible or len(visible) + 1 > plan["context"] or tokenizer.decode(visible, skip_special_tokens=False) != text:
                raise ValueError(f"Visible encoding did not roundtrip the same context for {doc}")
            affected = sum(i in hidden for i in original)
            changed = original != translated
            if changed != bool(affected) or len(visible) < len(original) + affected:
                raise ValueError("A retained original piece did not stay intact")
            direct = [direct_ids[i] for i in direct_tokenizer.encode(text, add_special_tokens=False).ids]
            source = [config["eos_token_id"], *visible]
            sequences.append(next(wiki_windows(doc, source, plan["context"])))
            evidence[doc] = {"bytes": len(text.encode("utf-8")), "changed_from_anchor": int(changed),
                             "changed_from_direct": int(translated != direct), "expanded_final_pieces": affected,
                             "anchor_tokens": len(original), "direct_tokens": len(direct)}
        prepared = list(batches(sequences, plan["tokens_per_batch"]))
        with olmo_layer_rope(model):
            rows = score_task(model, prepared, 4096, True)
        if sorted(texts) != [r["id"] for r in rows] or sum(r["tokens"] for r in rows) != sum(len(r.targets) for r in sequences):
            raise ValueError("Incomplete common evaluation text")
        results[cohort] = [{**row, **evidence[row["id"]]} for row in rows]
        print(args.action, args.arm, cohort, len(rows), flush=True)
    dump(args.plan.parent / f"{args.action}_{args.arm}.json", {"protocol_sha256": sha256(args.plan.parent / "evaluation_freeze.json"),
         "rows": results})


def summarize(args, plan, frozen):
    out = args.plan.parent
    stage = args.action.removeprefix("summarize-")
    freeze_sha = sha256(out / "evaluation_freeze.json")
    arms = ARM_NAMES if stage == "development" else (json.loads((out / "development_decision.json").read_text())["selected"],)
    records = {arm: json.loads((out / f"{stage}_{arm}.json").read_text()) for arm in arms}
    if any(run["protocol_sha256"] != freeze_sha for run in records.values()):
        raise ValueError("Arm did not use the frozen scoring protocol")
    dense = scores(Path(plan["dense_reference_plan"]).parent / f"{stage}_per_document.csv")
    direct = scores(Path(plan["old_plan"]).parent / "development_per_document.csv")
    anchor = direct if stage == "development" else scores(Path(frozen["anchor_holdout_scores"]))
    summary, documents = [], []
    for cohort in plan[stage]:
        references = {"dense": dense["teacher", cohort], "anchor": anchor["teacher", cohort]}
        if stage == "development":
            references["direct_leaf"] = direct["weight", cohort]
        for arm, run in records.items():
            rows = run["rows"][cohort]
            documents.extend({"cohort": cohort, "name": arm, **row} for row in rows)
            pairs = dict(references)
            if arm != "fixed_visibility" and stage == "development":
                pairs["fixed_visibility"] = records["fixed_visibility"]["rows"][cohort]
            for reference, control in pairs.items():
                bits, change, low, high = compare(rows, control)
                summary.append({"cohort": cohort, "name": arm, "reference": reference, "bits_per_byte": bits,
                                "change_percent": change, "lower": low, "upper": high, "documents": len(rows),
                                "changed_from_anchor": sum(row["changed_from_anchor"] for row in rows),
                                "changed_from_direct": sum(row["changed_from_direct"] for row in rows),
                                "expanded_final_pieces": sum(row["expanded_final_pieces"] for row in rows),
                                "tokens": sum(row["tokens"] for row in rows)})
                print(stage, cohort, arm, reference, change, low, high, flush=True)
    save_table(out / f"{stage}.csv", summary)
    save_table(out / f"{stage}_per_document.csv", documents)
    accepted = [arm for arm in frozen["selection_order"] if arm in arms and all(
        row["upper"] <= 2 for row in summary if row["name"] == arm and row["reference"] in ("anchor", "dense"))]
    dump(out / f"{stage}_decision.json", {"protocol_sha256": freeze_sha, "all_passing": accepted,
         "selected": accepted[0] if accepted else None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-fixed", "freeze", "development", "holdout", "summarize-development", "summarize-holdout"))
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--arm", choices=ARM_NAMES)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    plan = source_plan(args.plan)
    if args.action == "prepare-fixed":
        prepare_fixed(args, plan)
    elif args.action == "freeze":
        freeze(args, plan)
    elif args.action.startswith("summarize-"):
        summarize(args, plan, protocol(args))
    else:
        evaluate(args, plan, protocol(args))

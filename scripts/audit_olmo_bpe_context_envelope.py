"""Run the frozen broad-choice gate and seal the fixed long-text replication."""

import argparse
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import source_plan
from report_query_quality_gate import checked_runs
from report_query_quality_gate import run as quality_report
from score_olmo_bpe_quality import NATIVE, TEACHER_RUNS
from score_olmo_context_rebalanced_choices import audit_prefix
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

ROOT = Path("reports/query_compact/olmo3_bpe_context_envelope")
OLD = Path("reports/query_compact/olmo3_bpe_visibility/context_rebalanced")
RESULTS = Path("results/ifeval_fusion/olmo_bpe_context_envelope_choices")
ALIAS = "context_envelope"


def admitted():
    plan_path = ROOT / "development/plan.json"
    decision_path = ROOT / "development/decision.json"
    plan = source_plan(plan_path)
    decision = read_json(decision_path)
    if not decision["passed_against_dense"] or decision["plan_sha256"] != sha256(plan_path):
        raise ValueError("The candidate was not admitted to independent evaluation")
    return plan["models"]["ascii"], {str(path): sha256(path) for path in (plan_path, decision_path, Path(__file__))}


def extended():
    candidate, pins = admitted()
    source = OLD / "extended/plan.json"
    plan = source_plan(source)
    decision_path = ROOT / "extended/admission.json"
    out = ROOT / "extended/plan.json"
    admission = {"selected": ALIAS, "development_evidence": pins, "model_sha256": candidate["files"]["model.safetensors"]}
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(decision_path, admission)
    files = candidate["files"] | {"generation_config.json": sha256(Path(candidate["path"]) / "generation_config.json")}
    plan.update(candidate_name=ALIAS, holdout_decision=str(decision_path), checkpoint=candidate["path"],
                weights={name: files[name] for name in plan["weights"]})
    plan["checksums"].update(pins | {str(source): sha256(source), str(decision_path): sha256(decision_path)})
    save(out, plan)


@torch.inference_mode()
def choices(device):
    candidate, pins = admitted()
    folder = Path(candidate["path"])
    refs = candidate["files"] | {"generation_config.json": sha256(folder / "generation_config.json")}
    if any(sha256(folder / key) != digest for key, digest in refs.items()):
        raise ValueError("The registered independent model changed")
    protocol = read_json(NATIVE)
    names = protocol["gate"]["macro_tasks"]
    protocol["datasets"] = {task: protocol["datasets"][task] for task in names}
    source = Path(protocol["model_paths"]["teacher"])
    protocol["model_paths"] = {"teacher": str(source), ALIAS: str(folder)}
    protocol["frozen_files"] = {"teacher": protocol["frozen_files"]["teacher"],
                                ALIAS: {name: {"sha256": value} for name, value in refs.items()}}
    if sha256(source / "tokenizer.json") != refs["merge_graph.json"]:
        raise ValueError("The candidate changed the original BPE merge graph")
    composite = hashlib.sha256(f"{refs['merge_graph.json']}:{refs['visibility.json']}".encode()).hexdigest()
    protocol["frozen_files"][ALIAS]["tokenizer.json"] = {"sha256": composite,
                                                        "components": ["merge_graph.json", "visibility.json"]}
    protocol["cross_tokenizer"] = {"source_protocol_sha256": sha256(NATIVE), "checksums": pins, "source_caches": {}}
    tokenizer = VisibleBPE.from_pretrained(folder)
    original = Tokenizer.from_file(str(source / "tokenizer.json"))
    cached = {}
    for name, task in protocol["datasets"].items():
        conf, rows = checked_runs(protocol, TEACHER_RUNS, "teacher", name)
        items = list(read_jsonl(task["file"]["path"]))
        if {r["id"]: r["label"] for r in items} != {r["id"]: r["label"] for r in rows}:
            raise ValueError(f"The original task labels differ: {name}")
        exact = [audit_prefix(items, tok, protocol["settings"]["context_length"]) for tok in (original, tokenizer)]
        if exact[0] != exact[1]:
            raise ValueError(f"Lost a locked choice: {name}")
        cache = TEACHER_RUNS / name / "teacher"
        protocol["cross_tokenizer"]["source_caches"][name] = {
            "rows": sha256(cache / f"{name}.jsonl"), "receipt": sha256(cache / "collected.json"), "choices": exact[0]}
        cached[name] = (cache, conf)
    report = ROOT / "general_quality"
    locked = report / "protocol.json"
    if locked.exists() and read_json(locked) != protocol:
        raise ValueError("A different broad-task plan was already locked")
    if not locked.exists():
        report.mkdir(parents=True, exist_ok=True)
        save(locked, protocol)
    model = load_checkpoint(folder, device)
    count = sum(p.numel() for p in model.parameters())
    if count != candidate["parameters"] or any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("The independent model does not match its physical BF16 budget")
    with olmo_layer_rope(model):
        for name, task in protocol["datasets"].items():
            cache, conf = cached[name]
            target = RESULTS / name / ALIAS
            if (target / "collected.json").exists():
                checked_runs(protocol, RESULTS, ALIAS, name)
                continue
            settings = conf["protocol"]
            prepared = task_inputs(Path(task["data"]), name, tokenizer, settings, settings, None)
            result = score_task(model, prepared, settings["logits_chunk"], settings["fused_cross_entropy"])
            if len(result) != task["documents"]:
                raise ValueError(f"Incomplete fixed scoring: {name}")
            shutil.copytree(cache, RESULTS / name / "teacher", dirs_exist_ok=True)
            target.mkdir(parents=True, exist_ok=True)
            path = target / f"{name}.jsonl"
            save(path, result, lines=True)
            save(target / "collected.json", {"protocol": settings, "tokenizer_sha256": composite,
                 "data": conf["data"], "checkpoint": str(folder), "alias": ALIAS, "source_hashes": refs,
                 "limit": None, "parameters": count, "tasks": {name: {"items": len(result), "sha256": sha256(path)}}})
            print(name, len(result), flush=True)
    quality_report(SimpleNamespace(protocol=locked, results=RESULTS, output=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extended", "choices"))
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    extended() if args.action == "extended" else choices(args.device)

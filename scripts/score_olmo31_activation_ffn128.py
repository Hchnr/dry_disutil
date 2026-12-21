"""Add one fixed-data activation-energy FFN128 control to the OLMo 3.1 experiment."""

import argparse
import csv
import gc
import math
import random
import shutil
import time
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from activation_pruning_baseline import activation_keep
from compression_nll import collect, load_checkpoint
from query_layered_frontier import write_student
from report_query_quality_gate import checked_runs, run as quality_report
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256, wiki_segments
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import capture
from scripts import score_olmo31_topology_utility as old_quality
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

ALIAS = "activation_ffn128"
REPORT = transfer.REPORT / "activation_baseline"
MODEL = transfer.ART / ALIAS
WORK = transfer.WORK / "activation_baseline"
REFERENCE_ROLES = ("code31", "code31_transfer", "code31_rescore")
TASKS = {"gsm_diag": 96, "mbpp_diag": 64}
DATA = Path("data/eval")
TRAIN = DATA / "wiki_train.jsonl"
DOCS, LENGTH, SEED = 4, 512, 20261217


def token_hash(ids):
    return digest(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def calibration(tok):
    manifest = DATA / "manifest.json"
    if sha256(TRAIN) != read_json(manifest)["wiki_train"]["sha256"]:
        raise ValueError("Changed the fixed WikiText2-train snapshot")
    rows = list(read_jsonl(TRAIN))
    rng = random.Random(SEED)
    rng.shuffle(rows)
    records, windows = [], []
    for record in rows:
        choices = tok.encode(record["text"], add_special_tokens=False).ids
        if len(choices) < LENGTH:
            continue
        begin = rng.randrange(len(choices) - LENGTH + 1)
        part = choices[begin:begin + LENGTH]
        records.append({"id": record["id"], "offset": begin, "length": LENGTH, "token_sha256": token_hash(part)})
        windows.append(part)
        if len(windows) == DOCS:
            break
    if windows != wiki_segments(tok, split="train", count=DOCS, length=LENGTH, seed=SEED, root=DATA):
        raise ValueError("The exact repository-standard calibration positions changed")
    if len(windows) != DOCS or len({x["id"] for x in records}) != DOCS:
        raise ValueError("Expected four independent WikiText training documents")
    return {"data": str(TRAIN), "sha256": sha256(TRAIN), "manifest_sha256": sha256(manifest), "documents": records,
            "seed": SEED, "shape": [DOCS, LENGTH], "used_token_positions": DOCS * LENGTH,
            "distinct_token_ids": len(set(t for row in windows for t in row)), "ordered_ids_sha256": token_hash(windows)}, windows


def freeze(args):
    previous = read_json(transfer.LOCK)
    topology = transfer.ART / "code31_transfer"
    receipt = read_json(transfer.receipt("code31_transfer"))
    source = transfer.SOURCE["code31"]
    source_receipt = read_json(transfer.receipt("code31"))
    cfg = read_json(topology / "config.json")
    dense = read_json(source / "config.json")
    if (receipt["protocol_sha256"] != sha256(transfer.LOCK) or receipt["parameters"] != 6_932_262_912
            or previous["expected_parameters"] != receipt["parameters"] or dense["intermediate_size"] - 128 != cfg["intermediate_size"]
            or dense["num_hidden_layers"] != 32 or cfg["num_hidden_layers"] != 32
            or sha256(topology / "config.json") != receipt["config_sha256"]
            or sha256(topology / "tokenizer.json") != receipt["tokenizer_sha256"]
            or read_json(topology / "mapping.json") != receipt):
        raise ValueError("Expected exact registered Code3.1 transfer topology")
    frozen_rows = {task: sorted(entry["row"]["id"] for entry in previous["cases"] if entry["row"]["task"] == task) for task in TASKS}
    if any(len(frozen_rows[task]) != n or len(set(frozen_rows[task])) != n for task, n in TASKS.items()):
        raise ValueError("Expected exactly the prior 96 math and 64 program diagnostics")
    teacher_tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    windows, tokens = calibration(teacher_tok)
    inputs = (Path(__file__), Path("scripts/activation_pruning_baseline.py"), Path(transfer.__file__),
              Path(transfer.budget.energy.engine.__file__), Path("src/drydistill/olmo_rope.py"),
              Path("src/drydistill/single_probe.py"), Path("src/drydistill/eval_data.py"),
              Path("scripts/compression_nll.py"), Path("scripts/report_query_quality_gate.py"))
    references = {str(p): sha256(p) for p in (transfer.LOCK, *(transfer.receipt(r) for r in REFERENCE_ROLES),
                  *(transfer.WORK / f"{r}.json" for r in REFERENCE_ROLES), old_quality.LOCK)}
    return {"device": args.device, "parameters": receipt["parameters"], "dense_parameters": 7_298_011_136,
            "model": str(args.model), "source": str(source), "topology": str(topology), "reference_roles": list(REFERENCE_ROLES),
            "topology_file_sha256": {"model.safetensors": receipt["weight_sha256"], "config.json": receipt["config_sha256"],
                                     "tokenizer.json": receipt["tokenizer_sha256"]},
            "source_weight_sha256": {r["path"]: r["lfs"]["oid"] for r in source_receipt["entries"] if r["path"].endswith(".safetensors")},
            "source_config_sha256": sha256(source / "config.json"), "source_tokenizer_sha256": sha256(source / "tokenizer.json"),
            "calibration": windows, "ffn_removed_per_layer": 128, "calibration_body_forwards": 1,
            "calibration_backward": 0, "calibration_uses_layer_rope": True,
            "ranking": "activation_pruning_baseline.activation_keep, E[h^2] times squared norm of original down column",
            "diagnostic_ids": frozen_rows, "generation": previous["generation"], "prior_topology_protocol_sha256": sha256(transfer.LOCK),
            "source_receipts": references, "code_sha256": {str(p): sha256(p) for p in inputs},
            "scope": "single fixed activation-energy control; no formal GSM8K/HumanEval evaluation or selection"}, tokens


@torch.inference_mode()
def export(args, plan, windows):
    source, topology = Path(plan["source"]), Path(plan["topology"])
    for root, hashes in ((source, plan["source_weight_sha256"]), (topology, plan["topology_file_sha256"])):
        if any(sha256(root / name) != value for name, value in hashes.items()):
            raise ValueError("Changed dense Code 3.1 source or frozen non-FFN topology")
    if sha256(source / "config.json") != plan["source_config_sha256"] or sha256(source / "tokenizer.json") != plan["source_tokenizer_sha256"]:
        raise ValueError("Changed Code 3.1 teacher configuration")
    torch.cuda.set_device(args.device)
    net = load_checkpoint(source, args.device)
    small = read_json(topology / "config.json")
    count = sum(p.numel() for p in net.parameters())
    if count != plan["dense_parameters"] or any(p.dtype != torch.bfloat16 for p in net.parameters()):
        raise ValueError("Unexpected raw dense Code3.1 parameters or dtype")
    ids = torch.tensor(windows, device=args.device)
    body, head = [], []

    def observe_body(_module, _args, kwargs):
        body.append({"shape": list(kwargs["input_ids"].shape), "use_cache": kwargs["use_cache"]})

    begin = time.perf_counter()
    with olmo_layer_rope(net, enabled=True):
        h1 = net.model.register_forward_pre_hook(observe_body, with_kwargs=True)
        h2 = net.lm_head.register_forward_pre_hook(lambda *_: head.append(1))
        try:
            acts = capture(net, list(range(32)), ids, batch=DOCS)
        finally:
            h1.remove()
            h2.remove()
    torch.cuda.synchronize(args.device)
    capture_seconds = time.perf_counter() - begin
    if body != [{"shape": [DOCS, LENGTH], "use_cache": False}] or head:
        raise ValueError("Expected one calibrated main-model forward, no vocabulary projection")
    begin = time.perf_counter()
    raw, masks = {}, []
    overlap = {r: read_json(transfer.receipt(r))["ffn_indices"] for r in REFERENCE_ROLES[1:]}
    width = small["intermediate_size"]
    for i, layer in enumerate(net.model.layers):
        g, u, d = (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight)
        activation = acts.pop(i)
        if activation.shape != (DOCS * LENGTH, width + 128) or activation.dtype != torch.bfloat16:
            raise ValueError("Unexpected BF16 calibrated down-projection input")
        keep = activation_keep(activation.to(args.device), d, width)
        cut = sorted(set(range(width + 128)) - set(keep.tolist()))
        masks.append({"layer": i, "removed": cut, "width": width,
                      "overlap": {name: len(set(cut) & set(rows[i])) for name, rows in overlap.items()}})
        stem = f"model.layers.{i}.mlp."
        raw[stem + "gate_proj.weight"] = g.index_select(0, keep).cpu()
        raw[stem + "up_proj.weight"] = u.index_select(0, keep).cpu()
        raw[stem + "down_proj.weight"] = d.index_select(1, keep).cpu()
    torch.cuda.synchronize(args.device)
    ranking_seconds = time.perf_counter() - begin
    del net, ids, layer, g, u, d, activation
    gc.collect()
    torch.cuda.empty_cache()
    baseline = load_file(topology / "model.safetensors")
    if len(raw) != 96 or any(not name.startswith("model.layers.") or ".mlp." not in name or name not in baseline for name in raw):
        raise ValueError("The edit set must consist only of the 96 FFN weights")
    state = baseline | raw
    model_sha = write_student(state, small, topology, args.model)
    shutil.copyfile(topology / "config.json", args.model / "config.json")
    shutil.copyfile(topology / "chat_template.jinja", args.model / "chat_template.jinja")
    if sha256(args.model / "config.json") != plan["topology_file_sha256"]["config.json"]:
        raise ValueError("The serialized configuration must be identical to the old topology")
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as physical:
        parameters = sum(math.prod(physical.get_slice(key).get_shape()) for key in physical.keys())
        if (parameters != plan["parameters"] or set(physical.keys()) != set(baseline) or len(physical.keys()) != 355
                or any(not physical.get_tensor(name).view(torch.int16).equal(state[name].view(torch.int16)) for name in state)):
            raise ValueError("Unexpected exactly saved tensors, dtype bits, or FFN128 parameter count")
    manifest = {"protocol_sha256": sha256(args.report / "protocol.json"), "model": str(args.model), "parameters": parameters,
                "model_sha256": model_sha, "config_sha256": sha256(args.model / "config.json"),
                "tokenizer_sha256": sha256(args.model / "tokenizer.json"), "bitwise_original_non_ffn_tensors": len(baseline) - len(raw),
                "physical_ffn_slices": len(raw), "calibration": {**plan["calibration"], "body_calls": body, "vocab_head_calls": len(head),
                 "capture_seconds": capture_seconds, "ranking_and_slicing_seconds": ranking_seconds, "backward_steps": 0}, "layers": masks}
    save(args.model / "mapping.json", manifest)
    save(args.report / "construction.json", manifest)
    print("activation control sealed", parameters, model_sha, capture_seconds, ranking_seconds, flush=True)


def diagnostic_summary(args, plan, raw):
    roles = (*REFERENCE_ROLES, ALIAS)
    collected = {role: transfer.checked(role) for role in REFERENCE_ROLES} | {ALIAS: raw["rows"]}
    maps = {role: {(row["task"], row["id"]): row for row in rows} for role, rows in collected.items()}
    original = {(task, index) for task, ids in plan["diagnostic_ids"].items() for index in ids}
    if any(set(rows) != original or len(rows) != len(collected[role]) for role, rows in maps.items()):
        raise ValueError("160 original item IDs did not pair with the new arm")
    mathematics, complete, code = [], [], []
    for role in roles:
        diag = [maps[role]["gsm_diag", i] for i in plan["diagnostic_ids"]["gsm_diag"]]
        mathematics.append([r["correct"] for r in diag]); complete.append([r["correct"] and r["finish"] != "length" for r in diag])
        code.append([maps[role]["mbpp_diag", i]["correct"] for i in plan["diagnostic_ids"]["mbpp_diag"]])
    output = {"protocol_sha256": sha256(args.report / "protocol.json"), "raw_sha256": sha256(args.report / "generation.json"),
              "counts": {name: dict(zip(roles, [int(np.sum(x)) for x in matrix], strict=True))
                         for name, matrix in (("math_raw", mathematics), ("math_completed_numeric", complete), ("code_execution", code))}, "paired": {}}
    for name, rows in (("raw", mathematics), ("completed_numeric", complete)):
        means, draws = bootstrap({"math": np.asarray(rows, dtype=float), "code": np.asarray(code, dtype=float)}, 10_000, 20261219)
        output["paired"][name] = {role: {k: paired(v[-1] - v[i], draws[k][-1] - draws[k][i]) for k, v in means.items()}
                                  for i, role in enumerate(REFERENCE_ROLES)}
    save(args.report / "diagnostic_scores.json", output)
    print(output["counts"], output["paired"], flush=True)


@torch.inference_mode()
def diagnostic(args, plan, receipt):
    path = args.report / "generation.json"
    if path.exists():
        raw = read_json(path)
    else:
        torch.manual_seed(plan["generation"]["seed"])
        model = load_checkpoint(args.model, args.device)
        if any(p.dtype != torch.bfloat16 for p in model.parameters()) or sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("The normal Q/K runtime did not load the exact physical BF16 parameter count")
        native = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        tok = Tokenizer.from_file(plan["generation"]["tokenizer"])
        engine = transfer.budget.energy.engine
        cases = read_json(transfer.LOCK)["cases"]
        for entry in cases:
            text, limit = engine.prompt(entry["row"], plan["generation"])
            if native.encode(text, add_special_tokens=False).ids != entry["input"] or limit != entry["limit"]:
                raise ValueError("Candidate native prompt does not reproduce the fixed diagnostic inputs")
        start = time.monotonic()
        rows, preflight = engine.generate(model, cases, tok, plan["generation"])
        raw = {"protocol_sha256": sha256(args.report / "protocol.json"), "checkpoint_sha256": receipt["model_sha256"],
               "elapsed_seconds": time.monotonic() - start, "preflight": preflight, "rows": rows}
        save(path, raw)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if raw["protocol_sha256"] != sha256(args.report / "protocol.json") or raw["checkpoint_sha256"] != receipt["model_sha256"]:
        raise ValueError("Changed the fixed candidate or diagnostic generation protocol")
    diagnostic_summary(args, plan, raw)


def utility(args, plan, receipt):
    original = read_json(old_quality.LOCK)
    frozen = {**original, "model_paths": {"teacher": original["model_paths"]["teacher"], ALIAS: str(args.model)},
              "frozen_files": {"teacher": original["frozen_files"]["teacher"], ALIAS: {
                  name: {"sha256": sha256(args.model / name)} for name in ("config.json", "tokenizer.json", "mapping.json", "model.safetensors")}},
              "source_protocol_sha256": sha256(old_quality.LOCK), "one_new_candidate": ALIAS,
              "candidate_generation_protocol_sha256": sha256(args.report / "protocol.json"), "cache_hashes": {}}
    report = args.report / "utility"
    report.mkdir(exist_ok=True)
    root = WORK / "utility"
    for task, spec in original["datasets"].items():
        old = old_quality.RESULT / task / "teacher"
        checked_runs(original, old_quality.RESULT, "teacher", task)
        frozen["cache_hashes"][task] = {name: sha256(old / name) for name in ("collected.json", f"{task}.jsonl")}
        if sha256(spec["file"]["path"]) != spec["file"]["sha256"]:
            raise ValueError("The frozen general utility corpus changed")
    path = report / "protocol.json"
    if path.exists() and read_json(path) != frozen:
        raise ValueError("The existing broad gate changed")
    if not path.exists():
        save(path, frozen)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    settings = original["settings"]
    for task, spec in original["datasets"].items():
        previous = old_quality.RESULT / task / "teacher"
        current = root / task / "teacher"
        if not current.exists():
            shutil.copytree(previous, current)
        if any(sha256(current / name) != value for name, value in frozen["cache_hashes"][task].items()):
            raise ValueError("The copied Code 3.1 teacher cache changed")
        meta, _ = read_run(current)
        root_dir = Path(spec["data"])
        batches = task_inputs(root_dir, task, tokenizer, settings, settings, None)
        params = SimpleNamespace(context=settings["context_length"], tokens_per_batch=settings["tokens_per_batch"],
                                 logits_chunk=settings["logits_chunk"], fused=True, olmo_layer_rope=True,
                                 output=root / task, device=args.device)
        collect(params, task, meta["data"][task], sha256(args.model / "tokenizer.json"), batches, ALIAS, args.model)
    quality_report(SimpleNamespace(protocol=path, output=report, results=root))


def run(args):
    plan, windows = freeze(args)
    path = args.report / "protocol.json"
    args.report.mkdir(parents=True, exist_ok=True)
    if path.exists() and read_json(path) != plan:
        raise ValueError("Changed the independently frozen Code 3.1 data control")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    manifest = args.report / "construction.json"
    if not manifest.exists():
        export(args, plan, windows)
    receipt = read_json(manifest)
    if (receipt["protocol_sha256"] != sha256(path) or any(sha256(args.model / name) != receipt[key] for name, key in
             (("model.safetensors", "model_sha256"), ("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")))):
        raise ValueError("Changed the physical activation-ranked candidate")
    if args.action == "run":
        diagnostic(args, plan, receipt)
    if args.action == "utility":
        utility(args, plan, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--device", choices=("cuda:5",), default="cuda:5")
    run(parser.parse_args())

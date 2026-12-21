"""Test a reciprocal swap of late OLMo Math/Code attention content projections."""

import argparse
import gc
import json
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, check_sources, finalize
from drydistill.generation import check, early_stop, prompt, score
from drydistill.generation import run as generate
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision as teachers
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_content_circuit.json")
SCRIPT = Path("scripts/math_content_circuit.py")
LOCK = REPORTS / "math_content_circuit_lock.json"
PROBES = REPORTS / "math_content_circuit_probes.json"
SCORES = REPORTS / "math_content_circuit_scores.json"
ROOT = Path("results/ifeval_fusion/math_content_circuit")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_content_circuit")


def variants(cfg):
    code, math = cfg["teachers"]
    return {cfg["candidate"]: (code, math), cfg["reverse_probe"]: (math, code)}


def layers(cfg):
    return range(cfg["layer_start_zero_based"], cfg["layer_stop_zero_based"])


def locked_data(cfg):
    generation = read_json(teachers.baseline.GENERATION)
    tok = Tokenizer.from_file(generation["tokenizer"])

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    probes, overlap = [], []
    for task, group in (("gsm_diag", "math"), ("mbpp_diag", "code")):
        for example in cfg[group]:
            row = {**example, "task": task}
            text, limit = prompt(row, generation)
            phases = {}
            overlap.append({"format": row["question"], "plain": row["question"], "response": ""})
            if group == "math":
                for phase in ("unfinished", "solved"):
                    phases[phase] = encode(text + row[phase])
                    overlap.append(
                        {"format": row["question"], "plain": row["question"], "response": row[phase]}
                    )
                phases["answered"] = encode(
                    text + row["solved"] + f"\n\nThe final answer is {row['answer']}."
                )
            else:
                answer = row["starter"] + row["reference"]
                if check(answer, row["tests"]) != "pass":
                    raise ValueError(f"synthetic reference failed for {row['id']}")
                phases["code_prefix"] = encode(text + row["starter"])
                phases["code_body"] = encode(row["reference"])
                overlap.append({"format": row["question"], "plain": row["question"], "response": answer})
            probes.append({"row": row, "prompt_ids": encode(text), "limit": limit, "phases": phases})
    overlaps = audit_overlap(overlap, read_json(DIRECT_CONFIG))
    archive = read_json(teachers.baseline.LOCK)["evaluation_only_samples"]
    extra = diagnostic.overlap_audit(archive["math"] + archive["code"], [p["row"] for p in probes])
    return {
        "samples": probes,
        "overlap": {**overlaps, "prior_teacher_pilot": extra},
        "tokens_in_standalone_prompts": sum(len(p["prompt_ids"]) for p in probes),
        "choices": {k: encode(v) for k, v in cfg["choice_continuations"].items()},
        "stop_ids": generation["stops"],
        "teacher_forcing_is_diagnostic_only": True,
    }


def protocol(cfg):
    verify(diagnostic.LOCK, cfg["diagnostic_lock_sha256"])
    verify(diagnostic.SCORES, cfg["diagnostic_scores_sha256"])
    diagnostic.freeze(read_json(diagnostic.PLAN))
    for alias, checksum in cfg["teachers"].items():
        verify(teachers.MODELS / alias / "source.json", checksum)


def freeze(cfg):
    protocol(cfg)
    fingerprint = {
        "script_sha256": sha(SCRIPT),
        "plan_sha256": sha(PLAN),
        "teacher_development_scores_sha256": cfg["diagnostic_scores_sha256"],
        "calibration_tokens": 0,
    }
    if LOCK.exists():
        existing = read_json(LOCK)
        if any(existing[key] != value for key, value in fingerprint.items()):
            raise ValueError("late content experiment changed after freeze")
        return existing
    keys = [f"model.layers.{i}.self_attn.{p}.weight" for i in layers(cfg) for p in cfg["projectors"]]
    value = {**fingerprint, **locked_data(cfg), "updated_keys": keys, "swaps": variants(cfg)}
    write_json(LOCK, value)
    return value


def export(cfg):
    lock = freeze(cfg)
    base = Weights(teachers.MODELS / "olmo-base")
    proof = {}
    for name, (receiver, donor) in variants(cfg).items():
        a, b = (Weights(teachers.MODELS / alias) for alias in (receiver, donor))
        check_sources(a, a, base)
        check_sources(b, b, base)
        folder = ARTIFACTS / name
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / "fusion.json"
        if receipt.exists():
            verify(LOCK, read_json(receipt)["lock_sha256"])
            proof[name] = sha(receipt)
            continue
        saved = {
            "method": name,
            "receiver": receiver,
            "donor": donor,
            "lock_sha256": sha(LOCK),
            "updated_keys": lock["updated_keys"],
            "calibration_tokens": 0,
            "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        native_shards = a.provenance()["weights"]
        targets = set(lock["updated_keys"])
        for shard in sorted(set(a.mapping.values())):
            with safe_open(a.path / shard, framework="pt", device="cpu") as store:
                keys = store.keys()
                if targets.intersection(keys):
                    weights = {k: b.tensor(k, "cpu") if k in targets else store.get_tensor(k) for k in keys}
                    _serialize(folder, shard, weights, saved)
                    with safe_open(folder / shard, framework="pt", device="cpu") as output:
                        for key, source in weights.items():
                            merged = output.get_tensor(key)
                            if merged.dtype != torch.bfloat16 or not torch.equal(
                                merged.view(torch.int16), source.view(torch.int16)
                            ):
                                raise ValueError(f"physical BF16 transfer failed for {key}")
                else:
                    link = folder / shard
                    if not link.exists():
                        link.symlink_to((a.path / shard).resolve())
                    if link.resolve() != (a.path / shard).resolve():
                        raise ValueError(f"wrong immutable shard link {link}")
                    saved["shards"][shard] = native_shards[shard]
                    for key in keys:
                        tensor = store.get_tensor(key)
                        saved["index"]["weight_map"][key] = shard
                        saved["index"]["metadata"]["total_parameters"] += tensor.numel()
                        saved["index"]["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
        if saved["index"]["metadata"]["total_parameters"] != cfg["parameter_count"]:
            raise ValueError(f"parameter inventory changed for {name}")
        metadata = ROOT / "manifests"
        metadata.mkdir(parents=True, exist_ok=True)
        finalize(name, a, folder, {"results": str(metadata)}, saved)
        proof[name] = sha(receipt)
        print(name, "sealed", proof[name], flush=True)
    return proof


def artifact(name):
    folder = ARTIFACTS / name
    manifest = read_json(folder / "fusion.json")
    verify(LOCK, manifest["lock_sha256"])
    for file, checksum in manifest["shards"].items():
        verify(folder / file, checksum)
    return folder


def eos_summary(logits, stops, tokenizer):
    logits = logits.float()
    finish = logits[stops].logsumexp(0)
    continuation = logits.clone()
    continuation[stops] = -torch.inf
    top = int(continuation.argmax())
    return {
        "eos_logprob": float(finish - logits.logsumexp(0)),
        "eos_margin_vs_top_nonstop": float(finish - continuation[top]),
        "top_nonstop": tokenizer.decode([top], skip_special_tokens=False),
    }


def forced(model, ids, suffix, position, captured, counts):
    full = ids + suffix
    counts[0] += len(full)
    position[0] = len(ids) - 1
    captured.clear()
    outputs = model(
        torch.tensor([full], device=model.device), use_cache=False, logits_to_keep=len(suffix) + 1
    )
    logits = outputs.logits[0].float()
    loss = 0.0
    if suffix:
        target = torch.tensor(suffix, device=model.device)
        logprobs = logits[:-1].log_softmax(-1)
        loss = float(logprobs.gather(1, target[:, None]).mean())
    return loss, logits[0], dict(captured)


@torch.inference_mode()
def native_probe(cfg, lock, model, tokenizer):
    position, counts = [None], [0]
    captured, traces, scopes, numbers = {}, {}, {}, {}

    def hook(layer):
        def save(_module, _args, value):
            captured[layer] = value[0, position[0]].float().cpu()

        return save

    handles = [model.model.layers[i].self_attn.o_proj.register_forward_hook(hook(i)) for i in layers(cfg)]
    try:
        with olmo_layer_rope(model):
            for item in lock["samples"]:
                row, phases = item["row"], item["phases"]
                key = row["id"]
                numbers[key] = {}
                if row["task"] == "mbpp_diag":
                    lp, logits, trace = forced(
                        model, phases["code_prefix"], phases["code_body"], position, captured, counts
                    )
                    numbers[key]["code_body"] = {
                        "reference_nll": -lp,
                        **eos_summary(logits, lock["stop_ids"], tokenizer),
                    }
                    traces[f"{key}/code_body"], scopes[f"{key}/code_body"] = trace, "code_body"
                    continue
                for phase, ids in phases.items():
                    if phase == "answered":
                        continuations = {"none": []}
                    else:
                        continuations = lock["choices"]
                    margins = {}
                    for j, (kind, suffix) in enumerate(continuations.items()):
                        lp, logits, trace = forced(model, ids, suffix, position, captured, counts)
                        if j == 0:
                            margins.update(eos_summary(logits, lock["stop_ids"], tokenizer))
                            traces[f"{key}/{phase}"], scopes[f"{key}/{phase}"] = trace, phase
                        if kind != "none":
                            margins[f"{kind}_logprob_per_token"] = lp
                    if phase != "answered":
                        margins["answer_vs_recheck_logprob_per_token"] = (
                            margins["answer_logprob_per_token"] - margins["verify_logprob_per_token"]
                        )
                    numbers[key][phase] = margins
    finally:
        for handle in handles:
            handle.remove()
    trace = {key: torch.stack([val[i] for i in layers(cfg)]) for key, val in traces.items()}
    return numbers, trace, scopes, counts[0]


@torch.inference_mode()
def free_probe(cfg, lock, model, tokenizer):
    generation = read_json(teachers.baseline.GENERATION)
    items = sorted(
        ((r["row"], r["prompt_ids"], r["limit"]) for r in lock["samples"]), key=lambda j: len(j[1])
    )
    with decoder_layer_rope():
        decoder = Decoder(model, batch=cfg["synthetic_batch"], context=generation["cache_length"])
        ready = decoder.verify(items[0][1][:40])
        out = [
            {"id": r["id"], "task": r["task"], "tokens": count, "finish": end, "text": text, **score(r, text)}
            for r, text, count, end in decoder.generate(items, lock["stop_ids"], tokenizer, early_stop)
        ]
    return {"verification": ready, "rows": out}


def traces_summary(code, math, candidate, reverse, scopes):
    results = {}
    for phase in sorted(set(scopes.values())):
        keys = [k for k, label in scopes.items() if label == phase]
        a, b, c, d = [torch.stack([x[k] for k in keys]) for x in (code, math, candidate, reverse)]
        donor = b - a
        energy = donor.square().sum(dim=(0, 2)).clamp_min(1e-30)
        results[phase] = {
            "positions": len(keys),
            "code_math_difference_rms_by_layer": donor.square().mean(dim=(0, 2)).sqrt().tolist(),
            "math_direction_gain_on_code_by_layer": (((c - a) * donor).sum(dim=(0, 2)) / energy).tolist(),
            "code_direction_gain_on_math_by_layer": (((b - d) * donor).sum(dim=(0, 2)) / energy).tolist(),
        }
    return results


def probes(cfg, device):
    lock = freeze(cfg)
    tok = Tokenizer.from_file(read_json(teachers.baseline.GENERATION)["tokenizer"])
    models = {
        **{name: teachers.MODELS / name for name in cfg["teachers"]},
        **{name: artifact(name) for name in variants(cfg)},
    }
    raw, traces = {}, {}
    root = ROOT / "probes"
    root.mkdir(parents=True, exist_ok=True)
    for name, folder in models.items():
        model = load_model(folder, device)
        actual = sum(p.numel() for p in model.parameters())
        if actual != cfg["parameter_count"]:
            raise ValueError(f"unexpected parameter count for {name}")
        with torch.inference_mode():
            controlled, traces[name], scopes, tokens = native_probe(cfg, lock, model, tok)
            free = free_probe(cfg, lock, model, tok)
        path = root / f"{name}.json"
        write_json(path, {"raw_natural_outputs": free, "controlled": controlled, "forward_tokens": tokens})
        raw[name] = {
            "controlled": controlled,
            "summary": [dict(r, text=None) for r in free["rows"]],
            "teacher_forced_forward_tokens": tokens,
            "raw_result_sha256": sha(path),
        }
        print(
            name,
            "probes",
            {
                task: sum(r["correct"] for r in free["rows"] if r["task"] == task)
                for task in ("gsm_diag", "mbpp_diag")
            },
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        PROBES, {"lock_sha256": sha(LOCK), "traces": traces_summary(*traces.values(), scopes), "models": raw}
    )


def run(cfg, device):
    lock = freeze(cfg)
    name = cfg["candidate"]
    folder = artifact(name)
    for link, target in (
        (ROOT / "data", Path("data")),
        (ROOT / "configs", Path("configs")),
        (ROOT / "artifacts/f" / name, folder),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target.resolve(), target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError(f"unexpected candidate link {link}")
    runpath = ROOT / "results/generation" / name
    if (runpath / "diag.jsonl").exists() and not (runpath / "diag.done.json").exists():
        raise ValueError("preserve a partial diagnostic before a clean run")
    batch = read_json(diagnostic.LOCK)["archived_code_settings"]["batch"]
    with chdir(ROOT), decoder_layer_rope():
        output = generate(name, "diag", device, batch)
    if output["parameters"] != cfg["parameter_count"] or lock["calibration_tokens"] != 0:
        raise ValueError("candidate construction changed")


def report(cfg):
    freeze(cfg)
    previous = read_json(diagnostic.SCORES)
    name = cfg["candidate"]
    folder = ROOT / "results/generation" / name
    algo = read_json(diagnostic.PLAN)
    done = read_json(folder / "diag.done.json")
    if (done["resumed"], done["count"], done["parameters"]) != (0, 64, cfg["parameter_count"]):
        raise ValueError("partial or mismatched 32+32 candidate run")
    path = folder / "diag.jsonl"
    verify(path, done["sha256"])
    modelsha = sha(ARTIFACTS / name / "fusion.json")
    expected = dict(read_json(diagnostic.LOCK)["archived_code_settings"], name=name, model_hash=modelsha)
    if read_json(folder / "diag.config.json") != expected:
        raise ValueError("the original teacher scoring protocol did not match")
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    candidate = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in raw}
    result = {}
    for task, metric in previous["tasks"].items():
        rows = metric["rows"]
        ids = [r["olmo-code"]["id"] for r in rows]
        if any(candidate[key]["task"] != task for key in ids):
            raise ValueError(f"paired task changed in {task}")
        for key, row in zip(ids, rows, strict=True):
            row[name] = candidate[key]
        rng = np.random.default_rng(algo["bootstrap_seed"])
        indexes = rng.integers(0, len(ids), size=(algo["bootstrap_reps"], len(ids)))
        metrics = {}
        for label in algo["math_metrics"] if task == "gsm_diag" else ("executed",):
            values = {
                alias: [teachers.passed(r[alias], label) for r in rows] for alias in (*cfg["teachers"], name)
            }
            metrics[label] = {
                "counts": {k: sum(v) for k, v in values.items()},
                "candidate_vs_code": diagnostic.paired(values[name], values["olmo-code"], indexes),
            }
        result[task] = {
            "metrics": metrics,
            "rows": rows,
            "length_limited": {
                alias: sum(r[alias]["finish"] == "length" for r in rows) for alias in (*cfg["teachers"], name)
            },
        }
    write_json(
        SCORES,
        {
            "lock_sha256": sha(LOCK),
            "candidate_manifest_sha256": modelsha,
            "raw_output_sha256": done["sha256"],
            "tasks": result,
        },
    )
    print({task: val["metrics"] for task, val in result.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "probe", "run", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "export":
        export(cfg)
    elif args.action == "probe":
        probes(cfg, args.device)
    elif args.action == "run":
        run(cfg, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()

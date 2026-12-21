"""Transfer Math's conditional answer-entry margin into the last Code FFN."""

import argparse
import gc
import json
from contextlib import ExitStack, chdir
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import load_rows, prompt
from drydistill.generation import run as generate
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.phase_transfer import fold_into_bf16, protected_solver, rmsnorm_vjp
from scripts import math_code_revision as pilot
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_phase_transfer.json")
LOCK = REPORTS / "math_phase_transfer_lock.json"
LOCAL = REPORTS / "math_phase_transfer_probes.json"
SCORES = REPORTS / "math_phase_transfer_scores.json"
SOURCE = REPORTS / "olmo_math_code_deltas/geometry.json"
NAME = "math31-paired-phase-on-code"
ARTIFACT = Path("/tmp/dry_disutil_20261218/math_phase_transfer") / NAME
WORKSPACE = Path("results/ifeval_fusion/math_phase_transfer")
KEY = "model.layers.31.mlp.down_proj.weight"


def ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def protocol(cfg):
    verify(SOURCE, "70cfa2409ce4841011578d88795ba72e56164a9a882e7b7b776e1785d079c611")
    anchor = diagnostic.freeze(read_json(diagnostic.PLAN))
    gen = anchor["archived_code_settings"]["config"]
    tokenizer = Tokenizer.from_file(gen["tokenizer"])
    inputs, overlap = {}, {}
    markers = cfg["answer_openers"] + cfg["review_openers"]
    marker_ids = [ids(tokenizer, text) for text in markers]
    if any(len(token) != 1 for token in marker_ids) or len({token[0] for token in marker_ids}) != len(markers):
        raise ValueError("Openers must use distinct single tokens")
    benchmark = [r for task in ("gsm_diag", "mbpp_diag", "gsm8k", "humaneval") for r in load_rows(task)]
    named = (("construction", "protect_code"), ("independent", "independent_code"))
    for phase, code in named:
        questions = [{"question": f"{story} {question}"} for story, a, b, _ in cfg[phase] for question in (a, b)]
        questions.extend({"question": text} for text in cfg[code])
        overlap[phase] = diagnostic.overlap_audit(questions, benchmark)
        pairs = []
        for story, a, b, prefix in cfg[phase]:
            pair = []
            for question in (a, b):
                text, _ = prompt({"task": "gsm_diag", "question": f"{story} {question}"}, gen)
                text += f"{prefix}\n\n"
                tokenized = ids(tokenizer, text)
                for marker, first in zip(markers, marker_ids, strict=True):
                    if ids(tokenizer, text + marker) != tokenized + first:
                        raise ValueError(f"Opener is not a stable continuation: {marker}")
                pair.append(tokenized)
            pairs.append(pair)
        inputs[phase] = pairs
        inputs[code] = [ids(tokenizer, text) for text in cfg[code]]
    overlap["construction_vs_independent"] = diagnostic.overlap_audit(
        [{"question": " ".join(r[:3])} for r in cfg["construction"]],
        [{"question": " ".join(r[:3])} for r in cfg["independent"]],
    )
    count_pairs = sum(len(seq) for pair in inputs["construction"] for seq in pair)
    construction_tokens = 2 * count_pairs + sum(map(len, inputs["protect_code"]))
    if construction_tokens > cfg["max_construction_input_tokens"]:
        raise ValueError("Exceeded the frozen construction budget")
    frozen = {
        "plan_sha256": sha(PLAN), "script_sha256": sha(Path(__file__)),
        "solver_sha256": sha(Path("src/drydistill/phase_transfer.py")),
        "parent_diagnostic_sha256": sha(diagnostic.LOCK), "source_audit_sha256": sha(SOURCE),
        "inputs": inputs, "overlap": overlap, "marker_ids": [token[0] for token in marker_ids],
        "construction_input_tokens": construction_tokens, "changed_parameter": KEY,
    }
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("The phase-contrast experiment changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, frozen)
    return frozen


def load(role, device):
    name = {"code": "olmo-code", "math31": "olmo-math31"}[role]
    path = pilot.MODELS / name
    for shard, digest in read_json(SOURCE)["sources"][role]["verified_weights_sha256"].items():
        verify(path / shard, digest)
    model, loading = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True, trust_remote_code=False,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Non-strict load of {name}")
    return model.eval().to(device)


def capture(model, sequences, all_keys=False):
    block = model.model.layers[-1]
    tapped = {}

    def hook_down(_, inputs, output):
        tapped["key"] = inputs[0][0] if all_keys else inputs[0][0, -1]
        tapped["raw"] = output[0, -1]

    def hook_final(_, inputs):
        tapped["residual"] = inputs[0][0, -1]

    result = []
    device = model.lm_head.weight.device
    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model, enabled=True))
        stack.callback(block.mlp.down_proj.register_forward_hook(hook_down).remove)
        stack.callback(model.model.norm.register_forward_pre_hook(hook_final).remove)
        for sequence in sequences:
            tokens = torch.tensor([sequence], device=device)
            logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, 0]
            result.append({name: value.float().clone() for name, value in tapped.items()} | {"logits": logits.float()})
    return result


def gaps(rows, marker_ids, count):
    scores = torch.stack([item["logits"][marker_ids] for item in rows])
    return (scores[:, :count].mean(dim=1) - scores[:, count:].mean(dim=1)).view(-1, 2)


def compare_code(before, after):
    result = []
    for base, patched in zip(before, after, strict=True):
        p, q = (r["logits"].double().log_softmax(dim=-1) for r in (base, patched))
        result.append({
            "top1_equal": int(p.argmax()) == int(q.argmax()),
            "kl_nats": float((p.exp() * (p - q)).sum()),
            "top1_log_probability_change": float((q - p)[p.argmax()]),
        })
    return result


def collect_math(model, inputs):
    return {
        split: capture(model, [sequence for pair in inputs[split] for sequence in pair])
        for split in ("construction", "independent")
    }


def contrast_summary(values):
    contrast = values[:, 0] - values[:, 1]
    return {
        "solved_opening_gap": values[:, 0].tolist(),
        "unresolved_opening_gap": values[:, 1].tolist(),
        "solved_minus_unresolved": contrast.tolist(),
        "mean_contrast": float(contrast.mean()),
    }


@torch.inference_mode()
def construct(cfg, device):
    frozen = protocol(cfg)
    inputs = frozen["inputs"]
    marker_ids = frozen["marker_ids"]
    answer_count = len(cfg["answer_openers"])
    if (ARTIFACT / "fusion.json").exists():
        raise FileExistsError(ARTIFACT)

    math = load("math31", device)
    donor = {split: gaps(rows, marker_ids, answer_count) for split, rows in collect_math(math, inputs).items()}
    del math
    gc.collect()
    torch.cuda.empty_cache()
    print("Frozen teacher phase margins measured", flush=True)

    code = load("code", device)
    code_math = collect_math(code, inputs)
    code_fit = capture(code, inputs["protect_code"], all_keys=True)
    code_check = capture(code, inputs["independent_code"])
    fit_rows = code_math["construction"]
    a = gaps(fit_rows, marker_ids, answer_count)
    z = donor["construction"]
    correction = ((z[:, 0] - z[:, 1]) - (a[:, 0] - a[:, 1])).clamp(
        -cfg["target_margin_clip"], cfg["target_margin_clip"]
    )
    positive = fit_rows[::2]
    keys = torch.stack([r["key"] for r in positive])
    protect = torch.cat((
        torch.stack([r["key"] for r in fit_rows[1::2]]),
        *(r["key"] for r in code_fit),
    ))
    head_weight = code.lm_head.weight[marker_ids].float()
    direction = head_weight[:answer_count].mean(dim=0) - head_weight[answer_count:].mean(dim=0)
    post = code.model.layers[-1].post_feedforward_layernorm
    final = code.model.norm
    raw = torch.stack([r["raw"] for r in positive])
    residual = torch.stack([r["residual"] for r in positive])
    at_residual = rmsnorm_vjp(residual, final.weight.float(), final.variance_epsilon, direction)
    gradient = rmsnorm_vjp(raw, post.weight.float(), post.variance_epsilon, at_residual)
    desired = correction[:, None] * gradient / gradient.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
    transform, geometry = protected_solver(
        keys, protect, cfg["protected_singular_relative_floor"], cfg["ridge_relative"]
    )
    original = dict(code.named_parameters())[KEY]
    fitted, trace = fold_into_bf16(
        original, keys, desired, transform, cfg["bf16_correction_passes"], cfg["bf16_correction_fraction"]
    )
    shift = fitted.float() - original.float()
    raw_drift = protect @ shift.T
    geometry |= {
        "raw_fit_targets": correction.tolist(),
        "protected_positions": len(protect),
        "changed_bf16_coordinates": int(shift.count_nonzero()),
        "weight_relative_frobenius": float(shift.norm() / original.float().norm()),
        "initial_desired_response_energy": float(desired.square().sum()),
        "bf16_target_residual_energy_by_pass": trace,
        "bf16_protected_response_rms": float(raw_drift.square().mean().sqrt()),
    }
    original.copy_(fitted)
    patched_math = collect_math(code, inputs)
    patched_fit = capture(code, inputs["protect_code"])
    patched_check = capture(code, inputs["independent_code"])
    audit = {
        "locked_protocol_sha256": sha(LOCK),
        "geometry": geometry,
        "construction_input_tokens": frozen["construction_input_tokens"],
        "independent_input_tokens": {
            "per_model_paired_math": sum(len(seq) for pair in inputs["independent"] for seq in pair),
            "per_model_code_endpoint": sum(map(len, inputs["independent_code"])),
        },
        "phase": {
            split: {
                "math": contrast_summary(donor[split]),
                "code": contrast_summary(gaps(code_math[split], marker_ids, answer_count)),
                "student": contrast_summary(gaps(patched_math[split], marker_ids, answer_count)),
            }
            for split in donor
        },
        "protection": {
            "construction_code": compare_code(code_fit, patched_fit),
            "independent_code": compare_code(code_check, patched_check),
        },
    }
    print("Phase margins", audit["phase"], flush=True)
    write_json(LOCAL, audit)
    export(fitted.cpu().contiguous())


def export(fitted):
    source = Weights(pilot.MODELS / "olmo-code")
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    manifests = WORKSPACE / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    record = {
        "method": "paired_teacher_phase_margin",
        "lock_sha256": sha(LOCK), "local_audit_sha256": sha(LOCAL), "changed_tensors": [KEY],
        "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    fixed = 0
    source_hashes = read_json(SOURCE)["sources"]["code"]["verified_weights_sha256"]
    for shard in sorted(set(source.mapping.values())):
        source_path = source.path / shard
        with safe_open(source_path, framework="pt", device="cpu") as stored:
            keys = stored.keys()
            weights = {key: fitted if key == KEY else stored.get_tensor(key) for key in keys}
            share = (source_path, source_hashes[shard]) if KEY not in weights else None
            _serialize(ARTIFACT, shard, weights, record, shared=share)
            with safe_open(ARTIFACT / shard, framework="pt", device="cpu") as saved:
                for key in keys:
                    if not torch.equal(saved.get_tensor(key), weights[key]):
                        raise ValueError(f"BF16 serialization mismatch for {key}")
                    if key != KEY:
                        fixed += 1
    if fixed != 354 or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("Unexpected changed tensors or parameter count")
    record["fixed_tensors_bitwise"] = fixed
    finalize(NAME, source, ARTIFACT, {"results": str(manifests)}, record)
    print("Sealed candidate", record["total_parameters"], sha(ARTIFACT / "fusion.json"), flush=True)


def run(cfg, device):
    protocol(cfg)
    manifest = read_json(ARTIFACT / "fusion.json")
    verify(LOCK, manifest["lock_sha256"])
    verify(LOCAL, manifest["local_audit_sha256"])
    for shard, digest in manifest["shards"].items():
        verify(ARTIFACT / shard, digest)
    for link, target in (
        (WORKSPACE / "data", Path("data")),
        (WORKSPACE / "configs", Path("configs")),
        (WORKSPACE / "artifacts/f" / NAME, ARTIFACT),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(target.resolve(), target_is_directory=True)
        except FileExistsError:
            if link.resolve() != target.resolve():
                raise
    folder = WORKSPACE / "results/generation" / NAME
    if (folder / "diag.jsonl").exists() and not (folder / "diag.done.json").exists():
        raise ValueError("Archive partial outputs before a clean run")
    batch = read_json(diagnostic.LOCK)["archived_code_settings"]["batch"]
    with decoder_layer_rope(), chdir(WORKSPACE):
        return generate(NAME, "diag", device, batch)


def report(cfg):
    protocol(cfg)
    setup = read_json(diagnostic.LOCK)
    frozen = read_json(diagnostic.PLAN)
    refs = read_json(diagnostic.SCORES)["tasks"]
    folder = WORKSPACE / "results/generation" / NAME
    artifact = ARTIFACT / "fusion.json"
    verify(LOCK, read_json(artifact)["lock_sha256"])
    state = read_json(folder / "diag.done.json")
    verify(folder / "diag.jsonl", state["sha256"])
    if read_json(folder / "diag.config.json") != dict(
        setup["archived_code_settings"], name=NAME, model_hash=sha(artifact)
    ) or (state["resumed"], state["count"], state["parameters"]) != (0, 64, 7_298_011_136):
        raise ValueError("The candidate used different diagnostics")
    rows = [json.loads(line) for line in (folder / "diag.jsonl").read_text().splitlines()]
    expected = {(task, name) for task, names in setup["diagnostic_ids"].items() for name in names}
    if len(rows) != len(expected) or {(entry["task"], entry["id"]) for entry in rows} != expected:
        raise ValueError("Diagnostic inputs changed")
    student = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in rows}
    tasks = {}
    for task, names in setup["diagnostic_ids"].items():
        references = {r["olmo-code"]["id"]: r for r in refs[task]["rows"]}
        paired = {key: references[key] | {NAME: student[key]} for key in names}
        rng = np.random.default_rng(frozen["bootstrap_seed"])
        indexes = rng.integers(0, len(names), size=(frozen["bootstrap_reps"], len(names)))
        metrics = {}
        for metric in frozen["math_metrics"] if task == "gsm_diag" else ("executed",):
            scores = {
                model: [pilot.passed(paired[key][model], metric) for key in names]
                for model in ("olmo-code", "olmo-math31", NAME)
            }
            metrics[metric] = {
                "correct": {name: sum(value) for name, value in scores.items()},
                "paired_vs_code": diagnostic.paired(scores[NAME], scores["olmo-code"], indexes),
                "paired_vs_math": diagnostic.paired(scores[NAME], scores["olmo-math31"], indexes),
            }
        tasks[task] = {"metrics": metrics, "rows": paired}
    passed = all(tasks[task]["metrics"][metric]["correct"][NAME] >= cfg["diagnostic_gate"][task]
                 for task, metric in (("gsm_diag", "numeric_fallback"), ("mbpp_diag", "executed")))
    write_json(SCORES, {
        "lock_sha256": sha(LOCK), "model_manifest_sha256": sha(artifact),
        "output_sha256": state["sha256"], "tasks": tasks, "diagnostic_gate": passed,
    })
    print({task: r["metrics"] for task, r in tasks.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        protocol(cfg)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "run":
        run(cfg, args.device)
    else:
        report(cfg)

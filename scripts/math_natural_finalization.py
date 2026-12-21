"""Audit native math completion and test an exact Math/Code readout crossover."""

import argparse
import ast
import gc
import json
import operator
import re
from contextlib import chdir
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, check_sources, finalize
from drydistill.generation import load_rows, prompt
from drydistill.generation import run as generate
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision as revision
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_natural_finalization.json")
SCRIPT = Path("scripts/math_natural_finalization.py")
LOCK = REPORTS / "math_natural_finalization_lock.json"
TRACE = REPORTS / "math_natural_finalization_trace.json"
READOUT = REPORTS / "math_natural_finalization_readout.json"
SCORES = REPORTS / "math_natural_finalization_scores.json"
ROOT = Path("results/ifeval_fusion/math_natural_finalization")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_natural_finalization")
NUMBER = r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
VALUE = rf"\$?\s*(?P<value>{NUMBER})"
OPS = r"\s*[+\-−*×/÷]\s*"
CALC = re.compile(rf"(?P<expr>{NUMBER}(?:{OPS}{NUMBER}){{1,8}})\s*=\s*{VALUE}")
TENTATIVE = re.compile(
    rf"\b(?:the (?:final )?answer (?:is|should be)|the (?:total|result|difference) (?:is|should be)|"
    rf"(?:this|that) (?:gives|leaves)|which (?:gives|equals))\s+{VALUE}",
    re.IGNORECASE,
)
FINAL = re.compile(
    rf"(?:^|\n)[ \t]*(?:\*\*)?(?:Answer[ \t]*:|Final answer[ \t]*:|The final answer is|####)"
    rf"[ \t]*(?:\*\*)?{VALUE}|\\boxed\{{\s*\$?\s*(?P<boxed>{NUMBER})\s*\}}",
    re.IGNORECASE,
)
BINOP = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def freeze(cfg):
    verify(diagnostic.LOCK, cfg["teacher_development_lock_sha256"])
    verify(diagnostic.SCORES, cfg["teacher_development_scores_sha256"])
    verify(revision.SCORES, cfg["small_revision_scores_sha256"])
    diagnostic.freeze(read_json(diagnostic.PLAN))
    for alias, receipt in cfg["teachers"].items():
        verify(revision.MODELS / alias / "source.json", receipt)
    aliases = list(cfg["teachers"])
    tokenizers = [Tokenizer.from_file(str(revision.MODELS / name / "tokenizer.json")) for name in aliases]
    a, b = tokenizers
    changed = [i for i in range(a.get_vocab_size()) if a.id_to_token(i) != b.id_to_token(i)]
    if changed != cfg["changed_reserved_ids"]:
        raise ValueError("source vocabulary IDs differ from the fixed readout row rule")
    expected = {
        "plan_sha256": sha(PLAN),
        "script_sha256": sha(SCRIPT),
        "calibration_tokens": 0,
        "teacher_source_manifest_sha256": cfg["teachers"],
        "reserved_readout_rows_from_code": changed,
        "teacher_development_scores_sha256": cfg["teacher_development_scores_sha256"],
        "small_revision_scores_sha256": cfg["small_revision_scores_sha256"],
    }
    if LOCK.exists() and read_json(LOCK) != expected:
        raise ValueError("readout comparison was modified after freeze")
    if not LOCK.exists():
        write_json(LOCK, expected)
    return expected


def arithmetic(expr):
    text = expr.translate(str.maketrans({"×": "*", "÷": "/", "−": "-", ",": ""}))

    def reduce(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](reduce(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP:
            return BINOP[type(node.op)](reduce(node.left), reduce(node.right))
        raise ValueError("nonarithmetic expression")

    try:
        return reduce(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None


def events(text, answer):
    target = Fraction(answer.replace(",", ""))
    found = []
    for detector, category in (
        (CALC, "verified_equation"),
        (TENTATIVE, "stated_conclusion"),
        (FINAL, "explicit_final"),
    ):
        for match in detector.finditer(text):
            raw = match.group("value") or match.groupdict().get("boxed")
            try:
                value = Fraction(raw.replace(",", ""))
            except ValueError:
                continue
            if category == "verified_equation" and arithmetic(match.group("expr")) != value:
                continue
            if value != target:
                continue
            end = match.end()
            if text[end : end + 1] == ".":
                end += 1
            found.append(
                {"category": category, "start": match.start(), "end": end, "text": text[match.start() : end]}
            )
    return sorted(found, key=lambda e: (e["end"], e["category"] != "explicit_final", e["start"]))


def archived(cfg):
    old = read_json(diagnostic.SCORES)["output_hashes"]
    paths = {
        "olmo-code": Path(read_json(diagnostic.PLAN)["code_reference"]) / "diag.jsonl",
        "olmo-math31": diagnostic.OUT / "olmo-math31/diag.jsonl",
    }
    main = {}
    for name, p in paths.items():
        verify(p, old[name]["diag.jsonl"])
        main[name] = {
            r["id"]: r for line in p.read_text().splitlines() if (r := json.loads(line))["task"] == "gsm_diag"
        }
    cohorts = {"original32_512": (load_rows("gsm_diag"), main)}
    small = read_json(revision.SCORES)["arms"]
    fixed = read_json(revision.baseline.LOCK)["evaluation_only_samples"]["math"]
    for budget in ("math512", "math2048"):
        rs = {}
        for name in cfg["teachers"]:
            folder = revision.OUT if name == "olmo-math31" else revision.ARCHIVED
            p = folder / f"{name}_{budget}.json"
            verify(p, small[budget]["raw_output_sha256"][name])
            rs[name] = {x["id"]: x for x in read_json(p)["rows"]}
        cohorts[f"pilot6_{budget}"] = fixed, rs
    return cohorts


def trace(cfg):
    freeze(cfg)
    tokenizer = Tokenizer.from_file(read_json(revision.baseline.GENERATION)["tokenizer"])
    out = {}
    for cohort, (fixed, logs) in archived(cfg).items():
        by_teacher = {}
        for alias, rows in logs.items():
            scanned = []
            for r in fixed:
                row = rows[r["id"]]
                text = row["text"]
                found = events(text, r["answer"])
                first = found[0] if found else None
                final = next((e for e in found if e["category"] == "explicit_final"), None)
                entry_token = (
                    len(tokenizer.encode(text[: first["end"]], add_special_tokens=False).ids)
                    if first
                    else None
                )
                final_token = (
                    len(tokenizer.encode(text[: final["end"]], add_special_tokens=False).ids)
                    if final
                    else None
                )
                scanned.append(
                    {
                        "id": r["id"],
                        "finish": row["finish"],
                        "tokens": row["tokens"],
                        "official_numeric_correct": bool(row["correct"]),
                        "first_supported_correct": first,
                        "first_supported_correct_tokens": entry_token,
                        "explicit_correct_final": final,
                        "explicit_correct_final_tokens": final_token,
                    }
                )
            by_teacher[alias] = scanned
        out[cohort] = by_teacher
    write_json(TRACE, {"lock_sha256": sha(LOCK), "fixed_trace_groups": out})
    print(
        "Natural trajectory audit",
        {
            key: {
                name: (
                    sum(bool(x["first_supported_correct"]) for x in rows),
                    sum(bool(x["explicit_correct_final"]) for x in rows),
                )
                for name, rows in rs.items()
            }
            for key, rs in out.items()
        },
        flush=True,
    )
    return out


def export(cfg):
    lock = freeze(cfg)
    code, math = [Weights(revision.MODELS / name) for name in cfg["teachers"]]
    base = Weights(revision.MODELS / "olmo-base")
    for source in (code, math):
        check_sources(source, source, base)
    name, folder = cfg["candidate"], ARTIFACTS / cfg["candidate"]
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "fusion.json"
    if receipt.exists():
        verify(LOCK, read_json(receipt)["lock_sha256"])
        return
    replacement = {key: math.tensor(key, "cpu").clone() for key in cfg["copied_weights"]}
    ids = lock["reserved_readout_rows_from_code"]
    replacement["lm_head.weight"][ids] = code.tensor("lm_head.weight", "cpu")[ids]
    record = {
        "method": name,
        "lock_sha256": sha(LOCK),
        "calibration_tokens": 0,
        "copied_weights": cfg["copied_weights"],
        "reserved_readout_rows_from_code": ids,
        "source_manifest_sha256": cfg["teachers"],
        "shards": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    for shard, digest in code.provenance()["weights"].items():
        with safe_open(code.path / shard, framework="pt", device="cpu") as store:
            keys = store.keys()
            if replacement.keys() & set(keys):
                weights = {
                    key: replacement[key] if key in replacement else store.get_tensor(key) for key in keys
                }
                _serialize(folder, shard, weights, record)
                with safe_open(folder / shard, framework="pt", device="cpu") as output:
                    for key in keys:
                        actual = output.get_tensor(key)
                        if actual.dtype != torch.bfloat16 or not torch.equal(
                            actual.view(torch.int16), weights[key].view(torch.int16)
                        ):
                            raise ValueError(f"unexpected BF16 content at {key}")
            else:
                path = folder / shard
                if not path.exists():
                    path.symlink_to((code.path / shard).resolve())
                if path.resolve() != (code.path / shard).resolve():
                    raise ValueError(f"unexpected immutable source at {path}")
                record["shards"][shard] = digest
                for key in keys:
                    tensor = store.get_tensor(key)
                    record["index"]["weight_map"][key] = shard
                    record["index"]["metadata"]["total_parameters"] += tensor.numel()
                    record["index"]["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
    if record["index"]["metadata"]["total_parameters"] != cfg["parameter_count"]:
        raise ValueError("parameter inventory changed")
    summary = ROOT / "manifests"
    summary.mkdir(parents=True, exist_ok=True)
    finalize(name, code, folder, {"results": str(summary)}, record)
    print("readout checkpoint sealed", sha(receipt), flush=True)


def frozen_forward_positions(cfg):
    chronology = read_json(TRACE)
    verify(LOCK, chronology["lock_sha256"])
    rows, logs = archived(cfg)["original32_512"]
    prompts = {r["id"]: prompt(r, read_json(revision.baseline.GENERATION))[0] for r in rows}
    tokenizer = Tokenizer.from_file(read_json(revision.baseline.GENERATION)["tokenizer"])
    choices = {k: tokenizer.encode(v, add_special_tokens=False).ids for k, v in cfg["readout_choice"].items()}
    split = next(i for i, x in enumerate(zip(*choices.values())) if len(set(x)) > 1)
    prefix = choices["finish"][:split]
    ids = [choices[k][split] for k in ("finish", "recheck")]
    contexts = []
    for alias, variants in chronology["fixed_trace_groups"]["original32_512"].items():
        for item in variants:
            source = logs[alias][item["id"]]["text"]
            first = item["first_supported_correct"]
            final = item["explicit_correct_final"]
            for stage, event in (("correct_midtrace", first), ("explicit_final", final)):
                if event is None or (stage == "correct_midtrace" and event["category"] == "explicit_final"):
                    continue
                text = source[: event["end"]]
                tokens = tokenizer.encode(prompts[item["id"]] + text, add_special_tokens=False).ids
                if stage == "correct_midtrace":
                    tokens += prefix
                contexts.append(
                    {
                        "stage": stage,
                        "trajectory_teacher": alias,
                        "original_id": item["id"],
                        "prefix_ids": tokens,
                        "finish": item["finish"],
                    }
                )
    return contexts, ids


def use_readout(state, module, head_weights):
    return torch.nn.functional.linear(module(state), head_weights).float()


@torch.inference_mode()
def crossover(cfg, device):
    lock = freeze(cfg)
    contexts, choices = frozen_forward_positions(cfg)
    stops = read_json(revision.baseline.GENERATION)["stops"]
    results = []
    aliases = list(cfg["teachers"])
    for alias, other in (aliases, aliases[::-1]):
        model = load_model(revision.MODELS / alias, device)
        native_norm = model.model.norm
        transfer = Weights(revision.MODELS / other)
        remote_gain = transfer.tensor("model.norm.weight", device)
        remote_head = transfer.tensor("lm_head.weight", device).clone()
        preserved = lock["reserved_readout_rows_from_code"]
        remote_head[preserved] = model.lm_head.weight[preserved]
        alternative_norm = type(native_norm)(model.config.hidden_size, eps=model.config.rms_norm_eps).to(
            device=device, dtype=torch.bfloat16
        )
        alternative_norm.weight.copy_(remote_gain)
        capture = []

        def remember(_module, args, captured=capture):
            if args[0].ndim == 3:
                captured.append(args[0][0, -1].detach().clone())

        handle = native_norm.register_forward_pre_hook(remember)
        try:
            with olmo_layer_rope(model):
                for item in contexts:
                    capture.clear()
                    tokens = torch.tensor([item["prefix_ids"]], device=device)
                    native = model(tokens, use_cache=False, logits_to_keep=1).logits[0, 0].float()
                    if len(capture) != 1:
                        raise ValueError("unexpected normalized readout input count")
                    state = capture[0]
                    native_replay = use_readout(state, native_norm, model.lm_head.weight)
                    torch.testing.assert_close(native_replay, native, rtol=1e-3, atol=0.025)
                    swap = use_readout(state, alternative_norm, remote_head)
                    if item["stage"] == "correct_midtrace":
                        quartet = {
                            "own_margin": float(native[choices[0]] - native[choices[1]]),
                            "cross_margin": float(swap[choices[0]] - swap[choices[1]]),
                        }
                    else:

                        def margin(logits):
                            non_stop = logits.clone()
                            non_stop[stops] = -torch.inf
                            return float(logits[stops].logsumexp(0) - non_stop.max())

                        quartet = {"own_margin": margin(native), "cross_margin": margin(swap)}
                    results.append(
                        {
                            **{k: v for k, v in item.items() if k != "prefix_ids"},
                            "state_model": alias,
                            "cross_readout": other,
                            "prefix_tokens": len(item["prefix_ids"]),
                            **quartet,
                        }
                    )
        finally:
            handle.remove()
        print(alias, "cross-readout", len(contexts), "natural prefix positions", flush=True)
        del model, native_norm, remote_head, alternative_norm, remote_gain
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        READOUT,
        {
            "lock_sha256": sha(LOCK),
            "trace_sha256": sha(TRACE),
            "choices_at_first_distinct_token": choices,
            "participants": aliases,
            "contexts": contexts,
            "results": results,
        },
    )


def run(cfg, device):
    freeze(cfg)
    name = cfg["candidate"]
    folder = ARTIFACTS / name
    receipt = read_json(folder / "fusion.json")
    verify(LOCK, receipt["lock_sha256"])
    for path, checksum in receipt["shards"].items():
        verify(folder / path, checksum)
    for link, target in (
        (ROOT / "data", Path("data")),
        (ROOT / "configs", Path("configs")),
        (ROOT / "artifacts/f" / name, folder),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target.resolve(), target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError(f"bad candidate workspace path {link}")
    parent = ROOT / "results/generation" / name
    if (parent / "diag.jsonl").exists() and not (parent / "diag.done.json").exists():
        raise ValueError("preserve partial output before a clean diagnostic")
    batch = read_json(diagnostic.LOCK)["archived_code_settings"]["batch"]
    with decoder_layer_rope(), chdir(ROOT):
        return generate(name, "diag", device, batch)


def report(cfg):
    freeze(cfg)
    name = cfg["candidate"]
    folder = ROOT / "results/generation" / name
    candidate_receipt = ARTIFACTS / name / "fusion.json"
    done = read_json(folder / "diag.done.json")
    if (done["resumed"], done["count"], done["parameters"]) != (0, 64, cfg["parameter_count"]):
        raise ValueError("partial or mismatched diagnostic")
    path = folder / "diag.jsonl"
    verify(path, done["sha256"])
    expected = dict(
        read_json(diagnostic.LOCK)["archived_code_settings"], name=name, model_hash=sha(candidate_receipt)
    )
    if expected != read_json(folder / "diag.config.json"):
        raise ValueError("frozen development protocol changed")
    outputs = {
        r["id"]: {k: v for k, v in r.items() if k != "text"}
        for line in path.read_text().splitlines()
        if (r := json.loads(line))
    }
    references = read_json(diagnostic.SCORES)["tasks"]
    plan = read_json(diagnostic.PLAN)
    result = {}
    for task, earlier in references.items():
        rows = [{**r, name: outputs[r["olmo-code"]["id"]]} for r in earlier["rows"]]
        rng = np.random.default_rng(plan["bootstrap_seed"])
        random = rng.integers(0, len(rows), size=(plan["bootstrap_reps"], len(rows)))
        metrics = {}
        for label in plan["math_metrics"] if task == "gsm_diag" else ("executed",):
            values = {
                alias: [revision.passed(r[alias], label) for r in rows] for alias in (*cfg["teachers"], name)
            }
            metrics[label] = {
                "counts": {k: sum(v) for k, v in values.items()},
                "candidate_vs_code": diagnostic.paired(values[name], values["olmo-code"], random),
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
            "candidate_manifest_sha256": sha(candidate_receipt),
            "raw_output_sha256": done["sha256"],
            "tasks": result,
        },
    )
    print({task: data["metrics"] for task, data in result.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "trace", "export", "crossover", "run", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "trace":
        trace(cfg)
    elif args.action == "export":
        export(cfg)
    elif args.action == "crossover":
        crossover(cfg, args.device)
    elif args.action == "run":
        run(cfg, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()

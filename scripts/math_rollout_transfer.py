"""Fold a teacher's answer-entry and stop margins on verified natural rollouts."""

import argparse
import gc
import json
import re
from contextlib import chdir
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import early_stop, load_rows, prompt
from drydistill.generation import run as generate
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.phase_transfer import fold_into_bf16, protected_solver, rmsnorm_vjp
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import arithmetic, events

PLAN = Path("configs/math_rollout_transfer.json")
LOCK = REPORTS / "math_rollout_transfer_lock.json"
FIT = REPORTS / "math_rollout_transfer_fit.json"
LOCAL = REPORTS / "math_rollout_transfer_probes.json"
SCORES = REPORTS / "math_rollout_transfer_scores.json"
NAME = "math31-native-rollout-phase-on-code"
ARTIFACT = Path("/tmp/dry_disutil_20261218/math_rollout_transfer") / NAME
WORKSPACE = Path("results/ifeval_fusion/math_rollout_transfer")
INITIAL_LOCK = REPORTS / "math_rollout_transfer_initial_lock.json"
KEY = "model.layers.31.mlp.down_proj.weight"
WORD_EQUATION = re.compile(
    r"(?<![\w.])(?P<expr>[-+]?\d[\d,]*(?:\.\d+)?(?:\s*[+\-*/×÷−]\s*[-+]?\d[\d,]*(?:\.\d+)?)+)"
    r"\s+(?:is|equals|gives)\s+(?P<value>[-+]?\d[\d,]*(?:\.\d+)?)(?!\d)"
)


class WitnessTokenizer:
    """Keep the exact last generated token sequence without retokenizing it."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = ()

    def decode(self, ids, **kwargs):
        self.ids = tuple(ids)
        return self.tokenizer.decode(ids, **kwargs)


def freeze(cfg):
    older = phase.protocol(read_json(phase.PLAN))
    policy = read_json(diagnostic.LOCK)["archived_code_settings"]
    tok = Tokenizer.from_file(policy["config"]["tokenizer"])
    rows = []
    for i, (problem, answer) in enumerate(cfg["stories"]):
        row = {"id": f"rollout-fit-{i:02d}", "task": "gsm_diag", "question": problem, "answer": str(answer)}
        text, _ = prompt(row, policy["config"])
        rows.append(dict(row, prompt_ids=phase.ids(tok, text)))
    baseline = [r for name in ("gsm_diag", "gsm8k", "mbpp_diag", "humaneval") for r in load_rows(name)]
    old_fit = read_json(phase.PLAN)
    previous = [
        {"question": story + " " + question} for split in ("construction", "independent")
        for story, a, b, _ in old_fit[split] for question in (a, b)
    ]
    svamp = [
        {"question": r["Body"] + " " + r["Question"]} for r in read_json(Path("data/diagnostics/svamp.json"))
    ]
    frozen = {
        "script_sha256": sha(__file__), "config_sha256": sha(PLAN),
        "earlier_solver_sha256": sha(Path("src/drydistill/phase_transfer.py")),
        "source_audit_sha256": sha(phase.SOURCE), "diagnostic_lock_sha256": sha(diagnostic.LOCK),
        "rows": rows, "overlap": diagnostic.overlap_audit(rows, baseline + previous + svamp),
        "code_protection": older["inputs"]["protect_code"], "code_holdout": older["inputs"]["independent_code"],
        "entry_words": [phase.ids(tok, word)[0] for word in ("The", "Let")],
        "generation_config": policy["config"],
    }
    verify(INITIAL_LOCK, cfg["initial_lock_sha256"])
    verify(WORKSPACE / "rollouts.json", cfg["archived_rollouts_sha256"])
    if rows != read_json(INITIAL_LOCK)["rows"]:
        raise ValueError("The original training prompts changed")
    frozen |= {"initial_construction_lock_sha256": cfg["initial_lock_sha256"],
               "reused_training_rollouts_sha256": cfg["archived_rollouts_sha256"]}
    if frozen["entry_words"] != [791, 10267]:
        raise ValueError("The locked entry-token IDs changed")
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("The natural rollout experiment changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, frozen)
    return frozen, tok


def locate(row, trace, tokenizer, cfg):
    generated = trace["generated_ids"]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    good = events(text, row["answer"])
    for match in WORD_EQUATION.finditer(text):
        target = Fraction(match.group("value").replace(",", ""))
        if target == Fraction(row["answer"]) and arithmetic(match.group("expr")) == target:
            good.append({"category": "verified_word_equation", "start": match.start(),
                         "end": match.end(), "text": match.group()})
    good.sort(key=lambda item: item["end"])
    evidence = next((item for item in good if item["category"] != "explicit_final"), None)
    if evidence is None:
        return None
    later = next((item for item in good if item["category"] == "explicit_final"), None)
    if later is not None and later["start"] <= evidence["end"]:
        return None
    target = text[:evidence["end"]]
    end = next((i for i in range(1, min(len(generated), cfg["ready_token_limit"]) + 1)
                if tokenizer.decode(generated[:i], skip_special_tokens=False).startswith(target)), None)
    if end is None or end <= cfg["pre_evidence_tokens"]:
        return None
    ready = row["prompt_ids"] + generated[:end]
    prior = row["prompt_ids"] + generated[:end - cfg["pre_evidence_tokens"]]
    terminal = None
    if later is not None:
        stopping = text[:later["end"]]
        limit = min(len(generated), end + 48)
        end_answer = next((i for i in range(end, limit + 1)
                           if tokenizer.decode(generated[:i], skip_special_tokens=False).startswith(stopping)), None)
        if end_answer is not None:
            terminal = row["prompt_ids"] + generated[:end_answer]
    return {
        "id": row["id"], "evidence": evidence, "ready": ready, "earlier": prior,
        "terminal": terminal or (ready + phase.ids(tokenizer, f"\n\nThe final answer is {row['answer']}.")),
        "terminal_is_natural": terminal is not None,
    }


def collect_rollouts(model, frozen, tokenizer, cfg):
    with decoder_layer_rope():
        dec = Decoder(model, batch=len(frozen["rows"]), context=frozen["generation_config"]["cache_length"])
        witness = WitnessTokenizer(tokenizer)
        items = [(row, row["prompt_ids"], cfg["rollout_tokens"]) for row in frozen["rows"]]
        traces = {}
        for row, text, count, finish in dec.generate(items, frozen["generation_config"]["stops"], witness, early_stop):
            if len(witness.ids) != count or tokenizer.decode(witness.ids, skip_special_tokens=False) != text:
                raise ValueError("The recorded tokens were not the emitted rollout")
            traces[row["id"]] = {"text": text, "generated_ids": list(witness.ids), "finish": finish}
    return traces


def margins(logits, entry, stops):
    entry_rows = logits[::2]
    terminal_rows = logits[1::2]
    keep = terminal_rows.clone()
    keep[:, stops] = -torch.inf
    competitors = keep.argmax(dim=1)
    stop_values = terminal_rows[:, stops]
    return (
        entry_rows[:, entry[0]] - entry_rows[:, entry[1]],
        stop_values.logsumexp(dim=1) - keep.amax(dim=1),
        competitors,
        stop_values.softmax(dim=1),
    )


@torch.inference_mode()
def construct(cfg, device):
    frozen, tok = freeze(cfg)
    if (ARTIFACT / "fusion.json").exists():
        raise FileExistsError(ARTIFACT)
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    code = phase.load("code", device)
    traces = read_json(WORKSPACE / "rollouts.json")
    located = [locate(row, traces[row["id"]], tok, cfg) for row in frozen["rows"]]
    code_tokens = sum(map(len, frozen["code_protection"]))
    semantic_rollout = sum(len(row["prompt_ids"]) + len(traces[row["id"]]["generated_ids"])
                           for row in frozen["rows"])
    fit, running = [], semantic_rollout + code_tokens
    for example in (item for item in located if item is not None):
        needed = 2 * (len(example["ready"]) + len(example["terminal"])) + len(example["earlier"])
        if running + needed <= cfg["max_construction_input_tokens"]:
            fit.append(example)
            running += needed
        if len(fit) == cfg["max_fit_stories"]:
            break
    if not fit:
        raise ValueError("No verified evidence preceded a final line in the registered trajectories")
    positive = [pair[key] for pair in fit for key in ("ready", "terminal")]
    negative = [pair["earlier"] for pair in fit]
    inputs = {
        "code_natural_rollout": semantic_rollout, "paired_teacher_and_anchor_replay": 2 * sum(map(len, positive)),
        "code_and_pre_evidence_protection": sum(map(len, negative + frozen["code_protection"])),
    }
    if sum(inputs.values()) > cfg["max_construction_input_tokens"]:
        raise ValueError(f"The constructed states exceed the frozen calibration budget: {inputs}")
    write_json(FIT, {
        "lock_sha256": sha(LOCK), "natural_rollouts_sha256": sha(WORKSPACE / "rollouts.json"),
        "fit": fit, "eligible_stories": sum(item is not None for item in located),
        "construction_input_tokens": inputs,
    })
    print("Natural evidence located", len(fit), inputs, flush=True)

    math = phase.load("math31", device)
    teacher_logits = torch.stack([r["logits"] for r in phase.capture(math, positive)])
    del math
    gc.collect()
    torch.cuda.empty_cache()
    code_rows = phase.capture(code, positive)
    early = phase.capture(code, negative)
    code_guard = phase.capture(code, frozen["code_protection"], all_keys=True)
    independent = phase.capture(code, frozen["code_holdout"])
    entry, stops = frozen["entry_words"], frozen["generation_config"]["stops"]
    logits = torch.stack([r["logits"] for r in code_rows])
    a_entry, a_stop, competitor, probability = margins(logits, entry, stops)
    t_entry, t_stop, _, _ = margins(teacher_logits, entry, stops)
    gain_entry = (t_entry - a_entry).clamp(0, cfg["entry_gap_cap"])
    stop_target = t_stop.clamp(max=cfg["stop_training_margin_limit"])
    gain_stop = (stop_target - a_stop).clamp(0, cfg["stop_gap_cap"])
    head = code.lm_head.weight
    entry_direction = head[entry[0]].float() - head[entry[1]].float()
    stop_direction = probability @ head[stops].float() - head[competitor].float()
    logits_direction = torch.stack((entry_direction.expand_as(stop_direction), stop_direction), dim=1).flatten(0, 1)
    target = torch.stack((gain_entry, gain_stop), dim=1).flatten()

    block = code.model.layers[-1].post_feedforward_layernorm
    final = code.model.norm
    residual = torch.stack([r["residual"] for r in code_rows])
    raw = torch.stack([r["raw"] for r in code_rows])
    through_final = rmsnorm_vjp(residual, final.weight.float(), final.variance_epsilon, logits_direction)
    grad = rmsnorm_vjp(raw, block.weight.float(), block.variance_epsilon, through_final)
    desired = target[:, None] * grad / grad.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
    keys = torch.stack([r["key"] for r in code_rows])
    guard = torch.cat((torch.stack([r["key"] for r in early]), *(row["key"] for row in code_guard)))
    operator, geometry = protected_solver(keys, guard, cfg["rank_floor"], cfg["ridge_relative"])
    weight = dict(code.named_parameters())[KEY]
    patch, trace = fold_into_bf16(weight, keys, desired, operator, cfg["bf16_passes"], cfg["bf16_step"])
    move = patch.float() - weight.float()
    geometry |= {
        "protected_positions": len(guard), "bf16_changed_coordinates": int(move.count_nonzero()),
        "relative_weight_movement": float(move.norm() / weight.float().norm()),
        "native_grid_squared_residuals": trace,
        "actual_guard_response_rms": float((guard @ move.T).square().mean().sqrt()),
    }
    weight.copy_(patch)
    revised = torch.stack([r["logits"] for r in phase.capture(code, positive)])
    revised_entry, revised_stop, _, _ = margins(revised, entry, stops)
    report = {
        "lock_sha256": sha(LOCK), "fit_sha256": sha(FIT), "geometry": geometry,
        "entry": {"code": a_entry.tolist(), "math": t_entry.tolist(),
                  "requested_change": gain_entry.tolist(), "student": revised_entry.tolist()},
        "stop": {"code": a_stop.tolist(), "math": t_stop.tolist(),
                 "requested_change": gain_stop.tolist(), "student": revised_stop.tolist()},
        "independent_code": phase.compare_code(independent, phase.capture(code, frozen["code_holdout"])),
    }
    write_json(LOCAL, report)
    export(patch.cpu(), sum(inputs.values()))
    print("Fitted native rollout margins", report, flush=True)


def export(patch, inputs):
    source = Weights(phase.pilot.MODELS / "olmo-code")
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    manifest = WORKSPACE / "manifests"
    manifest.mkdir(parents=True, exist_ok=True)
    record = {
        "method": NAME, "lock_sha256": sha(LOCK), "fit_sha256": sha(FIT),
        "local_sha256": sha(LOCAL), "construction_input_tokens": inputs, "updated_tensors": [KEY],
        "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    source_shards = read_json(phase.SOURCE)["sources"]["code"]["verified_weights_sha256"]
    fixed = 0
    for shard in sorted(set(source.mapping.values())):
        with safe_open(source.path / shard, framework="pt", device="cpu") as file:
            keys = file.keys()
            tensors = {key: patch if key == KEY else file.get_tensor(key) for key in keys}
            shared = (source.path / shard, source_shards[shard]) if KEY not in tensors else None
            _serialize(ARTIFACT, shard, tensors, record, shared=shared)
            with safe_open(ARTIFACT / shard, framework="pt", device="cpu") as written:
                for key, tensor in tensors.items():
                    if not torch.equal(written.get_tensor(key), tensor):
                        raise ValueError(f"BF16 write diverged for {key}")
                    fixed += key != KEY
    if fixed != 354 or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("Unexpected parameter or unaffected tensor count")
    record["fixed_tensors_bitwise"] = fixed
    finalize(NAME, source, ARTIFACT, {"results": str(manifest)}, record)


def run(cfg, device):
    freeze(cfg)
    record = read_json(ARTIFACT / "fusion.json")
    for path, name in ((LOCK, "lock_sha256"), (FIT, "fit_sha256"), (LOCAL, "local_sha256")):
        verify(path, record[name])
    for shard, digest in record["shards"].items():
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
    path = WORKSPACE / "results/generation" / NAME
    if (path / "diag.jsonl").exists() and not (path / "diag.done.json").exists():
        raise ValueError("Preserve the incomplete rollout diagnosis before a clean run")
    batch = read_json(diagnostic.LOCK)["archived_code_settings"]["batch"]
    with decoder_layer_rope(), chdir(WORKSPACE):
        return generate(NAME, "diag", device, batch)


def report(cfg):
    freeze(cfg)
    predicted = WORKSPACE / "results/generation" / NAME
    lock = read_json(diagnostic.LOCK)
    policy = read_json(diagnostic.PLAN)
    previous = read_json(REPORTS / "math_phase_the_let_scores.json")["tasks"]
    done = read_json(predicted / "diag.done.json")
    verify(predicted / "diag.jsonl", done["sha256"])
    manifest = ARTIFACT / "fusion.json"
    if read_json(predicted / "diag.config.json") != dict(
        lock["archived_code_settings"], name=NAME, model_hash=sha(manifest)
    ) or (done["resumed"], done["count"], done["parameters"]) != (0, 64, 7_298_011_136):
        raise ValueError("The numerical diagnostics differ from the reference")
    rows = [json.loads(line) for line in (predicted / "diag.jsonl").read_text().splitlines()]
    expected = {(task, item) for task, ids in lock["diagnostic_ids"].items() for item in ids}
    if len(rows) != len(expected) or {(r["task"], r["id"]) for r in rows} != expected:
        raise ValueError("The diagnostic pairing inventory changed")
    by_id = {r["id"]: {key: value for key, value in r.items() if key != "text"} for r in rows}
    controls = ("olmo-code", "olmo-math31", "math31-the-let-phase-on-code")
    tasks = {}
    for task, ids in lock["diagnostic_ids"].items():
        archived = previous[task]["rows"]
        rng = np.random.default_rng(policy["bootstrap_seed"])
        sampled = rng.integers(0, len(ids), size=(policy["bootstrap_reps"], len(ids)))
        results = {}
        for metric in policy["math_metrics"] if task == "gsm_diag" else ("executed",):
            values = {key: [phase.pilot.passed(archived[i][key], metric) for i in ids] for key in controls}
            values[NAME] = [phase.pilot.passed(by_id[i], metric) for i in ids]
            results[metric] = {
                "totals": {name: sum(y) for name, y in values.items()},
                "vs_control": {name: diagnostic.paired(values[NAME], values[name], sampled) for name in controls},
            }
        tasks[task] = {"metrics": results, "rows": {i: archived[i] | {NAME: by_id[i]} for i in ids}}
    passes = all(tasks[task]["metrics"][metric]["totals"][NAME] >= cfg["diagnostic_gate"][task]
                 for task, metric in (("gsm_diag", "numeric_fallback"), ("mbpp_diag", "executed")))
    write_json(SCORES, {
        "lock_sha256": sha(LOCK), "manifest_sha256": sha(manifest), "diagnostic_output_sha256": done["sha256"],
        "passes_diagnostic_gate": passes, "tasks": tasks,
    })
    print({task: {m: row["totals"] for m, row in item["metrics"].items()} for task, item in tasks.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify-rollouts", "construct", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "run":
        run(cfg, args.device)
    elif args.action == "report":
        report(cfg)
    elif args.action == "verify-rollouts":
        frozen, tok = freeze(cfg)
        with torch.inference_mode():
            observed = collect_rollouts(phase.load("code", args.device), frozen, tok, cfg)
        if observed != read_json(WORKSPACE / "rollouts.json"):
            raise ValueError("The original Code training rollouts differed in the replay")
        print("All Code training token trajectories reproduced", flush=True)
    else:
        freeze(cfg)

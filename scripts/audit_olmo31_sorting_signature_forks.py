"""Intervene for one token on a native, signature-only source trajectory."""

import argparse
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor

from drydistill import generation
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_sorting_signature_actions as suite
from scripts.ifeval_run import sha, write_json


study, guard = suite.study, suite.guard
LOCK = suite.REPORT / "fork_protocol.json"
PARENT = "fixed_masked"
COMPARATORS = ("paired_column", "context_balanced_rows")
RECOGNIZED = re.compile(r"\breturn\s*$|(?:=|\bin)\s*$")


def source(role, shape):
    path = suite.REPORT / f"{role}_source_b{shape}.json"
    receipt = study.leases.pinned(path)
    raw = suite.WORK / f"{role}_source_b{shape}.npz"
    with np.load(raw, allow_pickle=False) as data:
        offsets = np.cumsum([0, *(len(row["tokens"]) for row in receipt["rows"])])
        marks = np.split(data["marks"], offsets[1:-1])
    return path, {row["id"]: (row, scores) for row, scores in zip(receipt["rows"], marks, strict=True)}


def distinct_first(a, b):
    for idx, (old, new) in enumerate(zip_longest(a, b)):
        if old != new:
            return idx if old is not None and new is not None else None
    return None


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    rules = suite.freeze()
    plan = study.freeze()
    cases = study.READ(Path(rules["source"]))
    tok = Tokenizer.from_file(str(Path(plan["models"][PARENT]["path"]) / "tokenizer.json"))
    paths = [Path(__file__), suite.LOCK]
    probes = {}
    for shape in rules["batch"]:
        baseline_path, baseline = source(PARENT, shape)
        paths.append(baseline_path)
        comparators = []
        for role in COMPARATORS:
            path, outputs = source(role, shape)
            paths.append(path)
            comparators.append((role, outputs))
        proposals = []
        for case in cases:
            original, marks = baseline[case["id"]]
            if original["strict"]:
                continue
            tokens = original["tokens"]
            chosen = {}
            for role, outputs in comparators:
                peer, _ = outputs[case["id"]]
                step = distinct_first(tokens, peer["tokens"])
                if peer["strict"] and step is not None:
                    chosen.setdefault((step, peer["tokens"][step]), []).append(role)
            if case["mode"] == "index":
                direct = []
                action = rules["token"]
                for step, (winner, _, target, rival) in enumerate(marks):
                    if winner == action or rival - target > 4.0:
                        continue
                    tail = tok.decode(tokens[max(0, step - 14):step], skip_special_tokens=False)
                    if not RECOGNIZED.search(tail):
                        continue
                    kind = "return" if re.search(r"\breturn\s*$", tail) else "construction"
                    direct.append((kind, float(rival - target), step))
                for kind in ("return", "construction"):
                    matches = [(gap, step) for label, gap, step in direct if label == kind]
                    if matches:
                        _, step = min(matches)
                        chosen.setdefault((step, action), []).append(f"nearest-{kind}")
            for (step, target), reasons in sorted(chosen.items()):
                proposals.append({"id": case["id"], "step": step, "target": target,
                                  "original": tokens[step], "history": tokens[:step],
                                  "tail": tok.decode(tokens[max(0, step - 24):step]), "reasons": reasons})
        probes[str(shape)] = proposals
    report = {"pins": {str(path): sha(path) for path in paths}, "forks": probes,
              "scope": "Source-only, failures under the fixed fusion. Select the first change that "
                       "led to a strict success under either physical edit, and the one nearest sorted "
                       "alternative at return and construction positions per numeric-order program. "
                       "Use native fixed-fusion history and one forced action. The foil is the closest "
                       "different alternative with the same one-token dose."}
    write_json(LOCK, report)
    return report


class Fork(LogitsProcessor):
    def __init__(self, width, plans, branch):
        self.width = width
        self.plans = plans
        self.branch = branch
        self.observed = {}

    def __call__(self, ids, scores):
        step = ids.shape[1] - self.width
        candidates = [(lane, plan) for lane, plan in self.plans.items() if plan["step"] == step]
        if not candidates:
            return scores
        changed = scores.clone()
        native = scores.detach().float().cpu().numpy()
        for lane, plan in candidates:
            if ids[lane, self.width:].tolist() != plan["history"]:
                raise ValueError("Counterfactual did not start at the identical native history")
            logits = native[lane]
            order = np.argsort(-logits, kind="stable")
            original, target = plan["original"], plan["target"]
            if int(order[0]) != original:
                raise ValueError("The logged native layout changed the original winner")
            alternatives = order[1:32]
            alternatives = alternatives[alternatives != target]
            selected = (target if self.branch == "target" else
                        min(alternatives, key=lambda token: abs(logits[token] - logits[target])))
            self.observed[lane] = {
                "selected": int(selected), "rank": int(np.flatnonzero(order == selected)[0]) + 1,
                "margin": float(logits[original] - logits[selected]), "native_top": order[:12].tolist(),
                "target_margin": float(logits[original] - logits[target]),
            }
            changed[lane].fill_(-torch.inf)
            changed[lane, selected] = scores[lane, selected]
        return changed


@torch.inference_mode()
def fork_batch(model, tok, cohort, local, rules, stops, branch):
    pad = model.config.pad_token_id
    width = max(len(row["input_ids"]) for row in cohort)
    ids = [[pad] * (width - len(row["input_ids"])) + row["input_ids"] for row in cohort]
    mask = [[0] * (width - len(row["input_ids"])) + [1] * len(row["input_ids"]) for row in cohort]
    config = GenerationConfig(max_new_tokens=rules["cap"], do_sample=False, pad_token_id=pad,
                              eos_token_id=stops, use_cache=True)
    hook = Fork(width, local, branch)
    trace = guard.NativeTrace(rules["token"]) if branch == "target" else None
    handle = model.lm_head.register_forward_hook(trace.collect) if trace is not None else None
    try:
        generated = model.generate(input_ids=torch.tensor(ids, device=model.device),
                                   attention_mask=torch.tensor(mask, device=model.device),
                                   generation_config=config, logits_processor=[hook]).tolist()
    finally:
        if handle is not None:
            handle.remove()
    if set(local) != set(hook.observed):
        raise ValueError("A qualifying native intervention was skipped")
    records, activation, labels, continuations = [], [], [], []
    for lane, proposal in local.items():
        emitted = generated[lane][width:]
        finish = next((i for i, token in enumerate(emitted) if token in stops), None)
        verified = generation.score(cohort[lane], tok.decode(emitted[:finish], skip_special_tokens=False))
        n = len(emitted) if finish is None else finish + 1
        probe = proposal | hook.observed[lane]
        if emitted[proposal["step"]] != probe["selected"]:
            raise ValueError("The prescribed single native decision was not emitted")
        records.append(probe | {"tokens": emitted[:n], "correct": bool(verified["correct"]),
                                "natural_eos": finish is not None,
                                "strict": bool(verified["correct"]) and finish is not None,
                                "verdict": verified["verdict"]})
        if trace is not None:
            idx = proposal["step"]
            activation.append(trace.states[idx][lane].cpu().contiguous().view(torch.int16).numpy())
            labels.append([proposal["original"], probe["selected"]])
            if records[-1]["strict"]:
                vectors = torch.stack(trace.states[:n])[:, lane].cpu().contiguous().view(torch.int16).numpy()
                native = torch.stack(trace.winners[:n])[:, lane].cpu().numpy()
                rival = torch.stack(trace.rivals[:n])[:, lane].cpu().numpy()
                scores = torch.stack(trace.values[:n])[:, lane].float().cpu().numpy()
                if any(token != int(pred) for i, (token, pred) in enumerate(zip(emitted[:n], native, strict=True))
                       if i != idx):
                    raise ValueError("An unforced decision did not equal native argmax")
                continuations.append((vectors, np.column_stack((native, rival, scores, emitted[:n]))))
            else:
                continuations.append(None)
    return records, activation, labels, continuations


def run(gpu, shape):
    lock = freeze()
    rules, plan = suite.freeze(), study.freeze()
    cases = study.READ(Path(rules["source"]))
    planned = defaultdict(list)
    for item in lock["forks"][str(shape)]:
        planned[item["id"]].append(item)
    output = suite.REPORT / f"causal_b{shape}.json"
    if output.exists():
        return study.leases.pinned(output)
    results, states, labels, continuations = [], [], [], []
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan, PARENT, device)
        with olmo_layer_rope(model):
            for start in range(0, len(cases), shape):
                group = cases[start:start + shape]
                candidates = [planned[case["id"]] for case in group]
                for run_index in range(max(map(len, candidates))):
                    local = {lane: items[run_index] for lane, items in enumerate(candidates)
                             if run_index < len(items)}
                    target, vectors, wanted, freed = fork_batch(model, tok, group, local, rules, plan["stops"], "target")
                    foil, _, _, _ = fork_batch(model, tok, group, local, rules, plan["stops"], "foil")
                    states.extend(vectors)
                    labels.extend(wanted)
                    continuations.extend(freed)
                    results.extend({"target": a, "foil": b} for a, b in zip(target, foil, strict=True))
                print(shape, "source items", start + len(group), "forks", len(results), flush=True)
    refs = [LOCK, suite.LOCK]
    if states:
        archive = suite.WORK / f"causal_b{shape}.npz"
        arrays = {"states": np.stack(states), "labels": np.asarray(labels, dtype=np.int64)}
        for index, trace in enumerate(continuations):
            if trace is not None:
                arrays[f"trajectory_{index}"], arrays[f"marks_{index}"] = trace
        np.savez(archive, **arrays)
        refs.append(archive)
    report = {"pins": {str(path): sha(path) for path in refs}, "results": results, "shape": shape, "gpu": gpu}
    write_json(output, report)
    print(shape, "target/foil strict", sum(row["target"]["strict"] for row in results),
          sum(row["foil"]["strict"] for row in results), "/", len(results), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    if args.stage == "freeze":
        for shape, items in freeze()["forks"].items():
            print(shape, len(items), [(x["id"], x["step"], x["target"], x["reasons"]) for x in items], flush=True)
    else:
        run(args.gpu, args.batch)

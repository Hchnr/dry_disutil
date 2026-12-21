"""Exercise the gate-only weights on source, new instructions, and prior regressions."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import generation
from scripts import eval_olmo31_sorting_activation_guard as control
from scripts import fit_olmo31_sorting_gate_transport as fit
from scripts.ifeval_run import sha, write_json

study, suite, guard = control.study, control.suite, control.guard
math = control.prior.math_eval
REPORT = fit.REPORT
LOCK, COLD = REPORT / "evaluation_protocol.json", REPORT / "cold.json"
ROLES = (fit.ROLE, "fixed_masked", "code31", "math31", control.prior.fitted.previous.ROLE, "margin_weighted")
NEW_TASKS = (
    ("summit_mask", "(abs(items[i] * 2 - cutoff), i % 3, -i)", "items[i] + i <= cutoff + 9"),
    ("drift_latch", "((items[i] - 2 * i) % 7, -items[i], i)", "i - items[i] >= cutoff - 8"),
    ("slope_bend", "(-abs(items[i] + cutoff), i % 4, i)", "(items[i] + i + cutoff) % 5 < 3"),
    ("harbor_window", "((items[i] - cutoff) % 6, -i)", "items[i] ** 2 - i >= cutoff"),
    ("edge_ribbon", "(i % 4, -(items[i] - i) ** 2, -i)", "items[i] + cutoff != i"),
    ("woven_shift", "(abs(items[i] - items[i-1]), items[i] % 4, -i)", "(items[i] - cutoff) % 7 != i % 7"),
    ("ledger_prism", "(-abs(3 * items[i] - cutoff), i % 4, i)", "items[i] - i < cutoff + 7"),
    ("crosswalk_rank", "((items[i] * i + cutoff) % 11, -i)", "(i + 2 * items[i]) % 6 != cutoff % 6"),
    ("bracket_fan", "(-items[i] % 5, i % 2, -i)", "abs(items[i] + cutoff) >= i // 2"),
    ("pivot_rack", "(abs(i - cutoff), items[i] % 7, i)", "items[i] * 2 + i >= cutoff"),
    ("sunken_trace", "((items[i] + i - cutoff) % 9, -items[i], -i)", "items[i] % 4 != (cutoff + i) % 4"),
    ("switchback_log", "(i // 4, abs(items[i] + cutoff - i), -i)", "items[i] ** 2 + i >= cutoff + 3"),
    ("faded_tile", "((i + items[i] ** 2) % 7, -i)", "items[i] < cutoff + i % 4 + 5"),
    ("interval_crown", "(abs(items[i] - 2 * i), -items[i], i)", "abs(items[i] - cutoff) % 7 < 5"),
    ("stream_knot", "(abs(items[i] + items[(i+1) % len(items)]), i % 3, -i)", "items[i] * i != cutoff + 1"),
    ("woven_riser", "((items[i] - cutoff) % 3, abs(items[i] + i), i)", "items[i] + cutoff * i >= -6"),
)


def fresh_cases(tokenizers):
    draw = random.Random(202612201252)
    cases = []
    for ordinal, (name, rank, predicate) in enumerate(NEW_TASKS):
        signature = f"def {name}(items, cutoff):"
        traversal = f"[i for i in sorted(range(len(items)), key=lambda i: {rank}) if {predicate}]"
        env = {}
        exec(compile(f"{signature}\n    return {traversal}\n", "<independent-gate-panel-oracle>", "exec"), env)
        oracle = env[name]
        samples = [([], 0), ([2], 0), ([0, 0, 0, 0], 1)]
        for _ in range(1500):
            values = [draw.randint(-12, 13) for _ in range(draw.randint(5, 15))]
            cutoff = draw.randint(-9, 9)
            sequence = oracle(values, cutoff)
            if sequence != sorted(sequence) and (values, cutoff) not in samples:
                samples.append((values, cutoff))
            if len(samples) == 11:
                break
        if len(samples) < 11:
            raise ValueError(f"Inadequate paired rank separation for {name}")
        order_words = (
            ("Present the accepted positions from smallest to largest index.",
             "Keep accepted positions in the order in which they were considered."),
            ("The output list must be ordered by the original index.",
             "The output list must follow the processing sequence."),
            ("After filtering, restore the original left-to-right list order.",
             "After filtering, preserve the new key-sorted sequence."),
            ("Output the selected positions in increasing position number.",
             "Output the positions in the stable key order."),
        )
        for mode, statement in zip(("index", "visit"), order_words[ordinal % len(order_words)], strict=True):
            core = (f"Accept the zero-based positions i satisfying {predicate}. "
                    f"The processing sequence is a stable ascending sort of positions by {rank}. "
                    "Return a list of the accepted indices.")
            wording = f"{statement} {core}" if ordinal % 2 else f"{core} {statement}"
            prompt = f'{signature}\n    """{wording}"""\n'
            encodings = [tok.encode(prompt, add_special_tokens=False).ids for tok in tokenizers]
            if any(ids != encodings[0] for ids in encodings[1:]):
                raise ValueError(f"Tokenizer mismatch on {name}")
            tests = []
            for values, cutoff in samples:
                expected = oracle(values, cutoff)
                if mode == "index":
                    expected = sorted(expected)
                tests.append(f"assert {name}({values!r}, {cutoff}) == {expected!r}")
            case = {"id": f"{name}-{mode}", "family": name, "mode": mode, "category": mode,
                    "question": prompt, "prompt": prompt, "input_ids": encodings[0], "function": name,
                    "task": "humaneval", "tests": tests}
            one = f"    return {traversal}\n"
            two = f"    return sorted({traversal})\n"
            if mode == "index":
                one, two = two, one
            if not generation.score(case, one)["correct"] or generation.score(case, two)["correct"]:
                raise ValueError(f"Counterfactual reference tests allow wrong output order for {name}")
            cases.append(case)
    draw.shuffle(cases)
    return cases


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    fit.freeze()
    previous = control.freeze()
    original = study.freeze()
    tokenizers = [Tokenizer.from_file(str(Path(original["models"][r]["path"]) / "tokenizer.json"))
                  for r in study.ROLES]
    cases = fresh_cases(tokenizers)
    file = REPORT / "prospective_programs.json"
    write_json(file, cases)
    refs = (Path(__file__), fit.LOCK, control.LOCK, file, math.LOCK, suite.LOCK, fit.onset.capture.OUT)
    data = {"pins": {str(p): sha(p) for p in refs}, "prospective": str(file), "n_programs": len(cases),
            "historical_mbpp": previous["fresh"], "historical_sort": previous["sort"], "human": previous["human"],
            "bootstrap_seed": 202612201253, "draws": 20000,
            "scope": "Freeze new independent prompt families, four output-order paraphrase forms and opposite "
                     "order tests. No prospective response enters the gate fit. B1 and B4 real EOS and all "
                     "assertions define primary pass. Reuse the existing MBPP, HumanEval and GSM8K regression panels."}
    write_json(LOCK, data)
    return data


def plans(role):
    if role != fit.ROLE:
        return control.plans(role)
    plan = control.plans("fixed_masked")
    candidate = study.leases.pinned(fit.OUT)
    if not candidate["eligible_for_cold"]:
        raise ValueError("Physical BF16 gate update missed source or guard constraints")
    return plan | {"models": plan["models"] | {role: candidate["model"]}}


def open_model(role, device):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = plans(role)
    return plan, study.open_role(plan, role, device)


@torch.inference_mode()
def cold(gpu):
    freeze()
    if COLD.exists():
        return study.leases.pinned(COLD)
    original = suite.freeze()
    settings = fit.onset.capture.freeze()
    prefix_cases = study.READ(Path(settings["partitions"]["fit"]["path"]))
    prior_prefix = study.leases.pinned(fit.onset.capture.OUT)["tracks"]
    source_cases = study.READ(Path(original["source"]))
    previous = study.leases.pinned(control.prior.control.COLD)["source"]
    score = {}
    with study.leases.gpu_lease(gpu) as device:
        plan, (model, tok) = open_model(fit.ROLE, device)
        prefix, _, _ = guard.generate(model, tok, prefix_cases, settings, plan["stops"])
        for shape in original["batch"]:
            key = str(shape)
            result, _, _ = guard.generate(model, tok, source_cases, original | {"batch": shape}, plan["stops"])
            target = {q for q, val in previous[key]["source_targets"].items() if val["strict"]}
            kept = [q["id"] for q in result if q["id"] in target and q["strict"]]
            score[key] = {"strict": sum(q["strict"] for q in result), "target_total": len(target),
                          "kept": kept, "rows": result}
            print("cold source", key, len(kept), len(target), flush=True)
    if [q["id"] for q in prefix] != [q["id"] for q in prior_prefix]:
        raise ValueError("Cold source order changed")
    exact = sum(a["tokens"] == b["tokens"] for a, b in zip(prefix, prior_prefix, strict=True))
    refs = (LOCK, fit.OUT, fit.onset.capture.OUT, control.prior.control.COLD)
    evidence = {"pins": {str(p): sha(p) for p in refs}, "gpu": gpu, "prefix_exact": exact,
                "source": score, "prefix": prefix,
                "admitted": all(len(q["kept"]) == q["target_total"] for q in score.values())}
    write_json(COLD, evidence)
    print(fit.ROLE, "cold", exact, len(prefix), evidence["admitted"], flush=True)
    return evidence


@torch.inference_mode()
def evaluate(role, panel, gpu):
    rule = freeze()
    path = REPORT / f"{role}_{panel}.json"
    if path.exists():
        return study.leases.pinned(path)
    refs = [LOCK]
    if role == fit.ROLE:
        if not study.leases.pinned(COLD)["admitted"]:
            raise ValueError("Prospective evaluation requires all source repairs after cold loading")
        refs.append(COLD)
    panels = {}
    with study.leases.gpu_lease(gpu) as device:
        plan, (model, tok) = open_model(role, device)
        if panel == "math":
            spec = math.freeze()
            panels["whole"] = []
            with math.MARGIN.guarded.olmo_layer_rope(model):
                for i in range(0, len(spec["cases"]), spec["batch"]):
                    group = spec["cases"][i:i + spec["batch"]]
                    raw = math.BASE.prior.TRIAL.run_batch(model, tok, group, spec)
                    panels["whole"].extend(q | math.BASE.prior.brief(q) for q in raw)
                    print(role, panel, len(panels["whole"]), flush=True)
        else:
            if panel in ("prospective", "historical_sort"):
                items = study.READ(Path(rule[panel]))
                settings, shapes = suite.freeze(), suite.freeze()["batch"]
            elif panel == "historical_mbpp":
                items = study.READ(Path(rule[panel]))
                spec = control.freeze()
                settings, shapes = {"cap": spec["fresh_cap"]}, [spec["fresh_batch"]]
            else:
                items = generation.load_rows("humaneval")
                settings, shapes = rule["human"], [rule["human"]["batch"]]
                if [q["id"] for q in items] != settings["ids"]:
                    raise ValueError("HumanEval task identity changed")
                items = [q | {"category": "code", "input_ids": tok.encode(q["question"], add_special_tokens=False).ids}
                         for q in items]
            for shape in shapes:
                rows, _, _ = guard.generate(model, tok, items, settings | {"batch": shape}, plan["stops"])
                panels[str(shape) if panel in ("prospective", "historical_sort") else "whole"] = rows
                print(role, panel, shape, sum(q["correct"] for q in rows), sum(q["strict"] for q in rows), flush=True)
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "panel": panel, "gpu": gpu, "rows": panels}
    write_json(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("freeze", "cold", "prospective", "historical_sort",
                                          "historical_mbpp", "human", "math"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--role", choices=ROLES, default=fit.ROLE)
    args = parser.parse_args()
    if args.panel == "freeze":
        print(freeze()["n_programs"], flush=True)
    elif args.panel == "cold":
        cold(args.gpu)
    else:
        evaluate(args.role, args.panel, args.gpu)

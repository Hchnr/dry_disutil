"""Freeze whole-program tasks and collect exact native sorting decisions."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_sorting_context_guard as guard_eval
from scripts.ifeval_run import sha, write_json


study, guard = guard_eval.study, guard_eval.guard
REPORT = guard.REPORT / "signature_actions"
WORK = guard.WORK / "signature_actions"
LOCK = REPORT / "protocol.json"
FRESH = (
    ("outer_span_locations", "(-abs(values[i] + threshold), i % 3, i)", "values[i] - i != threshold"),
    ("cycle_distance_locations", "((i + threshold) % 4, -abs(values[i]), i)", "values[i] >= i - threshold"),
    ("doubled_stride_locations", "((values[i] - i) % 5, -i)", "2 * values[i] != threshold + i"),
    ("matched_gap_locations", "(abs(values[i] + i - threshold), i % 2, -i)", "(values[i] - threshold) % 3 != 0"),
    ("backward_band_locations", "(-(i % 3), values[i] - i, -i)", "values[i] * i >= threshold"),
    ("mirrored_lock_locations", "((values[i] + i) % 3, -abs(i - threshold), i)", "abs(values[i]) + i > threshold"),
    ("staggered_flux_locations", "((i * 2 + values[i]) % 7, -i)", "values[i] - threshold <= i % 4"),
    ("crossed_square_locations", "(-(values[i] + threshold) ** 2, i % 3, -i)", "values[i] + i >= threshold"),
    ("weighted_race_locations", "(-abs(values[i] * 2 - threshold), -i % 3, i)", "(values[i] + i) % 4 != 0"),
    ("window_balance_locations", "((threshold - i) % 5, values[i] + i, -i)", "values[i] * 2 <= threshold - i"),
    ("shifted_residue_locations", "((i - threshold) % 3, abs(values[i] - i), i)", "values[i] != i + threshold"),
    ("hinged_tail_locations", "(-abs(values[i] - 2 * i), i % 2, -i)", "values[i] + threshold >= i % 3"),
)


def signature(case, key, predicate, tokenizers):
    order = ("Return those indices in ascending numerical order." if case["mode"] == "index"
             else "Return those indices in the traversal order, without reordering.")
    text = ("Given integer list values and integer threshold, visit the zero-based indices i in "
            f"increasing order of the Python key {key}. Key ties retain original order. "
            f"Select an index exactly when {predicate}. {order}")
    prompt = f'{case["heading"]}\n    """{text}"""\n'
    variants = [tok.encode(prompt, add_special_tokens=False).ids for tok in tokenizers]
    if any(ids != variants[0] for ids in variants):
        raise ValueError("The source and both teachers must share the same actual input IDs")
    return case | {"task": "humaneval", "category": case["mode"], "prompt": prompt,
                   "question": prompt, "input_ids": variants[0]}


def fresh_cases(tokenizers):
    cases = []
    rng = random.Random(202612201048)
    for name, key, predicate in FRESH:
        heading = f"def {name}(values, threshold):"
        implementation = f"[i for i in sorted(range(len(values)), key=lambda i: {key}) if {predicate}]"
        env = {}
        exec(compile(f"{heading}\n    return {implementation}\n", "<author-reference>", "exec"), env)
        reference = env[name]
        samples = [([], 0), ([0], 0)]
        while len(samples) < 12:
            values = [rng.randint(-8, 8) for _ in range(rng.randint(5, 13))]
            threshold = rng.randint(-7, 7)
            result = reference(values, threshold)
            if result != sorted(result) and (values, threshold) not in samples:
                samples.append((values, threshold))
        for mode in ("index", "visit"):
            tests = []
            for values, threshold in samples:
                reference_indices = reference(values, threshold)
                expected = sorted(reference_indices) if mode == "index" else reference_indices
                tests.append(f"assert {name}({values!r}, {threshold!r}) == {expected!r}")
            case = signature({"id": f"signature-fresh-{name}-{mode}", "heading": heading,
                              "function": name, "family": name, "mode": mode, "tests": tests},
                             key, predicate, tokenizers)
            right = f"sorted({implementation})" if mode == "index" else implementation
            wrong = implementation if mode == "index" else f"sorted({implementation})"
            for snippet, expected in ((right, True), (wrong, False)):
                if bool(guard.generation.score(case, f"    return {snippet}\n")["correct"]) != expected:
                    raise ValueError(f"The reference and ordering foil must disagree for {case['id']}")
            cases.append(case)
    rng.shuffle(cases)
    return cases


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan = guard_eval.models()
    tokenizers = [Tokenizer.from_file(str(Path(plan["models"][role]["path"]) / "tokenizer.json"))
                  for role in study.ROLES]
    recipes = {name: (key, pred) for name, key, pred in study.fixture.TASKS}
    source = [signature(case, *recipes[case["family"]], tokenizers)
              for case in study.cases(plan, "source")]
    held = fresh_cases(tokenizers)
    if {q["family"] for q in held} & set(recipes):
        raise ValueError("Author holdout families must be unseen")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    source_path, held_path = WORK / "source.json", WORK / "held.json"
    write_json(source_path, source)
    write_json(held_path, held)
    references = [Path(__file__), study.LOCK, Path(study.fixture.__file__), guard_eval.candidate.PROOF,
                  source_path, held_path]
    record = {"pins": {str(path): sha(path) for path in references}, "batch": [4, 1], "cap": 384,
              "token": 10839, "source": str(source_path), "held": str(held_path),
              "source_programs": len(source), "held_programs": len(held),
              "scope": "Reuse source-family assertions with only signature and complete textual semantics. "
                       "The new functions and assertions are sealed before any source run. Source search can "
                       "inspect actual first divergences between fixed fusion, single row and guarded rows. "
                       "No held generation enters source selection. Grade execution and real EOS separately."}
    write_json(LOCK, record)
    return record


def capture(role, gpu, split, shapes):
    lock = freeze()
    plan = guard_eval.models()
    records = study.READ(Path(lock[split]))
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, role, device)
        for shape in shapes:
            output = REPORT / f"{role}_{split}_b{shape}.json"
            if output.exists():
                study.leases.pinned(output)
                continue
            rows, states, scores = guard.generate(model, tok, records, lock | {"batch": shape},
                                                   plan["stops"], collect=split == "source")
            paths = [LOCK]
            if states:
                archive = WORK / f"{role}_{split}_b{shape}.npz"
                np.savez(archive, states=np.concatenate(states), marks=np.concatenate(scores))
                paths.append(archive)
            write_json(output, {"pins": {str(path): sha(path) for path in paths},
                                "role": role, "shape": shape, "gpu": gpu, "rows": rows})
            print(role, split, shape, sum(row["correct"] for row in rows),
                  sum(row["strict"] for row in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *guard_eval.ROLES))
    parser.add_argument("--split", choices=("source", "held"), default="source")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, nargs="+", choices=(4, 1), default=(4, 1))
    args = parser.parse_args()
    if args.role == "freeze":
        print(freeze(), flush=True)
    elif args.split == "held":
        parser.error("The new holdout is evaluated only after physical candidate and comparator maps are frozen")
    else:
        capture(args.role, args.gpu, args.split, args.batch)

"""Cold-test the compensated gate candidate against sealed 7B evaluation panels."""

import argparse
from pathlib import Path

import torch

from drydistill import generation
from scripts import eval_olmo31_sorting_gate_transport as original
from scripts import fit_olmo31_sorting_gate_rounding as fit
from scripts.ifeval_run import sha, write_json

study, guard, suite, math = original.study, original.guard, original.suite, original.math
REPORT = fit.REPORT
LOCK, COLD = REPORT / "rounding_eval_protocol.json", REPORT / f"{fit.ROLE}_cold.json"
REGRESSIONS = ("historical_sort", "historical_mbpp", "human", "math")


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    registry = original.freeze()
    refs = (Path(__file__), original.LOCK, fit.LOCK, fit.OUT)
    target = study.leases.pinned(fit.OUT)
    if not target["eligible_for_cold"]:
        raise ValueError("The bounded BF16-rounding fit did not pass its frozen cached constraints")
    plan = {"pins": {str(p): sha(p) for p in refs}, "registry": registry, "role": fit.ROLE,
            "scope": "The same prospectively authored order programs, prior general panels and native scoring "
                     "as the earlier gate protocol. The candidate is selected from training caches only."}
    write_json(LOCK, plan)
    return plan


def open_model(device):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    baseline = original.plans("fixed_masked")
    candidate = study.leases.pinned(fit.OUT)["model"]
    config = baseline | {"models": baseline["models"] | {fit.ROLE: candidate}}
    model, tok = study.open_role(config, fit.ROLE, device)
    return model, tok, config["stops"]


@torch.inference_mode()
def cold(gpu):
    freeze()
    if COLD.exists():
        return study.leases.pinned(COLD)
    source = suite.freeze()
    original_prefix = fit.onset.capture.freeze()
    prefix_cases = study.READ(Path(original_prefix["partitions"]["fit"]["path"]))
    prefix_archive = study.leases.pinned(fit.onset.capture.OUT)["tracks"]
    original_source = study.leases.pinned(original.control.prior.control.COLD)["source"]
    tasks = study.READ(Path(source["source"]))
    trace = {}
    with study.leases.gpu_lease(gpu) as device:
        model, tok, stops = open_model(device)
        heads, _, _ = guard.generate(model, tok, prefix_cases, original_prefix, stops)
        for shape in source["batch"]:
            key = str(shape)
            rows, _, _ = guard.generate(model, tok, tasks, source | {"batch": shape}, stops)
            targets = {i for i, q in original_source[key]["source_targets"].items() if q["strict"]}
            seen = {q["id"] for q in rows if q["strict"]}
            trace[key] = {"found": sorted(targets & seen), "required": sorted(targets),
                          "strict": sum(q["strict"] for q in rows), "rows": rows}
            print(fit.ROLE, "source", shape, len(targets & seen), len(targets), flush=True)
    if [q["id"] for q in heads] != [q["id"] for q in prefix_archive]:
        raise ValueError("Cold source prefix task ordering changed")
    exact = sum(a["tokens"] == b["tokens"] for a, b in zip(heads, prefix_archive, strict=True))
    refs = (LOCK, fit.OUT, fit.onset.capture.OUT, original.control.prior.control.COLD)
    result = {"pins": {str(p): sha(p) for p in refs}, "gpu": gpu, "role": fit.ROLE, "prefix_exact": exact,
              "prefix_total": len(heads), "prefix": heads, "source": trace,
              "admitted": all(q["found"] == q["required"] for q in trace.values())}
    write_json(COLD, result)
    print(fit.ROLE, "cold prefix", exact, len(heads), "admitted", result["admitted"], flush=True)
    return result


def code_items(panel, registry, tok):
    if panel in ("prospective", "historical_sort"):
        settings = suite.freeze()
        return study.READ(Path(registry[panel])), settings, settings["batch"]
    if panel == "historical_mbpp":
        previous = original.control.freeze()
        cases = study.READ(Path(registry[panel]))
        return cases, {"cap": previous["fresh_cap"]}, [previous["fresh_batch"]]
    settings = registry["human"]
    items = generation.load_rows("humaneval")
    if [q["id"] for q in items] != settings["ids"]:
        raise ValueError("HumanEval task identity changed")
    cases = [q | {"category": "code", "input_ids": tok.encode(q["question"], add_special_tokens=False).ids}
             for q in items]
    return cases, settings, [settings["batch"]]


@torch.inference_mode()
def evaluate(panels, gpu):
    plan = freeze()
    if not study.leases.pinned(COLD)["admitted"]:
        raise ValueError("Held evaluation requires all frozen source repairs after native cold load")
    with study.leases.gpu_lease(gpu) as device:
        model, tok, stops = open_model(device)
        for panel in panels:
            path = REPORT / f"{fit.ROLE}_{panel}.json"
            if path.exists():
                study.leases.pinned(path)
                continue
            refs = [LOCK, COLD]
            if panel == "math":
                spec = math.freeze()
                records = {"whole": []}
                with math.MARGIN.guarded.olmo_layer_rope(model):
                    for start in range(0, len(spec["cases"]), spec["batch"]):
                        items = spec["cases"][start:start + spec["batch"]]
                        generated = math.BASE.prior.TRIAL.run_batch(model, tok, items, spec)
                        records["whole"].extend(row | math.BASE.prior.brief(row) for row in generated)
                        print(fit.ROLE, panel, len(records["whole"]), flush=True)
                refs.append(math.LOCK)
            else:
                records = {}
                items, settings, shapes = code_items(panel, plan["registry"], tok)
                for batch in shapes:
                    rows, _, _ = guard.generate(model, tok, items, settings | {"batch": batch}, stops)
                    key = str(batch) if len(shapes) > 1 else "whole"
                    records[key] = rows
                    print(fit.ROLE, panel, batch, sum(q["correct"] for q in rows), sum(q["strict"] for q in rows),
                          flush=True)
            payload = {"pins": {str(p): sha(p) for p in refs}, "role": fit.ROLE, "panel": panel,
                       "gpu": gpu, "rows": records}
            write_json(path, payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="+", choices=("cold", "prospective", *REGRESSIONS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    todo = args.panels
    if todo[0] == "cold":
        cold(args.gpu)
        todo = todo[1:]
    if todo:
        evaluate(todo, args.gpu)

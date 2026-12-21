"""Diagnose syntax and wording transfer of the fixed order-role edit."""

import argparse
import ast
from pathlib import Path

import numpy as np
import torch

from drydistill import generation
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_order_role_source as probe
from scripts import fit_olmo31_order_role_contrast as fit
from scripts.ifeval_run import sha, verify, write_json

study, design, REPORT, WORK = fit.study, fit.design, fit.REPORT, fit.WORK
OUT = REPORT / "held_prefix_syntax.json"


def variant(case, tok, rewrite_body, rewrite_role):
    suffix = case["question"][len(case["free_prompt"]):]
    _, loop, _ = ast.parse("def check():\n" + suffix + " None").body[0].body
    predicate = loop.body[0]
    variable = predicate.body[0].value.func.value.id
    if rewrite_body:
        comp = ast.ListComp(elt=predicate.body[0].value.args[0], generators=[
            ast.comprehension(target=loop.target, iter=loop.iter, ifs=[predicate.test], is_async=0),
        ])
        suffix = f"    {variable} = {ast.unparse(ast.fix_missing_locations(comp))}\n    return"
    label = int(case["mode"] == "scan")
    free = case["free_prompt"]
    if rewrite_role:
        old = design.WORDS["held"][case["style"]][label]
        new = design.WORDS["source"][case["style"]][label]
        if free.count(old) != 1:
            raise ValueError(f"Unexpected role template on {case['id']}")
        free = free.replace(old, new, 1)
    question = free + suffix
    ids = tok.encode(question, add_special_tokens=False).ids
    alternatives = (f" sorted({variable})\n", f" {variable}\n")
    options = []
    for tail in alternatives:
        seq = tok.encode(question + tail, add_special_tokens=False).ids
        if seq[:len(ids)] != ids:
            raise ValueError(f"Anchor tokenization changed for {case['id']}")
        options.append(seq[len(ids)])
    result = case | {"question": question, "input_ids": ids, "choice_ids": options}
    if not generation.score(result, alternatives[label])["correct"] or generation.score(result, alternatives[1-label])["correct"]:
        raise ValueError(f"Variant did not preserve both answer-order contracts for {case['id']}")
    return result


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    registered = design.freeze()
    held = study.READ(Path(registered["held"]))
    arm = "shared_teacher_role"
    axis_path = WORK / f"{arm}_axes.npz"
    narrow = REPORT / f"{arm}_candidate.json"
    frontier = REPORT / f"{arm}_frontier_candidate.json"
    verify(axis_path, study.leases.pinned(narrow)["pins"][str(axis_path)])
    with np.load(axis_path, allow_pickle=False) as saved:
        axis = torch.from_numpy(saved["read_axis"]).double()
    result = {}
    frozen = study.leases.pinned(frontier)["model"]
    checkpoint = Path(frozen["path"]) / "model.safetensors"
    verify(checkpoint, frozen["weights_sha256"])
    from safetensors import safe_open

    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        plan = study.freeze()
        model, tok = study.open_role(plan, "fixed_masked", device)
        geometry = fit.Geometry(plan["models"]["fixed_masked"], device)
        with safe_open(checkpoint, framework="pt", device="cpu") as f:
            edit = f.get_tensor(geometry.name).to(device)
        with olmo_layer_rope(model):
            for replace_body, replace_words in ((False, False), (True, False), (False, True), (True, True)):
                tag = f"comprehension_{replace_body}_source_words_{replace_words}"
                tasks = [variant(item, tok, replace_body, replace_words) for item in held]
                rows = []
                for start in range(0, len(tasks), registered["probe_batch"]):
                    cohort = tasks[start:start + registered["probe_batch"]]
                    records, raw = probe.probe(model, cohort, plan["stops"])
                    captured = {k: v.to(device) for k, v in raw.items()}
                    base = geometry.infer(captured, geometry.weight).argmax(1).tolist()
                    moved = geometry.infer(captured, edit).argmax(1).tolist()
                    score = (raw["inner"].double() @ axis).tolist()
                    for ref, old, new, scalar in zip(records, base, moved, score, strict=True):
                        expect = ref["choice_ids"][int(ref["mode"] == "scan")]
                        rows.append(ref | {"rebased_baseline": old, "physical_first": new, "axis": scalar,
                                           "physical_correct": new == expect})
                summary = {}
                for mode in ("index", "scan"):
                    subset = [q for q in rows if q["mode"] == mode]
                    summary[mode] = {"n": len(subset), "axis_median": float(np.median([q["axis"] for q in subset])),
                                     "baseline_canonical": sum(q["strict_choice"] for q in subset),
                                     "physical_canonical": sum(q["physical_correct"] for q in subset),
                                     "native_AA": sum(q["native"] == q["rebased_baseline"] for q in subset)}
                result[tag] = {"summary": summary, "rows": rows}
                print(tag, summary, flush=True)
    refs = (Path(__file__), design.LOCK, Path(registered["held"]), narrow, frontier, axis_path)
    receipt = {"pins": {str(p): sha(p) for p in refs}, "results": result,
               "scope": "After all weights are frozen, factorial source-vs-new role wording and verified "
                        "comprehension-vs-loop prefixes for the same held tasks. Rebase physical first-step "
                        "scores onto identical native captured states; do not select weights on the diagnosis."}
    write_json(OUT, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    run(parser.parse_args().gpu)

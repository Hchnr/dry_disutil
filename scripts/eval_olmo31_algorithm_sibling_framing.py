"""Evaluate explicit calculation and closed program framing on the same authored cases."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_algorithm_siblings as original
from scripts import eval_olmo3_think_complementarity as closed
from scripts.ifeval_run import sha, verify, write_json

study, evaluation, signature = original.study, original.evaluation, original.signature
REPORT = original.design.REPORT / "explicit_framing"
LOCK = REPORT / "protocol.json"


def freeze():
    if LOCK.exists():
        return signature.study.leases.pinned(LOCK)
    plan = original.freeze()
    registry, _, _ = evaluation.register()
    inputs = [Path(spec["path"]) / "tokenizer.json" for spec in registry["models"].values()]
    tokenizers = [Tokenizer.from_file(str(p)) for p in inputs]
    tasks = study.read(original.design.CASES)
    rows = []
    for q in tasks:
        if q["category"] == "math":
            text = q["question"].replace("End with ####", "Show each calculation before answering. End with ####")
            row = q
        else:
            signature_line, _, description_tail = q["question"].partition('"""')
            function = signature_line.split("(")[0].strip()[4:]
            spec = description_tail.partition('"""')[0]
            heading = signature_line.strip()
            text = ("Implement the complete Python function below. Reply with one fenced Python code block and "
                    f"no discussion.\n\n{spec}\n\nRequired function signature: `{heading}`\n\n"
                    "Write the complete implementation now.\n")
            row = q | {"function": function, "task": "closed-sibling"}
        rows.append(row | {"question": text, "input_ids": original.design.aligned_ids(tokenizers, text)})
    REPORT.mkdir(exist_ok=True)
    cases = REPORT / "cases.json"
    write_json(cases, rows)
    refs = (Path(__file__), Path(closed.__file__), original.LOCK, original.design.CASES, evaluation.REG, cases)
    lock = {"pins": {str(p): sha(p) for p in refs}, "cases": str(cases), "roles": original.study.ROLES,
            "generation": {k: plan["settings"][k] for k in ("batch", "math_cap", "code_cap")},
            "scope": "Post-hoc framing diagnostic after native docstring code hit a floor. The algorithms, "
                     "answers, assertions, token caps, cache and model weights are unchanged. "
                     "Require a complete code function and do not select a model using these results."}
    write_json(LOCK, lock)
    return lock


@torch.inference_mode()
def run(role, gpu):
    plan = freeze()
    dest = REPORT / f"{role}.json"
    if dest.exists():
        return signature.study.leases.pinned(dest)
    registry, _, _ = evaluation.register()
    spec = registry["models"][role]
    root = Path(spec["path"])
    for shard, digest in spec["shards"].items():
        verify(root / shard, digest)
    verify(root / "config.json", spec["config_sha256"])
    verify(root / "tokenizer.json", spec["tokenizer_sha256"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = study.read(Path(plan["cases"]))
    settings = plan["generation"]
    label = signature.guard.generation.score

    def score(row, text):
        if row["task"] != "closed-sibling":
            return label(row, text)
        correct, verdict = closed.program_score(row, text)
        return {"correct": correct, "verdict": verdict}

    results = {}
    with signature.study.leases.gpu_lease(gpu) as device, patch.object(signature.guard.generation, "score", score):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model = signature.study.original.teachers.common.load_model(root, device).requires_grad_(False)
        if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != 7298011136:
            raise ValueError("Model must keep its original parameterized geometry")
        stops = signature.models()["stops"]
        for domain in ("math", "code"):
            tasks = [q for q in rows if q["category"] == domain]
            result, _, _ = signature.guard.generate(
                model, tok, tasks, {"batch": settings["batch"], "cap": settings[f"{domain}_cap"]}, stops)
            results[domain] = result
            print(role, domain, sum(q["correct"] for q in result), sum(q["strict"] for q in result), flush=True)
    refs = (LOCK, Path(spec["receipt"]))
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "results": results}
    write_json(dest, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--roles", choices=study.ROLES, nargs="+")
    options = parser.parse_args()
    if not options.roles:
        freeze()
    else:
        for role in options.roles:
            run(role, options.gpu)

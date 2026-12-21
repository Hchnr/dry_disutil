"""Check whether donor-only program successes depend on the prompt format."""

import argparse
import ast
from pathlib import Path
from textwrap import indent

import torch
from tokenizers import Tokenizer

from drydistill.generation import score
from scripts import math_counterfactual_protocol as engine
from scripts import math_fusion_code_readout as unsigned
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

LOCK = unsigned.FOLDER / "signed_protocol.json"
STAGES = ("anchor", "code")


def signature(row, reference):
    functions = [node for node in ast.parse(reference).body if isinstance(node, ast.FunctionDef)]
    called = ast.parse(row["tests"][0]).body[0]
    calls = [n.func.id for n in ast.walk(called) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    target = [node for node in functions if node.name in calls]
    if len(target) != 1 or len(target[0].body) == 0:
        return None
    func = target[0]
    signature_only = f"def {func.name}({ast.unparse(func.args)}):\n"
    description = row["question"] + "\nExample: " + row["tests"][0]
    escaped = description.replace("\\", "\\\\").replace('"""', '\\"""')
    text = signature_only + indent('"""' + escaped + '"""', "    ") + "\n"
    return row | {"task": "humaneval", "question": text}, func


def freeze():
    plan = unsigned.freeze()
    if LOCK.exists():
        state = read_json(LOCK)
        for path, digest in state["source_sha256"].items():
            verify(Path(path), digest)
        return plan, state
    cfg = plan["settings"]
    tokenizer = Tokenizer.from_file(cfg["tokenizer"])
    author = {f"mbpp-author-{r['task_id']}": r for r in unsigned.lines(unsigned.prior.MBPP)}
    cases, excluded = {}, {}
    for entry in plan["cohorts"]["trace"]:
        row = entry["row"]
        if row["task"] != "mbpp_diag":
            continue
        source = author[row["id"]]["code"]
        try:
            spec = signature(row, source)
        except SyntaxError:
            spec = None
        if spec is None:
            excluded[row["id"]] = "No unique top-level target signature"
            continue
        case, func = spec
        replay = indent("\n".join(ast.unparse(node) for node in func.body), "    ")
        if not score(case, replay)["correct"]:
            excluded[row["id"]] = "Extracted original function still requires code outside the signature"
            continue
        tokens = tokenizer.encode(case["question"], add_special_tokens=False).ids
        cases[row["id"]] = {"prompt": {"row": case, "input": tokens, "limit": cfg["human"]["max_new"]},
                            "signature": func.name, "task_id": row["id"]}
    if len(cases) < 40:
        raise ValueError("Too few executable controls under the signed prompt")
    files = (Path(__file__), unsigned.LOCK, unsigned.prior.MBPP, Path(engine.__file__))
    state = {"source_sha256": {str(p): sha(p) for p in files}, "cases": cases, "excluded": excluded,
             "policy": "Evaluate the same MBPP trace pools under a HumanEval-style signature. "
                       "No original test comparisons influence row or format choice. "
                       "At least four successful donor-only programs are needed for sparse readout construction."}
    write_json(LOCK, state)
    print("frozen", len(cases), len(excluded), sha(LOCK), flush=True)
    return plan, state


@torch.inference_mode()
def run(role, device):
    if role not in STAGES:
        raise ValueError("Unknown role")
    plan, state = freeze()
    path = unsigned.WORK / f"signed_{role}.json"
    if path.exists():
        verify(LOCK, read_json(path)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    model = unsigned.checkpoint(role, plan)
    tokenizer = Tokenizer.from_file(plan["settings"]["tokenizer"])
    prompts = [item["prompt"] for item in state["cases"].values()]
    rows, sentinel = engine.generate(model, prompts, tokenizer, plan["settings"])
    write_json(path, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(unsigned.MODELS[role]),
                      "input_positions": sum(len(r["input"]) for r in prompts),
                      "generated_positions": sum(r["total_new"] for r in rows),
                      "sentinel": sentinel, "rows": rows})
    print(role, len(rows), sum(r["correct"] for r in rows), sha(path), flush=True)


def report():
    _, state = freeze()
    comparisons = {}
    inputs = {}
    for format in ("trace", "signed"):
        data = {}
        for role in STAGES:
            path = unsigned.WORK / f"{format}_{role}.json"
            run = read_json(path)
            verify(LOCK if format == "signed" else unsigned.LOCK, run["protocol_sha256"])
            verify(unsigned.MODELS[role], run["checkpoint_sha256"])
            inputs[f"{format}_{role}"] = {
                "sha256": sha(path), "input_positions": run["input_positions"],
                "generated_positions": run["generated_positions"],
            }
            data[role] = {x["id"]: x["correct"] for x in run["rows"] if x["id"] in state["cases"]}
            if set(data[role]) != set(state["cases"]):
                raise ValueError("The prompt-format comparison must include identical questions")
        comparisons[format] = {
            "anchor": sum(data["anchor"].values()), "code": sum(data["code"].values()),
            "code_only": sorted(i for i in state["cases"] if data["code"][i] and not data["anchor"][i]),
            "anchor_only": sorted(i for i in state["cases"] if data["anchor"][i] and not data["code"][i]),
        }
    out = {"signed_protocol_sha256": sha(LOCK), "n": len(state["cases"]), "format_comparison": comparisons,
           "inputs": inputs, "admission": len(comparisons["signed"]["code_only"]) >= 4}
    write_json(unsigned.FOLDER / "signed_scores.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report", *STAGES))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    else:
        run(args.action, args.device)

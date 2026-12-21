"""Freeze small paired arithmetic and code cohorts, then record native generations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_transfer as phase
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_rollout_transfer import WitnessTokenizer

PLAN = Path("configs/math_branch_transfer.json")
LOCK = REPORTS / "math_branch_transfer_lock.json"
FIT_SCRIPT = Path("scripts/math_branch_transfer.py")
WORK = Path("results/ifeval_fusion/math_branch_transfer")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_branch_transfer")
ARM_NAMES = ("code", "math31", "donor", "label")


def freeze(cfg):
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    fit = [
        {"id": f"branch-fit-{i:02d}", "task": "gsm_diag", "question": question,
         "answer": str(answer), "expression": expression, "wrong_expression": wrong}
        for i, (question, answer, expression, wrong) in enumerate(cfg["fit"])
    ]
    assessment = [
        {"id": f"branch-math-{i:02d}", "task": "gsm_diag", "question": question, "answer": str(answer)}
        for i, (question, answer) in enumerate(cfg["assessment"])
    ] + [
        {"id": f"branch-code-{i:02d}", "task": "mbpp_diag", "question": question, "tests": tests}
        for i, (question, tests) in enumerate(cfg["code_assessment"])
    ]
    prior_math = [r for name in ("gsm_diag", "gsm8k") for r in load_rows(name)]
    prior_math += [{"question": r["Body"] + " " + r["Question"]}
                   for r in read_json(Path("data/diagnostics/svamp.json"))]
    prior_code = [r for name in ("mbpp_diag", "humaneval") for r in load_rows(name)]
    guard = [phase.ids(tok, text) for text in cfg["guard"]]

    def tokenize(rows, limit=None):
        records = []
        for row in rows:
            text, normal = prompt(row, settings)
            records.append({"row": row, "ids": phase.ids(tok, text), "limit": limit or normal})
        return records

    frozen = {
        "script_sha256": sha(__file__), "config_sha256": sha(PLAN), "source_sha256": sha(phase.SOURCE),
        "generation_lock_sha256": sha(diagnostic.LOCK), "settings": settings,
        "fit": tokenize(fit, cfg["rollout_tokens"]), "assess": tokenize(assessment), "guard": guard,
        "overlap": {
            "fit_assessment": diagnostic.overlap_audit(fit, assessment),
            "math_previous": diagnostic.overlap_audit(fit + assessment[:len(cfg["assessment"])], prior_math),
            "code_previous": diagnostic.overlap_audit(assessment[len(cfg["assessment"]):], prior_code),
        },
        "screen": "Both donor math endpoints improve on Code, neither code pass count nor paired macro declines.",
    }
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("The branch protocol changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, frozen)
    return frozen, tok


def scored_source(role, device):
    if role in ("code", "math31"):
        return phase.load(role, device)
    folder = ARTIFACTS / role
    manifest = read_json(folder / "fusion.json")
    verify(LOCK, manifest["lock_sha256"])
    verify(FIT_SCRIPT, manifest["fit_script_sha256"])
    for file, digest in manifest["shards"].items():
        verify(folder / file, digest)
    model = load_model(folder, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("The physical budget changed")
    return model


@torch.inference_mode()
def run(action, role, device, frozen, tokenizer):
    torch.cuda.set_device(device)
    settings = frozen["settings"]
    cases = frozen["fit" if action == "trace" else "assess"]
    destination = WORK / f"{action}_{role}.json"
    if destination.exists():
        raise FileExistsError(destination)
    model = scored_source(role, device)
    inputs = [(item["row"], item["ids"], item["limit"]) for item in cases]
    context = max(settings["cache_length"], ((max(len(ids) + limit for _, ids, limit in inputs) + 63) // 64) * 64)
    with decoder_layer_rope(), ThreadPoolExecutor(4) as executor:
        decoder = Decoder(model, batch=min(settings["batch_size"], len(inputs)), context=context)
        preflight = decoder.verify(inputs[0][1][:40])
        witness = WitnessTokenizer(tokenizer)
        rows, futures = [], {}
        for row, text, count, finish in decoder.generate(inputs, settings["stops"], witness, early_stop):
            item = {"id": row["id"], "task": row["task"], "text": text, "count": count, "finish": finish}
            if action == "trace":
                if len(witness.ids) != count or tokenizer.decode(witness.ids, skip_special_tokens=False) != text:
                    raise ValueError("Exact generated token replay failed")
                item["ids"] = list(witness.ids)
            else:
                futures[row["id"]] = executor.submit(score, row, text)
            rows.append(item)
        for item in rows:
            if action == "assess":
                item.update(futures[item["id"]].result())
    if {r["id"] for r in rows} != {r["id"] for r, _, _ in inputs} or len(rows) != len(inputs):
        raise ValueError("The native run did not emit exactly one result per input")
    WORK.mkdir(parents=True, exist_ok=True)
    if role in ("donor", "label"):
        receipt = ARTIFACTS / role / "fusion.json"
    else:
        alias = {"code": "olmo-code", "math31": "olmo-math31"}[role]
        receipt = Path("data/models") / alias / "source.json"
    write_json(destination, {"lock_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt),
                             "preflight": preflight, "rows": rows})
    print(action, role, len(rows), sha(destination), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "trace", "assess"))
    parser.add_argument("role", nargs="?", choices=ARM_NAMES)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    frozen, tokenizer = freeze(read_json(PLAN))
    if args.action == "freeze":
        print(sha(LOCK), frozen["overlap"])
    elif args.role is None or (args.action == "trace" and args.role not in ("code", "math31")):
        parser.error("A valid role is required")
    else:
        run(args.action, args.role, args.device, frozen, tokenizer)

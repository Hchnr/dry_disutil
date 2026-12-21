"""Extend only the fixed closed program requests after their 384-token floor."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_algorithm_sibling_framing as short
from scripts.ifeval_run import sha, verify, write_json

study, signature = short.study, short.signature
REPORT = short.REPORT / "long_delivery"
LOCK = REPORT / "protocol.json"


def freeze():
    if LOCK.exists():
        return signature.study.leases.pinned(LOCK)
    baseline = short.freeze()
    REPORT.mkdir(exist_ok=True)
    refs = (Path(__file__), short.LOCK, Path(baseline["cases"]), short.evaluation.REG)
    plan = {"pins": {str(p): sha(p) for p in refs}, "cases": baseline["cases"],
            "batch": baseline["generation"]["batch"], "short_cap": baseline["generation"]["code_cap"],
            "cap": 1536, "roles": study.ROLES,
            "scope": "Post-hoc terminal budget diagnosis after closed generated programs reached 384. "
                     "Keep the same program prompt, batch schedule, checkpoint, decoder and assertions. "
                     "Extend only the cap to 1536 for all roles. Compare the delivered prefixes against the short runs."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(role, gpu):
    plan = freeze()
    dest = REPORT / f"{role}.json"
    if dest.exists():
        return signature.study.leases.pinned(dest)
    registry, _, _ = short.evaluation.register()
    raw = registry["models"][role]
    root = Path(raw["path"])
    for s, expected in raw["shards"].items():
        verify(root / s, expected)
    verify(root / "config.json", raw["config_sha256"])
    verify(root / "tokenizer.json", raw["tokenizer_sha256"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tasks = [q for q in study.read(Path(plan["cases"])) if q["category"] == "code"]

    def judge(row, text):
        correct, verdict = short.closed.program_score(row, text)
        return {"correct": correct, "verdict": verdict}

    with signature.study.leases.gpu_lease(gpu) as device, patch.object(signature.guard.generation, "score", judge):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model = signature.study.original.teachers.common.load_model(root, device).requires_grad_(False)
        if sum(p.numel() for p in model.parameters()) != 7298011136 or model.dtype != torch.bfloat16:
            raise ValueError("The original matched checkpoints are required")
        rows, _, _ = signature.guard.generate(model, tok, tasks, plan, signature.models()["stops"])
    old_path = short.REPORT / f"{role}.json"
    earlier = signature.study.leases.pinned(old_path)["results"]["code"]
    if [r["id"] for r in rows] != [r["id"] for r in earlier]:
        raise ValueError("A frozen program roster differs from the short run")
    prefixes = sum(x["tokens"][:len(y["tokens"])] == y["tokens"] for x, y in zip(rows, earlier, strict=True))
    scored = {"pins": {str(p): sha(p) for p in (LOCK, old_path, Path(raw["receipt"]))}, "role": role, "gpu": gpu,
              "rows": rows, "same_short_prefix": prefixes, "correct": sum(r["correct"] for r in rows),
              "strict": sum(r["strict"] for r in rows), "eos": sum(r["natural_eos"] for r in rows)}
    write_json(dest, scored)
    print(role, {k: v for k, v in scored.items() if k not in ("pins", "rows")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=study.ROLES)
    parser.add_argument("--gpu", type=int, default=5)
    options = parser.parse_args()
    freeze() if options.role is None else run(options.role, options.gpu)

"""Run the same held sibling protocol with the official sharded teachers."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_algorithm_siblings as original
from scripts.ifeval_run import sha, verify, write_json


@torch.inference_mode()
def run(role, gpu):
    frozen = original.freeze()
    settings = frozen["settings"]
    dest = original.result_path(role)
    evaluator, suite = original.evaluation, original.signature
    if dest.exists():
        return suite.study.leases.pinned(dest)
    registered, _, _ = evaluator.register()
    spec = registered["models"][role]
    path = Path(spec["path"])
    for shard, digest in spec["shards"].items():
        verify(path / shard, digest)
    verify(path / "config.json", spec["config_sha256"])
    verify(path / "tokenizer.json", spec["tokenizer_sha256"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tasks = original.study.read(Path(settings["cases"]))
    if any(tok.encode(q["question"], add_special_tokens=False).ids != q["input_ids"] for q in tasks):
        raise ValueError("The teacher does not share the frozen task tokens")
    with suite.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        loader = suite.study.original.teachers.common.load_model
        model = loader(path, device).requires_grad_(False)
        if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != 7298011136:
            raise ValueError("The fixed-size teacher inventory changed")
        results = {}
        stops = suite.models()["stops"]
        for domain in ("math", "code"):
            subset = [q for q in tasks if q["category"] == domain]
            rows, _, _ = suite.guard.generate(
                model, tok, subset, {"batch": settings["batch"], "cap": settings[f"{domain}_cap"]}, stops)
            results[domain] = rows
            print(role, domain, sum(r["correct"] for r in rows), sum(r["strict"] for r in rows), flush=True)
    refs = (Path(__file__), original.LOCK, evaluator.REG, Path(spec["receipt"]))
    record = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "results": results}
    write_json(dest, record)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--roles", choices=original.study.TEACHERS, required=True, nargs="+")
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    for arm in args.roles:
        run(arm, args.gpu)

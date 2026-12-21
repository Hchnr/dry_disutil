"""Run the existing fixed fusion on the locked teacher-comparison math cohort."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import audit_olmo31_standardized_math_teachers as teachers
from scripts import recover_olmo31_answer_boundary_preflight as canary
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

REPORT = teachers.REPORT / "fixed_fusion"
WORK = teachers.WORK / "fixed_fusion"
LOCK = REPORT / "protocol.json"
ROLES = (*teachers.ROLES, "fixed_masked")


def freeze():
    p = teachers.checked()
    if LOCK.exists():
        proof = teachers.read(LOCK)
        for path, digest in proof["sources"].items():
            verify(Path(path), digest)
    else:
        model = teachers.independent.checkpoint_sources()["fixed_masked"]
        folder = Path(model["path"])
        sources = (Path(__file__), teachers.LOCK, Path(teachers.__file__), Path(canary.__file__),
                   folder / "tokenizer.json", folder / "config.json", Path(model["receipt"]))
        proof = {"sources": {str(path): sha(path) for path in sources}, "model": model,
                 "primary": "Same locked questions, format instructions, evaluator, native decoder and EOS policy. "
                            "Assess previously frozen fixed fusion against the best complete source teacher in each replicate. "
                            "No candidate construction or teacher selection uses outcomes on this cohort."}
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, proof)
    return p | {"models": p["models"] | {"fixed_masked": proof["model"]}}


def run(device):
    p = freeze()
    spec = p["models"]["fixed_masked"]
    out = WORK / "fixed_masked.json"
    if out.exists():
        verify(LOCK, teachers.read(out)["protocol_sha256"])
        return

    def load(_, role):
        if role != "fixed_masked":
            raise ValueError("Only the frozen fusion is in this supplement")
        path = Path(spec["path"])
        for filename, digest in spec["shards"].items():
            verify(path / filename, digest)
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        if any(tok.encode(case["prompt"], add_special_tokens=False).ids != case["input_ids"]
               for case in p["cases"]):
            raise ValueError("The native fusion tokenizer changed the prompts")
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        model = load_checkpoint(path, device)
        if sum(w.numel() for w in model.parameters()) != 7_298_011_136:
            raise ValueError("The exact same-parameter fusion is required")
        return model, tok

    class PairedDecoder(teachers.Decoder):
        def verify(self, example):
            first = super().verify(example)
            if all(first["top1"]):
                return first
            details = canary.disagreement(self, example)
            if any(max(row["flash_gap"], row["sdpa_gap"]) > .125 for row in details):
                raise ValueError(f"The cross-backend preflight exceeded the near-tie band: {details}")
            candidate = super().verify(p["cases"][1]["input_ids"][:48])
            return candidate | {"first": first, "first_logits": details}

    with (
        patch.multiple(teachers, LOCK=LOCK, WORK=WORK, checked=lambda: p, Decoder=PairedDecoder),
        patch.object(teachers.previous, "model_for", load),
    ):
        teachers.run("fixed_masked")


def score():
    p = freeze()
    rows, hashes, cases = {}, {}, p["cases"]
    expected = {c["id"] for c in cases}
    for role in ROLES:
        own = role == "fixed_masked"
        raw_path = (WORK if own else teachers.WORK) / f"{role}.json"
        raw = teachers.read(raw_path)
        verify(LOCK if own else teachers.LOCK, raw["protocol_sha256"])
        if raw["model"] != p["models"][role] or raw["role"] != role or len(raw["rows"]) != len(cases):
            raise ValueError("Mixed generation artifacts")
        hashes[role] = sha(raw_path)
        rows[role] = {row["id"]: row for row in raw["rows"]}
        if rows[role].keys() != expected:
            raise ValueError("Independent teacher and fusion question coverage differs")
    scores = {}
    for metric in ("exact", "strict", "standardized_exact"):
        values = np.array([[rows[role][c["id"]][metric] for c in cases] for role in ROLES], dtype=float)
        point, samples = bootstrap({metric: values}, 10000, 20261219)
        points, draws = point[metric], samples[metric]
        delta = draws[-1] - np.maximum(draws[0], draws[1])
        scores[metric] = {
            "passes": dict(zip(ROLES, values.sum(1).astype(int).tolist(), strict=True)),
            "fusion_vs_best_teacher_pp": points[-1] - max(points[:2]),
            "paired95_pp": np.quantile(delta, (.025, .975)).tolist(),
            "missed_teacher_union": [
                case["id"] for i, case in enumerate(cases) if values[:2, i].any() and not values[2, i]
            ],
            "fusion_only": [
                case["id"] for i, case in enumerate(cases) if values[2, i] and not values[:2, i].any()
            ],
        }
    out = {"protocol_sha256": sha(LOCK), "n": len(cases), "raw_sha256": hashes, "metrics": scores}
    write_json(REPORT / "scores.json", out)
    print({key: item["passes"] for key, item in scores.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score")
    sub.add_parser("run").add_argument("device")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        run(args.device)
    else:
        score()

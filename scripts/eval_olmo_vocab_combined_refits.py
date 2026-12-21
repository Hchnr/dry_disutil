"""Compose the disjoint input and Q/K refits at the original 6.146% budget."""

import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import eval_olmo_vocab_joint_refit as joint
import eval_olmo_vocab_qk_gram as gram
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from drydistill.eval_run import save

ROOT = joint.ROOT.with_name("olmo3_vocab_combined_refits")
WORK = joint.WORK.with_name(ROOT.name)
OUT = WORK / "combined_refits"
LOCK, RECEIPT = ROOT / "plan.json", ROOT / "construction.json"
FRESH = "combined_refits_c4"
ROLE = "combined_refits"


def freeze():
    if LOCK.is_file():
        return locked()
    base, anchor = joint.read(joint.PREVIOUS_LOCK), joint.read(joint.PREVIOUS_RECEIPT)
    arms = {"input": joint, "qk": gram}
    proofs = {}
    sources = [
        Path(__file__), Path(gram.__file__), Path(joint.__file__), joint.PREVIOUS_LOCK, joint.PREVIOUS_RECEIPT,
        joint.PREVIOUS / "per_document.csv", joint.PRIOR_LOCK, joint.METRIC_LOCK,
        joint.PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json", joint.SOURCE / "tokenizer.json",
        Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"),
    ]
    for part, runner in arms.items():
        proof = joint.read(runner.RECEIPT)
        joint.verify(runner.LOCK, proof["plan_sha256"])
        for file, mark in proof["sha256"].items():
            joint.verify(runner.OUT / file, mark)
        proofs[part] = proof["sha256"]
        sources.extend((runner.LOCK, runner.RECEIPT, runner.ROOT / "decision.json"))
    tokenizer = Tokenizer.from_file(str(joint.SOURCE / "tokenizer.json"))
    with patch.object(joint, "ROOT", ROOT):
        fresh, historical = joint.frozen_c4(tokenizer)
    for r in fresh["records"]:
        r["id"] = r["id"].replace("olmo-vocab-joint-refit-", "olmo-vocab-combined-refits-")
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return joint.seal(LOCK, {
        "inputs": historical | {str(p): joint.digest(p) for p in sources}, "fresh_c4": fresh,
        "source": anchor["sha256"], "arms": proofs, "teacher_files": base["teacher_files"],
        "teacher_parameters": base["physical"]["teacher"], "parameters": anchor["parameters"],
        "settings": base["settings"], "gate": {"teacher_upper": 2.0, "fresh_parent_upper": 0.1},
        "rule": "Compose the two disjoint physical refits selected after their separate diagnostics. Preserve the original "
                "bootstrap seed and all thresholds. Keep the Q/K Gram state, with only the input factor tensors and two BF16 "
                "gain tables copied from the independently built input refit. Measure the same historical cohorts plus another "
                "host-disjoint C4 cohort on all three entities. No new training positions, teacher forwards or backwards.",
    })


def locked():
    plan = joint.read(LOCK)
    for name, mark in plan["inputs"].items():
        joint.verify(Path(name), mark)
    return plan


def build():
    plan = locked()
    for name, path in (("input", joint.OUT), ("qk", gram.OUT)):
        for payload, mark in plan["arms"][name].items():
            joint.verify(path / payload, mark)
    state = load_file(gram.OUT / joint.WORD)
    factors = {joint.BASIS, joint.COEFFICIENTS}
    with safe_open(joint.OUT / joint.WORD, framework="pt") as refit:
        for name in factors:
            tensor = refit.get_tensor(name)
            if state[name].shape != tensor.shape or tensor.dtype != torch.bfloat16:
                raise ValueError("Disjoint input refit changed shape or precision")
            state[name] = tensor
    gains = sum(load_file(joint.OUT / name)["gain"].numel() for name in (joint.EXTRA, joint.SECOND_PARENT))
    total = sum(t.numel() for t in state.values()) + gains
    if total != plan["parameters"]:
        raise ValueError("Composition changed the physical parameter budget")
    OUT.mkdir(parents=True, exist_ok=True)
    for path in gram.OUT.iterdir():
        if path.name not in (joint.WORD, joint.EXTRA, joint.SECOND_PARENT):
            copyfile(path, OUT / path.name)
    for name in (joint.EXTRA, joint.SECOND_PARENT):
        copyfile(joint.OUT / name, OUT / name)
    temp = OUT / "model.partial"
    save_file(state, temp, metadata={"format": "pt"})
    temp.replace(OUT / joint.WORD)
    with (safe_open(OUT / joint.WORD, framework="pt") as stored,
          safe_open(gram.OUT / joint.WORD, framework="pt") as qk,
          safe_open(joint.OUT / joint.WORD, framework="pt") as inp):
        if any(not torch.equal(stored.get_tensor(name), (inp if name in factors else qk).get_tensor(name)) for name in state):
            raise ValueError("Physical composition differs from the registered source ownership")
    proof = {"plan_sha256": joint.digest(LOCK), "parameters": total, "input_factor_tensors": sorted(factors),
             "native_tensor_count": len(state), "training_tokens": 0, "forward": 0, "backward": 0,
             "sha256": {name: joint.digest(OUT / name) for name in (*plan["source"], "tokenizer.json")}}
    save(RECEIPT, proof)
    print(proof, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate", "report"))
    parser.add_argument("--role", choices=("teacher", "paired_rank384", ROLE))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build()
    else:
        plan = locked()
        with patch.multiple(gram, ROOT=ROOT, WORK=WORK, OUT=OUT, LOCK=LOCK, RECEIPT=RECEIPT,
                            FRESH=FRESH, COHORTS=(*joint.PAST, joint.PREVIOUS_FRESH, FRESH), SEED=plan["settings"]["seed"]):
            if args.action == "evaluate":
                gram.evaluate("gram_refit" if args.role == ROLE else args.role, args.device)
            else:
                gram.report()
        if args.action == "report":
            for name in ("summary.csv", "per_document.csv"):
                path = ROOT / name
                path.write_text(path.read_text().replace("gram_refit", ROLE), encoding="utf8")

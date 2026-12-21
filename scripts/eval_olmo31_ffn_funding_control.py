"""Factor out the effect of FFN funding cuts with an otherwise identical Q/K gain-off control."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from drydistill.olmo_independent_qk_residual import FACTOR_FILE, load_independent_qk_residual
from scripts import eval_olmo31_late_rank_qk_residual as evaluation
from scripts import export_olmo31_global_independent_qk as prior
from scripts.ifeval_run import sha, verify

REPORT, WORK = prior.REPORT / "ffn_funding_control", prior.WORK / "ffn_funding_control"
LOCK, RECEIPT = REPORT / "build.json", REPORT / "checkpoint.json"
CODEREPORT, CODEWORK = REPORT / "public_humaneval", WORK / "public_humaneval"
CODELOCK = CODEREPORT / "protocol.json"
READ, WRITE, CODE = prior.READ, prior.WRITE, evaluation.code
ROLE = "compact_factor_gains_off"


def export():
    if RECEIPT.exists():
        receipt = READ(RECEIPT)
        verify(LOCK, receipt["protocol_sha256"])
        return receipt
    formerly = READ(prior.RECEIPT)
    verify(prior.LOCK, formerly["protocol_sha256"])
    parent = formerly["models"][prior.ROLE]
    src = Path(parent["path"])
    for name, digest in (parent["shards"] | parent["metadata"]).items():
        verify(src / name, digest)
    build = {
        "pins": {str(p): sha(p) for p in (Path(__file__), prior.LOCK, prior.RECEIPT)},
        "source": parent,
        "scope": "Ablate only restored explicit BF16 Q/K gains, setting them to zero. All coefficients, "
                 "bases, coordinates, denominator repairs, FFN funding cuts, and readout remain identical. "
                 "This is a causal control, not a proposed student or a scoring-selected checkpoint.",
    }
    WRITE(LOCK, build)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    target = WORK / ROLE
    data = load_file(src / FACTOR_FILE)
    gain_names = [k for k in data if k.endswith(".gains")]
    if len(gain_names) != 64:
        raise ValueError("Expected one explicit Q/K gain for each projection in 32 layers")
    altered = data | {k: torch.zeros_like(data[k]) for k in gain_names}
    with TemporaryDirectory(prefix=".build-", dir=WORK) as scratch:
        stage = Path(scratch) / ROLE
        stage.mkdir(mode=0o700)
        for f in src.iterdir():
            if f.is_file() and f.name != FACTOR_FILE:
                shutil.copyfile(f, stage / f.name)
        verify(stage / prior.MODEL, parent["shards"][prior.MODEL])
        save_file(altered, stage / FACTOR_FILE, metadata={"format": "pt"})
        reread = load_file(stage / FACTOR_FILE)
        if any(not torch.equal(reread[k].view(torch.uint8), altered[k].view(torch.uint8)) for k in altered):
            raise ValueError("Gain-off intervention did not survive storage")
        net = load_independent_qk_residual(stage, "cpu")
        n = sum(p.numel() for p in net.parameters())
        if n != parent["parameters"]:
            raise ValueError("The gain ablation changed the physical budget")
        del net
        shards = parent["shards"] | {FACTOR_FILE: sha(stage / FACTOR_FILE)}
        spec = prior.local.NATIVE.model_record({"path": stage, "shards": shards, "parameters": n})
        stage.rename(target)
    record = {
        "protocol_sha256": sha(LOCK), "models": {ROLE: spec | {"path": str(target)}},
        "zeroed_gain_tensors": len(gain_names), "zeroed_gain_values": sum(data[k].numel() for k in gain_names),
        "same_base_and_physical_budget": True,
    }
    WRITE(RECEIPT, record)
    return record


def code_plan():
    original = CODE.freeze()
    artifact = READ(RECEIPT)
    verify(LOCK, artifact["protocol_sha256"])
    source = original | {
        "pins": {str(p): sha(p) for p in (Path(__file__), LOCK, RECEIPT, CODE.LOCK)},
        "models": original["models"] | artifact["models"],
        "scope": "Fixed public cohort originally frozen for the Action comparison. The same-size Q/K "
                 "gain-off sibling is compared to the Action host and to all existing factor archives.",
    }
    CODEWORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(CODELOCK, source)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "code", "compare"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "export":
        export()
    else:
        plan = code_plan()
        if args.stage == "code":
            with patch.multiple(CODE, WORK=CODEWORK, REPORT=CODEREPORT, LOCK=CODELOCK,
                                load_variable=load_independent_qk_residual):
                CODE.run(plan, (ROLE,), args.gpu)
        else:
            with patch.multiple(evaluation, ROLES=(ROLE,), roots=lambda _: (CODEREPORT, CODEWORK, CODELOCK)):
                evaluation.code_compare(plan)

"""Guard first decisions of executable programs in the phase-aware readout fit."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import fit_olmo31_phase_guarded_contract as phase
from scripts.ifeval_run import sha, verify, write_json

study, first = phase.study, phase.first
READ = study.READ
REPORT = phase.REPORT / "closed_source_guard"
WORK = phase.WORK / REPORT.name
LOCK, BUILD = REPORT/"protocol.json", REPORT/"construction.json"
ROLES = ("closed_guard_forward", "closed_guard_reverse")


def freeze():
    plan, rules = phase.freeze()
    bad = READ(phase.BUILD)
    verify(phase.LOCK, bad["protocol_sha256"])
    failures = [q for q in bad["rounds"] if "native_source" in q]
    if not failures or bad["checkpoints"]:
        raise ValueError("The phase fit requires a rejected native source observation")
    missed = failures[-1]["native_source"]
    if not any(v["lost_execution_eos"] for v in missed.values()):
        raise ValueError("No real executable source program was lost")
    files = (Path(__file__), phase.BUILD, phase.LOCK, study.LOCK, study.ROWS)
    frozen = rules | {"pins": {str(f): sha(f) for f in files},
                      "scope": "Keep all phase-aware objectives and gates. Give every previously successful "
                               "development trajectory an unconditional first-decision guard when it is the "
                               "registered reference path. No fresh outputs are used.",
                      "observed_source_losses": {v: r["lost_execution_eos"] for v,r in missed.items()}}
    if LOCK.exists() and READ(LOCK) != frozen:
        raise ValueError("The updated first-decision guard changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, frozen)
    return plan, frozen


def construct(plan, frozen, device):
    preexisting = phase.capture_code

    def phase_and_initial(net, shape, items, batch, p):
        records = preexisting(net, shape, items, batch, p)
        protected = [q for q in items if not q[2]]
        records.extend(first.capture(net, shape, protected, batch, 1, set(plan["stops"]), True))
        return records

    with patch.multiple(phase, REPORT=REPORT, WORK=WORK, LOCK=LOCK, BUILD=BUILD,
                        ROLES=ROLES, capture_code=phase_and_initial):
        phase.construct(plan, frozen, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", "construct", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    cfg = cli.parse_args()
    plan, frozen = freeze()
    if cfg.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        path = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{cfg.gpu}.lease"
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{cfg.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            if cfg.role == "construct":
                construct(plan, frozen, device)
            else:
                p = READ(BUILD)
                verify(LOCK, p["protocol_sha256"])
                study.run(plan, cfg.role, device, ["fresh"], False, extra=p["checkpoints"][cfg.role])

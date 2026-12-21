"""Write the verified code prefixes, including native early-EOS forks."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts import olmo31_signature_body_readout as readout
from scripts import olmo31_signature_body_writeback as old
from scripts.ifeval_run import sha, verify, write_json

REPORT = old.REPORT.parent / "math_body_writeback_eos"
WORK = old.WORK.parent / "math_body_writeback_eos"
LOCK = REPORT / "protocol.json"
CASES = WORK / "demonstrations.json"
READ = old.READ
CORE = old.core


def freeze():
    first = old.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        verify(CASES, p["cases_sha256"])
        return p
    selected = {q["case"]["id"]: q for q in READ(old.CASES)}
    group = old.dose.ladder.GROUPS[1]
    shape = evaluation.freeze()["shape"]["new"][group]
    originals = {}
    files = [Path(__file__), Path(readout.__file__), old.LOCK, old.CASES, old.dose.ROWS, evaluation.LOCK]
    for packet in sorted((evaluation.REPORT/"new/math31").glob(f"{group}_*.json")):
        row = READ(packet)
        verify(evaluation.LOCK, row["protocol_sha256"])
        raw = Path(row["raw"])
        verify(raw, row["sha256"])
        originals.update((r["id"], r) for r in READ(raw))
        files.extend((packet, raw))
    controls = {q["case"]["id"]: q for q in READ(old.dose.ROWS)["math31"]}
    eos_ids = []
    for n in old.dose.DOSES:
        arms = {}
        for role in ("teacher", "self"):
            note = old.dose.REPORT / f"math31_{n}_{role}.json"
            r = READ(note)
            verify(old.dose.LOCK, r["protocol_sha256"])
            verify(Path(r["raw"]), r["raw_sha256"])
            arms[role] = r["outcomes"]
            files.extend((note, Path(r["raw"])))
        for ident, source in arms["teacher"].items():
            if ident in selected or not source["correct"] or arms["self"][ident]["correct"]:
                continue
            native = originals[ident]
            row = controls[ident]
            target = row["eligible"][str(n)]["teacher"]
            prefix = native["tokens"]
            if (native["finish"] != "eos" or native["correct"] or len(target) <= len(prefix)
                    or target[:len(prefix)] != prefix):
                continue
            selected[ident] = {"case": row["case"], "prefix": target, "pivot": len(prefix),
                               "width": shape["prompt_width"], "context": shape["context"], "cap": shape["cap"],
                               "body_dose": n, "declaration_len": len(row["seeds"]["signature"]),
                               "anchor_prefix": prefix}
            eos_ids.append(ident)
    if not eos_ids:
        raise ValueError("The correction must include a real early-EOS fork")
    rows = list(selected.values())
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    CORE.old.SAVE(CASES, rows)
    reached = (3*len(rows)+3)//4
    p = first | {"pins": {str(q): sha(q) for q in files}, "cases_sha256": sha(CASES),
                 "eos_forks": eos_ids, "admission_reached": reached, "admission": reached,
                 "margin": first["action_margin"], "maximum_guard_changes": first["allowed_protection_changes"],
                 "broad_rms": .001, "allowed_full_logit_rms": .001,
                 "scope": "Correct omission of EOS when an archived emitted-token list is a proper prefix "
                          "of a verified program prefix. The actual stop is checked at its native fork. "
                          "Fit the same closed-loop output-row problem and preserve the original guard limits."}
    write_json(LOCK, p)
    print("registered", len(rows), "including early-EOS", len(eos_ids), flush=True)
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "construct"))
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    p = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock, patch.object(
                old, "CASES", CASES), patch.multiple(
                    readout, REPORT=REPORT, WORK=WORK, LOCK=LOCK, BUILD=REPORT/"construction.json"):
            fcntl.flock(lock, fcntl.LOCK_EX)
            dev = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(dev)
            torch.backends.cuda.matmul.allow_tf32 = False
            readout.construct(p, dev)

"""Register one externally admitted same-size checkpoint for the sealed teacher panel."""

import argparse
import fcntl
import os
import re
from pathlib import Path

import torch

from scripts import eval_olmo3_think_reserved_panel as panel
from scripts.ifeval_run import sha, verify, write_json

REGISTRATION = panel.REPORT / "candidate_registration.json"
ROLE = "admitted_candidate"
HEX = re.compile(r"[0-9a-f]{64}")


def open_public(path):
    path = path.resolve()
    if path.is_relative_to(panel.WORK.resolve()):
        raise ValueError("Admission and checkpoint receipts must come from the exposed development workflow")
    return path


def register(receipt_path, selection_path):
    receipt_path, selection_path = open_public(receipt_path), open_public(selection_path)
    exposed = panel.prior.read(receipt_path)
    protocol = panel.prior.read(panel.LOCK)
    raw_model = exposed["model"]
    weights = raw_model["shards"]
    folder = Path(raw_model["path"]).resolve()
    config = folder / "config.json"
    tokenizer = folder / "tokenizer.json"
    if exposed["parameters"] != protocol["params"]:
        raise ValueError("Candidate receipt does not have the reserved dense parameter count")
    if not weights or any(Path(name).name != name or not HEX.fullmatch(digest) or not (folder / name).is_file()
                          for name, digest in weights.items()):
        raise ValueError("Candidate receipt lacks complete named local shards and their expected SHA-256s")
    model_config = panel.prior.read(config)
    expected_config = panel.prior.read(Path(protocol["models"]["anchor"]["path"]) / "config.json")
    if any(model_config[k] != expected_config[k] for k in panel.prior.GEOMETRY):
        raise ValueError("Candidate changes the frozen dense model geometry")
    candidate_tokenizer_id = sha(tokenizer)
    known_tokenizers = {sha(Path(role["path"]) / "tokenizer.json") for role in protocol["models"].values()}
    if candidate_tokenizer_id not in known_tokenizers:
        raise ValueError("Candidate tokenizer is not one of the already locked same-input tokenizers")
    inputs = (Path(__file__).resolve(), panel.LOCK, receipt_path, selection_path, config, tokenizer)
    result = {
        "pins": {str(path): sha(path) for path in inputs},
        "parameters": protocol["params"], "role": ROLE,
        "model": {"path": str(folder), "receipt": str(receipt_path), "shards": weights},
        "selection_record": str(selection_path), "holdout_protocol_sha256": sha(panel.LOCK),
        "scope": "The single externally pre-admitted candidate. Registration reads no held prompts, gold, program tests or outcomes. The sealed candidate stage runs unchanged native evaluation and records only completion counts in the public report.",
    }
    if REGISTRATION.exists():
        if panel.prior.read(REGISTRATION) != result:
            raise ValueError("This holdout already has a different immutable candidate registration")
    else:
        write_json(REGISTRATION, result)
    return result


def run(gpu):
    registered = panel.prior.read(REGISTRATION)
    if registered["role"] != ROLE:
        raise ValueError("Unexpected sealed candidate role")
    for file, digest in registered["pins"].items():
        verify(Path(file), digest)
    verify(panel.LOCK, registered["holdout_protocol_sha256"])
    protocol = panel.locked()
    extended = protocol | {"models": protocol["models"] | {ROLE: registered["model"]}}
    with (panel.prior.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        torch.cuda.set_device(0)
        panel.run_role(extended, ROLE)
    complete = {}
    for domain in protocol["sizes"]:
        path = panel.REPORT / f"{ROLE}_{domain}_completion.json"
        receipt = panel.prior.read(path)
        verify(panel.LOCK, receipt["protocol_sha256"])
        verify(Path(receipt["sealed_path"]), receipt["sealed_output_sha256"])
        complete[domain] = {"path": str(path), "sha256": sha(path), "n": receipt["n"]}
    write_json(panel.REPORT / "candidate_completion.json", {
        "registration_sha256": sha(REGISTRATION), "holdout_protocol_sha256": sha(panel.LOCK),
        "completed_and_sealed": complete,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register_args = actions.add_parser("register")
    register_args.add_argument("--receipt", type=Path, required=True)
    register_args.add_argument("--selection-record", type=Path, required=True)
    run_args = actions.add_parser("run")
    run_args.add_argument("--gpu", choices=(4, 7), type=int, required=True)
    args = parser.parse_args()
    if args.action == "register":
        register(args.receipt, args.selection_record)
        print("registered exactly one sealed candidate", sha(REGISTRATION), flush=True)
    else:
        run(args.gpu)

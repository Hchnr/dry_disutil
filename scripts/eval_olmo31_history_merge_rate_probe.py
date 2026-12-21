"""Run frozen physical fusion models on the independent early-answer cohort."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_premature_rate_train as source
from scripts import eval_olmo31_history_preserving_code_merge as main
from scripts.ifeval_run import sha, verify, write_json

REPORT = main.fit.REPORT / "early_answer_rate_probe"
WORK = main.fit.WORK / "early_answer_rate_probe"
LOCK = REPORT / "protocol.json"
ROLES = ("fusion", "history_preserving")
read = main.read


def freeze():
    data, cohort = main.freeze(), source.checked()
    if LOCK.exists():
        protocol = read(LOCK)
        for name, digest in protocol["sources"].items():
            verify(Path(name), digest)
        return data, cohort
    build = read(main.fit.LOCK)
    previous = {r["id"] for r in build["guard_math"] + data["test"]["math"]}
    if previous.intersection(c["id"] for c in cohort["cases"]):
        raise ValueError("Supplemental evaluation overlaps the fit or primary evaluation")
    files = (Path(__file__), source.LOCK, Path(source.__file__), main.fit.LOCK, main.fit.EXPORT, main.LOCK)
    protocol = {
        "sources": {str(path): sha(path) for path in files},
        "scope": "Unmodified physical fusion models on the full independently frozen "
                 "remaining-amount/rate cohort. Reuse identical native batch, cap, EOS and scoring. "
                 "The candidate was exported earlier, before scoring the source teacher cohort.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, protocol)
    return data, cohort


@torch.inference_mode()
def run(role, device):
    data, cohort = freeze()
    path = WORK / f"{role}.json"
    if path.exists():
        verify(LOCK, read(path)["protocol_sha256"])
        return
    spec, tokenizer = main.specification(data, role)
    plan = {"models": {role: spec}, "tokenizer": tokenizer, "files": {tokenizer: data["sources"][tokenizer]}}
    trial = main.fit.fitter.bands.forks.trial
    model = trial.model_for(plan, role, device)
    tok = Tokenizer.from_file(tokenizer)
    if any(tok.encode(r["prompt"], add_special_tokens=False).ids != r["input_ids"] for r in cohort["cases"]):
        raise ValueError("The supplemental model has different prompt IDs")
    with decoder_layer_rope():
        dec = Decoder(model, batch=cohort["batch"], context=cohort["context"])
        preflight = main.native_probe(dec, data["smoke_inputs"], role)
        rows = source.iterate(cohort, dec, tok)
    write_json(path, {"protocol_sha256": sha(LOCK), "role": role, "model": spec, "rows": rows, "preflight": preflight})
    print(role, {name: sum(row[name] for row in rows) for name in ("exact", "strict", "premature_wrong")}, flush=True)


def report():
    primary, cohort = freeze()
    roles = source.ROLES + ROLES
    ids = [row["id"] for row in cohort["cases"]]
    raw, hashes = {}, {}
    for role in roles:
        teacher = role in source.ROLES
        path = (source.WORK if teacher else WORK) / f"{role}.json"
        body = read(path)
        verify(source.LOCK if teacher else LOCK, body["protocol_sha256"])
        spec = cohort["models"][role] if teacher else main.specification(primary, role)[0]
        if body["role"] != role or body["model"] != spec or Counter(r["id"] for r in body["rows"]) != Counter(ids):
            raise ValueError(f"Incomplete or wrong independent archive: {role}")
        raw[role], hashes[role] = {row["id"]: row for row in body["rows"]}, sha(path)
    metrics = {}
    for key in ("exact", "strict", "premature_wrong"):
        m = np.array([[raw[role][case][key] for case in ids] for role in roles], dtype=float)
        means, draws = bootstrap({key: m}, 10000, 20261219)
        metrics[key] = {"counts": dict(zip(roles, m.sum(1).astype(int).tolist(), strict=True)),
                        "candidate_vs_fusion_pp": means[key][3] - means[key][2],
                        "paired95_pp": np.quantile(draws[key][3] - draws[key][2], [.025, .975]).tolist()}
    traced = {}
    for role in roles:
        row = raw[role]["author-train-1767"]
        traced[role] = {key: row[key] for key in ("answer", "finish", "strict")} | {"new_tokens": len(row["tokens"])}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "n": len(ids), "raw_sha256": hashes,
                                       "metrics": metrics, "author-train-1767": traced})
    print(metrics, traced, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    sub.add_parser("report")
    job = sub.add_parser("run")
    job.add_argument("role", choices=ROLES)
    job.add_argument("device")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(args.role, args.device)
    else:
        report()

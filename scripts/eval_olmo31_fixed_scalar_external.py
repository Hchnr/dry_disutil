"""Score the fixed masked .75 checkpoint on the frozen uniform-donor external cohorts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill import generation
from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_uniform_external as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

ROLE = "fixed_masked"
REPORT = prior.REPORT.parent.parent / "fixed_scalar" / "external"
RAW = prior.RAW.parent.parent / "fixed_scalar" / "external"
LOCK = REPORT / "protocol.json"
REFERENCE = prior.ROLES
ROLES = (ROLE, *REFERENCE)
read = prior.read


def verify_sources(proof):
    for name, digest in proof["sources"].items():
        verify(Path(name), digest)


def freeze():
    if LOCK.exists():
        proof = read(LOCK)
        verify_sources(proof)
        return proof
    if (RAW / f"{ROLE}.json").exists():
        raise ValueError("External predictions already exist before this lock")

    base = prior.freeze()
    source_math = prior.REPORT / "math_scores.json"
    source_code = prior.REPORT / "code_scores.json"
    reference_math = read(source_math)
    reference_code = read(source_code)
    verify(prior.LOCK, reference_math["protocol_sha256"])
    verify(prior.LOCK, reference_code["protocol_sha256"])
    old_test = prior.official.freeze()
    formal_lock = REPORT.parent / "formal_protocol.json"
    formal = read(formal_lock)
    for k in ("expected_ids", "parameters", "settings", "prompt_sha256", "bootstrap"):
        if formal[k] != old_test[k]:
            raise ValueError(f"Changed original code generation protocol {k}")
    formal_scores = REPORT.parent / "scores.json"
    scores = read(formal_scores)
    verify(formal_lock, scores["protocol_sha256"])
    receipt = REPORT.parent / f"{ROLE}.json"
    scored = RAW.parent / f"{ROLE}.json"
    proof = read(receipt)
    native = read(scored)
    verify(receipt, formal["candidates"][ROLE]["receipt_sha256"])
    verify(receipt, native["checkpoint_sha256"])
    verify(formal_lock, native["protocol_sha256"])
    verify(scored, scores["raw_sha256"][ROLE])
    if proof["parameters"] != base["parameters"] or proof["weights_sha256"] != formal["candidates"][ROLE]["weights_sha256"]:
        raise ValueError("External candidate is not the scored original artifact")
    root = Path(proof["path"])
    verify(root / "config.json", proof["config_sha256"])
    verify(root / "tokenizer.json", proof["tokenizer_sha256"])
    verify(Path(base["settings"]["tokenizer"]), proof["tokenizer_sha256"])

    sources = [Path(__file__), prior.LOCK, source_math, source_code, formal_lock, formal_scores, receipt, scored,
               root / "config.json", root / "tokenizer.json", Path(base["settings"]["tokenizer"])]
    sources.extend(map(Path, base["sources"]))
    reference = {}
    for name in REFERENCE:
        raw = prior.RAW / f"{name}.json"
        verify(raw, reference_math["raw_sha256"][name])
        old = read(raw)
        verify(prior.LOCK, old["protocol_sha256"])
        if old["weights_digest"] != prior.external.digest(base["math_models"][name]["weights"]):
            raise ValueError(f"Archived external row weights changed {name}")
        entry = {"path": str(raw), "sha256": sha(raw)}
        sources.append(raw)
        if name in base["math_reference_64"]:
            retained = base["math_reference_64"][name]
            verify(Path(retained["path"]), retained["sha256"])
            sources.append(Path(retained["path"]))
            entry["retained"] = retained
        reference[name] = entry

    prior_code = read(source_code)["rows"]
    if any(set(prior_code[name]) != set(base["plus_ids"]) for name in REFERENCE):
        raise ValueError("Archived code references do not cover identical HumanEval+ cases")
    common, additional, plus = base["common"], base["additional"], base["plus_ids"]
    if (len(common), len(additional), len(plus)) != (64, 32, 158) or len(set(plus)) != 158:
        raise ValueError("Frozen external coverage changed")
    locked = {
        **{k: base[k] for k in ("parameters", "settings", "common", "additional", "plus_ids", "bootstrap",
                               "short_context", "long_context", "short_budget", "long_budget", "batch")},
        "sources": {str(f): sha(f) for f in sorted(set(sources))},
        "math_models": {ROLE: {"path": str(root), "weights": {"model.safetensors": proof["weights_sha256"]}}},
        "prior_lock_sha256": sha(prior.LOCK), "math_reference": reference, "code_reference": str(source_code),
        "code_formal_raw": str(scored), "candidate_receipt_sha256": sha(receipt),
        "scope": "Post-formal external replication of one immutable masked scalar .75 artifact. Exact old P1 64+32, "
                 "native B16 BF16 768→1280 cache geometry; paired by numeric template. HumanEval+ reruns "
                 "the same stronger assertions on unchanged formal code continuations. Report raw and actual EOS "
                 "separately. Reference archives are matched inputs and native policy. No fitting or updates.",
    }
    verify_sources(locked)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, locked)
    print("locked fixed-masked external", sha(LOCK), len(common) + len(additional), len(plus), flush=True)
    return locked


def math(device):
    proof = freeze()
    torch.cuda.set_device(device)
    with patch.multiple(prior, freeze=lambda: proof, REPORT=REPORT, RAW=RAW, LOCK=LOCK, NEW_ROLES=(ROLE,)):
        prior.math(ROLE, device)


def comparison(values, draws):
    out = {name: paired(values[0] - values[i], draws[0] - draws[i]) for i, name in enumerate(ROLES[1:], start=1)}
    out["strongest_teacher"] = paired(values[0] - values[-2:].max(), draws[0] - draws[-2:].max(0))
    return out


def report_math():
    proof = freeze()
    path = RAW / f"{ROLE}.json"
    new = read(path)
    verify(LOCK, new["protocol_sha256"])
    if new["weights_digest"] != prior.external.digest(proof["math_models"][ROLE]["weights"]):
        raise ValueError("Wrong external math weights digest")
    rows = {ROLE: new["rows"]}
    for name, ref in proof["math_reference"].items():
        rows[name] = read(Path(ref["path"]))["rows"]
        if "retained" in ref:
            rows[name] = read(Path(ref["retained"]["path"]))["rows"] + rows[name]
    common = proof["common"]
    additional = proof["additional"]
    expected = [r["row"]["id"] for r in common + additional]
    if any([r["id"] for r in rows[name]] != expected for name in ROLES):
        raise ValueError("Differing paired case order")
    tables = {}
    for label, start, stop in (("retained_64", 0, 64), ("new_32", 64, 96), ("pooled_96", 0, 96)):
        groups = [r["row"]["group"] for r in (common + additional)[start:stop]]
        if len(set(groups)) != len(groups) // 2 or any(a != b for a, b in zip(groups[::2], groups[1::2], strict=True)):
            raise ValueError("Invalid paired template order")
        tables[label] = {}
        modes = {"raw": lambda r: r["raw"], "true_eos": lambda r: r["raw"] and r["finish"] == "eos",
                 "explicit_eos": lambda r: r["strict"], "native_eos": lambda r: r["finish"] == "eos"}
        for mode, flag in modes.items():
            y = np.array([[flag(r) for r in rows[name][start:stop]] for name in ROLES], dtype=bool)
            v, d = bootstrap({"math": y.reshape(len(ROLES), len(groups)//2, 2).mean(-1)}, *proof["bootstrap"])
            tables[label][mode] = {"count": dict(zip(ROLES, map(int, y.sum(1)), strict=True)),
                                   "paired": comparison(v["math"], d["math"])}
    write_json(REPORT / "math_scores.json", {"protocol_sha256": sha(LOCK), "raw_candidate_sha256": sha(path),
                                            "metrics": tables})
    print("external P1 pooled", tables["pooled_96"], flush=True)


def report_code():
    proof = freeze()
    release, original = prior.external.prior.code_items()
    raw = Path(proof["code_formal_raw"])
    code = {r["id"]: r for r in read(raw)["rows"] if r["task"] == "humaneval"}
    ids = proof["plus_ids"]
    if len(code) != 164 or not all(i in code for i in ids):
        raise ValueError("Missing exact formal code item for augmented check")
    tests = {i: original[i] | {"tests": [prior.external.prior.augmented_test(release[i])]} for i in ids}

    def score_item(i):
        if code[i]["correct"]:
            return generation.score(tests[i], code[i]["text"])["verdict"]
        return "base_failed"

    verdicts = read(Path(proof["code_reference"]))["rows"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        verdicts[ROLE] = dict(zip(ids, pool.map(score_item, ids), strict=True))
    y = np.array([[verdicts[name][i] == "pass" for i in ids] for name in ROLES], dtype=bool)
    v, d = bootstrap({"code": y}, *proof["bootstrap"])
    counts = dict(zip(ROLES, map(int, y.sum(1)), strict=True))
    write_json(REPORT / "code_scores.json", {"protocol_sha256": sha(LOCK), "raw_candidate_sha256": sha(raw),
                                            "counts": counts, "rows": verdicts,
                                            "paired": comparison(v["code"], d["code"])})
    print("external HumanEval+", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "math", "report-math", "report-code"))
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    if args.stage == "math":
        math(args.device)
    else:
        {"freeze": freeze, "report-math": report_math, "report-code": report_code}[args.stage]()

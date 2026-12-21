"""Cold-score the paired and projected head edits on a fixed benchmark subset."""

import argparse
import fcntl
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts import fit_olmo3_shape_projected_readout as construction
from scripts import olmo3_prefix_posterior_transfer as previous
from scripts import olmo3_shape_projected_readout as exp
from scripts.ifeval_run import sha, verify, write_json

REPORT = exp.REPORT / "cold"
WORK = exp.WORK / "cold"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
DOMAINS = ("code", "math")
PRIMARY_ROLES = ("mixed", "paired", "projected")
ROLES = (*PRIMARY_ROLES, "posterior", "anchor", "think")
SOURCE = {"math": Path("data/diagnostics/gsm8k.jsonl"), "code": Path("data/diagnostics/humaneval.jsonl")}
SIZES = {"math": 36, "code": 20}
CAPS = {"math": 768, "code": 512}
EXCLUDED = re.compile(r"\b(?:encrypt\w*|decrypt\w*|cipher\w*|obfuscat\w*|password\w*|hash\w*|security|"
                      r"factori[sz]\w*|prime\w*|modular|modulo|xor|discrete log|rsa|sha|aes|lattice\w*|"
                      r"reverse engineering|packet\w*|network\w*|intrusion\w*|squirt gun\w*)\b", re.IGNORECASE)


def ranked(path):
    return sorted((json.loads(line) for line in path.read_text().splitlines()),
                  key=lambda q: hashlib.sha256(("shape-projected-v1:" + q["id"]).encode()).hexdigest())


def create_cases(source):
    tokenizer = Tokenizer.from_file(str(Path(source["base"]["path"]) / "tokenizer.json"))
    aliases = set(source["unsupported_alias_ids"])
    cases = {d: [] for d in DOMAINS}
    for domain in DOMAINS:
        for item in ranked(SOURCE[domain]):
            question = item["question"]
            if reserved.OUT_OF_SCOPE.search(question) or EXCLUDED.search(question):
                continue
            if domain == "math":
                answer = previous.prior.scoring.final_rational("Answer: " + str(item["answer"]))
                if answer is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + question + "\n")
                case = {"id": item["id"], "prompt": prompt, "gold": str(answer)}
            else:
                case = {"id": item["id"], "function": item["entry"], "tests": item["tests"]}
                reference = question + item["reference"]
                if reserved.OUT_OF_SCOPE.search(reference) or EXCLUDED.search(reference):
                    continue
                if not previous.prior.program_score(case, reference)[0]:
                    continue
                case["prompt"] = ("Implement the complete Python function whose specification follows. "
                                  "Return exactly one fenced Python code block with the complete function. "
                                  "Do not include a test harness.\n\n" + question.strip() + "\n\n"
                                  "Write the full implementation now.\n")
            case["question"] = question
            ids = tokenizer.encode(case["prompt"], add_special_tokens=False).ids
            if len(ids) > 256 or aliases.intersection(ids):
                continue
            case["input_ids"] = ids
            cases[domain].append(case)
            if len(cases[domain]) == SIZES[domain]:
                break
        if len(cases[domain]) != SIZES[domain]:
            raise ValueError(f"Not enough eligible {domain} benchmark cases")
    if len({tuple(q["input_ids"]) for rows in cases.values() for q in rows}) != sum(SIZES.values()):
        raise ValueError("The two benchmark subsets contain duplicate input IDs")
    return cases


def freeze():
    source = exp.freeze()
    if LOCK.exists():
        p = exp.READ(LOCK)
        for f, digest in p["pins"].items():
            verify(Path(f), digest)
        verify(CASES, p["sealed_cases_sha256"])
        return p
    construction.freeze()
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    cases = create_cases(source)
    reserved.write_private(CASES, cases)
    files = (Path(__file__), exp.LOCK, construction.LOCK, previous.prior.LOCK, Path(previous.prior.__file__),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"), *SOURCE.values())
    plan = {"pins": {str(f): sha(f) for f in files}, "sealed_cases_sha256": sha(CASES), "sizes": SIZES,
            "caps": CAPS, "stops": previous.prior.STOPS, "params": source["parameters"],
            "bootstrap_seed": 78621, "bootstrap_draws": 20000,
            "scope": "A fixed hash-ranked subset of published elementary arithmetic and benign algorithm "
                     "benchmarks, independent of all calibration prompts for this experiment. Past work "
                     "may have used these benchmarks. Adopt the same exact-value / isolated-execution "
                     "scorer and additionally require real EOS. This strict short-budget subset is "
                     "not the official full dataset pass@1. Do not select the intervention using it. "
                     "Run authors' actual endpoints too. Report both marginal scores and the same "
                     "case succeeding in B4 and B8 jointly."}
    write_json(LOCK, plan)
    return plan


def checkpoint(role):
    p = exp.freeze()
    if role == "mixed":
        return p["base"]
    if role == "posterior":
        return p["prior_posterior"]
    if role in ("anchor", "think"):
        return previous.freeze()["sources"][role]
    artifact = exp.READ(exp.OUT)
    verify(construction.LOCK, artifact["fit_protocol_sha256"])
    return artifact["artifacts"][role]


@torch.inference_mode()
def run(p, role, batch, gpu):
    spec = checkpoint(role)
    root = Path(spec["path"])
    cases = exp.READ(CASES)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    base = Tokenizer.from_file(str(Path(exp.freeze()["base"]["path"]) / "tokenizer.json"))
    if any(tok.id_to_token(i) != base.id_to_token(i) for i in p["stops"]):
        raise ValueError("Native endpoint changed stopping semantics")
    for group in cases.values():
        for q in group:
            if tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
                raise ValueError("Prompt tokenization differs across physical models")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    with (exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        for part, expected in spec["shards"].items():
            verify(root / part, expected)
        model = previous.prior.common.load_model(root, device)
        if sum(t.numel() for t in model.parameters()) != p["params"]:
            raise ValueError("The cold-loaded model physically changed parameter count")
        for d in DOMAINS:
            public = REPORT / f"{role}_b{batch}_{d}_completion.json"
            private = WORK / f"{role}_b{batch}_{d}.json"
            if public.is_file():
                existing = exp.READ(public)
                verify(LOCK, existing["protocol_sha256"])
                verify(private, existing["sealed_output_sha256"])
                if existing["shards"] != spec["shards"]:
                    raise ValueError("The completed role names a different checkpoint")
                continue
            print("starting native benchmark subset", role, batch, d, len(cases[d]), flush=True)
            rows = previous.prior.generate(model, tok, p | {"rows": cases, "batch": batch}, role, d, "shared")
            if {x["id"] for x in rows} != {x["id"] for x in cases[d]} or len(rows) != len(cases[d]):
                raise ValueError("Case set changed in native benchmark decode")
            reserved.write_private(private, rows)
            write_json(public, {"protocol_sha256": sha(LOCK), "shards": spec["shards"],
                                "sealed_output_path": str(private), "sealed_output_sha256": sha(private),
                                "role": role, "batch": batch, "domain": d, "n": len(rows)})
            print("completed native benchmark subset", role, batch, d, flush=True)


def load(role, batch, domain):
    f = REPORT / f"{role}_b{batch}_{domain}_completion.json"
    r = exp.READ(f)
    verify(LOCK, r["protocol_sha256"])
    outcome = Path(r["sealed_output_path"])
    verify(outcome, r["sealed_output_sha256"])
    rows = exp.READ(outcome)
    return {row["id"]: row for row in rows}


def summarize(p):
    seed = np.random.default_rng(p["bootstrap_seed"])
    geometry = (4, 8)
    roles_at = {4: PRIMARY_ROLES, 8: ROLES}
    counts, resamples = {}, {}
    for batch in geometry:
        counts[batch], resamples[batch] = {}, {}
    counts["both"], resamples["both"] = {}, {}
    for d, cases in exp.READ(CASES).items():
        ids = [row["id"] for row in cases]
        values = {}
        draws = seed.integers(0, len(ids), (p["bootstrap_draws"], len(ids)))
        for batch in geometry:
            counts[batch][d], values[batch] = {}, {}
            for role in roles_at[batch]:
                rows = load(role, batch, d)
                if set(rows) != set(ids):
                    raise ValueError("Cold inference did not cover the frozen cases")
                strict = np.array([rows[k]["strict"] for k in ids], dtype=bool)
                values[batch][role] = strict
                counts[batch][d][role] = {"strict": int(strict.sum()), "raw": sum(rows[k]["correct"] for k in ids),
                                        "eos": sum(rows[k]["finish"] == "eos" for k in ids), "n": len(ids)}
                resamples[batch][role] = (resamples[batch].get(role, 0.) + strict[draws].mean(1) / 2)
        counts["both"][d] = {}
        for role in PRIMARY_ROLES:
            a, b = values[4][role], values[8][role]
            both = a & b
            counts["both"][d][role] = {"strict": int(both.sum()), "different_result_between_batches":
                                      int((a != b).sum()), "n": len(ids)}
            resamples["both"][role] = resamples["both"].get(role, 0.) + both[draws].mean(1) / 2
    results = {}
    for batch, by_domain in counts.items():
        macro = {r: np.mean([100 * role_counts[r]["strict"] / role_counts[r]["n"]
                             for role_counts in by_domain.values()])
                 for r in resamples[batch]}
        comparisons = {}
        for lhs, rhs in (("projected", "mixed"), ("projected", "paired"), ("paired", "mixed")):
            values = (resamples[batch][lhs] - resamples[batch][rhs]) * 100
            comparisons[f"{lhs}_vs_{rhs}"] = {"macro_pp": float(macro[lhs] - macro[rhs]),
                                             "ci95_pp": np.quantile(values, [.025, .975]).tolist()}
        if batch == 8:
            strongest = np.maximum(resamples[batch]["think"], resamples[batch]["anchor"])
            comparisons["projected_vs_best_actual_teacher"] = {
                "macro_pp": float(macro["projected"] - max(macro["think"], macro["anchor"])),
                "ci95_pp": np.quantile((resamples[batch]["projected"] - strongest) * 100, [.025, .975]).tolist()}
        results[str(batch)] = {"domains": by_domain, "macro_pct": macro, "paired": comparisons}
    write_json(REPORT / "paired_results.json", {"protocol_sha256": sha(LOCK), "results": results})
    print(results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--batch", type=int, choices=(4, 8))
    cli.add_argument("--gpu", type=int)
    a = cli.parse_args()
    p = freeze()
    if a.action == "run":
        if any(x is None for x in (a.role, a.batch, a.gpu)):
            cli.error("--role/--batch/--gpu required for the native run")
        run(p, a.role, a.batch, a.gpu)
    elif a.action == "summarize":
        summarize(p)

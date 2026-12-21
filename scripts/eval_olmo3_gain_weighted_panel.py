"""Register the fixed weights-only candidate on the frozen 64+36 generation panel."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo3_kl_budget_fresh_holdout as original
from scripts import olmo3_qk_gain_weighted_budget as candidate
from scripts.ifeval_run import sha, verify, write_json


held, base = original.held, original.base
ROLE = candidate.ROLE
REFERENCES = ("interp75", "kl_budget")
REPORT = candidate.REPORT / "frozen_generation_supplement"
WORK = candidate.WORK / REPORT.name
LOCK = REPORT / "protocol.json"


def freeze():
    if LOCK.exists():
        plan = base.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    old = original.freeze()
    path = candidate.REPORT / f"{ROLE}.json"
    spec = base.read(path)
    verify(candidate.LOCK, spec["protocol_sha256"])
    verify(candidate.REPORT / "mask.json", spec["selected_masks_sha256"])
    if (spec["parameters"] != old["parameters"]["kl_budget"] or
            any(spec[field] != 0 for field in ("text_tokens", "model_forwards", "gradient_updates")) or
            old["sizes"] != {"math": 64, "code": 36} or old["graph"]):
        raise ValueError("Wrong recorded weights-only candidate or frozen native generation panel")
    folder = Path(spec["path"])
    for name, digest in spec["files"].items():
        if not name.endswith(".safetensors"):
            verify(folder / name, digest)
    marked = {"path": str(folder), "receipt": str(path),
              "shards": {n:h for n,h in spec["files"].items() if n.endswith(".safetensors")}}
    if held.physical_parameters(marked, True) != spec["parameters"]:
        raise ValueError("The measured BF16 weight count differs from the fixed candidate")
    verify(folder/"tokenizer.json", sha(Path(old["models"]["interp75"]["path"]) / "tokenizer.json"))
    cases = base.read(original.CASES)
    for domain, q in cases.items():
        if (original.apps.serial_hash([item["id"] for item in q]) != old["ids_sha256"][domain] or
                original.apps.serial_hash([item["input_ids"] for item in q]) != old["input_ids_sha256"][domain]):
            raise ValueError("The frozen prompt schedule or token IDs changed")
    dependencies = (Path(__file__), original.LOCK, original.CASES, candidate.LOCK, candidate.REPORT / "mask.json",
                    path, Path(original.__file__), Path(held.__file__), Path("src/drydistill/olmo_decode.py"),
                    Path("src/drydistill/olmo_rope.py"), folder / "config.json", folder / "tokenizer.json")
    plan = {k: old[k] for k in ("case_sha256", "batch", "stops", "caps", "graph", "context", "sizes",
                                "ids_sha256", "input_ids_sha256", "decoder", "inference")}
    plan.update({"models": old["models"] | {ROLE: marked},
                 "parameters": old["parameters"] | {ROLE: spec["parameters"]},
                 "references": {r: str(original.REPORT) for r in REFERENCES},
                 "pins": {str(p): sha(p) for p in dependencies},
                 "scope": "One already written weights-only model. Identical original 64+36 prompts, order, "
                          "decoder and strict scoring. Prior teacher and real-state KL raw receipts are read "
                          "only for paired analysis after this model finishes. Supplementary exploratory intervals "
                          "on a reused panel whose original aggregates were already published."})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def run(plan, gpu):
    def load(model, device):
        return held.load_paired_parent_vocab(Path(model["path"]), device), None

    with (base.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(held, REPORT=REPORT, WORK=WORK, CASES=original.CASES, LOCK=LOCK, GPUS={ROLE: gpu}), \
                patch.object(held.original_loader.native, "load_model", load):
            held.evaluate(plan, ROLE)


def rows(report, role, domain, lock, ids, count):
    receipt = base.read(report / f"{role}_{domain}_completion.json")
    verify(lock, receipt["protocol_sha256"])
    raw_path = Path(receipt["raw_path"])
    verify(raw_path, receipt["raw_sha256"])
    raw = base.read(raw_path)
    if (raw["role"] != role or raw["domain"] != domain or raw["protocol_sha256"] != sha(lock) or
            receipt["parameters"] != count or not len(raw["rows"]) == receipt["n"] == len(ids)):
        raise ValueError("Mismatched generation identity, protocol or volume")
    result = {r["id"]: r for r in raw["rows"]}
    if len(raw["rows"]) != len(ids) or set(result) != set(ids):
        raise ValueError("Different prompt coverage")
    return [result[i] for i in ids], receipt


def summarize(plan):
    rng = np.random.default_rng(plan["inference"]["seed"])
    n_draws = plan["inference"]["draws"]
    cases = base.read(original.CASES)
    regions, receipts, deltas, points = {}, {}, {r: [] for r in REFERENCES}, {r: [] for r in REFERENCES}
    for domain, prompts in cases.items():
        ids = [q["id"] for q in prompts]
        runs = {}
        for role in (ROLE, *REFERENCES):
            folder, lock = (REPORT, LOCK) if role == ROLE else (original.REPORT, original.LOCK)
            runs[role], receipts[f"{role}/{domain}"] = rows(folder, role, domain, lock, ids, plan["parameters"][role])
        draws = rng.integers(0, len(ids), (n_draws, len(ids)))
        info = {"counts": {}, "contrasts": {}}
        for role, records in runs.items():
            info["counts"][role] = {"n": len(records), "strict": sum(r["strict"] for r in records),
                                     "correct": sum(r["correct"] for r in records),
                                     "eos": sum(r["finish"] == "eos" for r in records),
                                     "median_tokens": float(np.median([len(r["tokens"]) for r in records]))}
            if domain == "math":
                info["counts"][role]["termination"] = dict(Counter(held.math_status(r) for r in records))
        for ref in REFERENCES:
            pairs = list(zip(runs[ROLE], runs[ref], strict=True))
            same = [(a["tokens"], a["finish"]) == (b["tokens"], b["finish"]) for a,b in pairs]
            if any(eq and a["correct"] != b["correct"] for eq,(a,b) in zip(same,pairs,strict=True)):
                raise ValueError("Identical output received a different grade")
            diff = np.array([int(a["strict"]) - int(b["strict"]) for a,b in pairs])
            deltas[ref].append(diff[draws].mean(1))
            points[ref].append(diff.mean())
            info["contrasts"][ref] = {"paired_strict": held.interval(diff, draws), "exact_sequence_matches": sum(same),
                                      "wins": [q for q,v in zip(ids,diff,strict=True) if v==1],
                                      "losses": [q for q,v in zip(ids,diff,strict=True) if v==-1]}
        regions[domain] = info
    macro = {ref: {"delta_pp": float(100*np.mean(points[ref])),
                   "paired_95ci_pp": (100*np.quantile(np.mean(deltas[ref],0), [.025,.975])).tolist()}
             for ref in REFERENCES}
    write_json(REPORT / "paired.json", {"protocol_sha256": sha(LOCK), "domains": regions, "equal_domain_macro": macro,
                                       "original_and_supplemental_receipts": receipts})
    print("paired macro", macro, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "run", "summarize"))
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    plan = freeze()
    print("Frozen supplementary registration", sha(LOCK), plan["sizes"], flush=True)
    if args.operation == "run":
        run(plan, args.gpu)
        summarize(plan)
    if args.operation == "summarize":
        summarize(plan)

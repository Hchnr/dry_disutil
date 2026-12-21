"""Secondary complete-Teacher comparisons on the sealed late-margin tasks."""

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo3_causal_late_margin as cold
from scripts import olmo3_causal_late_margin_probe as probe
from scripts.ifeval_run import sha, verify, write_json

LOCK = cold.REPORT / "teacher_protocol.json"
ROLES = ("anchor", "think")


def freeze():
    p = cold.get_panel()
    if LOCK.exists():
        record = probe.fit_read(LOCK)
        for f, value in record["pins"].items():
            verify(f, value)
        return record
    plan = probe.freeze()
    record = {"pins": {str(f): sha(f) for f in (Path(__file__), cold.LOCK, cold.REVIEW, probe.LOCK,
                                             probe.REPORT / "construction.json")},
              "models": {r: plan["teachers"][r] for r in ROLES}, "case_sha256": p["cases_sha256"],
              "primary": "Secondary comparison to actual anchor and Think endpoints on exactly the 60 originally "
                         "fixed cold prompts. Report paired rank against the stronger endpoint selected in each "
                         "paired bootstrap replicate. Endpoint outputs do not change the artifact, sample set, "
                         "dose, development admission, or baseline."}
    write_json(LOCK, record)
    return record


def run(role, device):
    record, p = freeze(), cold.get_panel()
    spec = record["models"][role]
    path = Path(spec["path"])
    for f, value in spec["shards"].items():
        verify(path / f, value)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = probe.fit_read(cold.CASES)
    if any(tokenizer.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]
           for cases in rows.values() for q in cases):
        raise ValueError("Endpoint has different token coordinates on the held prompts")
    model = cold.BASE.common.load_model(path, device)
    if sum(t.numel() for t in model.parameters()) != cold.BASE.PARAMETERS:
        raise ValueError("Endpoint is not the equivalent native parameter class")
    for d in ("code", "math"):
        file = cold.WORK / f"{role}_{d}.json"
        receipt = cold.REPORT / f"{role}_{d}_completion.json"
        print("starting endpoint", role, d, flush=True)
        result = cold.BASE.generate(model, tokenizer, p | {"rows": rows}, role, d, "shared")
        if sorted(q["id"] for q in result) != sorted(q["id"] for q in rows[d]):
            raise ValueError("Endpoint result did not cover the same cases")
        probe.safety.reserved.write_private(file, {"rows": result})
        write_json(receipt, {"teacher_protocol_sha256": sha(LOCK), "raw_path": str(file), "raw_sha256": sha(file),
                             "model": spec, "n": len(result)})
        print("complete endpoint", role, d, sum(q["strict"] for q in result), flush=True)


def stats():
    freeze()
    p = cold.get_panel()
    rng = np.random.default_rng(p["seed"])
    sampled, point, counts, receipts = {}, {}, {}, {}
    for d, questions in probe.fit_read(cold.CASES).items():
        order = [q["id"] for q in questions]
        idx = rng.integers(0, len(order), (p["draws"], len(order)))
        counts[d] = {}
        for role in (*cold.ROLES, *ROLES):
            out = probe.fit_read(cold.REPORT / f"{role}_{d}_completion.json")
            if role in ROLES:
                verify(LOCK, out["teacher_protocol_sha256"])
            else:
                verify(cold.LOCK, out["protocol_sha256"])
            verify(out["raw_path"], out["raw_sha256"])
            r = {q["id"]: q for q in probe.fit_read(out["raw_path"])["rows"]}
            if set(order) != set(r):
                raise ValueError("Paired teacher study is missing cases")
            receipts[f"{role}/{d}"] = out
            strict = np.array([r[k]["strict"] for k in order], dtype=int)
            point[role] = point.get(role, 0.0) + strict.mean() / 2
            sampled[role] = sampled.get(role, 0.0) + strict[idx].mean(axis=1) / 2
            counts[d][role] = {"strict": int(strict.sum()), "raw_correct": sum(q["correct"] for q in r.values()),
                               "eos": sum(q["finish"] == "eos" for q in r.values())}
    winner = max(point[r] for r in ROLES)
    maxima = np.maximum(*(sampled[r] for r in ROLES))
    against = {r: {"point_pp": 100 * (point[r] - winner),
                   "interval_pp": (100 * np.quantile(sampled[r] - maxima, [.025, .975])).tolist()}
               for r in cold.ROLES}
    result = {"teacher_protocol_sha256": sha(LOCK), "sealed_cold_protocol_sha256": sha(cold.LOCK),
              "receipts": receipts, "counts": counts, "points": point, "against_strongest_endpoint": against}
    write_json(cold.REPORT / "teacher_results.json", result)
    print(counts, point, against, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "stats", *ROLES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "stats":
        stats()
    else:
        run(args.action, args.device)

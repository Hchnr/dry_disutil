"""Reuse the original MATH-500/LBPP protocol for two teacher-skew checkpoints."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_fusion_independent_domains as stock
from scripts import eval_olmo31_teacher_skew_independent as independent
from scripts import olmo31_teacher_skew_reciprocal as merge
from scripts import recover_olmo31_answer_boundary_preflight as native
from scripts.ifeval_run import sha, verify, write_json

REPORT = merge.REPORT / "external_domains"
WORK = merge.WORK / "external_domains"
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
OLD_SCORES = stock.REPORT / "scores.json"
CANARIES = independent.CODE_DIR / "protocol.json"
NEW = ("teacher_skew", "reverse_skew")
BASE = stock.ROLES
TEACHERS = ("code31", "math31")
ROLES = (*NEW, *BASE)
MAX_NEAR_TIE = .125
read = stock.read
Decoder = stock.Decoder


def freeze():
    original = stock.checked()
    if LOCK.exists():
        plan = read(LOCK)
        for path, digest in plan["sources"].items():
            verify(Path(path), digest)
        return plan
    if {k: len(v) for k, v in original["cohorts"].items()} != {"math": 93, "code": 101}:
        raise ValueError("The old independent domain cohorts changed")
    known = read(OLD_SCORES)
    verify(stock.LOCK, known["protocol_sha256"])
    originals = {role: {} for role in BASE}
    for role in BASE:
        for domain in original["caps"]:
            path = stock.RESULTS / f"{role}_{domain}.json"
            verify(path, known["raw_sha256"][role][domain])
            originals[role][domain] = str(path)
    models, receipts = {}, {}
    for role in NEW:
        receipt = merge.REPORT / f"{role}.json"
        spec = read(receipt)
        verify(merge.LOCK, spec["protocol_sha256"])
        if spec["role"] != role or spec["parameters"] != stock.PARAMETERS:
            raise ValueError(f"An independently frozen same-size artifact is required for {role}")
        folder = Path(spec["path"])
        verify(folder / "config.json", spec["config_sha256"])
        verify(folder / "tokenizer.json", spec["tokenizer_sha256"])
        native_tok = stock.Tokenizer.from_file(str(folder / "tokenizer.json"))
        if any(native_tok.encode(item["row"]["prompt"], add_special_tokens=False).ids != item["input"]
               for group in original["cohorts"].values() for item in group):
            raise ValueError(f"Frozen native input parity failed for {role}")
        models[role] = {"path": str(folder), "shards": {"model.safetensors": spec["weights_sha256"]},
                        "receipt": str(receipt)}
        receipts[role] = str(receipt)
    smoke = read(CANARIES)["smoke_inputs"]
    files = (Path(__file__), stock.LOCK, Path(stock.__file__), OLD_SCORES, merge.LOCK, CANARIES,
             Path(native.__file__), *(Path(p) for p in receipts.values()),
             *(Path(p) for by_domain in originals.values() for p in by_domain.values()))
    plan = {"sources": {str(p): sha(p) for p in files}, "original_protocol_sha256": sha(stock.LOCK),
            "new_models": models, "baseline_raw": originals, "old_scores": str(OLD_SCORES),
            "cohorts": {"math": 93, "code": 101}, "roles": list(ROLES), "native_non_scoring_canaries": smoke,
            "native_near_tie_maximum_gap": MAX_NEAR_TIE,
            "primary": original["primary"], "secondary": original["secondary"],
            "analysis": {"seed": stock.math500.SEED, "replicates": stock.math500.REP,
                         "best_teacher": "Maximum of the two complete teachers' equal-weight macro in each paired resample. "
                                         "Subtask teacher maxima apply only inside their own domains."},
            "scope": "Reuse all original inputs, prompt IDs, BF16 batch/cache/RoPE, original math/EOS and isolated APPS-style "
                     "LBPP assertion scoring, and original stock raw and per-item outcomes with verified hashes. "
                     "Run only two new same-parameter checkpoints; evaluate them as locked articles with no fit or reselection. "
                     "A discrepant original first-row verification may use the already frozen non-scoring canaries "
                     "only within the existing 0.125 near-tie rule, never by changing generation or score."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("external fixed cohort", sha(LOCK), plan["cohorts"], flush=True)
    return plan


class ExternalDecoder(Decoder):
    """Only permit the established near-tie recovery during the non-scoring verify."""

    def verify(self, prompt):
        default = Decoder.verify(self, prompt)
        if all(default["top1"]):
            return default
        protocol = read(LOCK)
        primary = native.disagreement(self, prompt)
        threshold = protocol["native_near_tie_maximum_gap"]
        if not primary or any(max(x["flash_gap"], x["sdpa_gap"]) > threshold for x in primary):
            raise ValueError(f"Original native verification disagreed beyond the prespecified near-tie threshold: {primary}")
        receipts = []
        for ids in protocol["native_non_scoring_canaries"]:
            alternative = Decoder.verify(self, ids)
            receipts.append(alternative)
            if all(alternative["top1"]):
                return {"top1": alternative["top1"], "original_probe": default, "original_near_ties": primary,
                        "non_scoring_probes": receipts, "resolution_protocol_sha256": sha(LOCK)}
            if any(max(x["flash_gap"], x["sdpa_gap"]) > threshold for x in native.disagreement(self, ids)):
                raise ValueError("A non-scoring canary exceeded the native near-tie threshold")
        raise ValueError("All frozen non-scoring canaries disagreed with the native decoder")


def original_settings(plan):
    original = stock.checked()
    verify(stock.LOCK, plan["original_protocol_sha256"])
    return original | {"models": original["models"] | plan["new_models"]}


def run(role, index):
    plan = freeze()
    original = original_settings(plan)
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(stock, checked=lambda: original, RESULTS=WORK, Decoder=ExternalDecoder):
            stock.run(role, f"cuda:{index}")


def archived_scores(plan, original):
    archived = read(Path(plan["old_scores"]))
    out = {}
    for role in BASE:
        out[role] = {}
        for domain, filename in plan["baseline_raw"][role].items():
            path = Path(filename)
            verify(path, archived["raw_sha256"][role][domain])
            raw = read(path)
            verify(stock.LOCK, raw["protocol_sha256"])
            if (raw["role"], raw["domain"], raw["model"]) != (role, domain, original["models"][role]):
                raise ValueError("The original baseline raw evidence changed")
            expected = [c["row"]["id"] for c in original["cohorts"][domain]]
            outcomes = archived["per_item"][role][domain]
            if [v["id"] for v in outcomes] != expected or Counter(v["id"] for v in raw["rows"]) != Counter(expected):
                raise ValueError("The old per-item table does not match the frozen raw inputs")
            out[role][domain] = outcomes
    return out


def compare(rows, original, metric):
    arrays = {task: np.array([[item[metric] for item in rows[role][task]] for role in ROLES], dtype=float)
              for task in original["caps"]}
    values, draws = stock.bootstrap(arrays, stock.math500.REP, stock.math500.SEED)
    result = {}
    for domain, values_here in values.items():
        sample, result_domain = draws[domain], {}
        indexes = {r: i for i, r in enumerate(ROLES)}
        for role, idx in indexes.items():
            if role not in NEW:
                continue
            points = {r: float(values_here[i]) for r, i in indexes.items()}
            bounds = {}
            teacher_idx = [indexes[t] for t in TEACHERS]
            teacher_point = max(points[t] for t in TEACHERS)
            refs = {"best_complete_teacher": (teacher_point, sample[teacher_idx].max(0))}
            for label in ("fixed_masked", *[r for r in NEW if r != role], *TEACHERS):
                refs[label] = points[label], sample[indexes[label]]
            for ref, (ref_value, ref_draws) in refs.items():
                item = {"difference_pp": float(values_here[idx] - ref_value),
                        "interval95_pp": np.quantile(sample[idx] - ref_draws, [.025, .975]).tolist()}
                if domain != "specialty" and ref in indexes:
                    a, b = arrays[domain][idx], arrays[domain][indexes[ref]]
                    item |= {"gains": int((a > b).sum()), "losses": int((a < b).sum())}
                bounds[ref] = item
            result_domain[role] = bounds
        result[domain] = {"scores_percent": dict(zip(ROLES, values_here.tolist(), strict=True)),
                          "new_role_paired": result_domain}
        if domain != "specialty":
            result[domain]["correct_counts"] = dict(zip(ROLES, arrays[domain].sum(1).astype(int).tolist(), strict=True))
            result[domain]["n"] = len(arrays[domain][0])
    return result


def report():
    plan = freeze()
    original = original_settings(plan)
    outcomes = archived_scores(plan, original)
    hashes = {}
    # Use the unmodified original judge, and don't regenerate the verified stock runs.
    with patch.object(stock, "RESULTS", WORK):
        for role in NEW:
            outcomes[role], hashes[role] = {}, {}
            for domain in original["caps"]:
                outcomes[role][domain], hashes[role][domain] = stock.scored(original, role, domain)
    tables = {metric: compare(outcomes, original, metric) for metric in ("primary", "raw")}
    artifact = {"protocol_sha256": sha(LOCK), "original_domain_protocol_sha256": sha(stock.LOCK),
                "stock_scores_sha256": sha(OLD_SCORES), "new_raw_sha256": hashes, "tables": tables,
                "per_item": outcomes}
    write_json(OUT, artifact)
    print("strict counts", {d: v["correct_counts"] for d, v in tables["primary"].items() if d != "specialty"}, flush=True)
    t = tables["primary"]["specialty"]
    print("strict equal weight", t["scores_percent"], t["new_role_paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=NEW)
    cli.add_argument("--device", type=int, choices=(3, 4))
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    elif args.role and args.device is not None:
        run(args.role, args.device)
    else:
        cli.error("--role and --device are required for inference")

"""Seal a third distance cohort whose distracting record uses the same arithmetic schema."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from drydistill.olmo_layerwise_qk_residual import load_layerwise_qk_residual
from scripts import eval_olmo31_distance_arithmetic_holdout as old
from scripts import eval_olmo31_distance_arithmetic_replication as rep
from scripts import export_olmo31_global_independent_qk as global_qk
from scripts import export_olmo31_late_rank_qk_residual as late
from scripts import olmo31_distance_matched_records_author as author
from scripts.ifeval_run import sha, verify

REPORT = old.REPORT.with_name("olmo31_distance_matched_records")
WORK = old.WORK.with_name(REPORT.name)
LOCK, ROWS = REPORT / "protocol.json", WORK / "cases.json"
NATIVE, READ, WRITE = old.native, old.READ, rep.WRITE
ROLES = (old.ACTION, global_qk.ROLE, *late.MODES.values())


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if LOCK.exists():
            plan = READ(LOCK)
            for p, digest in plan["pins"].items():
                verify(p, digest)
            verify(ROWS, plan["rows_sha256"])
            return plan
        previous, replication = old.freeze(), rep.freeze()
        for source in (global_qk, late):
            verify(source.LOCK, READ(source.RECEIPT)["protocol_sha256"])
        base = previous["models"][old.ACTION]
        models = {old.ACTION: base} | READ(global_qk.RECEIPT)["models"] | READ(late.RECEIPT)["models"]
        if set(models) != set(ROLES) or any(
            spec["parameters"] > base["parameters"] or
            spec["metadata"]["tokenizer.json"] != base["metadata"]["tokenizer.json"]
            for spec in models.values()
        ):
            raise ValueError("The sealed matched-records variants differ in tokenizer or budget")
        vocab = Path(base["path"]) / "tokenizer.json"
        verify(vocab, base["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(vocab))
        sources = (*old.OLD, (old.ROWS, old.LOCK, sha(old.LOCK)), (rep.ROWS, rep.LOCK, sha(rep.LOCK)))
        verify(rep.ROWS, replication["rows_sha256"])
        with patch.multiple(old, AUTHOR=Path(author.__file__), FAMILY_UNITS=author.FAMILIES, OLD=sources):
            banks, counts, distance = old.make_bank(tok, previous)
            exclusions, sizes = old.exclude(banks, tok)
        fields = ("batch", "shape", "stops", "groups", "draws", "noninferiority_lower_pp")
        files = (Path(__file__), Path(author.__file__), Path(NATIVE.__file__), old.ROWS, rep.ROWS,
                 old.LOCK, rep.LOCK, global_qk.LOCK, global_qk.RECEIPT, late.LOCK, late.RECEIPT, vocab)
        NATIVE.PRIVATE_WRITE(ROWS, banks)
        plan = {field: previous[field] for field in fields} | {
            "pins": exclusions | {str(p): sha(p) for p in files}, "rows_sha256": sha(ROWS),
            "models": models, "roles": list(ROLES), "task_count": 48, "seed": 15100927,
            "wording_distance_roles": old.VIEWS, "family_sizes": counts, "token_distance": distance,
            "exclusion_counts": sizes,
            "scope": "New held-out matched-record arithmetic. Each distractor contains the same operational "
                     "schema and yields a distinct verified answer. The source label determines which facts "
                     "apply. Actual questions and answers enter neither allocation, spectrum, nor model. "
                     "Swap the two records at identical token length. Keep generation limits, tokenizer, "
                     "task pairing, and strict exact-value-plus-EOS grading fixed.",
        }
        WRITE(LOCK, plan)
        print(LOCK, sha(LOCK), counts, distance, flush=True)
        return plan


def run(plan, role, group, gpu):
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    params = {"REPORT": REPORT, "WORK": WORK, "LOCK": LOCK, "ROWS": ROWS}
    if role == global_qk.ROLE:
        params["load_variable"] = load_independent_qk_residual
    elif role in late.MODES.values():
        params["load_variable"] = load_layerwise_qk_residual
    with patch.multiple(NATIVE, **params), lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(plan, role, group, gpu)


def compare(plan):
    banks = READ(ROWS)
    ids = [r["id"] for r in banks[NATIVE.GROUPS[0]]]
    if len(ids) != plan["task_count"] or any([r["id"] for r in banks[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("Matched-record task pairing changed")
    observations, packets = {}, {}
    with patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
        for role in ROLES:
            observations[role], proof = rep.gather(plan, role, ids)
            packets |= proof
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    counts = {role: {k: dict(zip(("near", "far"), v.sum(1).tolist(), strict=True)) for k, v in ar.items()}
              for role, ar in observations.items()}
    effects = {}
    for left in late.MODES.values():
        effects[left] = {}
        for right, values in observations.items():
            if right == left:
                continue
            near, far = observations[left]["strict"] - values["strict"]
            effects[left][right] = {k: rep.paired(v, draws) for k, v in (
                ("near", near), ("far", far), ("pooled", (near + far) * .5), ("far_minus_near", far - near),
            )}
    path = REPORT / "comparison.json"
    WRITE(path, {"protocol_sha256": sha(LOCK), "counts": counts, "paired": effects, "packets": packets})
    print(path, sha(path), counts, effects, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--group", choices=NATIVE.GROUPS)
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "run":
        if args.role is None or args.group is None or args.gpu is None:
            cli.error("Specify one frozen role, near/far group and GPU")
        run(plan, args.role, args.group, args.gpu)
    elif args.stage == "compare":
        compare(plan)

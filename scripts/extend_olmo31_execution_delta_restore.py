"""One preregistered development extension of the execution rollback screen."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from drydistill.generation import prompt
from scripts import fit_olmo31_execution_delta_restore as fit
from scripts import olmo31_execution_delta_restore as original
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = original.REPORT / "extended"
LOCK = REPORT / "protocol.json"
WORK = original.WORK / "extended"
ART = original.ART / "extended"


def freeze():
    if LOCK.exists():
        value = read_json(LOCK)
        for path, digest in value["extended_sources"].items():
            verify(Path(path), digest)
        return value
    earlier = original.freeze()
    first_attempt = read_json(fit.FIT_LOCK)
    verify(original.LOCK, first_attempt["study_sha256"])
    if first_attempt["constructible"]:
        raise ValueError("Extension is registered only for a failed initial execution screen")
    blocked, prior = pools.banned_rows()
    catalogs = sorted(REPORTS.glob("*/plan.json"))
    for p in catalogs:
        blocked.extend(pools.row_fields(read_json(p)))
    blocked.extend(x["row"]["question"] for x in earlier["train"] + earlier["blind"])
    rows = pools.take("execution-donor-rollback-20261219-extension", pools.mbpp_rows(601, 974, "train"),
                      80, blocked, True)
    cfg = earlier["settings"]
    tok = Tokenizer.from_file(cfg["tokenizer"])
    math = Tokenizer.from_file(str(original.folder("math31") / "tokenizer.json"))
    supplement = []
    for row in rows:
        text, limit = prompt(row, cfg)
        ids = tok.encode(text, add_special_tokens=False).ids
        if math.encode(text, add_special_tokens=False).ids != ids:
            raise ValueError(f"Ordinary token coordinates differ in {row['id']}")
        supplement.append({"row": row, "ids": ids, "limit": limit})
    sources = (Path(__file__), original.LOCK, Path(original.__file__), Path(fit.__file__), fit.FIT_LOCK,
               original.raw("train", "code31"), original.raw("train", "donor_only"),
               Path("data/diagnostics/mbpp_author_full.jsonl"), *prior, *catalogs)
    locked = earlier | {"train": earlier["train"] + supplement, "supplement": supplement,
                        "extended_sources": {str(p): sha(p) for p in set(sources)}, "previous_lock_sha256": sha(original.LOCK),
                        "extension": "One frozen 80-prompt MBPP training supplement after the 40-prompt gate failed. "
                                     "Keep the two-program minimum, solver, model shape, control and untouched "
                                     "blind outcomes. Do not repeat the first 40 generations."}
    return original.donor.sweep.topology.budget.energy.previous.seal(LOCK, locked)


@contextmanager
def binding(plan, work=WORK):
    with patch.multiple(original, LOCK=LOCK, WORK=work, REPORT=REPORT, ART=ART, freeze=lambda: plan), +         patch.multiple(fit, FIT_LOCK=REPORT / "fit_protocol.json", FIT=REPORT / "fit.json"):
        yield


def supplement(role, device):
    plan = freeze()
    with binding(plan | {"train": plan["supplement"]}, WORK / "supplement"):
        original.run("train", role, device)


def stitch_train(role, plan):
    old_path = original.raw("train", role)
    extra_path = WORK / "supplement" / f"train_{role}.json"
    first, extra = read_json(old_path), read_json(extra_path)
    verify(original.LOCK, first["protocol_sha256"])
    verify(LOCK, extra["protocol_sha256"])
    for source in (first, extra):
        verify(original.receipt(role), source["checkpoint_sha256"])
    rows = first["rows"] + extra["rows"]
    if len(rows) != 120 or {r["id"] for r in rows} != {c["row"]["id"] for c in plan["train"]}:
        raise ValueError("Supplemental prompt coverage differs")
    write_json(WORK / f"train_{role}.json", {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(original.receipt(role)),
                                            "rows": rows, "source_hashes": [sha(old_path), sha(extra_path)]})


def construct(device):
    plan = freeze()
    for role in ("code31", "donor_only"):
        stitch_train(role, plan)
    with binding(plan):
        fit.construct(device)


def blind(role, device):
    plan = freeze()
    if role in ("code31", "math31", "donor_only"):
        old = original.raw("blind", role)
        result = read_json(old)
        verify(original.LOCK, result["protocol_sha256"])
        verify(original.receipt(role), result["checkpoint_sha256"])
        if {r["id"] for r in result["rows"]} != {c["row"]["id"] for c in plan["blind"]}:
            raise ValueError("The independent benchmark IDs changed")
        write_json(WORK / f"blind_{role}.json", result | {"protocol_sha256": sha(LOCK), "source_sha256": sha(old)})
    else:
        with binding(plan):
            original.run("blind", role, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "supplement", "construct", "blind", "report"))
    parser.add_argument("--role", choices=original.ROLES)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "supplement" and args.role in ("code31", "donor_only"):
        supplement(args.role, args.device)
    elif args.action == "construct":
        construct(args.device)
    elif args.action == "blind" and args.role:
        blind(args.role, args.device)
    elif args.action == "report":
        plan = freeze()
        with binding(plan):
            original.report()
    else:
        parser.error("select a role compatible with the requested stage")

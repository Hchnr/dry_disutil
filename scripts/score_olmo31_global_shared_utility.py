"""Use the same full utility panel for the globally allocated shared factor."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import export_olmo31_global_shared_qk as shared
from scripts import score_olmo31_shared_qk_utility as study
from scripts.ifeval_run import sha, verify

REPORT, WORK = shared.REPORT / "common_utility", shared.WORK / "common_utility"
LOCK = REPORT / "protocol.json"
LOCAL_PLAN, LOCAL_WORK = study.LOCK, study.WORK
LOCAL_RECEIPT = study.REPORT / "same_head_dense.json"
LOCAL_ROLE = study.LOCAL


def freeze():
    with patch.multiple(study, factor=shared, LOCAL=shared.ROLE, REPORT=REPORT,
                        WORK=WORK, LOCK=LOCK, __file__=__file__):
        return study.freeze()


def report(plan):
    earlier = study.READ(LOCAL_PLAN)
    archived = study.READ(LOCAL_RECEIPT)
    verify(LOCAL_PLAN, archived["protocol_sha256"])
    for path, digest in archived["paired_archives"].items():
        verify(path, digest)
    refs = {
        study.DENSE: (earlier, LOCAL_WORK),
        LOCAL_ROLE: (earlier, LOCAL_WORK),
        study.BASE: (study.READ(study.BASE_PROTOCOL), study.PUBLIC),
    }
    rng = np.random.default_rng(plan["settings"]["seed"])
    outcomes, receipt_hashes = {}, {}
    for role, (cfg, ref) in refs.items():
        comparisons, samples = {}, []
        for task in study.TASKS:
            current = study.gate.checked_runs(plan, WORK, shared.ROLE, task)
            before = study.gate.checked_runs(cfg, ref, role, task)
            difference, draw = study.contrast(plan, current, before, task, rng)
            raw = WORK / task / shared.ROLE
            for p in (raw / "collected.json", raw / f"{task}.jsonl"):
                receipt_hashes[str(p)] = sha(p)
            comparisons[task] = difference
            if task != "wiki_test":
                samples.append(draw)
        comparisons["macro"] = {"delta_pp": float(np.mean([comparisons[t]["delta_pp"] for t in study.TASKS[1:]])),
                               "ci95_pp": np.quantile(np.stack(samples).mean(0), [.025, .975]).tolist()}
        policy = plan["gate"]
        flags = {"ppl": comparisons["wiki_test"]["ci95_pct"][1] <= policy["wiki_test_ppl_upper_relative_percent"],
                 "macro": comparisons["macro"]["ci95_pp"][0] >= policy["macro_accuracy_lower_pp"],
                 "each": all(comparisons[t]["ci95_pp"][0] >= policy["each_core_task_lower_pp"]
                             for t in study.TASKS[1:])}
        outcomes[role] = {"comparison": comparisons, "passes": flags}
    path = REPORT / "comparison.json"
    study.WRITE(path, {"protocol_sha256": sha(LOCK), "archived_reference_sha256": sha(LOCAL_RECEIPT),
                       "outputs": outcomes, "candidate_receipts": receipt_hashes})
    print(path, sha(path), outcomes, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--gpu", type=int, default=6)
    args = cli.parse_args()
    torch.set_num_threads(4)
    frozen = freeze()
    if args.stage == "run":
        with patch.multiple(study, factor=shared, LOCAL=shared.ROLE, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            study.run(frozen, shared.ROLE, study.TASKS, args.gpu)
    elif args.stage == "report":
        report(frozen)
    else:
        print(LOCK, sha(LOCK), flush=True)

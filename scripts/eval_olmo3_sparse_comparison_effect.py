"""Compare a qualified sparse patch to both registered arms on the revealed panel."""

from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo3_local_comparison_transfer as panel
from scripts import olmo3_sparse_comparison_repair as sparse
from scripts import report_olmo3_local_comparison_asserted as audited
from scripts.ifeval_run import sha, verify, write_json


prior, runner = panel.prior, panel.runner
REPORT, WORK = sparse.REPORT / "revealed_transfer", sparse.WORK / "revealed_transfer"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    fit, replay, free = [prior.pinned(path) for path in (sparse.FIT, sparse.RELOAD, sparse.FREE)]
    if not (fit["published"] and replay["reload_pass"] and free["ready_for_public"]):
        raise ValueError("Only an independently qualified sparse candidate may be evaluated")
    verify(sparse.MODEL, fit["pins"][str(sparse.MODEL)])
    reference = prior.pinned(audited.RESULT)
    seed = panel.freeze()
    corrected = prior.READ(audited.CORRECTED)
    if len(corrected) != reference["n"] or any(not all(test.startswith("assert ") for test in q["tests"]) for q in corrected):
        raise ValueError("The revealed comparison requires corrected executable assertions")
    files = (Path(__file__), Path(runner.__file__), panel.LOCK, panel.JOIN, audited.RESULT,
             audited.CORRECTED, sparse.MODEL, sparse.FIT, sparse.RELOAD, sparse.FREE)
    data = {key: seed[key] for key in ("gpu", "shapes", "cap", "stops", "parameters", "cases")}
    data.update(pins={str(p): sha(p) for p in files}, models={sparse.ROLE: prior.READ(sparse.MODEL)},
                scope="Post-hoc preservation comparison on 20 previously revealed programs. The two original "
                      "arms and sparse candidate use the same device and corrected assertions. The sparse "
                      "mask is selected solely with the native archive before retesting.")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_json(LOCK, data)
    return data


def score_details(role, key, fixed, plan):
    shape = int(key[-1])
    name = f"{role}_b{shape}.json"
    work, report, protocol = {
        sparse.ROLE: (WORK, REPORT, LOCK),
        panel.BASE: (panel.WORK, panel.REPORT, panel.LOCK),
        panel.candidate.ROLE: (panel.WORK, panel.REPORT, panel.JOIN),
    }[role]
    raw, receipt = work / name, report / name
    sealed = prior.READ(receipt)
    verify(raw, sealed["raw_sha256"])
    verify(protocol, sealed["registration_sha256"])
    rows = prior.READ(raw)["rows"]
    if [q["id"] for q in rows] != plan["cases"]:
        raise ValueError("Scored panel changed its frozen order")
    corrected = rows if role == sparse.ROLE else fixed["per_case"][role][key]
    mask = {q["id"] for q in corrected if q["strict"]}
    return mask, [panel.incumbent.tokens_of(q) for q in rows], receipt


def evaluate():
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    plan = freeze()
    with patch.multiple(runner, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=audited.CORRECTED):
        runner.score(plan, plan["models"])
    fixed = prior.pinned(audited.RESULT)
    roles = (panel.BASE, panel.candidate.ROLE, sparse.ROLE)
    receipts, summaries, masks, sequences = {str(LOCK): sha(LOCK)}, {}, {}, {}
    for role in roles:
        b1, tokens_1, source_1 = score_details(role, "B1", fixed, plan)
        b4, tokens_4, source_4 = score_details(role, "B4", fixed, plan)
        masks[role] = b1 & b4
        sequences[role] = {"B1": tokens_1, "B4": tokens_4}
        summaries[role] = {"strict_both": len(masks[role]), "strict_B1": len(b1), "strict_B4": len(b4),
                           "tokens_B1": sum(map(len, tokens_1)), "tokens_B4": sum(map(len, tokens_4))}
        receipts.update({str(path): sha(path) for path in (source_1, source_4)})
    comparisons = {}
    selected = sparse.ROLE
    for role in roles[:-1]:
        comparisons[role] = {"gains": sorted(masks[selected] - masks[role]), "losses": sorted(masks[role] - masks[selected]),
                             "identical_output": {key: sum(a == b for a, b in zip(seqs, sequences[selected][key], strict=True))
                                                  for key, seqs in sequences[role].items()}}
    result = {"pins": receipts, "models": summaries, "sparse_relative_to": comparisons}
    write_json(OUTCOME, result)
    print(summaries, comparisons, flush=True)
    return result


if __name__ == "__main__":
    evaluate()

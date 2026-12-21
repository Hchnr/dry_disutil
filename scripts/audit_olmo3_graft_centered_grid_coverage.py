"""Compare the original and centered physical row on revealed B4 decode states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import audit_olmo3_graft_decision_coverage as coverage
from scripts import olmo3_graft_centered_grid as centered
from scripts.ifeval_run import sha, verify, write_json


panel, graft, prior = coverage.panel, coverage.graft, coverage.prior
REPORT = centered.REPORT / "revealed_coverage"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze(gpu):
    if LOCK.exists():
        protocol = prior.pinned(LOCK)
        if protocol["device"] != gpu:
            raise ValueError("Use the frozen diagnostic device")
        return protocol
    outcome = prior.pinned(coverage.RESULT)
    fit = prior.pinned(centered.FIT)
    publication = prior.pinned(centered.REPORT / "export_source.json")
    if not fit["published"] or not publication["pins"].get(str(centered.MODEL)):
        raise ValueError("The centered candidate must first pass physical fitting and export")
    paths = (Path(__file__), Path(coverage.__file__), coverage.RESULT, centered.FIT, centered.MODEL,
             centered.REPORT / "export_source.json", graft.MODEL, graft.parent.MODEL, panel.CASES, panel.LOCK)
    protocol = {"pins": {str(path): sha(path) for path in paths}, "device": gpu, "batch": 4,
                "token": outcome["target"], "scope": "Retrospective B4 comparison on the 24 already revealed "
                "programs, at the same unmodified physical baseline cache states. These states were not used "
                "to fit either row. No result selects a candidate or claims free-generation transfer."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, protocol)
    return protocol


@torch.inference_mode()
def compare(protocol):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    settings = panel.freeze()
    cases = prior.READ(panel.CASES)
    shape, token = protocol["batch"], protocol["token"]
    name = f"{graft.parent.ROLE}_b{shape}.json"
    receipt, raw = panel.REPORT / name, panel.WORK / name
    verify(raw, prior.READ(receipt)["raw_sha256"])
    previous = prior.READ(raw)["rows"]
    specs = {key: prior.READ(path) for key, path in (
        ("baseline", graft.parent.MODEL), ("original", graft.MODEL), ("centered", centered.MODEL))}
    recorded = {"original": [], "centered": []}
    with prior.gpu_lease(protocol["device"]) as device:
        net, tokenizer = prior.model({"models": {graft.parent.ROLE: specs["baseline"]}},
                                     graft.parent.ROLE, device)
        rows = {key: prior.head_rows(spec, [token])[0].to(device) for key, spec in specs.items()}
        head = net.lm_head
        if not torch.equal(head.weight[token], rows["baseline"]):
            raise ValueError("The loaded readout differs from the audited baseline")
        for start in range(0, len(cases), shape):
            batch = cases[start:start + shape]
            targets = [graft.tokens_of(row) for row in previous[start:start + shape]]
            observers = {key: coverage.PairObserver(head, token, rows["baseline"], rows[key],
                                                    [len(seq) for seq in targets]) for key in recorded}
            hooks = [head.register_forward_hook(observer) for observer in observers.values()]
            try:
                current = prior.OLD.generate(net, tokenizer, batch, settings | {"batch": shape})
            finally:
                for hook in hooks:
                    hook.remove()
            if [graft.tokens_of(row) for row in current] != targets:
                raise ValueError("The unmodified model did not reproduce the revealed B4 trajectories")
            for key, observer in observers.items():
                if observer.changed_words_excluding_target or len(observer.rows) != sum(map(len, targets)):
                    raise ValueError("The swap must affect just the specified readout row and cover every target")
                recorded[key].extend((batch[lane]["id"], offset, value) for lane, offset, value in observer.rows)
            print("centered row coverage positions", len(recorded["centered"]), flush=True)
    source = prior.READ(coverage.REPORT / "observations_b4.json")["rows"]
    expected = [(row["id"], row["offset"], row["old_top"], row["new_top"], row["old_target_logit"],
                 row["new_target_logit"], row["competitor_logit"]) for row in source]
    actual = [(case, offset, row[0], row[1], row[3], row[4], row[5])
              for case, offset, row in recorded["original"]]
    summary = {}
    for key, records in recorded.items():
        values = np.asarray([row for _, _, row in records])
        dots = values[:, 6]
        summary[key] = {"positions": len(values), "argmax_changes": int((values[:, 0] != values[:, 1]).sum()),
                        "rounded_logit_changes": int((values[:, 3] != values[:, 4]).sum()),
                        "positive_dots": int((dots > 0).sum()), "mean_dot": float(dots.mean()),
                        "mean_abs_dot": float(np.abs(dots).mean()),
                        "dot_p05_p50_p95": np.quantile(dots, [.05, .5, .95]).tolist()}
    result = {"pins": {str(LOCK): sha(LOCK), str(receipt): sha(receipt)}, "results": summary,
              "prior_native_logit_records_equal": sum(a == b for a, b in zip(actual, expected, strict=True)),
              "paired_states": all((case, offset) == (other_case, other_offset)
                                   for (case, offset, _), (other_case, other_offset, _) in
                                   zip(recorded["original"], recorded["centered"], strict=True))}
    if not result["paired_states"]:
        raise ValueError("Both interventions must measure the same native states")
    write_json(OUTCOME, result)
    print(summary, flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=7)
    compare(freeze(cli.parse_args().gpu))

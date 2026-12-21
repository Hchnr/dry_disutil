"""Re-evaluate fitted margins at identical anchor token positions in the physical models."""

import argparse
import gc

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_delta_path_fold as previous
from scripts import math_revision_trajectory_fold as fold
from scripts import math_revision_trajectory_protocol as protocol
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

OUTPUT = protocol.FOLDER / "exact_replay.json"


def margins(model, entry, device, stop):
    prefix, answer = entry["input"], entry["continuation"]
    token = torch.tensor([prefix + answer], device=device)
    target = torch.tensor(answer, device=device)
    eos = entry["terminal"] == "eos"
    start = len(prefix) - 1
    positions = torch.arange(start, start + len(answer) + eos, device=device)
    logits = model(token, logits_to_keep=positions, use_cache=False).logits[0].float()
    values, ranking = logits[:len(answer)].topk(2, dim=1)
    rival = torch.where(ranking[:, 0] == target, values[:, 1], values[:, 0])
    result = logits[:len(answer)].gather(1, target[:, None]).squeeze(1) - rival
    if eos:
        last = logits[-1]
        ids = torch.arange(last.numel(), device=device)
        end = torch.isin(ids, stop)
        result = torch.cat((result, (last[end].max() - last.masked_fill(end, -torch.inf).max())[None]))
    return result.cpu().numpy()


@torch.inference_mode()
def run(device):
    lock = protocol.freeze()
    fit = read_json(fold.FIT)
    verify(fold.LOCK, fit["fit_plan_sha256"])
    verify(fold.TRACE, fit["trajectories_sha256"])
    traces = read_json(fold.TRACE)
    names = ("code", *(r for r, c in fit["choices"].items() if c and "same_state_as" not in c))
    torch.cuda.set_device(device)
    stop_ids = torch.tensor(lock["settings"]["stops"], device=device)
    guard_records, margins_by_source, pairs_by_source, receipts = {}, {}, {}, {}
    for name in names:
        receipts[name] = protocol.verify_checkpoint(name, lock)
        model = load_model(protocol.receipt(name).parent, device)
        margins_by_source[name], pairs_by_source[name] = {}, {}
        with olmo_layer_rope(model):
            for row in traces["guards"]:
                key = row["id"]
                observed = margins(model, row, device, stop_ids)
                if name == "code":
                    compatible = np.flatnonzero(observed >= 0)
                    lowest = compatible[np.argsort(observed[compatible], kind="stable")[:8]]
                    guard_records[key] = {"risk_positions": lowest, "anchor_matching_positions": compatible}
                record = guard_records[key]
                selected = observed[record["risk_positions"]]
                margins_by_source[name][key] = {"domain": row["domain"], "mean_low_margin": float(selected.mean()),
                                                 "risk_flips": int((selected < 0).sum()),
                                                 "total_anchor_aligned_flips": int(
                                                     (observed[record["anchor_matching_positions"]] < 0).sum())}
            for row in traces["pairs"]:
                pairs_by_source[name][row["id"]] = {
                    part: float(previous.log_score(model, {"input": row["input"]} | row[part], device, stop_ids))
                    for part in ("good", "bad")}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    contrasts = {}
    for name in names[1:]:
        case_differences = {key: m["mean_low_margin"] - margins_by_source["code"][key]["mean_low_margin"]
                            for key, m in margins_by_source[name].items()}
        gains = {key: (r["good"] - r["bad"]) - (pairs_by_source["code"][key]["good"] - pairs_by_source["code"][key]["bad"])
                 for key, r in pairs_by_source[name].items()}
        contrasts[name] = {"mean_delta": {domain: float(np.mean([case_differences[r["id"]]
                            for r in traces["guards"] if r["domain"] == domain])) for domain in ("code", "math")},
                           "pair_advantage_mean": float(np.mean(list(gains.values()))),
                           "paired_advantage_by_case": gains, "margin_delta_by_case": case_differences}
    write_json(OUTPUT, {"fit_sha256": sha(fold.FIT), "models": receipts, "pairs": pairs_by_source,
                        "guards": margins_by_source, "actual_contrasts": contrasts})
    print(contrasts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    run(parser.parse_args().device)

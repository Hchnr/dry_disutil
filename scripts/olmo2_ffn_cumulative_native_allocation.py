"""Qualify a substantial physical FFN candidate by exact cumulative TRAIN replay."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch

import olmo2_ffn_native_window_allocation as study
from drydistill.eval_data import sha256


REPORT = study.REPORT.with_name("olmo2_ffn_cumulative_native_allocation")
OUT = study.WORK.with_name("ffn_cumulative_native_allocation") / "ffn_cumulative_512"
CHANNELS = 512
COUNT = 32
TARGET = study.PARENT_PARAMS - CHANNELS * 3 * study.HIDDEN


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    paths = [study.REPORT / f"scopes_{i}.json" for i in (0, 1)]
    old = study.read(study.REPORT / "protocol.json")
    previous = study.read(study.REPORT / "fit_selection.json")
    donor_report = study.REPORT.with_name("olmo2_ffn_window_donor_response") / "fit_response.json"
    if previous["winner"] is not None or study.read(donor_report)["passed"]:
        raise ValueError("Use the already accepted wider path when available")
    refs = (Path(__file__), Path(study.__file__), donor_report, study.REPORT / "protocol.json",
            study.REPORT / "fit_selection.json", *paths)
    plan = {"source_sha256": {str(p): sha256(p) for p in refs}, "fit_bounds": old["gate_bounds"],
            "budget_channels": CHANNELS, "parameters": TARGET, "teacher_parameters": study.TEACHER_PARAMS,
            "per_layer_packet": COUNT, "groups": [list(g) for g in study.GROUPS],
            "method": "Cut a complete fixed 32-coordinate packet in each of four selected four-layer groups. "
            "Reuse the corresponding independent native group effects for the first round only. At each remaining "
            "round compare each nonselected group on top of the actual cumulative native BF16 body, with full-vocabulary "
            "logits on the original TRAIN FIT all the way through the model. Minimize the worst fraction of the unchanged "
            "mean NLL, document peak NLL or KL limits, then the worst top-three, then the worst document and mean KL. "
            "No scope additions use independent TRAIN. Export one agreed 512-channel research artifact, and proceed to "
            "the same independent TRAIN and original quality series only if its final native FIT meets all fixed bounds."}
    study.stable_save(REPORT / "protocol.json", plan)
    return old, [study.read(p) for p in paths]


def preference(score, gates):
    fractions = [d[k] / limit for d in score["domains"].values()
                 for k, limit in zip(("mean_nll", "worst_nll", "mean_kl"), gates, strict=True)]
    return max(fractions), *study.priority(score)


def masks(orders, picked):
    return {d: orders[str(d)][:COUNT] if i in picked else [] for i, group in enumerate(study.GROUPS) for d in group}


@torch.inference_mode()
def native_search(plan, scopes, device):
    path = REPORT / "fit_selection.json"
    if path.exists():
        return study.read(path)
    orders = scopes[0]["channel_order"] | scopes[1]["channel_order"]
    old = scopes[0]["scopes"] | scopes[1]["scopes"]
    model = study.native.load_checkpoint(study.PARENT, str(device))
    baseline, _ = study.capture(model, plan["fit"], ())
    picked, history = [], []
    rounds = CHANNELS // (COUNT * len(study.GROUPS[0]))
    for i in range(rounds):
        candidates = {}
        for group in range(len(study.GROUPS)):
            if group in picked:
                continue
            if i == 0:
                score = old[str(group)][str(COUNT)]
            else:
                change = {d: rows for d, rows in masks(orders, [*picked, group]).items() if rows}
                with study.narrowed(model, change):
                    actual = study.measure(model, plan["fit"], baseline)
                score = study.summarize(actual, plan["gate_bounds"]) | {"documents": actual}
                print("Exact cumulative FIT", i, group, score["passed"], score["domains"], flush=True)
            candidates[group] = score
        preferred = min(candidates, key=lambda g: (preference(candidates[g], plan["gate_bounds"]), g))
        picked.append(preferred)
        history.append({"selected": preferred, "passed": candidates[preferred]["passed"],
                        "candidates": {str(g): value for g, value in candidates.items()}})
    winner = history[-1]["candidates"][str(picked[-1])]
    final = {"selected_groups": picked, "history": history, "winner": "cumulative_native",
             "result": winner, "masks": {str(d): ids for d, ids in masks(orders, picked).items()},
             "protocol_sha256": sha256(REPORT / "protocol.json")}
    study.stable_save(path, final)
    print("Exact cumulative combined-width FIT", picked, winner["passed"], winner["domains"], flush=True)
    return final


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=4)
    args = cli.parse_args()
    plan, scopes = freeze()
    device = torch.device("cuda", args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    with study.lease(device):
        selected = native_search(plan, scopes, device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(study, REPORT=REPORT, OUT=OUT, TARGET=TARGET, CHANNELS=CHANNELS):
            audit = study.export(plan, selected)
            result = selected["result"]
            admitted = result["passed"] and study.archive(plan, device, audit)["passed"]
        status = "FIT rejected"
        if result["passed"]:
            status = "eligible for original language and utility" if admitted else "independent TRAIN rejected"
        study.stable_save(REPORT / "outcome.json", {"fit_pass": result["passed"], "archive_pass": admitted, "status": status})


if __name__ == "__main__":
    main()

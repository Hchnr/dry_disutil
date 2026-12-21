"""Cross archived native hidden states with physical B1 and B4 head layouts."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


LOCK = archive.REPORT / "layout_crossover_protocol.json"
RESULT = archive.REPORT / "layout_crossover.json"


def freeze(gpu):
    model_receipt = native.REPORT / f"{native.ROLE}.json"
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if plan["gpu"] != gpu:
            raise ValueError("Head crossover needs one registered GPU")
        return plan
    previous = prior.freeze()
    counts = [len(batch["rows"]) for batch in previous["calibration"]]
    sources = (Path(__file__), Path(native.__file__), prior.LOCK, model_receipt, native.VERIFIED)
    result = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
              "model": native.ROLE, "b4_batch_sizes": counts, "scope": "Only the twenty previously archived paths, "
              "including three short incorrect outputs; condition on their complete token prefixes. Compare full-head "
              "top tokens for each hidden origin on both real invocation layouts. Check the head storage copy bitwise."}
    archive.REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


def capture(net, config, groups, ids):
    addressed = []
    stage_counts = []
    with patch.object(prior, "Replay", native.ExactReplay):
        for rows in groups:
            replay, width = prior.replay_batch(net, config, rows, ids)
            sequence = []
            for offset in range(replay.offset):
                active = [(row["id"], offset, lane, row["target"][offset]) for lane, row in enumerate(rows)
                          if row["kind"] != "filler" and offset < len(row["target"])]
                if active:
                    sequence.append(active)
            if len(sequence) != len(replay.steps):
                raise ValueError("Original token addresses do not align with the head trace")
            for step, addresses in zip(replay.steps, sequence, strict=True):
                if [a[2] for a in addresses] != step.lanes or [a[3] for a in addresses] != step.desired.flatten().tolist():
                    raise ValueError("Native head lost a lane or token identity")
                addressed.append((step, addresses))
            detail = {"batch": len(rows), "prefill_width": width, "forward_calls": replay.offset,
                      "input_tokens": sum(len(row["input_ids"]) for row in rows),
                      "positions": sum(map(len, sequence))}
            stage_counts.append(detail)
            print("native capture", detail, flush=True)
    return addressed, stage_counts


def same_storage_layout(value):
    return torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=value.device).copy_(value)


def compare_batch(a, b):
    return (a.view(torch.int16) != b.view(torch.int16)).count_nonzero(dim=-1)


@torch.inference_mode()
def audit(device):
    frozen = freeze(device.index)
    if RESULT.exists():
        return prior.pinned(RESULT)
    config = prior.freeze()
    net, _ = prior.model(config | {"models": archive.existing_models(config)}, native.ROLE, device)
    ids = torch.tensor(config["edited"], device=device)
    b4, b4_cost = capture(net, config, [batch["rows"] for batch in config["calibration"]], ids)
    targets = [row for batch in config["calibration"] for row in batch["rows"] if row["kind"] != "filler"]
    b1, b1_cost = capture(net, config, [[row] for row in targets], ids)
    singles = {(case, offset): (step, token) for step, [(case, offset, lane, token)] in b1 if lane == 0}
    if len(singles) != sum(sum(len(step.lanes) for step, _ in cohort) for cohort in (b1,)):
        raise ValueError("Single-row head addresses repeat")
    a_a1, a_a4, metrics, labels = [], [], [], []
    for batched, addresses in b4:
        with_b1 = same_storage_layout(batched.hidden)
        a_a4.append(compare_batch(net.lm_head(with_b1), batched.loaded_logits).sum())
        will_compare = []
        for case, offset, lane, desired in addresses:
            single, target = singles[case, offset]
            if desired != target:
                raise ValueError("Crossed layouts do not use the same target token")
            with_b4 = same_storage_layout(single.hidden)
            a_a1.append(compare_batch(net.lm_head(with_b4), single.loaded_logits).sum())
            with_b1[lane, -1].copy_(single.hidden[0, -1])
            with_b4[0, -1].copy_(batched.hidden[lane, -1])
            c = net.lm_head(with_b4)[0, -1]
            will_compare.append((single, c, case, offset, lane, desired))
        hybrid = net.lm_head(with_b1)
        for single, c, case, offset, lane, desired in will_compare:
            a, b, d = single.loaded_logits[0, -1], hybrid[lane, -1], batched.loaded_logits[lane, -1]
            h1, h4 = single.hidden[0, -1].float(), batched.hidden[lane, -1].float()
            values = [row.argmax().float() for row in (a, b, c, d)]
            values += [row[desired].float() for row in (a, b, c, d)]
            values += [compare_batch(a, d).float(), compare_batch(a, b).float(), compare_batch(c, d).float(),
                       compare_batch(a, c).float(), compare_batch(b, d).float(), (h1 - h4).square().mean().sqrt()]
            metrics.append(torch.stack(values))
            labels.append((case, offset, desired))
    bad1 = int(torch.stack(a_a1).sum())
    bad4 = int(torch.stack(a_a4).sum())
    if bad1 or bad4:
        raise ValueError(f"The output-head copy failed bitwise A/A: B1={bad1}, B4={bad4}")
    if set(singles) != {(q, s) for q, s, _ in labels} or len(labels) != len(singles):
        raise ValueError("The crossover did not cover the same geometry-independent token addresses")
    counts = Counter()
    changes = []
    hidden_rms = []
    for (case, offset, desired), values in zip(labels, torch.stack(metrics).cpu().tolist(), strict=True):
        a, b, c, d = map(int, values[:4])
        counts["logit_words_native_b1_vs_b4"] += int(values[8])
        counts["logit_words_change_layout_h1"] += int(values[9])
        counts["logit_words_change_layout_h4"] += int(values[10])
        counts["logit_words_change_hidden_b1"] += int(values[11])
        counts["logit_words_change_hidden_b4"] += int(values[12])
        hidden_rms.append(values[13])
        counts["distinct_native_greedy"] += int(a != d)
        counts["greedy_diff_when_only_layout_changes_h1"] += int(a != b)
        counts["greedy_diff_when_only_layout_changes_h4"] += int(c != d)
        counts["greedy_diff_when_only_hidden_changes_b1"] += int(a != c)
        counts["greedy_diff_when_only_hidden_changes_b4"] += int(b != d)
        if len({a, b, c, d}) == 1:
            continue
        attribution = "same_native_winner_hybrid_disagreement"
        if a != d:
            attribution = "hidden_sensitive_only" if a == b and c == d else "layout_sensitive_only" if a == c and b == d else "interaction"
        counts[f"changes_{attribution}"] += 1
        changes.append({"id": case, "offset": offset, "desired": desired, "top_ids_h1L1_h1L4_h4L1_h4L4": [a, b, c, d],
                        "target_logits": values[4:8], "hidden_rms_difference": values[13], "pattern": attribution})
    result = {"pins": {str(LOCK): sha(LOCK)}, "gpu": frozen["gpu"], "positions": len(singles),
              "a_a_differing_words": {"B1": bad1, "B4": bad4}, "capture_b1": b1_cost, "capture_b4": b4_cost,
              "counts": dict(counts), "changes": changes,
              "hidden_rms_quartiles": torch.tensor(hidden_rms).quantile(torch.tensor([0., .25, .5, .75, 1.])).tolist()}
    write_json(RESULT, result)
    print("crossover", result["positions"], result["counts"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    options = parser.parse_args()
    with prior.gpu_lease(options.gpu) as device:
        audit(device)

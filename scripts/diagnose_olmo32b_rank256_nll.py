"""Decompose the original development PG-19 readout loss on the common native body."""

from collections import defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.eval_data import read_jsonl
import olmo32b_rank256_risk as trial


def tail_logits(head, hidden, anchor):
    low = F.linear(F.linear(hidden, head.basis), head.coefficients)
    return (low.float() + anchor + head.bias.float()).bfloat16().float()


@torch.inference_mode()
def run(device):
    task = "wiki_pg19_validation"
    protocol = trial.shared.PROTOCOL
    tokenizer = Tokenizer.from_file(str(trial.PARENT / "tokenizer.json"))
    batches = trial.shared.task_inputs(trial.shared.TASKS[task], task, tokenizer, protocol, protocol, None)
    model = trial.anchors.load(trial.PARENT, [device, device])
    parent = model.lm_head
    heads = {role: trial.projected.witnesses.stored_head(trial.OUT / role, device) for role in trial.ROLES}
    count = parent.weight.size(0)
    accum = {role: defaultdict(lambda: [0, 0, 0.0, 0.0]) for role in heads}
    with trial.shared.olmo_layer_rope(model):
        for batch in batches:
            native = model.model(input_ids=batch.ids.to(device), use_cache=False).last_hidden_state
            hidden = native.flatten(0, 1).index_select(0, batch.select.to(device))
            labels = parent.logical_rows[batch.labels.to(device)]
            chunks = {role: [] for role in heads}
            for values, gold in zip(hidden.split(2048), labels.split(2048), strict=True):
                dense = F.linear(values, parent.weight)
                common_log_z = dense.float().logsumexp(-1)
                anchor = (dense.index_select(-1, parent.ancestors.flatten()).unflatten(-1, parent.ancestors.shape).float()
                          * parent.anchor_gains.float()).sum(-1)
                tail_gold = gold >= count
                positions = tail_gold.nonzero().flatten()
                tail_index = gold[positions] - count
                baseline = tail_logits(parent, values, anchor)
                common_adjustment = F.softplus(baseline.logsumexp(-1).double() - common_log_z.double())
                reference_gold = baseline[positions, tail_index]
                for role, head in heads.items():
                    logits = tail_logits(head, values, anchor)
                    normalizer_delta = F.softplus(logits.logsumexp(-1).double() - common_log_z.double()) - common_adjustment
                    target_delta = torch.zeros_like(normalizer_delta)
                    target_delta[positions] = (reference_gold - logits[positions, tail_index]).double()
                    chunks[role].append(torch.stack((tail_gold, normalizer_delta, target_delta)).cpu())
            for role, pieces in chunks.items():
                outcomes = torch.cat(pieces, dim=1).split([len(row.targets) for row in batch.rows], dim=1)
                for row, values in zip(batch.rows, outcomes, strict=True):
                    total = accum[role][row.item]
                    total[0] += len(row.targets)
                    total[1] += int(values[0].sum())
                    total[2] += float(values[1].sum())
                    total[3] += float(values[2].sum())
    rel = Path("development") / f"{task}.jsonl"
    reference = {row["id"]: row for row in read_jsonl(trial.PARENT_REPORT / rel)}
    report = {}
    for role, rows in accum.items():
        if {key: x[0] for key, x in rows.items()} != {key: x["tokens"] for key, x in reference.items()}:
            raise ValueError("Decomposition did not reproduce the full archived development target inventory")
        result = {
            "target_positions": sum(x[0] for x in rows.values()),
            "tail_targets": sum(x[1] for x in rows.values()),
            "normalizer_delta_nll": sum(x[2] for x in rows.values()),
            "gold_logit_delta_nll": sum(x[3] for x in rows.values()),
        }
        result["total_delta_nll"] = result["normalizer_delta_nll"] + result["gold_logit_delta_nll"]
        score_path = trial.REPORT / role / rel
        if score_path.exists():
            reported = {row["id"]: row for row in read_jsonl(score_path)}
            result["delta_nll_from_original_native_scores"] = sum(reported[k]["nll"] - reference[k]["nll"] for k in reference)
            result["max_abs_per_token_error_vs_original_native_scores"] = max(
                abs(a + b - (reported[k]["nll"] - reference[k]["nll"])) / len_
                for k, (len_, _, a, b) in rows.items())
        report[role] = result
        print(role, result, flush=True)
    trial.shared.save(trial.REPORT / "development_pg19_nll_decomposition.json", report)


if __name__ == "__main__":
    gpu = 7
    with (trial.base.ROOT.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(device)

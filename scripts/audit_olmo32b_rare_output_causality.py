"""Partition the measured PPL change into rare logits and dense GEMM shape."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
import olmo32b_rare_output_mass as artifact
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from drydistill.eval_score import decode_batch

ROLE = artifact.ROLES[1]
REPORT = artifact.REPORT / "causal_replay"
ARMS = ("native", "tail_only", "dense_only", "physical_both")


def seal():
    parent = artifact.PARENT / artifact.accepted.MANIFEST
    score = artifact.REPORT / ROLE / "admission.json"
    plan = {"roles": list(ARMS), "scope": "Post-selection diagnostic at identical frozen accepted hidden states, "
            "using the existing fixed PG-19 and C4 development cohorts. No construction changes.",
            "source_sha256": {str(p): artifact.shared.sha256(p) for p in (
                Path(__file__), parent, score, artifact.REPORT / "construction.json",
                artifact.OUT / ROLE / artifact.accepted.MANIFEST, artifact.shared.REPORT / "protocol.json")}}
    lock = REPORT / "protocol.json"
    if lock.exists() and artifact.base.read(lock) != plan:
        raise ValueError("The physical readout diagnostic changed after freeze")
    if not lock.exists():
        artifact.shared.save(lock, plan)


def folded_logits(kept, extra, layout):
    return torch.cat((kept, extra), dim=-1).index_select(-1, layout)


def arms(x, dense, retained, selected):
    full = F.linear(x, dense)
    kept = F.linear(x, retained.weight)
    tail = (F.linear(F.linear(x, retained.basis), retained.coefficients).float()
            + retained.bias.float()).bfloat16()
    only_tail = full.clone()
    only_tail.index_copy_(-1, selected, tail)
    full_tail = full.index_select(-1, selected)
    return full, only_tail, folded_logits(kept, full_tail, retained.logical_rows), folded_logits(
        kept, tail, retained.logical_rows)


@torch.inference_mode()
def run(devices):
    seal()
    base, shared = artifact.base, artifact.shared
    with patch.object(artifact.multi, "ROLE", "static_refit"):
        model = artifact.multi.load_multi(artifact.PARENT, devices)
    dense = model.get_output_embeddings().weight
    selected = torch.tensor(base.read(artifact.REPORT / "construction.json")["output_tail"],
                            dtype=torch.long, device=devices[0])
    retained = artifact.load_readout(ROLE, devices[0])
    tok = Tokenizer.from_file(str(artifact.PARENT / "tokenizer.json"))
    settings = shared.PROTOCOL
    output = {}
    with shared.olmo_layer_rope(model):
        for task, path in shared.TASKS.items():
            inputs = shared.task_inputs(path, task, tok, settings, settings, None)
            results = {arm: defaultdict(lambda: {"tokens": 0, "nll": 0.0}) for arm in ARMS}
            decomposition = {arm: torch.zeros(3, device=devices[0], dtype=torch.float64) for arm in ARMS}
            hits, valid = 0, 0
            for batch in inputs:
                device = devices[0]
                hidden = model.model(input_ids=batch.ids.to(device), use_cache=False).last_hidden_state
                h = hidden.flatten(0, 1).index_select(0, batch.select.to(device))
                targets = batch.labels.to(device)
                scores = {arm: [] for arm in ARMS}
                for x, y in zip(h.split(settings["logits_chunk"]), targets.split(settings["logits_chunk"]), strict=True):
                    logits = arms(x, dense, retained, selected)
                    base_z = logits[0].float().logsumexp(-1)
                    base_y = logits[0].gather(-1, y[:, None]).flatten().float()
                    hits += int(torch.isin(y, selected).sum())
                    valid += len(y)
                    for name, z in zip(ARMS, logits, strict=True):
                        scores[name].append(cross_entropy_loss(z, y)[0])
                        mass = z.float().logsumexp(-1)
                        target = z.gather(-1, y[:, None]).flatten().float()
                        rare = z.index_select(-1, selected).float().logsumexp(-1)
                        decomposition[name] += torch.stack((
                            (mass - base_z).double().sum(), (base_y - target).double().sum(),
                            (rare - mass).exp().double().sum()))
                for name in ARMS:
                    for row in decode_batch(batch, torch.cat(scores[name]).cpu().numpy()):
                        out = results[name][row["id"]]
                        out["tokens"] += row["tokens"]
                        out["nll"] += row["nll"]
            for name in ARMS:
                rows = [{"id": key, **row} for key, row in sorted(results[name].items())]
                shared.save(REPORT / f"{task}_{name}.jsonl", rows, lines=True)
            contrasts = {name: shared.compare(REPORT / f"{task}_native.jsonl", REPORT / f"{task}_{name}.jsonl")
                         for name in ARMS[1:]}
            output[task] = {"target_tail_hits": hits, "positions": valid, "vs_native": contrasts,
                            "mean_components": {name: dict(zip(("log_partition_delta", "target_logit_loss",
                                  "tail_probability"), (v / valid).tolist(), strict=True))
                                               for name, v in decomposition.items()}}
            for name, reference in (("native", accepted_rows(task)), ("physical_both", candidate_rows(task))):
                witness = shared.compare(reference, REPORT / f"{task}_{name}.jsonl")
                if abs(witness["ppl_ratio"] - 1.0) > 1e-6:
                    raise ValueError(f"Replayed physical logits and archived results disagree in {task}/{name}")
            shared.save(REPORT / "result.json", output)
            print(task, output[task], flush=True)


def accepted_rows(task):
    return artifact.accepted.REPORT / "static_refit/development" / f"{task}.jsonl"


def candidate_rows(task):
    return artifact.REPORT / ROLE / "development" / f"{task}.jsonl"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", nargs=2, type=int, default=(0, 2))
    args = cli.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(set(args.devices)):
            lease = locks.enter_context((artifact.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run([torch.device(f"cuda:{gpu}") for gpu in args.devices])

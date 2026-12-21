"""Bounded same-body native timing for the selected rank192 and qualified peers."""

from contextlib import ExitStack
import fcntl
from pathlib import Path
from statistics import median

import numpy as np
import torch

import bench_olmo32b_quartet_resident as resident
import bench_olmo32b_rank1280_b1_split_graph as old_prompt
import olmo32b_rank192_archived_fit as trial


REPORT = trial.REPORT / "runtime_pg19_b1"
ARMS = {"rank256_a": "rank256", "rank256_b": "rank256", "rank128": "rank128", "rank192": "rank192"}
BASE_ORDERS = (
    ("rank256_a", "rank192", "rank128", "rank256_b"),
    ("rank192", "rank256_b", "rank256_a", "rank128"),
    ("rank128", "rank256_a", "rank256_b", "rank192"),
    ("rank256_b", "rank128", "rank192", "rank256_a"),
)
ORDERS = BASE_ORDERS + tuple(tuple(reversed(x)) for x in BASE_ORDERS)
DRAW, SEED = 20000, 192128


def freeze(device):
    selection = trial.REPORT / "selection.json"
    chosen = trial.base.read(selection)["role"]
    if chosen not in trial.ROLES or not trial.base.read(trial.REPORT / chosen / "admission.json")["admitted"]:
        raise ValueError("Timing is scoped to the rank192 artifact admitted by the frozen development gate")
    history = [value[2] / value[1] for value in trial.PEERS.values()]
    paths = {"rank256": history[0], "rank128": history[1], "rank192": trial.OUT / chosen}
    counts = {name: trial.base.read(path / trial.MANIFEST)["physical_parameters"] for name, path in paths.items()}
    output_shard = trial.base.read(trial.PARENT / trial.first.INDEX)["weight_map"]["lm_head.weight"]
    checkpoint_hashes = {
        name: {"manifest_sha256": trial.shared.sha256(path / trial.MANIFEST),
               "readout_shard_sha256": trial.base.read(path / trial.MANIFEST)["files"][output_shard]}
        for name, path in paths.items()
    }
    archived = old_prompt.REPORT / "protocol.json"
    book = trial.base.read(archived)["b1"]
    actual = old_prompt.b1.prefix_record(old_prompt.BOOK)
    if list(book["ids"]) != list(actual["ids"]) or len(book["ids"]) != 3584:
        raise ValueError("The archived canonical B=1 PG-19 request changed")
    refs = (Path(__file__), Path(resident.__file__), archived, old_prompt.BOOK, selection,
            trial.REPORT / chosen / "admission.json", trial.REPORT / "physical_axis_audit.json",
            *(p / trial.MANIFEST for p in paths.values()))
    plan = {"device": str(device), "accelerator": torch.cuda.get_device_name(device),
            "scope": "One frozen 3,584-token PG-19 B1 request, stock native BF16 SDPA cached decode, 24 actual "
                     "greedy host deliveries, one common resident physical body and three resident readouts "
                     "on a single H100. Full per-arm A/A logits/KV/ID parity, then counterbalanced blocks "
                     "with duplicate rank256 control. Model readout switching, loading, audit and tokenization "
                     "are outside timed request. No corpus training inputs are used by this measurement.",
            "prompt": book, "steps": resident.STEPS, "orders": [list(order) for order in ORDERS],
            "paths": {name: str(path) for name, path in paths.items()}, "parameters": counts,
            "checkpoint_sha256": checkpoint_hashes,
            "seed": SEED, "draws": DRAW, "source_sha256": {str(p): trial.shared.sha256(p) for p in refs}}
    lock = REPORT / "protocol.json"
    if lock.exists():
        if trial.base.read(lock) != plan:
            raise ValueError("The pinned single-GPU timing request changed")
    else:
        trial.shared.save(lock, plan)
    return plan


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    model = trial.anchors.load(trial.PARENT, [device, device])
    heads = {name: trial.prior.projected.witnesses.stored_head(Path(path), device)
             for name, path in plan["paths"].items()}
    model.set_output_embeddings(heads["rank256"])
    prefix = torch.tensor([plan["prompt"]["ids"]], device=device)
    parity, reference, rounds = {}, {}, []
    with trial.shared.olmo_layer_rope(model):
        for name, head in heads.items():
            model.set_output_embeddings(head)
            actual = sum(v.numel() for v in model.parameters())
            if actual != plan["parameters"][name]:
                raise ValueError("The resident rank budget differs from the run manifest")
            a = resident.stream(model, prefix, [device], audit=True)
            b = resident.stream(model, prefix, [device], audit=True)
            parity[name] = {k: v for k, v in resident.check_exact(a, b).items() if k not in ("native", "cached")}
            reference[name] = a[0]["delivered"]
            del a, b
            resident.stream(model, prefix, [device])
        for order in ORDERS:
            block = {}
            for arm in order:
                name = ARMS[arm]
                model.set_output_embeddings(heads[name])
                row, _ = resident.stream(model, prefix, [device])
                if reference[name] != row["delivered"]:
                    raise ValueError("A timed request changed that exact checkpoint's greedy output")
                row["cached_23_tokens_ms"] = row["request_ms"] - row["ttft_ms"]
                block[arm] = row
            rounds.append(block)
            print("paired B1 native request", len(rounds),
                  {k: round(v["request_ms"], 2) for k, v in block.items()}, flush=True)
    rng = np.random.default_rng(SEED)
    metrics = {}
    for name in (*resident.MEASURES, "cached_23_tokens_ms"):
        middle = [(r["rank256_a"][name] + r["rank256_b"][name]) / 2 for r in rounds]
        metrics[name] = {"rank256_duplicate_mean_median_ms": median(middle)}
        for role in ("rank128", "rank192"):
            timings = [r[role][name] for r in rounds]
            metrics[name][role] = {"median_ms": median(timings), "relative_to_rank256_pct": resident.bootstrap_percent(
                [100 * (v / prior - 1) for v, prior in zip(timings, middle, strict=True)], rng, DRAW)}
        metrics[name]["rank256_AA_pct"] = resident.bootstrap_percent(
            [100 * (r["rank256_a"][name] / r["rank256_b"][name] - 1) for r in rounds], rng, DRAW)
    trial.shared.save(REPORT / "parity_and_rounds.json", {"same_role_AA": parity, "native_delivered_ids": reference,
                                                          "same_native_delivered_ids_across_ranks": all(
                                                              ids == reference["rank256"] for ids in reference.values()),
                                                          "rounds": rounds})
    trial.shared.save(REPORT / "result.json", {"metrics": metrics, "blocks": len(rounds)})


if __name__ == "__main__":
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        lease = files.enter_context((trial.base.ROOT.parent / "cuda7.lease").open("r+"))
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device("cuda:7")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)

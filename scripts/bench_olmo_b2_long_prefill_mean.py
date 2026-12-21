"""Verify the native-order compact prefill mean on fixed real OLMo B2 examples."""

import argparse
import fcntl
import itertools
import random
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.nn.functional as F

import profile_olmo_b2_long_first_batch as old_profile
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_prefill_short_terms import _square_prefill_inputs
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs, _energy_and_squares
from drydistill.olmo3_long_prefill_mean import CompactOlmo3NativeOrderPrefillPairs
from drydistill.olmo_rope import olmo_layer_rope

previous = old_profile.long
prior = previous.earlier
old = previous.old
anchor = old_profile.anchor
ROOT = previous.ROOT.parent / "matched_b2_long_prefill_native_order_mean"
LOCK = ROOT / "protocol.json"
ARMS = ("teacher", "original", "grouped")
ROLES = (("original", CompactOlmo3RMSScalarWritePairs), ("grouped", CompactOlmo3NativeOrderPrefillPairs))
LAYERS = (0, 15, 31)
SEED = 202612191829
TORCH_HEADER = Path(torch.__file__).parent / "include/ATen/native/cuda/Reduce.cuh"


def freeze():
    origin = previous.freeze()
    paths = [Path(__file__), previous.LOCK, old_profile.LOCK, Path(old_profile.__file__),
             Path("src/drydistill/olmo3_long_prefill_mean.py"), TORCH_HEADER]
    rounds = [{"kind": "real", "order": list(p + p[::-1])} for p in itertools.permutations(ARMS)] * 2
    warmup = rounds[:2]
    rounds += [{"kind": "sham", "order": list(p)} for p in ("ABBA", "BAAB")] * 2
    random.Random(SEED).shuffle(rounds)
    plan = {"sources": origin["sources_sha256"] | {str(p): sha256(p) for p in paths},
            "origin": sha256(previous.LOCK), "torch_version": torch.__version__,
            "cases": origin["cases"], "models": origin["models"], "readiness": origin["readiness"],
            "policy": origin["policy"], "precision": origin["precision"], "delivery": origin["delivery"],
            "local_layers": list(LAYERS), "local_rounds": 12, "local_replays_per_arm": 4,
            "rounds": rounds, "warmup": warmup, "request_upper_limit_percent": 5.,
            "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
            "scope": "At B2x1280, replace only compact prefill full-width squared Q/K scratch and the two "
                     "native width-4096 means with a 32-lane per-row register reduction. Replicate this ATen "
                     "source's per-lane four stride-128 accumulators, left fold, and descending warp tree. "
                     "Retain stock BF16 GEMMs, original short rank and diagonal reduction, BF16 carrier, "
                     "and exact final normalized scatter. The decode path is byte-identical source. "
                     "Require carrier, means and normalized Q/K bit equality on every layer, and full "
                     "native eager parity for all three roles at fixed and free conditions before timing. "
                     "Reuse previously seen B2x1280 inputs for a controlled engineering comparison. "
                     "Keep original readiness gate and label unqualified load separately."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if previous.current.prior.read(LOCK) != plan:
            raise ValueError("Native-order mean protocol changed")
    else:
        save(LOCK, plan)
    return plan


def count_different(a, b):
    dtype = torch.int32 if a.dtype == torch.float32 else torch.int16
    return int((a.view(dtype) != b.view(dtype)).count_nonzero())


def check_exact_means(previous_pair, candidate, hidden):
    thin = [F.linear(hidden, weight) for weight in previous_pair.weights]
    stride = [x.shape[-1] for x in thin]
    rank_size, block = 8, 512
    square = torch.empty_like(hidden, dtype=torch.float32)
    scratch = tuple(hidden.new_empty((*hidden.shape[:2], rank_size), dtype=torch.float32) for _ in thin)
    rows = hidden.shape[0] * hidden.shape[1]
    _square_prefill_inputs[(rows, 4096 // block)](
        hidden, *thin, *stride, *previous_pair.active, square, *scratch, 4096, block, rank_size,
        enable_fp_fusion=False,
    )
    ranks = [x.sum(-1) for x in scratch]
    diagonals = [square @ d for d in previous_pair.diagonal]
    carrier = tuple(hidden.new_empty(hidden.shape[:2]) for _ in thin)
    wide = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in thin)
    _energy_and_squares[(2, rows * 4096 // block)](
        *thin, *previous_pair.inverse, *ranks, *diagonals, *carrier, *wide, *stride, *previous_pair.slots,
        4096, block, enable_fp_fusion=False,
    )
    target = [value.mean(-1, keepdim=True) for value in wide]
    new_carrier, new_mean = candidate.mean_and_carrier(hidden, thin, ranks, diagonals)
    return {"carrier": [count_different(x, y) for x, y in zip(carrier, new_carrier, strict=True)],
            "means": [count_different(x, y) for x, y in zip(target, new_mean, strict=True)],
            "normalized_qk": [count_different(x, y) for x, y in
                              zip(previous_pair.normalized(hidden), candidate.normalized(hidden), strict=True)]}


def projection_audit(w, baseline, candidate, cpu):
    output = []
    representatives = {}

    def check_layer(i):
        def hook(_module, args):
            hidden = args[0]
            result = check_exact_means(baseline.pairs[i], candidate.pairs[i], hidden)
            output.append({"layer_zero_based": i, "shape": list(hidden.shape), **result})
            if i in LAYERS:
                representatives[i] = hidden.detach()
        return hook

    with ExitStack() as scopes:
        scopes.enter_context(baseline.active())
        for i, layer in enumerate(w.model.model.layers):
            scopes.callback(layer.self_attn.q_proj.register_forward_pre_hook(check_layer(i)).remove)
        w.model(input_ids=old.prior.common.upload(cpu, w.model.device), use_cache=False, logits_to_keep=1)
    if [r["layer_zero_based"] for r in output] != list(range(32)):
        raise ValueError("Unexpected compact projection traversal")
    return output, representatives


@torch.inference_mode()
def run(plan, cohort, index):
    output = ROOT / f"{cohort}_gpu{index}"
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as descriptor, patch.object(old, "GPU", index):
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            readiness = old.readiness(output / "readiness.json", plan["readiness"])
        if readiness["minimum_free_mib"] < plan["readiness"]["minimum_free_mib"]:
            raise RuntimeError("Insufficient same-card free capacity")
        if any(r["name"] != "NVIDIA H100 80GB HBM3" for r in readiness["samples"]):
            raise ValueError("Unexpected device class")
        old.validate(old.freeze())
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        student_role = old.ROLES[1]
        w = previous.current.Weight(student_role, plan["models"][student_role], device)
        case = plan["cases"][cohort]
        cpu, suffix = previous.current.tensor_inputs(case, 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        with ExitStack() as scope:
            scope.enter_context(olmo_layer_rope(w.model))
            w.install(True)
            modules = {key: factory(w.model, short_rank=True, paired_prefill=True) for key, factory in ROLES}
            checked, hidden = projection_audit(w, modules["original"], modules["grouped"], cpu)
            passed = all(not any(row[k]) for row in checked for k in ("carrier", "means", "normalized_qk"))
            result = {"protocol_sha256": sha256(LOCK), "cohort": cohort, "device": index,
                      "readiness_qualified": readiness["eligible"], "local_bitwise_gate": passed, "local_checks": checked}
            save(output / "result.json", result)
            print("all layer native means and QK exact", passed, flush=True)
            if not passed:
                return
            weights = {"teacher": previous.current.Weight("teacher", plan["models"]["teacher"], device)}
            scope.enter_context(olmo_layer_rope(weights["teacher"].model))
            graphs = {"teacher": anchor.HandoffGraph(weights["teacher"], cpu, mirror, plan["policy"], attached=True)}
            for key, factory in ROLES:
                with patch.object(anchor, "CompactOlmo3B2Pairs", factory):
                    graphs[key] = anchor.HandoffGraph(w, cpu, mirror, plan["policy"], attached=True)
                print("captured", key, flush=True)
            result["capture"] = {key: g.creation for key, g in graphs.items()}
            evidence = {k: {} for k in ARMS}
            for keys in (("teacher",), ("original", "grouped")):
                weight = graphs[keys[0]].w
                for label, tokens, fixed in (("forced", cpu, suffix), ("foreign_forced", mirror, suffix.flip(1).contiguous()),
                                            ("free_reentered", cpu, None)):
                    weight.install(False)
                    native = old.prior.native_trace(weight.model, old.prior.common.upload(tokens, device), fixed)
                    weight.install(True)
                    for key in keys:
                        g = graphs[key]
                        evidence[key][label] = anchor.parity_trace(native, anchor.trace(g.model, g.prefill, g.decode, tokens, fixed))
            exact = all(previous.current.proof_ok(v, 2, case["length"]) for proof in evidence.values() for v in proof.values())
            result.update(bitwise_gate=exact, proof=evidence, gpu_before=old.snapshot(), processes_before=old.processes())
            save(output / "result.json", result)
            print("full bitwise", exact, flush=True)
            if not exact:
                return
            with previous.process_samples(index, output / "nvml_process_samples.jsonl"):
                local = prior.local_timing(graphs, hidden, plan)
                result["local_timing"] = local
                for row in local:
                    print("local", row["layer"], {k: median(v[k] for v in row["ms_per_replay"])
                                                  for k in ("original", "grouped")}, flush=True)
                save(output / "result.json", result)
                result["timing"] = prior.measure(plan, graphs, evidence, cpu, suffix, output, index)
            result["nvml_sha256"] = sha256(output / "nvml_process_samples.jsonl")
            save(output / "result.json", result)
            print("requests", {k: v["wall_ms"] for k, v in result["timing"].items()
                               if k in ("grouped_vs_teacher", "grouped_vs_original", "B_vs_A")}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="pg19")
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=6)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device)

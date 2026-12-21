"""Compare restore-plus-RoPE fusion against the exact student and same-graph teacher."""

import argparse
import fcntl
import itertools
import random
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_prefill_short_terms as matched
import confirm_olmo_b2_rms_long_requests as long
import torch
from transformers.models.olmo3 import modeling_olmo3

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_prefill_rotary_restore import CompactOlmo3PrefillRotaryPairs
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

ROOT = long.ROOT.parent / "matched_b2_prefill_rotary_restore"
LOCK = ROOT / "protocol.json"
SEED = 202612192013
ROTARY = CompactOlmo3PrefillRotaryPairs
STUDENT = CompactOlmo3RMSScalarWritePairs
anchor = matched.anchor


def freeze():
    if LOCK.is_file():
        locked = long.current.prior.read(LOCK)
        for source, digest in locked["source_sha256"].items():
            long.current.prior.verify(Path(source), digest)
        return locked
    prior = long.freeze()
    files = (Path(__file__), long.LOCK, Path(matched.__file__), Path(anchor.__file__),
             Path(modeling_olmo3.__file__), Path("src/drydistill/olmo3_b2_prefill_rotary_restore.py"),
             Path("src/drydistill/olmo3_b2_rms_scalar_write.py"),
             Path("src/drydistill/olmo3_b2_shared_prefix_storage.py"))
    real = [{"kind": "real", "order": list(p + p[::-1])} for p in itertools.permutations(matched.ARMS)] * 3
    sham = [{"kind": "sham", "order": list(p)} for p in ("ABBA", "BAAB")] * 4
    rounds = real + sham
    random.Random(SEED).shuffle(rounds)
    plan = {key: prior[key] for key in ("readiness", "cases", "models", "policy", "precision", "delivery")}
    plan |= {"source_sha256": {str(p): sha256(p) for p in files}, "unchanged_input_protocol": sha256(long.LOCK),
             "rounds": rounds, "warmup": real[:2], "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
             "request_upper_limit_percent": 5.0, "student_request_speedup_upper_pp": 0.0,
             "timing": "18 counterbalanced matched triple blocks and eight same-teacher sham blocks. "
                       "If the original held-lease screening or exact gate fails, do not run latency comparisons. "
                       "Require a strictly negative complete-request wall-time upper 95% versus the unchanged "
                       "student, and separately require a +5% or lower upper 95% versus the same-graph teacher.",
             "scope": "Reuse development C4/PG19 B2×1280 inputs with forced, row-swapped, and free 31-step replay. "
                      "Fuse only final compact RMS restoration and native BF16 RoPE. Both GEMMs, FP32 reduction, "
                      "V/O, native SDPA, RoPE tables, valid prefix/continuation KV and decode are unchanged. "
                      "Require all 32 layers' actual rotated BF16 Q/K and strides, all full logits and "
                      "IDs and complete valid cache exact. Structural operation counts are not timing."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


def attention_values(original_pair, hidden, position):
    q, k = original_pair.normalized(hidden)
    q, k = (tensor.view(2, 1280, 32, 128).transpose(1, 2) for tensor in (q, k))
    return modeling_olmo3.apply_rotary_pos_emb(q, k, *position)


def rotated_values(pair, hidden, position):
    return tuple(value.view(2, 1280, 32, 128).transpose(1, 2) for value in pair.rotated(hidden, position))


def local_proof(weight, original, rotary, rows):
    evidence, state = [], None

    def register(index):
        def capture(_module, args, kwargs):
            nonlocal state
            hidden = args[0] if args else kwargs["hidden_states"]
            positions = args[1] if len(args) > 1 else kwargs["position_embeddings"]
            expected = attention_values(original.pairs[index], hidden, positions)
            observed = rotated_values(rotary.pairs[index], hidden, positions)
            evidence.append({"layer_one_based": index + 1, "shape": list(expected[0].shape),
                             "strides": [[list(a.stride()), list(b.stride())]
                                         for a, b in zip(expected, observed, strict=True)],
                             "different_bf16": [matched.bitwise(a, b)
                                                for a, b in zip(expected, observed, strict=True)]})
            if index == 15:
                state = hidden, positions
        return capture

    with ExitStack() as stack:
        stack.enter_context(original.active())
        for i, layer in enumerate(weight.model.model.layers):
            stack.callback(layer.self_attn.register_forward_pre_hook(register(i), with_kwargs=True).remove)
        weight.model(input_ids=long.old.prior.common.upload(rows, weight.model.device),
                     use_cache=False, logits_to_keep=1)
    if state is None or [t["layer_one_based"] for t in evidence] != list(range(1, 33)):
        raise ValueError("The projector audit did not visit all 32 original prefill layers")
    return evidence, state


def operation_counts(weight, original, rotary, state):
    counts = {}
    for key, action, pair in (("original", attention_values, original), ("grouped", rotated_values, rotary)):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as observed:
            action(pair.pairs[15], *state)
            torch.cuda.synchronize(weight.model.device)
        counts[key] = {r.key: r.count for r in observed.key_averages()
                       if r.key.startswith("aten::") and r.key in
                       ("aten::linear", "aten::mm", "aten::matmul", "aten::sum", "aten::mean",
                        "aten::mul", "aten::add", "aten::cat", "aten::neg")}
    return counts


@torch.inference_mode()
def run(plan, cohort, index):
    out = ROOT / f"{cohort}_gpu{index}"
    old, current = long.old, long.current
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as fd, patch.object(old, "GPU", index):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            readiness = old.readiness(out / "readiness.json", plan["readiness"])
        if readiness["minimum_free_mib"] < plan["readiness"]["minimum_free_mib"]:
            raise RuntimeError("Insufficient capacity for a matched H100 comparison")
        if any(row["name"] != "NVIDIA H100 80GB HBM3" for row in readiness["samples"]):
            raise ValueError("Use the frozen H100 device class")
        old.validate(old.freeze())
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        case = plan["cases"][cohort]
        cpu, suffix = current.tensor_inputs(case, 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        key = old.ROLES[1]
        student = current.Weight(key, plan["models"][key], device)
        with ExitStack() as stack:
            stack.enter_context(olmo_layer_rope(student.model))
            student.install(True)
            original, rotary = STUDENT(student.model), ROTARY(student.model)
            local, state = local_proof(student, original, rotary, cpu)
            projection_exact = all(not any(r["different_bf16"]) and all(a == b for a, b in r["strides"])
                                   for r in local)
            result = {"protocol_sha256": sha256(LOCK), "device": index, "cohort": cohort,
                      "readiness_qualified": readiness["eligible"], "projection_bitwise_gate": projection_exact,
                      "projection_checks": local}
            save(out / "result.json", result)
            print("rotated projection bits and strides", projection_exact, flush=True)
            if not projection_exact:
                return
            result["local_operators"] = operation_counts(student, original, rotary, state)
            del original, rotary, state
            save(out / "result.json", result)
            teacher = current.Weight("teacher", plan["models"]["teacher"], device)
            stack.enter_context(olmo_layer_rope(teacher.model))
            graphs = {"teacher": anchor.HandoffGraph(teacher, cpu, mirror, plan["policy"], attached=True)}
            for role, factory in (("original", STUDENT), ("grouped", ROTARY)):
                with patch.object(anchor, "CompactOlmo3B2Pairs", factory):
                    graphs[role] = anchor.HandoffGraph(student, cpu, mirror, plan["policy"], attached=True)
                print("captured", role, flush=True)
            passed, proof = matched.proof(graphs, cpu, suffix, case["length"])
            result.update(bitwise_gate=passed, proof=proof,
                          capture={r: g.creation for r, g in graphs.items()})
            save(out / "result.json", result)
            print("complete request bits", passed, flush=True)
            if passed and readiness["eligible"]:
                with long.process_samples(index, out / "nvml_process_samples.jsonl"):
                    timing = matched.measure(plan, graphs, proof, cpu, suffix, out, index)
                result["timing"] = timing
                result["real_request_speedup_pass"] = (
                    timing["grouped_vs_original"]["wall_ms"]["ci95_percent"][1]
                    < plan["student_request_speedup_upper_pp"]
                )
                save(out / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5), type=int, default=3)
    args = cli.parse_args()
    protocol = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(protocol, args.cohort, args.device)

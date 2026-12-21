"""Audit resident storage and request fidelity for single-copy padded K prefill."""

import argparse
import fcntl
import random
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_padded_k_runtime as previous
import diagnose_olmo_paired_parent_b2_shared_load as matched
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_padded_k import CompactOlmo3PaddedKPrefillPairs
from drydistill.olmo3_b2_padded_k_alias import CompactOlmo3AliasedKPrefillPairs, prepare_compact_k_backing
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

old, current, anchor = previous.old, previous.current, previous.anchor
ROOT = previous.ROOT / "single_copy"
LOCK = ROOT / "protocol.json"
SEED = 202612191841
INDEX = 3


class FreshWeight(current.Weight):
    """Construct only input wrappers before attaching graph runtimes."""

    def __init__(self, role, info, device):
        self.label = role
        self.model = current.prior.load_paired_parent_vocab(Path(info["path"]), device)
        if self.model.dtype != torch.bfloat16 or sum(v.numel() for v in self.model.parameters()) != info["params"]:
            raise ValueError("Physical runtime model changed")
        self.embedding = self.model.get_input_embeddings()
        self.fast = current.prior.FixedPairedParentInput(self.embedding)


def freeze():
    parent = previous.freeze()
    original = previous.ROOT / "c4_gpu3/result.json"
    paths = (Path(__file__), Path("src/drydistill/olmo3_b2_padded_k_alias.py"), previous.LOCK,
             original, Path(matched.__file__), previous.ROOT / "stride_audit/result.json")
    orders = [("real", "ABBA")] * 6 + [("real", "BAAB")] * 6 + [("sham", "ABBA")] * 2 + [("sham", "BAAB")] * 2
    random.Random(SEED).shuffle(orders)
    plan = {"sources_sha256": parent["sources_sha256"] | {str(p): sha256(p) for p in paths},
            "case": parent["cases"]["c4"], "model": parent["models"][old.ROLES[1]], "gpu": INDEX,
            "stages": list(matched.STAGE_KEYS), "rounds": orders,
            "warmup": [("real", "ABBA"), ("real", "BAAB")], "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
            "parent_sha256": sha256(previous.LOCK), "readiness": parent["readiness"],
            "policy": parent["policy"], "delivery": parent["delivery"],
            "scope": "Rehome fresh K Parameters before graph creation to a single shared padded backing. "
                     "The native diagonal row occupies first discarded pad output, other pad rows stay zero. "
                     "Validate all 32 native weight prefixes, pointers, aliases, active allocator bytes, "
                     "three native C4 layer states. Compare old-layout vs new-layout native eager and "
                     "reference zero-padded vs aliased-padded fixed and free full logits, IDs and effective KV. "
                     "Time a short same-card two-arm relative comparison only after exact parity between "
                     "memory realizations, plus same-reference sham. This does not restore native BF16 "
                     "on the approximate path or establish a dense speed/quality claim."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if old.prior.read(LOCK) != plan:
            raise ValueError("The single-copy protocol changed")
    else:
        save(LOCK, plan)
    return plan


def manufacture(w, cpu, forced):
    device = w.model.device
    tokens = old.prior.common.upload(cpu, device)
    before = {name: old.prior.native_trace(w.model, tokens, fixed)
              for name, fixed in (("forced", forced), ("free", None))}
    torch.cuda.synchronize(device)
    params_before = sum(p.numel() for p in w.model.parameters())
    bytes_before = torch.cuda.memory_allocated(device)
    active_before = active_allocations(device)
    backing, proofs = prepare_compact_k_backing(w.model)
    torch.cuda.synchronize(device)
    after = torch.cuda.memory_allocated(device)
    active_after = active_allocations(device)
    params_after = sum(p.numel() for p in w.model.parameters())
    expected = sum(r["new_storage_bytes"] - r["original_storage_bytes"] for r in proofs)
    used = {r["shared_storage_pointer"] for r in proofs}
    lingering = [r["original_storage_pointer"] for r in proofs if
                r["original_storage_pointer"] in active_after and r["original_storage_pointer"] not in used]
    for row in proofs:
        row["old_allocator_block"] = active_before[row["original_storage_pointer"]]
        row["shared_allocator_block"] = active_after[row["shared_storage_pointer"]]
    allocator_delta = sum(r["shared_allocator_block"]["size"] - r["old_allocator_block"]["size"] for r in proofs)
    requested_delta = sum(r["shared_allocator_block"]["requested"] - r["old_allocator_block"]["requested"] for r in proofs)
    alias = CompactOlmo3AliasedKPrefillPairs(w.model, backing)
    native_proof = {k: anchor.parity_trace(before[k], old.prior.native_trace(w.model, tokens, f))
                    for k, f in (("forced", forced), ("free", None))}
    memory = {"torch_allocated_before_bytes": bytes_before, "torch_allocated_after_bytes": after,
              "torch_allocated_delta_bytes": after - bytes_before, "expected_new_storage_bytes": expected,
              "k_allocator_block_delta_bytes": allocator_delta, "k_requested_delta_bytes": requested_delta,
              "retained_unaliased_native_k_pointers": lingering,
              "parameter_count_before": params_before, "parameter_count_after": params_after,
              "shared_runtime": alias.allocation(), "layers": proofs}
    memory["guard"] = (not lingering and len(used) == len(proofs)
                       and allocator_delta == after - bytes_before and requested_delta == expected
                       and params_before == params_after)
    return alias, memory, native_proof


def pair_checks(w, alias, reference, cpu):
    dispatch = previous.isolated.dispatch
    native = CompactOlmo3RMSScalarWritePairs(w.model)
    hidden = dispatch.profile.hidden_states(dispatch.WeightScope(w, native), cpu)
    checks = []
    for i, h in hidden.items():
        expected = reference.pairs[i].normalized(h)
        observed = alias.pairs[i].normalized(h)
        checks.append({"layer_one_based": i + 1,
                       "bf16_qk_diff": [dispatch.profile.bitwise(a, b) for a, b in zip(expected, observed, strict=True)]})
    return checks


def active_allocations(device):
    segments = torch.cuda.memory._snapshot(device=device)["segments"]
    return {block["address"]: {"size": block["size"], "requested": block["requested_size"]}
            for segment in segments for block in segment["blocks"] if block["state"] == "active_allocated"}


@torch.inference_mode()
def run(plan):
    out = ROOT / f"c4_gpu{INDEX}"
    lock = Path(f"/tmp/dry_disutil_20261218/cuda{INDEX}.lease")
    with lock.open("r+") as lease, patch.object(old, "GPU", INDEX):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            readiness = old.readiness(out / "readiness.json", plan["readiness"])
        if readiness["minimum_free_mib"] < 22 * 1024 or any(x["name"] != "NVIDIA H100 80GB HBM3" for x in readiness["samples"]):
            raise RuntimeError("Need a matched H100 with sufficient free capacity")
        device = torch.device(f"cuda:{INDEX}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        w = FreshWeight(old.ROLES[1], plan["model"], device)
        cpu, suffix = current.tensor_inputs(plan["case"], 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        result = {"protocol_sha256": sha256(LOCK), "readiness_qualified": readiness["eligible"]}
        with olmo_layer_rope(w.model):
            alias, memory, native_proof = manufacture(w, cpu, suffix)
            result.update(memory=memory, native_proof=native_proof)
            save(out / "result.json", result)
            print("single copy allocator bytes", memory["torch_allocated_delta_bytes"], flush=True)
            if not memory["guard"]:
                print("single copy memory check failed", {k: v for k, v in memory.items() if k != "layers"}, flush=True)
                return
            if not all(current.proof_ok(x, 2, previous.LENGTH) for x in native_proof.values()):
                print("native prefill/decode changed", flush=True)
                return
            original = CompactOlmo3PaddedKPrefillPairs(w.model)
            projection = pair_checks(w, alias, original, cpu)
            result["projection"] = projection
            save(out / "result.json", result)
            if any(any(layer["bf16_qk_diff"]) for layer in projection):
                print("approximate projection changed", projection, flush=True)
                return
            graphs = {}
            for role, runtime in (("padded", original), ("aliased", alias)):
                with patch.object(anchor, "CompactOlmo3B2Pairs", return_value=runtime):
                    graphs[role] = anchor.HandoffGraph(w, cpu, mirror, plan["policy"], attached=True)
            saved = old.prior.read(previous.ROOT / "c4_gpu3/result.json")["precision"]["grouped"]
            modes = (("forced", cpu, suffix), ("mirror_forced", mirror, suffix.flip(1).contiguous()),
                     ("free", cpu, None))
            proof = {}
            new_checks = {}
            for name, inputs, fixed in modes:
                traces = {role: anchor.trace(g.model, g.prefill, g.decode, inputs, fixed) for role, g in graphs.items()}
                proof[name] = anchor.parity_trace(traces["padded"], traces["aliased"])
                old_trace = saved[name]
                new_checks[name] = {"same_old_ids": old_trace["new_ids"] == traces["aliased"]["ids"].flatten().tolist(),
                                    "same_old_effective_prefix_hash": [tuple(x) for x in old_trace["cache_sha256"]["prefix_cache"]["graph"]] == traces["aliased"]["prefix_cache"],
                                    "same_old_effective_final_hash": [tuple(x) for x in old_trace["cache_sha256"]["final_cache"]["graph"]] == traces["aliased"]["final_cache"]}
            exact = all(current.proof_ok(x, 2, previous.LENGTH) for x in proof.values())
            result.update(approximate_proof=proof, original_approximate_archived=new_checks,
                          storage_path_bitwise=exact, capture={key: graph.creation for key, graph in graphs.items()})
            save(out / "result.json", result)
            print("identical zero pad vs aliased pad", exact, new_checks, flush=True)
            if exact and all(all(c.values()) for c in new_checks.values()):
                identifiers = {"padded": "old_ids", "aliased": "new_ids"}
                ready = {k: {"forced": {"old_ids": proof["forced"][v]}} for k, v in identifiers.items()}
                with previous.inherited.process_samples(INDEX, out / "nvml_process_samples.jsonl"), patch.multiple(
                    matched, GPU=INDEX, REPORT=out, REF="padded", CANDIDATE="aliased"
                ):
                    result["timing"] = matched.timed(graphs, cpu, suffix, ready, plan)
                result["nvml_sha256"] = sha256(out / "nvml_process_samples.jsonl")
                save(out / "result.json", result)
                print("request compare", result["timing"]["real"]["wall_ms"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan)

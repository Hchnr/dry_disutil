"""Whole-request comparison against unpadded K with no reduced-precision partial sums."""

import argparse
import fcntl
import random
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_aliased_k_padding as shared
import bench_olmo_b2_padded_k_runtime as padded
import diagnose_olmo_paired_parent_b2_shared_load as matched
import probe_olmo_b2_k_reduction_policy as reduction
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_padded_k import PREFILL_SHAPE, _PaddedKPair
from drydistill.olmo3_b2_padded_k_alias import CompactOlmo3AliasedKPrefillPairs, prepare_compact_k_backing
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs, _ScalarWritePair
from drydistill.olmo_rope import olmo_layer_rope

old, current, anchor = padded.old, padded.current, padded.anchor
ROOT = reduction.ROOT / "fullacc_reference"
LOCK = ROOT / "protocol.json"
SEED = 202612192029


class OddKFullAccumulationPair(_PaddedKPair):
    def __init__(self, attention):
        _ScalarWritePair.__init__(self, attention, short_rank=True, paired_prefill=True)
        self.padded_k = self.weights[1]

    def normalized(self, hidden):
        if hidden.shape != PREFILL_SHAPE:
            return _ScalarWritePair.normalized(self, hidden)
        original = F.linear

        def linear(x, w, bias=None):
            if w is self.padded_k:
                with reduction.settings((False, True, "default")):
                    return original(x, w, bias)
            return original(x, w, bias)

        with patch.object(F, "linear", linear):
            return super().normalized(hidden)


class CompactOlmo3OddFullAccumulationPairs(CompactOlmo3RMSScalarWritePairs):
    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Require registered BF16 OLMo runtime")
        self.pairs = [OddKFullAccumulationPair(layer.self_attn) for layer in model.model.layers]
        if any((p.input_width, p.width) != (4096, 4096) for p in self.pairs):
            raise ValueError("Require registered compact projection shapes")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False


def freeze():
    parent = padded.freeze()
    fresh = reduction.fresh.freeze()
    cases = {"prior_pg_disagreement": parent["cases"]["pg19"], "recent_pg": fresh["cases"]["pg19"]}
    files = (Path(__file__), Path(reduction.__file__), reduction.LOCK, padded.LOCK, reduction.fresh.LOCK,
             padded.ROOT / "pg19_gpu5/result.json", reduction.ROOT / "pg19_gpu5.json", reduction.ROOT / "c4_gpu3.json")
    rounds = [("real", "ABBA")] * 6 + [("real", "BAAB")] * 6 + [("sham", "ABBA")] * 2 + [("sham", "BAAB")] * 2
    random.Random(SEED).shuffle(rounds)
    plan = {"source_sha256": {str(f): sha256(f) for f in files}, "teacher_immutable": parent["models"]["teacher"],
            "student": parent["models"][old.ROLES[1]], "cases": cases, "policy": parent["policy"],
            "readiness": parent["readiness"], "timing_case": "prior_pg_disagreement",
            "stages": list(matched.STAGE_KEYS), "warmup": [("real", "ABBA"), ("real", "BAAB")],
            "rounds": rounds, "bootstrap_replicates": 10000, "bootstrap_seed": SEED,
            "scope": "Three runtime arithmetic paths on one unchanged checkpoint: stock student, native odd K "
                     "with default-library reduced-precision reduction disallowed only around prefill K, and "
                     "shared Pad64 ordinary math. Keep graph, batches, sampled tokens, cache, delivery, other "
                     "GEMMs, norm and RoPE unchanged. Confirm original and full-accumulation against their own "
                     "eager before timing. Compare forced and natural trajectories on the previous divergence and "
                     "one separate recent PG batch. Reusing cases is mechanistic diagnosis only; local time "
                     "full-accumulation-vs-Pad64 on the old divergence, same-reference sham. The project native "
                     "reference and its strict BF16/quality/+5% thresholds remain unchanged."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and old.prior.read(LOCK) != plan:
        raise ValueError("The full-accumulation benchmark protocol changed")
    if not LOCK.exists():
        save(LOCK, plan)
    return plan


def greedy_agreement(a, b):
    same = (a["ids"] == b["ids"]).reshape(-1, 2)
    return {"matching_ids": int(same.sum()), "total_ids": same.numel(),
            "prefixes": [int(x.int().cumprod(0).sum()) for x in same.T]}


def verify_and_score(model, w, graphs, cases, device):
    results = {}
    for case, data in cases.items():
        cpu, suffix = current.tensor_inputs(data, 2, device)
        result = {}
        for phase, forced in (("forced", suffix), ("free", None)):
            w.install(True)
            histories = {k: anchor.trace(g.model, g.prefill, g.decode, cpu, forced) for k, g in graphs.items()}
            pairs = (("stock", "pad64"), ("stock", "native_full_acc"), ("native_full_acc", "pad64"))
            phase_data = {}
            if forced is not None:
                w.install(False)
                tokens = old.prior.common.upload(cpu, device)
                base = old.prior.native_trace(model, tokens, forced)
                with graphs["native_full_acc"].compact.active():
                    reference = old.prior.native_trace(model, tokens, forced)
                phase_data["native_exact"] = {"stock": anchor.parity_trace(base, histories["stock"]),
                                              "native_full_acc": anchor.parity_trace(reference, histories["native_full_acc"])}
                phase_data["pairwise"] = {f"{a}_to_{b}": padded.forced_metrics(histories[a], histories[b],
                                                                             model.config.eos_token_id) for a, b in pairs}
                phase_data["role_ids"] = {k: v["ids"].flatten().tolist() for k, v in histories.items()}
            else:
                phase_data["free_pairwise"] = {f"{a}_to_{b}": greedy_agreement(histories[a], histories[b]) for a, b in pairs}
                phase_data["role_ids"] = {k: v["ids"].flatten().tolist() for k, v in histories.items()}
            if case == "prior_pg_disagreement":
                archived = old.prior.read(padded.ROOT / "pg19_gpu5/result.json")["precision"]["grouped"][phase]
                phase_data["pad64_archived_ids"] = histories["pad64"]["ids"].flatten().tolist() == archived["new_ids"]
                phase_data["pad64_archived_prefix_cache"] = histories["pad64"]["prefix_cache"] == [
                    tuple(x) for x in archived["cache_sha256"]["prefix_cache"]["graph"]]
                phase_data["pad64_archived_final_cache"] = histories["pad64"]["final_cache"] == [
                    tuple(x) for x in archived["cache_sha256"]["final_cache"]["graph"]]
            result[phase] = phase_data
        results[case] = result
        print("case comparison", case, result["free"]["free_pairwise"], flush=True)
    return results


@torch.inference_mode()
def run(plan, index):
    output = ROOT / f"pg19_gpu{index}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            qualified = old.readiness(output / "readiness.json", plan["readiness"])
        if qualified["minimum_free_mib"] < 22 * 1024 or any(x["name"] != "NVIDIA H100 80GB HBM3" for x in qualified["samples"]):
            raise RuntimeError("Full-accumulation trial needs matched H100 memory")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        w = shared.FreshWeight(old.ROLES[1], plan["student"], device)
        backing, _audit = prepare_compact_k_backing(w.model)
        support = CompactOlmo3AliasedKPrefillPairs(w.model, backing)
        runtimes = {"stock": CompactOlmo3RMSScalarWritePairs(w.model),
                    "native_full_acc": CompactOlmo3OddFullAccumulationPairs(w.model), "pad64": support}
        cpu, suffix = current.tensor_inputs(plan["cases"][plan["timing_case"]], 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        with olmo_layer_rope(w.model):
            graphs = {}
            for key, runtime in runtimes.items():
                with patch.object(anchor, "CompactOlmo3B2Pairs", return_value=runtime):
                    graphs[key] = anchor.HandoffGraph(w, cpu, mirror, plan["policy"], attached=True)
            observations = verify_and_score(w.model, w, graphs, plan["cases"], device)
            accurate = all(v["exact"] for x in observations.values() for v in x["forced"]["native_exact"].values())
            archived = all(observations["prior_pg_disagreement"][phase][f"pad64_archived_{k}"]
                           for phase in ("forced", "free") for k in ("ids", "prefix_cache", "final_cache"))
            result = {"protocol_sha256": sha256(LOCK), "readiness_qualified": qualified["eligible"],
                      "original_and_full_acc_eager_match": accurate, "pad64_archived_matches": archived,
                      "physical_parameters": sum(v.numel() for v in w.model.parameters()),
                      "comparisons": observations, "capture": {r: g.creation for r, g in graphs.items()}}
            save(output / "result.json", result)
            if accurate and archived:
                tested = {r: graphs[r] for r in ("native_full_acc", "pad64")}
                evidence = {r: {"forced": {"old_ids": observations[plan["timing_case"]]["forced"]["role_ids"][r]}}
                            for r in tested}
                with padded.inherited.process_samples(index, output / "nvml_process_samples.jsonl"), patch.multiple(
                    matched, GPU=index, REPORT=output, REF="native_full_acc", CANDIDATE="pad64"
                ):
                    result["timing"] = matched.timed(tested, cpu, suffix, evidence, plan)
                result["nvml_sha256"] = sha256(output / "nvml_process_samples.jsonl")
                save(output / "result.json", result)
                print("wall time relative to full accumulator", result["timing"]["real"]["wall_ms"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=5)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)

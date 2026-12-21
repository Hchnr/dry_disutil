"""Capture fixed-shape Qwen prefill and replay compact V/O during exact streaming."""

import argparse
from contextlib import contextmanager, nullcontext
from copy import copy
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_compact_value_decode_graph import CompactValueDecodeGraphs
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from scripts import bench_qwen15b_value_ffn_capacity_runtime as baseline

FIRST_CAPTURE = baseline.REPORT / "fixed_prefill" / "protocol.json"
REPORT = FIRST_CAPTURE.parent / "trunk_replay"
ROLES = ("teacher_a", "teacher_b", "hybrid_vocab", "hybrid_graph")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


class FixedPrefillReplay:
    """Borrow captured logits and create private cache metadata for a serialized request."""

    def __init__(self, model, embeddings):
        if (model.training or embeddings.dtype != torch.bfloat16 or not embeddings.is_cuda
                or embeddings.ndim != 3 or embeddings.shape[1] < 2
                or set(model.config.layer_types) != {"full_attention"}
                or model.config._attn_implementation != "sdpa"):
            raise ValueError("Expected a fixed, unpadded CUDA Qwen2 attention prefix")
        self.model, self.eager = model, model.forward
        self.caller = torch.cuda.current_stream(embeddings.device)
        self.storage = embeddings.clone()
        self.active_now = False
        self.replays = 0
        side = torch.cuda.Stream(device=embeddings.device)
        side.wait_stream(self.caller)
        cache = DynamicCache(config=model.config)
        mask = {"full_attention": None}
        with torch.cuda.stream(side):
            for layer in cache.layers:
                layer.lazy_initialization(self.storage.new_empty(0), self.storage.new_empty(0))
            for _ in range(2):
                model.model(inputs_embeds=self.storage, attention_mask=mask, use_cache=True)
        self.caller.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = model.model(inputs_embeds=self.storage, attention_mask=mask, past_key_values=cache,
                                      use_cache=True)
        self.caller.wait_stream(side)
        if self.output.past_key_values.get_seq_length() != embeddings.shape[1]:
            raise ValueError("Incomplete captured prefill KV")

    def forward(self, *args, **kwargs):
        embedding = kwargs.get("inputs_embeds")
        if (args or kwargs.keys() != {"inputs_embeds", "past_key_values", "use_cache", "logits_to_keep"}
                or embedding is None or embedding.shape != self.storage.shape
                or embedding.dtype != self.storage.dtype or embedding.device != self.storage.device
                or kwargs.get("past_key_values") is not None or kwargs.get("use_cache") is not True
                or kwargs.get("logits_to_keep") != 1):
            return self.eager(*args, **kwargs)
        if self.replayed_this_request:
            raise ValueError("A replayed prefill cache must finish its request before another prefill")
        self.storage.copy_(embedding)
        self.graph.replay()
        self.replayed_this_request = True
        self.replays += 1
        # Native DynamicLayer.update appends into a new buffer. Private layer objects
        # let decode update metadata without mutating the graph's original cache.
        cache = copy(self.output.past_key_values)
        cache.layers = [copy(layer) for layer in cache.layers]
        logits = self.model.lm_head(self.output.last_hidden_state[:, -1:, :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=cache)

    @contextmanager
    def active(self):
        if self.active_now or torch.cuda.current_stream(self.storage.device) != self.caller:
            raise ValueError("The borrowed cache may only be used for one serialized request at a time")
        self.active_now, self.replayed_this_request = True, False
        try:
            with patch.object(self.model, "forward", self.forward):
                yield
        finally:
            self.active_now = False


def freeze(device):
    original = baseline.REPORT / "protocol.json"
    old = baseline.read(original)
    prior_result = baseline.REPORT / "result.json"
    measured = baseline.read(prior_result)
    cases = [c for c in old["cases"] if measured["requests"].get(c["name"], {}).get("status") == "completed"]
    boot, = baseline.placements_snapshot([device])
    if not cases or any(boot[k] >= bound for k, bound in (("used_mib", 2048), ("gpu_util_pct", 6))):
        raise ValueError("Need completed matched requests and low GPU load")
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists():
        raise FileExistsError(lock)
    orders = [list(ROLES[i] for i in order) for order in ROWS] * 3
    source = (Path(__file__), original, prior_result, FIRST_CAPTURE, Path(baseline.__file__))
    plan = {"device": str(device), "cases": cases, "boot": boot, "teacher": old["teacher"], "candidate": old["candidate"],
            "source_sha256": {str(p): sha256(p) for p in source}, "orders": orders,
            "scope": "Compare isolated fixed-shape trunk prefill+decode graphs to the same decode-only hybrid on packages "
                     "already qualified for actual greedy 32-step timing. Capture and fixed cache setup are outside "
                     "timing; real embedding, graph input copy, fresh cache metadata and all host deliveries are inside. "
                     "Require exact output and cache parity on the original and an independently perturbed prompt "
                     "followed by original prompt replay. Teacher A/A ±5%, required for measured advantage. The "
                     "first full capture exited 139 before any parity or timing records. This route runs the same "
                     "fused vocabulary head eagerly outside capture and leaves the checkpoint and prompt rules fixed."}
    save(lock, plan)
    return plan


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    baseline.setup(device)
    teacher_path = Path(plan["teacher"]["path"])
    for name, digest in plan["teacher"]["sha256"].items():
        baseline.verify(teacher_path / name, digest)
    teacher = baseline.load_checkpoint(teacher_path, device)
    hybrid = load_qwen_rank128_compact_value(plan["candidate"]["experimental_model_directory"], str(device))
    fast = baseline.FastVocabulary(hybrid)
    result = {}
    for case in plan["cases"]:
        ids = torch.tensor(case["ids"], device=device)
        alt = ids.clone()
        alt[:, -1] = (alt[:, -1] + 1) % 151665
        altered = {**case, "ids": alt.tolist()}
        decode = CompactValueDecodeGraphs(hybrid, len(ids))
        started = baseline.monotonic()
        used = torch.cuda.memory_allocated(device)
        with fast.active():
            hidden = fast.original.prefill(ids, case["ids"], fast.dispatch.logical_rows)
            prefill = FixedPrefillReplay(hybrid, hidden)
        print("Captured fixed-shape native prefill trunk", case["name"], flush=True)
        torch.cuda.synchronize(device)
        setup = {"prefill_graph_capture_ms": 1000 * (baseline.monotonic() - started),
                 "incremental_active_bytes": torch.cuda.memory_allocated(device) - used}

        def execute(role, audit=False, prompt=ids, spec=case):
            if role.startswith("teacher"):
                return baseline.stream(teacher, prompt, spec, audit=audit)
            with fast.active(), decode.active(), prefill.active() if role == "hybrid_graph" else nullcontext():
                return baseline.stream(hybrid, prompt, spec, vocab=fast, audit=audit)

        proofs = {}
        for label, prompt, spec in (("actual", ids, case), ("other", alt, altered), ("actual_repeat", ids, case)):
            _, eager = execute("hybrid_vocab", audit=True, prompt=prompt, spec=spec)
            _, graph = execute("hybrid_graph", audit=True, prompt=prompt, spec=spec)
            checked = baseline.parity(eager, graph)
            proofs[label] = checked
            if not baseline.check_parity(checked):
                raise ValueError(f"Whole prefill graph did not preserve native BF16 and KV for {case['name']}: {label}")
            del eager, graph
        expected = {role: execute(role)[0] for role in ROLES}
        if any(x["early_eos"] for x in expected.values()):
            raise ValueError("A previously qualified request terminated in its fixed timing window")
        rounds = []
        for order in plan["orders"]:
            rows = {role: execute(role)[0] for role in order}
            if any(row["delivered"] != expected[role]["delivered"] or row["early_eos"] for role, row in rows.items()):
                raise ValueError("Timed request differs from source greedy behavior")
            rounds.append({"order": order, "results": rows})
        shape = case["name"]
        save(REPORT / f"{shape}_details.json", {"actual_requests": rounds, "parity": proofs, "capture": setup,
                                              "prefill_replays": prefill.replays})
        # The original summarizer expects all six fields; aliases reuse the identical
        # decode-only sample and are left out of every reported first-prefill claim.
        comparisons = baseline.summarize([{**entry, "results": {**entry["results"],
            "hybrid_native": entry["results"]["hybrid_vocab"], "parent_fast": entry["results"]["hybrid_vocab"]}}
            for entry in rounds])
        for metric in comparisons.values():
            for key in ("hybrid_native_vs_teacher", "hybrid_graph_vs_hybrid_native", "hybrid_graph_vs_parent_fast"):
                del metric[key]
            for key in ("hybrid_native", "parent_fast"):
                del metric["per_role_median_ms"][key]
        result[shape] = comparisons
        save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "requests": result})
        print(shape, comparisons["ttft_ms"], comparisons["wall_ms"], flush=True)
        del prefill, decode, hidden
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))

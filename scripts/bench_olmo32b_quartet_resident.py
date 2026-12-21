"""Benchmark matched live streaming from resident teacher and physical quartet models."""

import argparse
import fcntl
import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import numpy as np
import torch
from accelerate import dispatch_model, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from bench_olmo_bpe_native import gpu_snapshot
from score_sharded_olmo_qk import TensorShards, source_index
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection, install_compact_projections, validate_compact_gains

REPORT = release.LANGUAGE / "resident_streaming"
SPLIT = (22, 43)
STEPS = 24
ROLES = ("teacher_a", "teacher_b", "native_quartet", "cached_diagonal")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
MEASURES = ("ttft_ms", "request_ms", "intertoken_median_ms", "intertoken_p95_ms", "decode_mean_ms")
REQUESTS = (
    ("pg19_b1_4608", Path("data/pg19_long/wiki_pg19_test.jsonl"), 1, 4608),
    ("c4_b2_1280", Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"), 2, 1280),
)


def info(path):
    return json.loads(path.read_text())


def freeze(devices, student):
    manifest = info(student / "standalone.json")
    evidence = info(release.LANGUAGE / "result.json")
    gate = info(release.LANGUAGE / "general_quality/quality_gate_decisions.json")
    if (not evidence["holdout"]["all_cohorts_pass"] or gate["quartet_4045"]["qualification"] != "pass"
            or manifest["parameters"] != evidence["parameters"]):
        raise ValueError("The resident comparison requires the physically qualified quartet student")
    if sha256(student / "tokenizer.json") != sha256(release.SOURCE / "tokenizer.json"):
        raise ValueError("Teacher and student tokenizer bytes must match")
    if sha256(student / "config.json") != sha256(release.SOURCE / "config.json"):
        raise ValueError("The base config is fixed; compact shapes come only from the student descriptor")
    tokenizer = Tokenizer.from_file(str(student / "tokenizer.json"))
    requests = []
    for name, path, batch, context in REQUESTS:
        retained = []
        for record in read_jsonl(path):
            ids = tokenizer.encode(record["text"], add_special_tokens=False).ids
            if len(ids) >= context:
                retained.append((record["id"], ids[:context]))
            if len(retained) == batch:
                break
        if len(retained) != batch:
            raise ValueError(f"Not enough native-length held-out prompts for {name}")
        requests.append({"name": name, "source": str(path), "sha256": sha256(path), "length": context,
                         "ids": [ids for _, ids in retained], "documents": [name for name, _ in retained]})
    plan = {
        "student": str(student), "standalone_sha256": sha256(student / "standalone.json"),
        "source_sha256": sha256(release.SOURCE / "source.json"),
        "teacher_index_sha256": sha256(release.SOURCE / "model.safetensors.index.json"),
        "student_language_gate_sha256": sha256(release.LANGUAGE / "result.json"),
        "student_general_gate_sha256": sha256(release.LANGUAGE / "general_quality/quality_gate_decisions.json"),
        "placement": [str(device) for device in devices], "split_after_layer": list(SPLIT),
        "roles": list(ROLES), "requests": requests, "actual_delivered_steps": STEPS,
        "measured_orders": [[ROLES[index] for index in order] for order in ORDERS] * 3,
        "metrics": list(MEASURES), "resamples": 10_000, "seed": 20261220,
        "teacher_AA_bound_pct": 5, "teacher_latency_upper_pct": 5,
        "streaming": "Native BF16 SDPA and layered RoPE, physically resident on the same three H100s. "
                     "Each ID is delivered to the host and then fed to the very next model call. "
                     "Run exactly 24 greedy outputs, record the first EOS without truncating the timed workload.",
        "optimized_student": "Keep the native CompactProjection order of operations; cache only each "
                             "constant BF16 diagonal weight row cast to FP32, then squared. "
                             "Require full-logit, actual greedy, and final effective KV bitwise parity "
                             "against the same-weight native student before timing.",
        "code_hashes": {str(p): sha256(p) for p in (Path(__file__), Path("src/drydistill/olmo_rope.py"),
                                                     Path("src/drydistill/query_compact.py"))},
    }
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists() and info(path) != plan:
        raise ValueError("The original resident streaming benchmark is frozen")
    if not path.exists():
        save(path, plan)
    return plan


def segment(index):
    return sum(index >= split for split in SPLIT)


def allocate(path, devices, compact=False):
    descriptor = info(path / "overlay.json") if compact else None
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    index = source_index(path)
    if descriptor is not None and (
        descriptor["replacement_index"] or descriptor["source_sha256"] != sha256(path / "source.json")
        or sha256(path / "overlay.json") != info(path / "standalone.json")["loader_shape_sha256"]
        or sha256(path / "model.safetensors.index.json") != info(path / "standalone.json")["index_sha256"]
    ):
        raise ValueError("All benchmark student tensors must come from its complete standalone index")
    expected_shards = (descriptor["sha256"] if descriptor else {
        row["path"]: row["lfs"]["oid"] for row in info(path / "source.json")["entries"]
        if row["path"].endswith(".safetensors")})
    if set(expected_shards) != set(index.values()):
        raise ValueError("Checkpoint index contains unpinned payloads")
    device_map = {name: str(devices[0]) for name in ("model.embed_tokens", "model.norm", "model.rotary_emb", "lm_head")}
    device_map.update({
        f"model.layers.{i}": str(devices[segment(i)]) for i in range(config.num_hidden_layers)
    })
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        if descriptor:
            install_compact_projections(model, descriptor["projections"])
            for layer, width in zip(model.model.layers, descriptor["ffn_widths"], strict=True):
                for side in ("gate", "up", "down"):
                    outgoing = side == "down"
                    pair = (width, config.hidden_size) if outgoing else (config.hidden_size, width)
                    setattr(layer.mlp, f"{side}_proj", torch.nn.Linear(*pair, bias=False, device="meta",
                                                                     dtype=torch.bfloat16))
                layer.mlp.intermediate_size = width
    parameters = dict(model.named_parameters())
    if set(index) != set(parameters):
        raise ValueError("Checkpoint tensor inventory differs from declared model shape")
    files = defaultdict(list)
    for name, shard in index.items():
        files[shard].append(name)
    with TensorShards(path, index) as tensors:
        for shard, names in sorted(files.items()):
            if sha256(path / shard) != expected_shards[shard]:
                raise ValueError(f"Checkpoint payload digest mismatch: {shard}")
            for name in names:
                parts = name.split(".")
                module = ".".join(parts[:3] if parts[:2] == ["model", "layers"] else parts[:-1])
                value = tensors.weight(name)
                if value.shape != parameters[name].shape or value.dtype != torch.bfloat16:
                    raise ValueError(f"Incorrect native weight shape or precision: {name}")
                set_module_tensor_to_device(model, name, device_map[module], value=value)
            print("Resident", "quartet" if compact else "teacher", shard, flush=True)
    rotary = model.model.rotary_emb.to(devices[0])
    frequencies = [value for name, value in rotary.named_buffers() if name.endswith("inv_freq")]
    if not frequencies or any(value.dtype != torch.float32 for value in frequencies):
        raise ValueError("Native OLMo RoPE requires FP32 frequency tables")
    if descriptor:
        validate_compact_gains(model, descriptor["projections"])
    return dispatch_model(model.eval(), device_map, main_device=str(devices[0]), skip_keys=["past_key_values"])


class CacheDiagonal:
    def __init__(self, model):
        self.entries = []
        for block in model.model.layers:
            for name in ("q_proj", "k_proj"):
                proj = getattr(block.self_attn, name)
                if isinstance(proj, CompactProjection) and proj.diagonal:
                    self.entries.append((proj, proj.weight.detach()[-1].float().square()))
        if not self.entries:
            raise ValueError("The student had no diagonal Q/K projections to cache")

    @property
    def bytes(self):
        return sum(t.element_size() * t.numel() for _, t in self.entries)

    def apply(self, proj, diagonal):
        def forward(hidden):
            thin = torch.nn.functional.linear(hidden, proj.weight[:-1])
            keep = proj.keep.numel()
            dense = thin.new_zeros((*thin.shape[:-1], proj.out_features))
            dense.index_copy_(-1, proj.keep, thin[..., :keep])
            energy = thin[..., keep:].float().square().sum(-1)
            energy = energy + hidden.float().square() @ diagonal
            dense[..., proj.energy_slot] = energy.sqrt().to(dense.dtype)
            return dense
        return forward

    @contextmanager
    def scope(self, enabled):
        with ExitStack() as stack:
            if enabled:
                for proj, diagonal in self.entries:
                    stack.enter_context(patch.object(proj, "forward", self.apply(proj, diagonal)))
            yield


def synchronize(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def resident(devices):
    return [torch.cuda.memory_allocated(d) for d in devices]


@torch.inference_mode()
def stream(net, prefix, devices, audit=False):
    synchronize(devices)
    start_resident = resident(devices)
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    started = monotonic()
    prev = None
    tokens = prefix
    outputs, times, retained_logits = [], [], []
    for _ in range(STEPS):
        current = net(input_ids=tokens, past_key_values=prev, use_cache=True, logits_to_keep=1)
        prev = current.past_key_values
        tokens = current.logits[:, -1].argmax(-1, keepdim=True)
        delivered = tokens.flatten().tolist()
        times.append(monotonic())
        outputs.append(delivered)
        if audit:
            retained_logits.append(current.logits.clone())
    if prev.get_seq_length() != prefix.shape[1] + STEPS - 1 or len(prev.layers) != len(net.model.layers):
        raise ValueError("Native decode returned a mismatched context or layer count")
    intervals = [(b - a) * 1000 for a, b in zip(times[:-1], times[1:], strict=True)]
    row = {
        "ttft_ms": 1000 * (times[0] - started), "request_ms": 1000 * (times[-1] - started),
        "intertoken_median_ms": median(intervals), "intertoken_p95_ms": float(np.percentile(intervals, 95)),
        "decode_mean_ms": sum(intervals) / len(intervals), "delivered": outputs,
        "first_eos_step_by_row": [
            next((step + 1 for step, out in enumerate(outputs) if out[lane] == net.config.eos_token_id), None)
            for lane in range(prefix.shape[0])
        ],
        "peak_request_extra_bytes": [
            torch.cuda.max_memory_allocated(d) - used for d, used in zip(devices, start_resident, strict=True)
        ],
    }
    return row, (retained_logits, prev) if audit else None


def check_exact(native, cached):
    first, audit_a = native
    second, audit_b = cached
    if first["delivered"] != second["delivered"]:
        raise ValueError("Cached diagonal changed actual greedy output IDs")
    ls_a, kv_a = audit_a
    ls_b, kv_b = audit_b
    count, cache_elements = 0, 0
    if len(ls_a) != STEPS or len(kv_a.layers) != 64:
        raise ValueError("Did not audit every requested output and layer")
    for a, b in zip(ls_a, ls_b, strict=True):
        if a.dtype != torch.bfloat16 or not a.view(torch.uint8).equal(b.view(torch.uint8)):
            raise ValueError("Cached diagonal changed complete logits")
        count += a.numel()
    for depth, (left, right) in enumerate(zip(kv_a.layers, kv_b.layers, strict=True)):
        for side in ("keys", "values"):
            a, b = getattr(left, side), getattr(right, side)
            if a.shape != b.shape or a.dtype != b.dtype or not a.contiguous().view(torch.uint8).equal(
                b.contiguous().view(torch.uint8)
            ):
                raise ValueError(f"Cached diagonal changed the {depth + 1}th {side} cache")
            cache_elements += a.numel()
    return {"bitwise_logits": count, "effective_KV_elements": cache_elements, "KV_layers": 64,
            "delivered_ids": sum(len(item) for item in first["delivered"]), "native": first, "cached": second}


def bootstrap_percent(values, rng, draws):
    values = np.array(values, dtype=np.float64)
    samples = np.median(values[rng.integers(len(values), size=(draws, len(values)))], axis=1)
    return {"median_pct": float(np.median(values)), "ci95_pct": interval(samples)}


def summarize(plan, rounds):
    rng = np.random.default_rng(plan["seed"])
    summary = {}
    for name, rows in rounds.items():
        stats = {}
        for metric in MEASURES:
            aa = [100 * (row["results"]["teacher_a"][metric] / row["results"]["teacher_b"][metric] - 1)
                  for row in rows]
            aa_report = bootstrap_percent(aa, rng, plan["resamples"])
            fair = max(abs(x) for x in aa_report["ci95_pct"]) <= plan["teacher_AA_bound_pct"]
            stats[metric] = {"teacher_AA": aa_report, "teacher_comparison_qualified": fair}
            for role in ("native_quartet", "cached_diagonal"):
                values = [
                    100 * (row["results"][role][metric] /
                           ((row["results"]["teacher_a"][metric] + row["results"]["teacher_b"][metric]) / 2) - 1)
                    for row in rows
                ]
                comparison = bootstrap_percent(values, rng, plan["resamples"])
                stats[metric][role] = {**comparison, "passes_teacher_upper":
                                       fair and comparison["ci95_pct"][1] <= plan["teacher_latency_upper_pct"]}
            values = [100 * (row["results"]["cached_diagonal"][metric] / row["results"]["native_quartet"][metric] - 1)
                      for row in rows]
            stats[metric]["cached_vs_same_weight_native"] = bootstrap_percent(values, rng, plan["resamples"])
        summary[name] = stats
    return summary


@torch.inference_mode()
def run(devices, student):
    plan = freeze(devices, student)
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    free = [torch.cuda.mem_get_info(device)[0] for device in devices]
    if any(n < 43 * 2**30 for n in free):
        raise ValueError(f"Insufficient free memory for the declared fully resident three-device comparison: {free}")
    start = resident(devices)
    teacher = allocate(release.SOURCE, devices, compact=False)
    after_teacher = resident(devices)
    quartet = allocate(student, devices, compact=True)
    after_quartet = resident(devices)
    cached = CacheDiagonal(quartet)
    count = [sum(p.numel() for p in model.parameters()) for model in (teacher, quartet)]
    if count != [32_233_522_176, 30_929_622_016]:
        raise ValueError(f"Changed resident physical parameter counts: {count}")
    actual = {
        "parameters": dict(zip(("teacher", "quartet"), count, strict=True)), "gpu_free_before_load": free,
        "teacher_allocated": [b - a for a, b in zip(start, after_teacher, strict=True)],
        "quartet_allocated": [b - a for a, b in zip(after_teacher, after_quartet, strict=True)],
        "cached_diagonal_extra_bytes": cached.bytes, "cached_diagonal_projections": len(cached.entries),
        "gpu_devices": [gpu_snapshot(device) for device in devices],
    }
    save(REPORT / "resident_memory.json", actual)
    audit, rounds = {}, {}
    with olmo_layer_rope(teacher), olmo_layer_rope(quartet):
        for case in plan["requests"]:
            name = case["name"]
            prompt = torch.tensor(case["ids"], device=devices[0], dtype=torch.long)
            native = stream(quartet, prompt, devices, audit=True)
            with cached.scope(True):
                candidate = stream(quartet, prompt, devices, audit=True)
            audit[name] = check_exact(native, candidate)
            del native, candidate
            save(REPORT / "exactness.json", audit)
            print("Resident bitwise parity", name, audit[name]["bitwise_logits"], flush=True)
        for case in plan["requests"]:
            name = case["name"]
            prompt = torch.tensor(case["ids"], device=devices[0], dtype=torch.long)
            rows = []
            for i, order in enumerate([list(ROLES), list(reversed(ROLES)), *plan["measured_orders"]]):
                measurements = {}
                for role in order:
                    model = teacher if role.startswith("teacher") else quartet
                    with cached.scope(role == "cached_diagonal"):
                        measurements[role], _ = stream(model, prompt, devices)
                if measurements["teacher_a"]["delivered"] != measurements["teacher_b"]["delivered"]:
                    raise ValueError("Teacher A/A changed its actual greedy outputs")
                if any(measurements[role]["delivered"] != audit[name]["native"]["delivered"]
                       for role in ("native_quartet", "cached_diagonal")):
                    raise ValueError("A timed release lost its audited greedy trace")
                if i >= 2:
                    rows.append({"order": order, "results": measurements})
                    save(REPORT / f"{name}_rounds.json", rows)
                    print("Resident rounds", name, len(rows), flush=True)
            rounds[name] = rows
            save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"),
                                         "summary": summarize(plan, rounds), "complete_cases": list(rounds)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", nargs=3, type=int, default=(0, 2, 6))
    cli.add_argument("--student", type=Path, default=release.DEFAULT_PACKAGE)
    args = cli.parse_args()
    devices = [torch.device(f"cuda:{index}") for index in args.devices]
    if len(set(devices)) != 3:
        raise ValueError("The comparison needs three different GPU placements")
    with ExitStack() as leases:
        for index in sorted(args.devices):
            lease = leases.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(devices, args.student)

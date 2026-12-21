"""Compare saturated, mixed-length, real greedy OLMo 3 7B deliveries."""

import argparse
import json
from collections import deque
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer
from transformers.cache_utils import Cache, CacheLayerMixin

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import HeadMajorDecoder, _DirectPrefillLayer
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

TEACHER = Path("data/models/olmo-base")
STUDENT = Path("/tmp/dry_disutil_20261218/query_layered_frontier/tail_transport5098")
BOOKS = Path("data/pg19_long/wiki_pg19_test.jsonl")
C4 = Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl")
DATA = {"pg19": BOOKS, "c4": C4}
LENGTHS = {"pg19": (6144, 768, 4608, 1536, 5120, 1024, 3072, 2048),
           "c4": (1536, 256, 1280, 512, 1792, 384, 1024, 768)}
LIMITS = (20, 36, 24, 64, 48, 76, 32, 56)
ARMS = ("teacher_a", "teacher_b", "student_original", "student_skip_empty")
METRICS = ("total_ms", "decode_ms", "prefill_ms", "tokens_per_second", "decode_tokens_per_second",
           "first_wave_ms", "full_occupancy_decode_ms", "cache_bytes", "request_peak_extra_bytes")
BATCH, TARGET, SEED = 8, 64, 20261220


def freeze(domain, out, rounds, device, n_requests):
    tok_path = TEACHER / "tokenizer.json"
    if sha256(tok_path) != sha256(STUDENT / "tokenizer.json"):
        raise ValueError("The originally qualified tokenizer must be unchanged")
    tokenizer = Tokenizer.from_file(str(tok_path))
    data_path = DATA[domain]
    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line]
    excluded = {f"pg19-test-{n}" for n in (10146, 10321, 40700, 10356, 10762, 15562, 22424, 12204, 43536)}
    rows = [row for row in rows if row["id"] not in excluded]
    rng = np.random.default_rng(SEED)
    rng.shuffle(rows)
    pool = [(row["id"], tokenizer.encode(row["text"], add_special_tokens=False).ids) for row in rows]
    chosen = []
    for i in range(n_requests):
        length = LENGTHS[domain][i % BATCH]
        limit = LIMITS[(i + i // BATCH * 3) % BATCH]
        pick = next(j for j, (_, ids) in enumerate(pool) if len(ids) >= length + TARGET)
        identity, tokens = pool.pop(pick)
        chosen.append({"id": identity, "prompt": tokens[:length], "continuation": tokens[length:length + TARGET],
                       "limit": limit})
    sources = (Path(__file__), data_path, tok_path, STUDENT / "mapping.json", TEACHER / "source.json",
               Path("src/drydistill/head_major_decode.py"), Path("src/drydistill/packed_attention_kernels.py"),
               Path("src/drydistill/static_packed_decode.py"), Path("src/drydistill/olmo_rope.py"))
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / "protocol.json"
    if protocol.exists():
        raise ValueError(f"Use a fresh benchmark output: {out}")
    order = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(rounds)]
    plan = {"domain": domain, "requests": chosen, "batch": BATCH,
            "capacity": ((max(LENGTHS[domain]) + max(LIMITS) + 63) // 64) * 64,
            "device": str(device), "device_name": torch.cuda.get_device_name(device),
            "dtype": "BF16", "timing_orders": order, "seed": SEED,
            "teacher": str(TEACHER), "student": str(STUDENT),
            "sha256": {str(path): sha256(path) for path in sources},
            "scope": "A fixed queue refills the next free slot, with native unpadded prefill, one shared CUDA "
                     "whole-step graph per arm, host greedy delivery, actual EOS or length, and the same "
                     "32-layer BF16 checkpoint RoPE policy. Repeat two teacher arms. Predeclared natural token "
                     "PPL uses a separate stock teacher-forced score on real next tokens."}
    save(protocol, plan)
    return plan


class FlashPrefillLayer(CacheLayerMixin):
    """Append native dense prefill into the same static arena used by Flash decode."""

    def __init__(self, state, sliding_window):
        super().__init__()
        self.dense = state.keys.view_as(state.values)
        self.val = state.values
        self.max_cache_len = state.capacity
        self.sliding_window = sliding_window
        self.is_sliding = sliding_window is not None
        self.cumulative_length = 0

    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        self.is_initialized = True

    def get_seq_length(self):
        return self.cumulative_length

    def get_max_cache_shape(self):
        return self.sliding_window or -1

    def get_mask_sizes(self, query_length):
        past = self.cumulative_length
        if self.is_sliding:
            past = min(past, self.sliding_window - 1)
        return past + query_length, self.cumulative_length - past

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        length = key_states.shape[-2]
        total, start = self.get_mask_sizes(length)
        past = total - length
        if past:
            slots = torch.arange(start, start + past, device=key_states.device) % self.max_cache_len
            key = torch.cat((self.dense.index_select(1, slots).transpose(1, 2), key_states), dim=2)
            value = torch.cat((self.val.index_select(1, slots).transpose(1, 2), value_states), dim=2)
        else:
            key, value = key_states.contiguous(), value_states.contiguous()
        self.cumulative_length += length
        live = min(length, self.max_cache_len)
        start = self.cumulative_length - live
        where = start % self.max_cache_len
        if where + live <= self.max_cache_len:
            self.dense[:, where:where + live].copy_(key_states[..., -live:, :].transpose(1, 2))
            self.val[:, where:where + live].copy_(value_states[..., -live:, :].transpose(1, 2))
        else:
            slots = torch.arange(start, start + live, device=key_states.device) % self.max_cache_len
            self.dense.index_copy_(1, slots, key_states[..., -live:, :].transpose(1, 2))
            self.val.index_copy_(1, slots, value_states[..., -live:, :].transpose(1, 2))
        return key, value


class SlotService:
    """Reuse one graph and one native KV arena across successive requests."""

    def __init__(self, decoder, layer_type):
        self.decoder = decoder
        self.model = decoder.model
        self.layers = []
        for i in range(decoder.batch):
            layers = []
            for block, state in zip(self.model.model.layers, decoder.states, strict=True):
                view = replace(state, keys=state.keys[i:i + 1], values=state.values[i:i + 1])
                layers.append(layer_type(view, block.self_attn.sliding_window))
            self.layers.append(layers)
        self.token_host = torch.empty(decoder.batch, dtype=torch.long, pin_memory=True)
        self.position_host = torch.empty(decoder.batch, dtype=torch.int32, pin_memory=True)

    def prefill(self, ids, slot):
        layers = self.layers[slot]
        for layer in layers:
            layer.cumulative_length = 0
        cache = Cache(layers=layers)
        return self.model(ids, use_cache=True, past_key_values=cache, logits_to_keep=1).logits[:, -1]

    def step(self, tokens, positions, capture):
        decoder = self.decoder
        self.token_host[:] = torch.as_tensor(tokens)
        self.position_host[:] = torch.as_tensor(positions)
        decoder.token[:, 0].copy_(self.token_host, non_blocking=True)
        decoder.position.copy_(self.position_host, non_blocking=True)
        graph, out = capture
        graph.replay()
        return out[:, -1]


def bitwise(a, b):
    return a.is_contiguous() and b.is_contiguous() and a.view(torch.uint8).equal(b.view(torch.uint8))


def stream(service, requests, inputs, capture, *, audit=False):
    model = service.model
    stopping = model.config.eos_token_id
    stop = {stopping} if isinstance(stopping, int) else set(stopping)
    pad = model.config.pad_token_id
    active = [None] * BATCH
    ids = [[] for _ in requests]
    proof = [] if audit else None
    limits = [r["limit"] for r in requests]
    pending = deque(range(len(requests)))
    positions = [0] * BATCH
    tokens = [pad] * BATCH
    reasons = [None] * len(requests)
    occupancy = []
    full_time = decode_time = prefill_time = first_wave = 0.0
    started = perf_counter()

    def deliver(slot, token):
        index = active[slot]
        ids[index].append(token)
        if token in stop or len(ids[index]) == limits[index]:
            reasons[index] = "eos" if token in stop else "length"
            active[slot], positions[slot], tokens[slot] = None, 0, pad
        else:
            tokens[slot] = token

    while pending or any(index is not None for index in active):
        for i in range(BATCH):
            if active[i] is not None or not pending:
                continue
            index = pending.popleft()
            active[i] = index
            positions[i] = inputs[index].shape[1]
            beginning = perf_counter()
            logits = service.prefill(inputs[index], i)
            token = logits.argmax(-1).item()
            prefill_time += perf_counter() - beginning
            if audit:
                proof.append((("prefill", index), logits.contiguous().cpu()))
            deliver(i, token)
        if not first_wave:
            first_wave = perf_counter() - started
        lanes = [(i, index) for i, index in enumerate(active) if index is not None]
        if not lanes:
            continue
        occupancy.append(len(lanes))
        next_step = perf_counter()
        logits = service.step(tokens, positions, capture)
        proposed = logits.argmax(-1).tolist()
        elapsed = perf_counter() - next_step
        decode_time += elapsed
        if len(lanes) == BATCH:
            full_time += elapsed
        if audit:
            for i, index in lanes:
                proof.append((("decode", index), logits[i:i + 1].contiguous().cpu()))
        for i, _ in lanes:
            positions[i] += 1
            deliver(i, proposed[i])
    total = perf_counter() - started
    delivered = sum(map(len, ids))
    return {"total_ms": total * 1e3, "prefill_ms": prefill_time * 1e3, "decode_ms": decode_time * 1e3,
            "full_occupancy_decode_ms": full_time * 1e3, "first_wave_ms": first_wave * 1e3,
            "mean_decode_occupancy": sum(occupancy) / len(occupancy),
            "full_occupancy_steps": occupancy.count(BATCH), "decode_steps": len(occupancy),
            "tokens_per_second": delivered / total, "decode_tokens_per_second": sum(occupancy) / decode_time,
            "delivered": delivered, "output_ids": ids, "finish_reasons": reasons}, proof


def quality(model, requests, device):
    results = []
    with olmo_layer_rope(model):
        for row in requests:
            prompt = row["prompt"]
            target = row["continuation"]
            sequence = torch.tensor([prompt + target], device=device)
            actual = model(sequence, use_cache=False, logits_to_keep=len(target) + 1).logits[0, :-1]
            loss = torch.nn.functional.cross_entropy(actual.float(), sequence[0, -len(target):], reduction="sum")
            results.append(float(loss))
    return results


def ratio_ci(ratios, rng):
    ratios = np.array(ratios)
    sample = ratios[rng.integers(len(ratios), size=(10000, len(ratios)))]
    return {"paired_median_pct": float(np.median(ratios)),
            "ci95_pct": np.quantile(np.median(sample, axis=-1), [0.025, 0.975]).tolist()}


def summary(rows, seed):
    rng = np.random.default_rng(seed)
    metrics = {}
    for key in METRICS:
        indexed = [row["arms"] for row in rows]
        metrics[key] = metrics_for_key(indexed, key, rng)
    return metrics


def metrics_for_key(rows, key, rng):
    def pairs(control, candidate):
        return ratio_ci([100 * (candidate(x) / control(x) - 1) for x in rows], rng)

    teacher = lambda row: (row["teacher_a"][key] + row["teacher_b"][key]) / 2
    base = lambda row: row["student_original"][key]
    skip = lambda row: row["student_skip_empty"][key]
    return {"median": {arm: median(row[arm][key] for row in rows) for arm in ARMS},
            "teacher_a_vs_b": pairs(lambda row: row["teacher_b"][key], lambda row: row["teacher_a"][key]),
            "original_student_vs_teacher": pairs(teacher, base),
            "skip_empty_vs_teacher": pairs(teacher, skip),
            "skip_empty_vs_original_student": pairs(base, skip)}


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan = freeze(args.domain, args.output, args.rounds, device, args.requests)
    requests = plan["requests"]
    inputs = [torch.tensor([row["prompt"]], device=device) for row in requests]
    teacher = load_checkpoint(TEACHER, device)
    student = load_checkpoint(STUDENT, device)
    counts = {name: sum(p.numel() for p in model.parameters()) for name, model in
              (("teacher", teacher), ("student", student))}
    if counts != {"teacher": 7_298_011_136, "student": 6_925_971_456}:
        raise ValueError(counts)
    teacher_dec = StaticDecoder(teacher, BATCH, plan["capacity"], packed=False)
    student_dec = HeadMajorDecoder(student, BATCH, plan["capacity"])
    services = {name: SlotService(dec, layer) for name, dec, layer in
                (("teacher", teacher_dec, FlashPrefillLayer), ("student", student_dec, _DirectPrefillLayer))}
    student_original = (student_dec.graph, student_dec.output)
    student_dec.skip_empty = True
    student_dec.position.zero_()
    student_dec._capture()
    student_skip = (student_dec.graph, student_dec.output)
    teacher_cap = (teacher_dec.graph, teacher_dec.output)
    captures = dict(zip(ARMS, (teacher_cap, teacher_cap, student_original, student_skip), strict=True))
    torch.cuda.synchronize(device)
    print("Resident", counts, "batch", BATCH, "capacity", plan["capacity"], flush=True)

    def measure(arm, audit=False):
        service = services[arm.split("_")[0]]
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        with olmo_layer_rope(service.model):
            result, proof = stream(service, requests, inputs, captures[arm], audit=audit)
        result.update(cache_bytes=service.decoder.cache_bytes(), pool_baseline_bytes=baseline,
                      request_peak_extra_bytes=torch.cuda.max_memory_allocated(device) - baseline)
        return result, proof

    warmup = measure("teacher_a")[0]
    original, expected = measure("student_original", True)
    candidate, actual = measure("student_skip_empty", True)
    if original["output_ids"] != candidate["output_ids"] or len(expected) != len(actual):
        raise ValueError("Skipping empty capacity changed actual token or finished-row delivery")
    same = 0
    for (a_name, a), (b_name, b) in zip(expected, actual, strict=True):
        if a_name != b_name or not bitwise(a, b):
            raise ValueError(f"Skipping empty capacity changed a BF16 logit at {a_name}")
        same += a.numel()
    save(args.output / "parity.json", {"same_bf16_logits": same, "same_delivered_ids": candidate["delivered"],
                                        "original": original, "candidate": candidate, "teacher": warmup})
    print("Bitwise same-student delivery", same, candidate["delivered"], flush=True)
    del expected, actual
    rows = []
    for order in plan["timing_orders"]:
        trial = {}
        for arm in order:
            trial[arm], _ = measure(arm)
            reference = warmup if arm.startswith("teacher") else original
            if trial[arm]["output_ids"] != reference["output_ids"]:
                raise ValueError(f"Timing changed greedy delivery for {arm}")
        rows.append({"order": order, "arms": trial})
        save(args.output / "rounds.json", rows)
        print(len(rows), {arm: round(row["total_ms"], 1) for arm, row in trial.items()}, flush=True)
    save(args.output / "result.json", summary(rows, SEED))
    teacher_nll, student_nll = quality(teacher, requests, device), quality(student, requests, device)
    target = sum(len(row["continuation"]) for row in requests)
    ratios = (np.array(student_nll) - np.array(teacher_nll)) / TARGET
    rng = np.random.default_rng(SEED)
    sampled = ratios[rng.integers(len(ratios), size=(10000, len(ratios)))]
    score = {"teacher_ppl": float(np.exp(sum(teacher_nll) / target)),
             "student_ppl": float(np.exp(sum(student_nll) / target)),
             "student_vs_teacher_pct": float(100 * np.expm1(ratios.mean())),
             "document_cluster_ci95_pct": np.quantile(100 * np.expm1(sampled.mean(axis=1)), [0.025, 0.975]).tolist(),
             "targets": target, "documents": [r["id"] for r in requests],
             "per_doc_teacher_nll": teacher_nll, "per_doc_student_nll": student_nll}
    save(args.output / "continuation_ppl.json", score)
    save(args.output / "outcome.json", {"matched_bf16_delivery": True, "parameters": counts,
         "pins": {name: sha256(args.output / name) for name in ("protocol.json", "parity.json", "rounds.json",
                                                               "result.json", "continuation_ppl.json")}})
    print("Teacher-forced native continuation PPL", score["student_vs_teacher_pct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(DATA), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--requests", type=int, default=16)
    run(parser.parse_args())

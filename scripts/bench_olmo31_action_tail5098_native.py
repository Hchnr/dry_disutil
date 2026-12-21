"""Compare four frozen Math3.1 margin artifacts using the same native B1 request path."""

import argparse
import fcntl
import gc
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import bench_olmo31_math_forward_exact_qk as replay
from scripts import bench_olmo_bpe_native as hardware
from scripts import score_olmo31_tail5098_action_utility as action
from scripts.ifeval_run import sha, verify, write_json

ROLE = action.ROLE
ARTIFACT = action.PHYSICAL
MARGIN = action.baseline.archive
REPORT = action.EXCHANGE / "native_deployment"
LOCK, RAW, RESULT = (REPORT / f"{name}.json" for name in ("protocol", "raw_timing", "summary"))
DATA = {
    "pg19": Path("data/pg19_long/wiki_pg19_test.jsonl"),
    "c4": Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl"),
}
LENGTHS = {"short": 256, "long": 1152}
ROLES = ("dense", "compact_1612", "pristine_5098", "action_5098")
SHAPE = {"batch": 1, "physical_batch": 1, "prompt_bucket": 64, "max_prompt": 1152, "context": 1216}
MODES = ("fixed", "greedy")
STEPS, ROUNDS, SEED = 16, 8, 20261222
STOPS = (100257, 100265)
READ = action.READ


def freeze():
    verify(action.RECEIPT, action.RECEIPT_SHA)
    chosen = READ(action.RECEIPT)
    verify(action.EXCHANGE / "protocol.json", chosen["protocol_sha256"])
    verify(ARTIFACT.RECEIPT, action.baseline.PHYSICAL_RECEIPT)
    pristine = READ(ARTIFACT.RECEIPT)
    verify(ARTIFACT.LOCK, pristine["protocol_sha256"])
    margin = MARGIN.model_sources()
    small = READ(margin.CHECKPOINTS)
    verify(margin.LOCK, small["protocol_sha256"])
    verify(margin.CONSTRUCTION, small["construction_sha256"])
    verify(margin.SOURCE, margin.PINS[margin.SOURCE])
    full = READ(margin.SOURCE)
    verify(margin.LOCK, full["protocol_sha256"])
    specs = {
        "dense": full["models"][MARGIN.DENSE_ROLE],
        "compact_1612": small["models"][MARGIN.ROLE],
        "pristine_5098": pristine["models"][ARTIFACT.MARGIN],
        "action_5098": chosen["models"][ROLE],
    }
    if not chosen["complete_output_head_unchanged"] or specs["action_5098"]["shards"] != {
        ARTIFACT.MODEL: action.SHARD_SHA
    }:
        raise ValueError("Expected the designated action artifact with the frozen dense head")
    models = {role: ARTIFACT.native.model_record(spec) for role, spec in specs.items()}
    marker = models["action_5098"]["metadata"]["tokenizer.json"]
    if tuple(models[r]["parameters"] for r in ROLES) != (
        7_298_011_136,
        7_180_337_152,
        action.COUNT,
        action.COUNT,
    ) or any(v["metadata"]["tokenizer.json"] != marker for v in models.values()):
        raise ValueError("Incorrect physical parameter inventory or tokenizer")
    tok = Tokenizer.from_file(str(Path(models["action_5098"]["path"]) / "tokenizer.json"))
    cases = {}
    for domain, path in DATA.items():
        rows = sorted(
            read_jsonl(path),
            key=lambda item: hashlib.sha256(
                (f"olmo31-action-deployment-v1/{domain}/" + item["id"]).encode()
            ).digest(),
        )
        used = set()
        for band, length in LENGTHS.items():
            for row in rows:
                if row["id"] in used:
                    continue
                offset = 301 if band == "short" else 719
                ids = tok.encode(row["text"][offset : offset + 24000], add_special_tokens=False).ids
                if len(ids) < length + STEPS:
                    continue
                prompt, continuation = ids[:length], ids[length : length + STEPS]
                if any(t in STOPS for t in continuation):
                    continue
                used.add(row["id"])
                cases[f"{domain}_{band}"] = {
                    "id": row["id"],
                    "domain": domain,
                    "character_offset": offset,
                    "prompt": prompt,
                    "fixed_continuation": continuation,
                }
                break
            else:
                raise ValueError(f"Missing natural-text window for {domain}/{band}")
    pins = (
        Path(__file__),
        Path(replay.__file__),
        Path(hardware.__file__),
        action.RECEIPT,
        ARTIFACT.RECEIPT,
        ARTIFACT.LOCK,
        margin.CHECKPOINTS,
        margin.SOURCE,
        *DATA.values(),
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_fixed_shape_decode.py"),
        Path("src/drydistill/width_search.py"),
        Path("src/drydistill/query_compact.py"),
    )
    plan = {
        "pins": {str(p): sha(p) for p in pins},
        "models": models,
        "cases": cases,
        "execution": SHAPE,
        "timing_modes": MODES,
        "generation_steps": STEPS,
        "stops": STOPS,
        "rounds": ROUNDS,
        "paired_seed": SEED,
        "device": 7,
        "head_sha256_all_roles": action.HEAD_SHA,
        "scope": (
            "Same-device warm pretokenized single requests, same FlashAttention and CUDA graph geometry. "
            "Time prefill, host first token and every streamed generated token. Fixed mode teacher-forces "
            "the original natural next tokens on later calls; free mode respects EOS and step cap. "
            "Stock SDPA and bit-exact same-model eager replay are validation only. Cold loading, "
            "tokenization, graph capture and verification are outside timing. Resident models are "
            "counterbalanced; separate solo action and dense memory observations exclude other arms."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        saved = READ(LOCK)
        # JSON lists are used for immutable request metadata.
        if saved != plan | {"timing_modes": list(MODES), "stops": list(STOPS)}:
            raise ValueError("The frozen deployment protocol changed")
    else:
        write_json(LOCK, plan)
    return plan


def verified_receipts(plan):
    for role, model in plan["models"].items():
        root = Path(model["path"])
        for name, digest in (model["metadata"] | model["shards"]).items():
            verify(root / name, digest)
        index = root / "model.safetensors.index.json"
        name = READ(index)["weight_map"][ARTIFACT.HEAD] if index.exists() else ARTIFACT.MODEL
        with safe_open(root / name, framework="pt", device="cpu") as reader:
            value = reader.get_tensor(ARTIFACT.HEAD)
            if (
                value.dtype != torch.bfloat16
                or tuple(value.shape) != (100278, 4096)
                or (ARTIFACT.head_sha(value) != plan["head_sha256_all_roles"])
            ):
                raise ValueError(f"Unexpected physical BF16 output head for {role}")
        print("Verified checkpoint and full output head", role, flush=True)


def load(plan, role, device):
    spec = plan["models"][role]
    torch.cuda.synchronize(device)
    alloc = torch.cuda.memory_allocated(device)
    net = replay.build.prior.compression_nll.load_checkpoint(Path(spec["path"]), device)
    torch.cuda.synchronize(device)
    if sum(p.numel() for p in net.parameters()) != spec["parameters"] or net.dtype != torch.bfloat16:
        raise ValueError(f"Wrong loaded checkpoint type or parameter count for {role}")
    weights = torch.cuda.memory_allocated(device) - alloc
    with decoder_layer_rope():
        decoder = FixedShapeDecoder(net, **plan["execution"])
    torch.cuda.synchronize(device)
    decoder.graph = replay.ReplayCounter(decoder.graph)
    return decoder, {
        "before_model_allocated_bytes": alloc,
        "model_allocation_delta_bytes": weights,
        "parameter_bf16_bytes": 2 * spec["parameters"],
        "model_and_decoder_allocation_delta_bytes": torch.cuda.memory_allocated(device) - alloc,
        "live_kv_bytes": sum(x.numel() * x.element_size() for x in decoder.cache),
        "prefill_staging_kv_bytes": sum(x.numel() * x.element_size() for x in decoder.prefill_cache),
    }


def trace(decoder, case, mode, *, direct=False):
    prefix, forced = case["prompt"], case["fixed_continuation"]
    first = decoder.prefill([prefix], [0])
    ordered = [first.clone()]
    outputs = [first.argmax(-1).item()]
    for i in range(STEPS - 1):
        if mode == "greedy" and outputs[-1] in STOPS:
            break
        token = forced[i] if mode == "fixed" else outputs[-1]
        position = len(prefix) + i
        if direct:
            ids = torch.tensor([[token]], device=decoder.device)
            starts = torch.tensor([position], dtype=torch.int32, device=decoder.device)
            scores = decoder.forward(ids, decoder.slots[:1], starts)
            outputs.append(scores.argmax(-1).item())
        else:
            outputs.append(decoder.step([token], [position])[0])
            scores = decoder.decode_logits[:1]
        ordered.append(scores.clone())
    return outputs, torch.cat(ordered)


def check(decoder, case):
    stock = decoder.verify(case["prompt"])
    evidence = {"stock_sdpa": stock, "same_weight_graph_vs_direct_flash": {}}
    for mode in MODES:
        graph_ids, graph_scores = trace(decoder, case, mode)
        direct_ids, direct_scores = trace(decoder, case, mode, direct=True)
        if (
            graph_ids != direct_ids
            or not torch.equal(graph_scores.view(torch.int16), direct_scores.view(torch.int16))
            or not torch.isfinite(graph_scores).all()
        ):
            raise ValueError("Same-weight direct Flash and CUDA graph path diverged")
        evidence["same_weight_graph_vs_direct_flash"][mode] = {
            "bitwise_bf16": True,
            "steps": len(graph_ids),
            "ids": graph_ids,
            "logits_sha256": hashlib.sha256(graph_scores.cpu().view(torch.uint8).numpy()).hexdigest(),
        }
    return evidence


def timed(decoder, case, mode):
    prefix, forced = case["prompt"], case["fixed_continuation"]
    device = decoder.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    replays = decoder.graph.replays
    t0 = perf_counter()
    output = decoder.prefill([prefix], [0]).argmax(-1).tolist()
    first = perf_counter()
    for i in range(STEPS - 1):
        if mode == "greedy" and output[-1] in STOPS:
            break
        token = forced[i] if mode == "fixed" else output[-1]
        output.extend(decoder.step([token], [len(prefix) + i]))
    done = perf_counter()
    torch.cuda.synchronize(device)
    if decoder.graph.replays - replays != len(output) - 1:
        raise ValueError("Decode did not always execute its captured CUDA graph")
    eos = mode == "greedy" and output[-1] in STOPS
    tpot = 1000 * (done - first) / (len(output) - 1) if len(output) > 1 else None
    wall = (done - t0) * 1000
    peak = torch.cuda.max_memory_allocated(device)
    return {
        "ttft_ms": (first - t0) * 1000,
        "tpot_ms": tpot,
        "request_ms": wall,
        "request_tokens_per_second": 1000 * (len(output) - int(eos)) / wall,
        "decode_tokens_per_second": 1000 / tpot if tpot else None,
        "tokens": len(output),
        "finished": "eos" if eos else "cap",
        "ids": output,
        "before_allocated_bytes": before,
        "peak_allocated_bytes": peak,
        "request_incremental_peak_bytes": peak - before,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def summarize(plan, result):
    cases = {}
    fields = (
        "ttft_ms",
        "tpot_ms",
        "request_ms",
        "request_tokens_per_second",
        "decode_tokens_per_second",
        "request_incremental_peak_bytes",
    )
    rng = np.random.default_rng(SEED)
    picks = rng.integers(ROUNDS, size=(10000, ROUNDS))
    for mode, conditions in result["paired"].items():
        cases[mode] = {}
        for name, runs in conditions.items():
            out = {role: {} for role in ROLES}
            for role in ROLES:
                for metric in fields:
                    values = [round_rows[role][metric] for round_rows in runs]
                    out[role][metric] = float(median(values)) if all(v is not None for v in values) else None
                out[role]["generated_tokens"] = runs[0][role]["tokens"]
                out[role]["finish"] = runs[0][role]["finished"]
            effects = {}
            for ref in ROLES[:-1]:
                compared = {}
                for metric in fields[:-1]:
                    a, b = ([row[role][metric] for row in runs] for role in (ref, "action_5098"))
                    if any(v is None for v in a + b):
                        continue
                    before, after = map(np.asarray, (a, b))
                    delta = (np.median(after[picks], axis=1) / np.median(before[picks], axis=1) - 1) * 100
                    compared[metric] = {
                        "action_relative_pct": float(100 * (median(b) / median(a) - 1)),
                        "ci95_pp": np.quantile(delta, (0.025, 0.975)).tolist(),
                    }
                effects[ref] = compared
            cases[mode][name] = {"medians": out, "action_relative": effects}
    isolated = {}
    for role, records in result["solo"].items():
        isolated[role] = {
            "model_plus_decoder_bytes": result["memory"][role]["model_and_decoder_allocation_delta_bytes"],
            "case_peaks": {
                key: {
                    k: trial[k]
                    for k in ("before_allocated_bytes", "peak_allocated_bytes", "peak_reserved_bytes")
                }
                for key, trial in records.items()
            },
        }
    return {
        "protocol_sha256": sha(LOCK),
        "raw_sha256": sha(RAW),
        "shape": SHAPE,
        "rounds": ROUNDS,
        "isolated_allocations": isolated,
        "memory_roles": result["memory"],
        "cases": cases,
        "limit": "Paired repeated same-device warm latency, not an independent deployment population. "
        "A single logical and physical request; no prefill graph or cross-model output equivalence claim.",
    }


@torch.inference_mode()
def run(plan):
    device = torch.device("cuda:7")
    lease = ARTIFACT.native.native.official.linear.WORK.parent / "cuda7.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.mem_get_info(device)[0] < 68 * 2**30:
            raise ValueError("Four native decoders require a nearly empty 80 GiB H100")
        verified_receipts(plan)
        result = {
            "protocol_sha256": sha(LOCK),
            "gpu_initial": hardware.gpu_snapshot(device),
            "torch_version": torch.__version__,
            "memory": {},
            "validation": {},
            "paired": {m: {name: [] for name in plan["cases"]} for m in MODES},
            "solo": {},
        }
        decoders = {}
        for role in ROLES:
            decoders[role], result["memory"][role] = load(plan, role, device)
            result["validation"][role] = {
                key: check(decoders[role], case) for key, case in plan["cases"].items()
            }
            print("Native direct parity OK", role, flush=True)
            if role == "dense":
                result["solo"][role] = {
                    key: timed(decoders[role], case, "fixed") for key, case in plan["cases"].items()
                }
        for mode in MODES:
            for i in range(ROUNDS):
                cases = tuple(plan["cases"])
                order = ROLES[i % len(ROLES) :] + ROLES[: i % len(ROLES)]
                keys = cases[i % len(cases) :] + cases[: i % len(cases)]
                for name in keys:
                    row = {}
                    for role in order:
                        got = timed(decoders[role], plan["cases"][name], mode)
                        if (
                            got["ids"]
                            != result["validation"][role][name]["same_weight_graph_vs_direct_flash"][mode][
                                "ids"
                            ]
                        ):
                            raise ValueError("Timed output differs from verified direct native inference")
                        row[role] = got
                    result["paired"][mode][name].append(row)
                print("Native cycle", mode, i + 1, flush=True)
                write_json(RAW, result)
        for role in ROLES[:-1]:
            del decoders[role]
        gc.collect()
        torch.cuda.empty_cache()
        result["solo"]["action_5098"] = {
            key: timed(decoders["action_5098"], case, "fixed") for key, case in plan["cases"].items()
        }
        result["gpu_final"] = hardware.gpu_snapshot(device)
    write_json(RAW, result)
    write_json(RESULT, summarize(plan, result))
    print(RESULT, sha(RESULT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    args = cli.parse_args()
    torch.set_num_threads(4)
    frozen = freeze()
    print(LOCK, sha(LOCK), flush=True)
    if args.stage == "run":
        run(frozen)

"""Compare the parent-residual, Euclidean and dense OLMo weights with matched graphs."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from hashlib import sha256 as order_hash
from itertools import permutations
from pathlib import Path
from statistics import median

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_dynamic_rollout import PG, check
from bench_olmo_vocab_tail_fused_decode import touch_graph
from bench_olmo_vocab_tail_qk_transfer import METRICS, relative
from bench_olmo_vocab_tail_sides import qualify
from bench_qwen15b_compiled_subspace import measure, row_storage
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_parent import EXTRA, OLD, TARGET, WORD
from eval_olmo_vocab_tail_parent import ROOT as PARENT
from eval_olmo_vocab_tail_sides import read, seal, verify
from tokenizers import Tokenizer

from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_parent import load_parent_vocab
from drydistill.olmo_vocab_parent_runtime import SingleTokenParentResidualInput
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput

OUT = PARENT / "matched_graph"
LOCK, RESULT = OUT / "protocol.json", OUT / "result.json"
SOURCE = PARENT.with_name("olmo3_vocab_tail_fused_decode") / "protocol.json"
MASK = PARENT.with_name("olmo3_vocab_tail_mask_exact_rollout") / "protocol.json"
PARENT_PROOF = PARENT / "parent.json"
ARMS = ("teacher", "euclidean", "parent")
ROUNDS = tuple(permutations(ARMS)) * 2
STEPS = 31


def cases(plan, old_runs):
    tail = set(plan["selected_ids"])
    tokenizer = Tokenizer.from_file(str(OLD / "tokenizer.json"))
    seen = {
        tuple(row["ids"][:128])
        for run in old_runs
        for case in run["cases"].values()
        for row in (case["measured"], case["seed"])
    }
    collected = {}
    for label, length, candidates in (
        ("c4", 128, plan["fresh"]["records"]),
        ("pg19", 384, read_jsonl(PG)),
    ):
        order = sorted(
            candidates, key=lambda row: order_hash(f"drydistill/parent-graph-1/{label}/{row['id']}".encode()).digest()
        )
        pair = []
        for row in order:
            ids = row.get("ids")
            if ids is None:
                ids = tokenizer.encode(row["text"][:20000], add_special_tokens=False).ids
            ids = ids[: length + STEPS]
            if len(ids) != length + STEPS or tuple(ids[:128]) in seen:
                continue
            hits = [i for i in range(length, len(ids)) if ids[i] in tail]
            if not pair and not hits:
                continue
            seen.add(tuple(ids[:128]))
            pair.append({"id": row["id"], "ids": ids, "tail_suffix_positions": hits})
            if len(pair) == 2:
                break
        if len(pair) != 2:
            raise ValueError(f"Could not find distinct measured/seed requests for {label}")
        collected[label] = {"length": length, "measured": pair[0], "seed": pair[1]}
    return collected


def freeze():
    main = read(SOURCE)
    base_plan = read(PARENT / "plan.json")
    receipt = read(PARENT_PROOF)
    verify(PARENT / "plan.json", receipt["plan_sha256"])
    models = {
        "teacher": main["teacher"],
        "euclidean": main["student"],
        "parent": {
            "path": str(TARGET),
            "params": receipt["parameters"],
            "sha256": {
                WORD: receipt["main_sha256"],
                EXTRA: receipt["aux_sha256"],
                "mapping.json": receipt["mapping_sha256"],
                "tokenizer.json": main["student"]["sha256"]["tokenizer.json"],
            },
        },
    }
    pins = (
        SOURCE, MASK, PARENT_PROOF, PARENT / "plan.json", PG, Path(__file__),
        Path("src/drydistill/olmo_vocab_parent_runtime.py"),
        Path("src/drydistill/olmo_vocab_parent.py"),
        Path("src/drydistill/olmo3_fused_dynamic_rollout.py"),
        Path("src/drydistill/olmo3_dynamic_rollout.py"),
        Path("scripts/bench_olmo_vocab_tail_dynamic_rollout.py"),
        Path("scripts/bench_qwen15b_compiled_subspace.py"),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "files": {str(p): sha256(p) for p in pins}, "weights": models,
        "cases": cases(base_plan, (main, read(MASK))), "orders": [list(x) for x in ROUNDS],
        "bootstrap": main["bootstrap"], "steps": STEPS, "warmup": 2,
        "precision": "Native-to-graph per weight for forced/free trajectories, full BF16 logits, IDs and valid KV. "
                     "The actual measured forced suffix must exercise the parent branch.",
        "timing": "Dense and both compact weights use the exact native-mask entire decode graph. The old and parent "
                  "weights both use the paired short-rank Q/K replay. Same device, batch 1, alternating arm order.",
    })


def summarize(rows, bootstrap):
    pairs = (("parent", "euclidean"), ("parent", "teacher"), ("euclidean", "teacher"))
    return {
        "medians": {a: {k: median(r[a][k] for r in rows) for k in METRICS} for a in ARMS},
        "contrasts": {
            f"{a}_vs_{b}": {k: relative(rows, a, b, k, bootstrap) for k in METRICS} for a, b in pairs
        },
    }


@torch.inference_mode()
def run(device):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    plan = read(LOCK)
    for name, checksum in plan["files"].items():
        verify(Path(name), checksum)
    for data in plan["weights"].values():
        for name, checksum in data["sha256"].items():
            verify(Path(data["path"]) / name, checksum)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 43 * 2**30:
        raise RuntimeError("Need 43 GiB free for three resident weights and their graph pools")
    models = {
        role: loader(Path(plan["weights"][role]["path"]), device)
        for role, loader in zip(ARMS, (load_checkpoint, load_vocab_tail, load_parent_vocab), strict=True)
    }
    if any(
        m.dtype != torch.bfloat16 or sum(x.numel() for x in m.parameters()) != plan["weights"][role]["params"]
        for role, m in models.items()
    ):
        raise ValueError("Inconsistent parameter count or dtype")
    initial = {role: model.get_input_embeddings() for role, model in models.items() if role != "teacher"}
    wrappers = {
        role: wrap(initial[role])
        for role, wrap in (("euclidean", SingleTokenSubspaceInput), ("parent", SingleTokenParentResidualInput))
    }
    scopes = {role: CompactProjectionRuntime(models[role]).active for role in wrappers}
    scopes["teacher"] = nullcontext
    paired = {role: CompactOlmo3ShortRankPairs(models[role]) for role in wrappers}
    result = {
        "protocol_sha256": sha256(LOCK), "gpu_start": gpu_snapshot(device), "cases": {},
        "bytes": {role: row_storage(m) for role, m in models.items()},
    }
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model))
        for label, case in plan["cases"].items():
            length = case["length"]
            ids = torch.tensor(case["measured"]["ids"], device=device)
            prefix, suffix = ids[None, :length], ids[length:].reshape(-1, 1, 1)
            seed = torch.tensor(case["seed"]["ids"][:length], device=device)[None]
            trial = {"capture": {}, "proof": {}, "gpu_before": gpu_snapshot(device)}
            graphs = {}
            for role in ARMS:
                model = models[role]
                if role in wrappers:
                    model.set_input_embeddings(wrappers[role])
                capture = CapturedOlmo3DynamicDecode if role == "teacher" else CapturedOlmo3FusedDynamicDecode
                graphs[role], trial["capture"][role] = touch_graph(
                    capture, model, seed, len(suffix), paired.get(role)
                )
                if role in wrappers:
                    model.set_input_embeddings(initial[role])
                trial["proof"][role] = check(model, scopes[role], graphs[role], prefix, suffix)
            trial["qualified"] = all(qualify(v) for outcome in trial["proof"].values() for v in outcome.values())
            result["cases"][label] = trial
            save(RESULT, result)
            print("bitwise", label, trial["qualified"], flush=True)
            if not trial["qualified"]:
                raise ValueError("Large-vocabulary or valid-KV parity failed")
            times = []
            for i, order in enumerate((ROUNDS[-1], ROUNDS[-2], *ROUNDS)):
                row = {"order": list(order)}
                for role in order:
                    with scopes[role]():
                        row[role] = measure(models[role], prefix, suffix, graphs[role], device)
                if i >= plan["warmup"]:
                    times.append(row)
            trial["rounds"] = times
            trial["timing"] = summarize(times, plan["bootstrap"])
            trial["gpu_after"] = gpu_snapshot(device)
            save(RESULT, result)
            print("latency", label, {r: v["wall_ms"] for r, v in trial["timing"]["medians"].items()}, flush=True)
            del graphs
            gc.collect()
            torch.cuda.empty_cache()
    result["gpu_final"] = gpu_snapshot(device)
    save(RESULT, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(torch.device(args.device))

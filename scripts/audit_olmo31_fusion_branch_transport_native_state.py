"""Replay frozen fit scheduling and read the original CUDA-graph head tensors."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_fusion_branch_transport as prior_fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "native_state_audit"
WORK = trial.WORK / "native_state_audit"
LOCK = REPORT / "protocol.json"
SPLITS = ("seed", "fit")
read = trial.previous.read


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in p["files"].items():
            verify(Path(path), digest)
        return p
    base = trial.checked()
    if base["design"]["fit_splits"] != list(SPLITS):
        raise ValueError("Expected the two original fitting splits")
    targets = {}
    files = [
        Path(__file__),
        Path(trial.__file__),
        Path(prior_fit.__file__),
        prior_fit.FIT_LOCK,
        trial.LOCK,
        Path(trial.previous.__file__),
        Path("scripts/math_rollout_transfer.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
    ]
    for split in SPLITS:
        split_receipt = trial.split_plan(split)
        archive = trial.REPORT / f"{split}_forks.json"
        evidence = read(archive)
        verify(trial.LOCK, evidence["protocol_sha256"])
        verify(prior_fit.FIT_LOCK, evidence["fit_protocol_sha256"])
        verify(trial.split_lock(split), evidence["split_sha256"])
        feature_path = trial.WORK / f"{split}_features.pt"
        verify(feature_path, evidence["features_sha256"])
        for role, digest in evidence["model_log_sha256"].items():
            verify(trial.log_path(split, role), digest)
        a, b = (trial.results(base, split, role) for role in ("fusion", "code"))
        selected = []
        for row in evidence["rows"]:
            if not row["rescued"]:
                continue
            name, first = row["id"], row["first_token"] - 1
            own, other = a[name]["tokens"], b[name]["tokens"]
            if (
                first <= 0
                or own[:first] != other[:first]
                or own[first] == other[first]
                or not row["fusion_replays_original_tokens"]
            ):
                raise ValueError(f"Not an exact previously rescued incremental fork: {name}")
            selected.append(
                {
                    "id": name,
                    "zero_based_emitted_position": first,
                    "archived_fusion_token": own[first],
                    "archived_code_token": other[first],
                }
            )
        targets[split] = selected
        files.extend(
            (
                trial.split_lock(split),
                Path(split_receipt["source"]),
                archive,
                feature_path,
                *(trial.log_path(split, role) for role in ("fusion", "code")),
            )
        )
    if {k: len(v) for k, v in targets.items()} != {"seed": 2, "fit": 1}:
        raise ValueError("Expected the previously observed three rescued fitting cases")
    p = {
        "files": {str(f): sha(f) for f in sorted(set(files))},
        "targets": targets,
        "scope": "No model edit, no development or blind outputs. Use exactly the original frozen full-size fusion, "
        "unaltered B12 CUDA graph Decoder.generate, same ordered cases, split, context, budget and stops. "
        "Retain graph lm_head input and logits tensor references without adding captured kernels. "
        "At an original rescued target step record BF16 graph state and complete emitted logits, "
        "check same-shape fresh BF16 head and singleton head, then replay the common prefix by singleton prefill "
        "for a diagnostic only. No reconstruction can replace the original graph state.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("fixed native state audit", sha(LOCK), targets, flush=True)
    return p


def state_stats(logits, expected, alternative):
    fp = logits.float()
    return {
        "top_token": int(fp.argmax()),
        "fusion_token_logit": float(fp[expected]),
        "code_token_logit": float(fp[alternative]),
        "fusion_minus_code": float(fp[expected] - fp[alternative]),
        "code_rank": 1 + int((fp > fp[alternative]).sum()),
        "top8": fp.topk(8).indices.tolist(),
    }


def graph_decoder(model, plan):
    saved = {}

    def before(_module, args):
        saved["input"] = args[0]

    def after(_module, _args, output):
        saved["logits"] = output

    handles = (model.lm_head.register_forward_pre_hook(before), model.lm_head.register_forward_hook(after))
    try:
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
    finally:
        for h in handles:
            h.remove()
    if (
        decoder.graph is None
        or saved["input"].shape[0] != plan["batch"]
        or saved["logits"].shape[0] != plan["batch"]
    ):
        raise ValueError("Expected exact original batch CUDA graph tensors")
    if saved["input"].dtype != torch.bfloat16 or saved["logits"].dtype != torch.bfloat16:
        raise ValueError("Unexpected graph feature precision")
    return decoder, saved


def run_tape(decoder, graph, cases, plan, targets, tokenizer, head):
    reference = {row["id"]: row for row in targets}
    prompt_keys = {tuple(ids): case["id"] for case, ids, _ in cases}
    prompt_lengths = {case["id"]: len(ids) for case, ids, _ in cases}
    if len(prompt_keys) != len(cases):
        raise ValueError("Duplicate original prompt after tokenization")
    active, saved, records = {}, {}, []
    step_calls = 0
    prefill_calls = 0
    do_prefill, do_step = decoder.prefill, decoder.step

    def prefill(seq, slots):
        nonlocal prefill_calls
        prefill_calls += 1
        for i, ids in zip(slots, seq, strict=True):
            active[i] = prompt_keys[tuple(ids)]
        return do_prefill(seq, slots)

    def step(tokens, lengths):
        nonlocal step_calls
        out = do_step(tokens, lengths)
        step_calls += 1
        for slot, name in active.items():
            if name not in reference or name in saved:
                continue
            wanted = reference[name]["zero_based_emitted_position"]
            if lengths[slot] != prompt_lengths[name] + wanted - 1:
                continue
            current = graph["logits"][slot]
            hidden = graph["input"][slot]
            if int(current.argmax()) != out[slot]:
                raise ValueError("Captured graph logits do not generate the observed native token")
            rebatch = head(graph["input"])[slot]
            singleton = head(hidden[None])[0]
            saved[name] = {
                "native_hidden": hidden.cpu().clone().contiguous(),
                "native_logits": current.cpu().clone().contiguous(),
                "runtime": {
                    "slot": slot,
                    "graph_step_one_based": step_calls,
                    "native_cache_length": lengths[slot],
                    "cache_input_token": tokens[slot],
                    "native_predicted_token": out[slot],
                    "rebatch_bf16_logit_exact_count": int((rebatch == current).sum()),
                    "rebatch_max_abs_logit_delta": float((rebatch.float() - current.float()).abs().max()),
                    "singleton_bf16_logit_exact_count": int((singleton == current).sum()),
                    "singleton_max_abs_logit_delta": float((singleton.float() - current.float()).abs().max()),
                    "singleton_same_hidden": state_stats(
                        singleton,
                        reference[name]["archived_fusion_token"],
                        reference[name]["archived_code_token"],
                    ),
                },
            }
        return out

    witness = trial.previous.WitnessTokenizer(tokenizer)
    with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
        for case, output, count, finish in decoder.generate(
            cases, plan["stops"], witness, lambda _c, _t: False
        ):
            ids = list(witness.ids)
            if len(ids) != count:
                raise ValueError("Recorded token count differs from ordinary native generation")
            records.append(
                {
                    "id": case["id"],
                    "tokens": ids,
                    "finish": finish,
                    "verdict": trial.previous.verdict(case, output),
                }
            )
            if len(records) % 16 == 0:
                print("native replay", len(records), len(cases), flush=True)
    return records, saved, {"graph_replays": step_calls, "native_prefill_calls": prefill_calls}


def singleton_prefill(decoder, model, tokenizer, case, tokens, original, alternative):
    captured = []
    h = model.lm_head.register_forward_pre_hook(lambda _m, vals: captured.append(vals[0]))
    try:
        ids = tokenizer.encode(case["prompt"], add_special_tokens=False).ids
        out = decoder.prefill([ids + tokens], [0])[0]
        if len(captured) != 1:
            raise ValueError("Missing singleton prefix witness")
        hidden = captured[0][0]
        return (
            hidden.cpu().clone().contiguous(),
            out.cpu().clone().contiguous(),
            state_stats(out, original, alternative),
        )
    finally:
        h.remove()


def trace_fingerprint(rows):
    lines = [[r["id"], r["tokens"], r["finish"], r["verdict"]] for r in sorted(rows, key=lambda r: r["id"])]
    return sha256(
        trial.previous.json.dumps(lines, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


@torch.inference_mode()
def run(split, device):
    audit = freeze()
    plan = trial.checked()
    out = REPORT / f"{split}.json"
    if out.exists():
        verify(LOCK, read(out)["audit_protocol_sha256"])
        verify(WORK / f"{split}_head_states.safetensors", read(out)["head_states_sha256"])
        return
    start = monotonic()
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    entries = trial.items(plan, split, tokenizer)
    original = trial.results(plan, split, "fusion")
    model = trial.model_for(plan, "fusion", device)
    with decoder_layer_rope():
        decoder, graph = graph_decoder(model, plan)
        rows, saved, counts = run_tape(
            decoder, graph, entries, plan, audit["targets"][split], tokenizer, model.lm_head
        )
        if Counter(r["id"] for r in rows) != Counter(original.keys()):
            raise ValueError("Original full-split native scheduling did not cover the exact registered rows")
        expected = list(original.values())
        fields = ("tokens", "finish", "verdict")
        differences = {
            field: [r["id"] for r in rows if r[field] != original[r["id"]][field]] for field in fields
        }
        order_match = [r["id"] for r in rows] == [r["id"] for r in expected]
        token_total = sum(len(r["tokens"]) for r in rows)
        metadata, tensors = [], {}
        cases = {r["id"]: r for r, _, _ in entries}
        for target in audit["targets"][split]:
            name = target["id"]
            if name not in saved:
                metadata.append(
                    target | {"captured": False, "native_trajectory_exact": name not in differences["tokens"]}
                )
                continue
            values = saved[name]
            e, a = target["archived_fusion_token"], target["archived_code_token"]
            index = target["zero_based_emitted_position"]
            true_trace = name not in differences["tokens"] and name not in differences["finish"]
            if true_trace and values["runtime"]["native_predicted_token"] != e:
                raise ValueError(f"Captured the wrong replay position for {name}")
            short_hidden, short_logits, short_stats = singleton_prefill(
                decoder, model, tokenizer, cases[name], original[name]["tokens"][:index], e, a
            )
            tensors[name + ".native_hidden"] = values["native_hidden"]
            tensors[name + ".native_logits"] = values["native_logits"]
            tensors[name + ".reprefill_hidden"] = short_hidden
            tensors[name + ".reprefill_logits"] = short_logits
            delta = short_hidden.float() - values["native_hidden"].float()
            metadata.append(
                target
                | values["runtime"]
                | {
                    "captured": True,
                    "native_trajectory_exact": true_trace,
                    "native": state_stats(values["native_logits"], e, a),
                    "singleton_prefix_prefill": short_stats,
                    "prefill_vs_native_hidden_relative_l2": float(
                        delta.norm() / values["native_hidden"].float().norm()
                    ),
                    "prefill_max_abs_logit_delta": float(
                        (short_logits.float() - values["native_logits"].float()).abs().max()
                    ),
                }
            )
    tape = WORK / f"{split}_head_states.safetensors"
    temp = tape.with_suffix(".pending")
    save_file(tensors, temp)
    temp.replace(tape)
    final = {
        "audit_protocol_sha256": sha(LOCK),
        "trial_protocol_sha256": sha(trial.LOCK),
        "original_tape_sha256": sha(trial.log_path(split, "fusion")),
        "head_states": str(tape),
        "head_states_sha256": sha(tape),
        "split": split,
        "device": device,
        "cases": len(rows),
        "original_order_exact": order_match,
        "original_normalized_trace_sha256": trace_fingerprint(expected),
        "replayed_normalized_trace_sha256": trace_fingerprint(rows),
        "mismatches": differences,
        "consumed_prompt_tokens": sum(len(ids) for _, ids, _ in entries),
        "emitted_tokens": token_total,
        "recorded": metadata,
        "elapsed_seconds_with_load": monotonic() - start,
        **counts,
    }
    write_json(out, final)
    print(
        "native audit",
        split,
        "full",
        len(rows),
        "mismatch",
        {k: len(v) for k, v in differences.items()},
        "targets",
        [(x["id"], x.get("native"), x.get("singleton_prefix_prefill")) for x in metadata],
        sha(out),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("freeze", *SPLITS))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.split == "freeze":
        freeze()
    elif args.device != "cuda:4":
        raise ValueError("This locked audit is only authorized on CUDA4")
    else:
        run(args.split, args.device)

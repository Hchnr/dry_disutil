"""Isolate a four-row prompt cache from the subsequent one-row decoder geometry."""

import argparse
from pathlib import Path

import torch
from transformers import DynamicCache, GenerationConfig

from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


REPORT = archive.REPORT / "prefill_cache_transfer"
WORK = archive.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "outcome.json"


def freeze(gpu):
    previous = prior.freeze()
    if LOCK.exists():
        data = prior.pinned(LOCK)
        if data["gpu"] != gpu:
            raise ValueError("The cache transfer comparison was pinned to a different device")
        return data, previous
    b1 = prior.pinned(archive.RESULT)
    targets = [row["id"] for row in b1["candidates"] if row["source"] == "screen_b4_to_b1"]
    if not targets:
        raise ValueError("No archived geometry divergence found")
    paths = (Path(__file__), archive.RESULT, prior.LOCK, native.VERIFIED, native.REPORT / f"{native.ROLE}.json")
    data = {"pins": {str(path): sha(path) for path in paths}, "gpu": gpu, "ids": targets,
            "scope": "Only the pre-existing B4-correct/B1-failed archive. Hold the first greedy B1 token and all later "
                     "B1 decoder calls fixed. Replace only the native prefill K/V with the matching logical prompt "
                     "suffix from its original padded four-row batch. Require a B1-to-B1 copied cache to reproduce the "
                     "actual unforced B1 continuation exactly. No public prompts, training, or weight edits."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, data)
    return data, previous


def generation(net, previous, cap, **extra):
    return GenerationConfig(max_new_tokens=cap, do_sample=False, pad_token_id=net.config.pad_token_id,
                            eos_token_id=sorted(previous["stops"]), use_cache=True, **extra)


def prefill(net, previous, prompts):
    pad = net.config.pad_token_id
    width = max(map(len, prompts))
    inputs = torch.tensor([[pad] * (width - len(ids)) + ids for ids in prompts], device=net.device)
    masks = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts], device=net.device)
    output = net.generate(input_ids=inputs, attention_mask=masks,
                          generation_config=generation(net, previous, 1, return_dict_in_generate=True, output_logits=True))
    if not torch.equal(output.sequences[:, :width], inputs) or output.past_key_values.get_seq_length() != width:
        raise ValueError("The stored native prefill KV is not aligned to the actual batch width")
    return output, width


def logical_suffix(cache, lane, length):
    per_layer = []
    for layer in cache.layers:
        k = layer.keys[lane:lane + 1, :, -length:, :].clone(memory_format=torch.contiguous_format)
        v = layer.values[lane:lane + 1, :, -length:, :].clone(memory_format=torch.contiguous_format)
        if k.shape[-2] != length or v.shape != k.shape or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("The native attention cache did not retain the complete logical prompt")
        per_layer.append((k, v))
    return per_layer


def continue_native_b1(net, tok, previous, case, initial, values):
    length = len(case["input_ids"])
    cache = DynamicCache(ddp_cache_data=values, config=net.config)
    if cache.get_seq_length() != length:
        raise ValueError("Reconstructed cache length breaks logical positions")
    prompt_with_first = case["input_ids"] + [initial]
    inputs = torch.tensor([prompt_with_first], device=net.device)
    if initial in previous["stops"]:
        return prior.OLD.score(case, tok, case["input_ids"], [initial], set(previous["stops"]))
    output = net.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), past_key_values=cache,
                          generation_config=generation(net, previous, previous["cap"] - 1))[0].tolist()
    if output[:len(prompt_with_first)] != prompt_with_first or len(output) > length + previous["cap"]:
        raise ValueError("The native seeded continuation departed from the exact prompt or cap")
    return prior.OLD.score(case, tok, case["input_ids"], output[length:], set(previous["stops"]))


@torch.inference_mode()
def audit(device):
    if RESULT.exists():
        return prior.pinned(RESULT)
    plan, previous = freeze(device.index)
    net, tok = prior.model(previous | {"models": archive.existing_models(previous)}, native.ROLE, device)
    source = {row["id"]: row for row in prior.pinned(archive.LOCK)["cases"]}
    lookup = {row["id"]: (batch["rows"], lane) for batch in previous["calibration"]
              for lane, row in enumerate(batch["rows"]) if row["kind"] != "filler"}
    rows, collected = [], []
    for id_ in plan["ids"]:
        case = source[id_]
        batch, lane = lookup[id_]
        if len(batch) != 4 or batch[lane]["input_ids"] != case["input_ids"]:
            raise ValueError("The historical comparison no longer represents a true B4 lane")
        native_b1 = prior.OLD.generate(net, tok, [case], previous | {"batch": 1})[0]
        length = len(case["input_ids"])
        with prior.OLD.olmo_layer_rope(net):
            one, width1 = prefill(net, previous, [case["input_ids"]])
            four, width4 = prefill(net, previous, [row["input_ids"] for row in batch])
            initial = int(one.sequences[0, width1])
            crossed_initial = int(four.sequences[lane, width4])
            own = logical_suffix(one.past_key_values, 0, length)
            crossed = logical_suffix(four.past_key_values, lane, length)
            kv_diff = {kind: sum(int((a[k].view(torch.int16) != b[k].view(torch.int16)).count_nonzero())
                                for a, b in zip(own, crossed, strict=True)) for k, kind in enumerate(("key", "value"))}
            kv_words = sum(layer[0].numel() for layer in own)
            seeded_own = continue_native_b1(net, tok, previous, case, initial, own)
            seeded_cross = continue_native_b1(net, tok, previous, case, initial, crossed)
        replay = seeded_own["tokens"] == native_b1["tokens"] and seeded_own["terminal"] == native_b1["terminal"]
        archived = batch[lane]["target"]
        emitted = seeded_cross["tokens"] + ([seeded_cross["terminal"]] if seeded_cross["terminal"] is not None else [])
        breakdown = {"id": id_, "prompt_tokens": length, "b4_prefill_width": width4,
                     "same_first_token": initial == crossed_initial, "b1_first": initial, "b4_first": crossed_initial,
                     "b1_to_b1_exact_control": replay, "native_b1_strict": native_b1["strict"],
                     "b4_cache_with_b1_decode_strict": seeded_cross["strict"],
                     "b4_cache_with_b1_decode_eos": seeded_cross["finish"] == "eos",
                     "b4_cache_with_b1_decode_matches_archived_b4": emitted == archived,
                     "prefix_equal_to_original_b4": prior.OLD.oracle.common_prefix(emitted, archived),
                     "prefix_equal_to_native_b1": prior.OLD.oracle.common_prefix(seeded_cross["tokens"], native_b1["tokens"]),
                     "cache_word_differences": kv_diff, "cache_words_per_kind": kv_words}
        rows.append(breakdown)
        collected.append({"id": id_, "native_b1": native_b1, "seeded_b1": seeded_own, "seeded_cross": seeded_cross,
                          "archive_b4": archived})
        print(breakdown, flush=True)
    raw = WORK / "tapes.json"
    write_json(raw, {"gpu": device.index, "tapes": collected})
    result = {"pins": {str(LOCK): sha(LOCK)}, "gpu": device.index, "rows": rows, "raw_sha256": sha(raw),
              "all_native_controls_exact": all(row["b1_to_b1_exact_control"] for row in rows)}
    write_json(RESULT, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    with prior.gpu_lease(args.gpu) as device:
        audit(device)

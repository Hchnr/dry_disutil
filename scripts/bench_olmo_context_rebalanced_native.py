"""Measure native generation with the rebalanced checkpoint and unchanged 5.012% trunk."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from bench_olmo_bpe_native import ARMS, audit_pair, gpu_snapshot, measure, prompts, summarize
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash

STUDY = Path("reports/query_compact/olmo3_bpe_visibility/context_rebalanced")
FRESH = STUDY / "fresh_opus"
OUTPUT = STUDY / "native_latency.json"
WARMUP = 1
REPEATS = 6


def text_inputs(fresh):
    yield from prompts()
    for locale in ("ar", "ja", "ru"):
        cohort = fresh["corpora"][locale]
        rows = list(read_jsonl(cohort["path"]))
        row = next((row for row in rows if len(row["text"].encode("utf-8")) >= 1024), None)
        if row is None:
            row = max(rows, key=lambda item: len(item["text"].encode("utf-8")))
        yield locale, row["id"], 1024, row["text"].encode("utf-8")[:1024].decode("utf-8", errors="ignore")


@torch.inference_mode()
def run(device_name, resume):
    registered = source_plan(STUDY / "plan.json")
    fresh = source_plan(FRESH / "plan.json")
    admission = json.loads((FRESH / "decision.json").read_text())
    if admission["plan_sha256"] != file_hash(FRESH / "plan.json") or not admission["fresh_joint_admitted"]:
        raise ValueError("Expected the rebalanced artifact certified on its fresh OPUS sample")
    folders = {"decoder": Path(registered["teacher"]), "joint": Path(registered["output"])}
    receipts, identical = audit_pair(folders, registered)
    if receipts["joint"]["parameters"] != registered["expected_student_parameters"]:
        raise ValueError("Wrong parameter budget")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    models, residence = {}, {}
    for arm, folder in folders.items():
        before = torch.cuda.memory_allocated(device)
        models[arm] = load_checkpoint(folder, device)
        torch.cuda.synchronize(device)
        residence[arm] = torch.cuda.memory_allocated(device) - before
        if sum(p.numel() for p in models[arm].parameters()) != receipts[arm]["parameters"]:
            raise ValueError(f"Parameter budget changed on load: {arm}")
    tokenizer = {
        "decoder": Tokenizer.from_file(str(folders["decoder"] / "tokenizer.json")),
        "joint": VisibleBPE.from_pretrained(folders["joint"]),
    }
    facts = {
        "provenance": {arm: {"model_sha256": receipts[arm]["model_sha256"], "parameters": receipts[arm]["parameters"]}
                       for arm in ARMS},
        "fresh_opus_protocol_sha256": file_hash(FRESH / "plan.json"),
        "original_native_benchmark_sha256": file_hash(Path(__file__).with_name("bench_olmo_bpe_native.py")),
        "script_sha256": file_hash(Path(__file__)),
        "identical_body_tensors": identical, "resident_allocated_bytes_per_load": residence,
        "bf16_parameter_payload_bytes": {arm: 2 * receipts[arm]["parameters"] for arm in ARMS},
        "limits": {"warmup_pairs": WARMUP, "measured_pairs": REPEATS, "dtype": "bfloat16",
                   "native_dynamic_cache": True, "greedy_decode_steps_after_first": 32, "batch": 1,
                   "order": "alternating AB/BA"},
        "gpu_initial": gpu_snapshot(device), "records": [],
    }
    if resume:
        earlier = json.loads(OUTPUT.read_text())
        for key in ("provenance", "fresh_opus_protocol_sha256", "original_native_benchmark_sha256", "limits"):
            if earlier[key] != facts[key]:
                raise ValueError(f"Cannot resume a different benchmark: {key}")
        facts["incomplete_run_sha256"] = file_hash(OUTPUT)
        facts["incomplete_run_script_sha256"] = earlier["script_sha256"]
        facts["initial_gpu_before_resume"] = earlier["gpu_initial"]
        facts["records"] = earlier["records"]
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model, enabled=True))
        for index, (locale, doc, byte_limit, text) in enumerate(text_inputs(fresh)):
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            if index < len(facts["records"]):
                saved = facts["records"][index]
                if (locale, doc, byte_limit, text_hash) != (
                    saved["locale"], saved["document"], saved["input_byte_limit"], saved["text_sha256"]
                ):
                    raise ValueError("Previously measured text changed before resume")
                continue
            token_ids = {arm: tok.encode(text, add_special_tokens=False).ids for arm, tok in tokenizer.items()}
            for arm, tok in tokenizer.items():
                if tok.decode(token_ids[arm], skip_special_tokens=False) != text:
                    raise ValueError(f"Original bytes changed for {arm}: {doc}")
            pairs = []
            for rep in range(WARMUP + REPEATS):
                order = ARMS if (index + rep) % 2 == 0 else ARMS[::-1]
                result = {arm: measure(models[arm], tokenizer[arm], text, token_ids[arm], device) for arm in order}
                if rep >= WARMUP:
                    pairs.append({"order": order, **result})
            summary = summarize(pairs)
            facts["records"].append({
                "locale": locale, "document": doc, "input_byte_limit": byte_limit,
                "actual_bytes": len(text.encode("utf-8")), "text_sha256": text_hash,
                "tokens": {arm: len(seq) for arm, seq in token_ids.items()}, "pairs": pairs,
                "gpu_after": gpu_snapshot(device), **summary,
            })
            save(OUTPUT, facts)
            print(locale, doc, byte_limit, summary["paired_joint_change_percent"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.device, args.resume)

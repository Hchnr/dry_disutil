"""Compare logits and timed prefills of a Query-compact checkpoint and its teacher."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median

import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import sha256


def read_tokens(data, tokenizer, length, device):
    task = "wiki_pg19_validation"
    payload = data / f"{task}.jsonl"
    manifest = json.loads((data / "manifest.json").read_text())[task]
    if sha256(payload) != manifest["sha256"]:
        raise ValueError("Changed evaluation documents")
    rows = [json.loads(line) for line in payload.read_text().splitlines()[:4]]
    ids = [tokenizer.encode(row["text"], add_special_tokens=False).ids[:length] for row in rows]
    if len(ids) != 4 or any(len(row) < length for row in ids):
        raise ValueError("Short evaluation document")
    return [row["id"] for row in rows], torch.tensor(ids, device=device)


def measure_prefill(model, tokens, repeats):
    model.model(tokens, use_cache=False)
    torch.cuda.synchronize()
    timings = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        model.model(tokens, use_cache=False)
        end.record()
        end.synchronize()
        timings.append(begin.elapsed_time(end))
    return timings


@torch.inference_mode()
def run(args):
    if not 1 <= args.length or not 2 <= args.repeats:
        raise ValueError("Need positive length and at least two timings per checkpoint")
    if sha256(args.teacher / "tokenizer.json") != sha256(args.student / "tokenizer.json"):
        raise ValueError("Different tokenizers")
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    torch.cuda.set_device(args.device)
    ids, tokens = read_tokens(args.data, tokenizer, args.length, args.device)
    teacher = load_checkpoint(args.teacher, args.device)
    references = [teacher(x, use_cache=False).logits.cpu() for x in tokens.split(1)]
    timings = {"teacher": measure_prefill(teacher, tokens, args.repeats)}
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    student = load_checkpoint(args.student, args.device)
    kl_values, agreement = [], []
    for x, reference in zip(tokens.split(1), references, strict=True):
        a = reference.to(device=args.device, dtype=torch.float32)
        b = student(x, use_cache=False).logits.float()
        log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
        kl = (log_a.exp() * (log_a - log_b)).sum(-1)
        kl_values.append(float(kl.mean()))
        agreement.append(float((a.argmax(-1) == b.argmax(-1)).float().mean()))
    timings["student"] = measure_prefill(student, tokens, args.repeats)
    result = {
        "documents": ids,
        "length": args.length,
        "teacher_to_student_kl_by_document": kl_values,
        "top1_agreement_by_document": agreement,
        "timing_order": "separate runs of teacher then student",
        "prefill_timings_ms": timings,
        "median_prefill_ms": {name: median(ms) for name, ms in timings.items()},
        "device": torch.cuda.get_device_name(args.device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["median_prefill_ms"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19"))
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=16)
    run(parser.parse_args())

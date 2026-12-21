"""Validate the split decoder with fresh PG-19 spans on the admitted rank-1515 student."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import audit_olmo32b_spectral_decode as audit
import bench_olmo32b_static_gather_decode as gather
import numpy as np
from olmo32b_rare_output_joint_complement import OUT, REPORT, anchors
from olmo32b_split_decoder_graph import SplitDecoderGraphs
from tokenizers import Tokenizer
import torch


ROLE = "sequential_gains"
CHECKPOINT = OUT / ROLE
QUALITY = REPORT / ROLE / "original_utility" / "quality_gate_decisions.json"
SOURCE = audit.experiment.base.SOURCE
OLD_RUNTIME = audit.PREVIOUS.parent / "split_decoder_graph" / "protocol.json"
REPORT_ROLE = ("teacher_a", "teacher_b", "student_a", "student_b", "student_split")
CYCLE = tuple(REPORT_ROLE[i:] + REPORT_ROLE[:i] for i in range(len(REPORT_ROLE)))
ORDERS = (*CYCLE, *(tuple(reversed(row)) for row in CYCLE))
BOOKS = ("10321", "10356")
CONTEXT = 3072
EARLIEST_OFFSET = 8192
MANIFESTS = (Path("data/pg19/manifest.json"), Path("data/pg19_long/manifest.json"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def novel_prefixes(book_root):
    known = [json.loads(p.read_text())["wiki_pg19_test"] for p in MANIFESTS]
    runtime_protocol = audit.resident.REPORT / "protocol.json"
    previous = json.loads(runtime_protocol.read_text())["requests"]
    old_runtime_books = {d for case in previous for d in case["documents"] if d.startswith("pg19-")}
    tokenizer = Tokenizer.from_file(str(CHECKPOINT/"tokenizer.json"))
    records = []
    for number in BOOKS:
        document = f"pg19-test-{number}"
        if document in old_runtime_books:
            raise ValueError("A selected document has already supplied a runtime prompt")
        raw = (book_root/f"{number}.txt").read_bytes()
        if any(sha(raw) != m["books"][document]["sha256"] for m in known):
            raise ValueError(f"Official PG-19 book bytes differ from the pinned manifests: {document}")
        text = raw.decode("utf-8-sig")
        old = sorted((m["books"][document]["character_offset"],
                      m["books"][document]["character_offset"]+m["character_budget"]) for m in known)
        gaps = []
        left = EARLIEST_OFFSET
        for start, end in old:
            if left < start:
                gaps.append((left,start))
            left = max(left,end)
        if left < len(text):
            gaps.append((left,len(text)))
        for begin,end in gaps:
            begin = text.find("\n",begin,end)
            if begin < 0:
                continue
            begin += 1
            segment = text[begin:min(end,begin+40000)]
            encoded = tokenizer.encode(segment, add_special_tokens=False)
            if len(encoded.ids) < CONTEXT:
                continue
            end = begin + encoded.offsets[CONTEXT-1][1]
            if any(max(begin,x) < min(end,y) for x,y in old):
                raise ValueError("Selected text overlaps an existing project scoring excerpt")
            ids = encoded.ids[:CONTEXT]
            records.append({"document": document, "source": known[0]["books"][document]["source"], "book_sha256": sha(raw),
                            "character_start": begin, "character_end_exclusive": end, "old_scoring_intervals": old,
                            "prefix_text_sha256": sha(text[begin:end].encode()), "ids": ids,
                            "token_ids_sha256": sha(json.dumps(ids,separators=(",",":")).encode())})
            break
    if len(records) != 2 or records[0]["ids"] == records[1]["ids"]:
        raise ValueError("Need two distinct nonoverlapping PG-19 prefixes with native token lengths")
    return records, runtime_protocol


def freeze(folder, book_root, devices):
    plan = json.loads((REPORT/"protocol.json").read_text())
    accepted = json.loads(QUALITY.read_text())[ROLE]
    manifest = json.loads((CHECKPOINT/"vocab_branch.json").read_text())
    if (plan["rank"] != 1515 or plan["parameters"] != 30_809_070_848 or
            accepted["qualification"] != "pass" or manifest["physical_parameters"] != accepted["parameters"] or
            manifest["physical_parameters"] != plan["parameters"]):
        raise ValueError("Use the exact approved 4.419161% rank-1515 bundle")
    overlay = json.loads((CHECKPOINT/"overlay.json").read_text())
    spectral = json.loads((audit.spectral.PACKAGE/"overlay.json").read_text())
    if any(overlay[k] != spectral[k] for k in ("projections","ffn_widths")):
        raise ValueError("The admitted rank-1515 checkpoint changed the tested body topology")
    if (CHECKPOINT/"tokenizer.json").read_bytes() != (SOURCE/"tokenizer.json").read_bytes():
        raise ValueError("Teacher and student use different token IDs")
    records, old_runtime = novel_prefixes(book_root)
    inherited = json.loads(OLD_RUNTIME.read_text())["source_sha256"]
    sources = (*MANIFESTS, old_runtime, OLD_RUNTIME, REPORT/"protocol.json", QUALITY, CHECKPOINT/"vocab_branch.json",
               CHECKPOINT/"overlay.json", CHECKPOINT/"tokenizer.json", SOURCE/"source.json",
               SOURCE/"model.safetensors.index.json", Path(__file__), Path(anchors.__file__))
    protocol = {"role": ROLE, "rank": 1515, "student_parameters": manifest["physical_parameters"],
                "teacher_parameters": accepted["teacher_parameters"], "devices": list(map(str,devices)),
                "split_after_layer": 32, "precision": "BF16", "attention": "SDPA, layer-specific RoPE, dynamic KV",
                "requests": records, "context": CONTEXT, "delivered_steps": audit.resident.STEPS,
                "request_orders": ORDERS, "bootstrap_seed": 100278, "draws": 10000, "aa_bound_pct": 5,
                "source_sha256": {**inherited, **{str(s): audit.experiment.shared.sha256(s) for s in sources}}}
    out = folder/"protocol.json"
    if out.exists():
        raise ValueError("Use a fresh result directory")
    audit.dump(out,protocol)
    return protocol


def summary(rounds, plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    output = {}
    for name in audit.resident.MEASURES:
        values = [{arm: row["arms"][arm][name] for arm in REPORT_ROLE} for row in rounds]
        student = lambda r: (r["student_a"]+r["student_b"])/2
        teacher = lambda r: (r["teacher_a"]+r["teacher_b"])/2
        comparisons = {label: audit.resident.bootstrap_percent([100*(r[arm]/reference(r)-1) for r in values],
                                                                rng, plan["draws"])
                       for label,arm,reference in (
                           ("teacher_aa","teacher_a",lambda r:r["teacher_b"]),
                           ("student_aa","student_a",lambda r:r["student_b"]),
                           ("split_vs_student","student_split",student),
                           ("split_vs_teacher","student_split",teacher))}
        output[name] = {"median_ms": {arm: median(r[arm] for r in values) for arm in REPORT_ROLE} |
                                     {"teacher_ab": median(teacher(r) for r in values),
                                      "student_ab": median(student(r) for r in values)},
                        "comparisons": comparisons,
                        "aa_pass": all(max(map(abs,comparisons[k]["ci95_pct"])) <= plan["aa_bound_pct"]
                                       for k in ("student_aa","teacher_aa"))}
    return output


@torch.inference_mode()
def run(folder, book_root, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder, book_root, devices)
    start = perf_counter()
    student = anchors.load(CHECKPOINT, devices)
    print("Approved rank-1515 student resident", flush=True)
    with patch.object(audit.resident,"SPLIT",(32,)):
        teacher = audit.resident.allocate(SOURCE, devices)
    models = {"student": student, "teacher": teacher}
    receipt = audit.spectral.previous.control.physical_receipt(models, devices)
    receipt["strict_load_seconds"] = perf_counter()-start
    audit.dump(folder/"residency.json",receipt)
    print("Teacher and student simultaneously resident", flush=True)
    prefix = torch.tensor([r["ids"] for r in plan["requests"]], device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(student), audit.experiment.shared.olmo_layer_rope(teacher):
        original = gather.StaticGather(student)
        fused = audit.CompactGQAPrefillEpilogue(student, original.runtime)
        begin = perf_counter()
        used = {str(d): torch.cuda.memory_allocated(d) for d in devices}
        candidate = SplitDecoderGraphs(student)
        audit.resident.synchronize(devices)
        audit.dump(folder/"setup.json",{"seconds":perf_counter()-begin,
                                        "gpu_allocated_delta":{str(d):torch.cuda.memory_allocated(d)-used[str(d)]
                                                               for d in devices}})

        def request(arm, parity=False):
            selected = models[arm.split("_",1)[0]]
            counts = (original.decode.replays, fused.calls, *candidate.calls)
            with ExitStack() as active:
                if selected is student:
                    active.enter_context(original.active())
                    active.enter_context(fused.active())
                active.enter_context(candidate.active() if arm == "student_split" else nullcontext())
                result = audit.resident.stream(selected,prefix,devices,audit=parity)
            calls = tuple(b-a for a,b in zip(counts,(original.decode.replays,fused.calls,*candidate.calls),strict=True))
            required = ((0,64,1472,1472) if arm == "student_split" else
                        (1472,64,0,0) if selected is student else (0,0,0,0))
            if calls != required:
                audit.dump(folder/"coverage_failure.json",{"arm":arm,"got":calls,"required":required})
                raise ValueError("A normal decode fell outside the preregistered path")
            result[0]["calls"] = calls
            return result

        native = audit.resident.stream(student,prefix,devices,audit=True)
        reference = request("student_a",parity=True)
        parity = {"student_a_vs_native": audit.resident.check_exact(native,reference)}
        expected = {"student":reference[0]["delivered"]}
        del native
        for arm in ("student_b","student_split"):
            check = request(arm,parity=True)
            try:
                parity[arm] = audit.resident.check_exact(reference, check)
            except ValueError as error:
                audit.dump(folder/"parity_failure.json",{"arm":arm,"error":str(error)})
                raise
            del check
        del reference
        one,two = (request(name,parity=True) for name in ("teacher_a","teacher_b"))
        parity["teacher_b"] = audit.resident.check_exact(one,two)
        expected["teacher"] = one[0]["delivered"]
        del one,two
        audit.dump(folder/"parity.json",parity)
        print("Full native/student/candidate and teacher A/A gates passed", flush=True)
        rows = []
        for order in ORDERS:
            arms = {}
            for arm in order:
                arms[arm],_ = request(arm)
                if arms[arm]["delivered"] != expected[arm.split("_",1)[0]]:
                    raise ValueError("A timed request changed the expected greedy IDs")
            rows.append({"order":order,"arms":arms})
            audit.dump(folder/"rounds.json",rows)
            print(len(rows),{arm:round(v["request_ms"],1) for arm,v in arms.items()},flush=True)
        audit.dump(folder/"result.json",summary(rows,plan))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--books",type=Path,required=True)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5,6):
            handle = locks.enter_context((audit.experiment.base.ROOT.parent/f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.output,args.books,[torch.device("cuda:5"),torch.device("cuda:6")])

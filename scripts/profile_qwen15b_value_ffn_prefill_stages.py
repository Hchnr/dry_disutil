"""Separate eager exact Qwen prefill phases without changing the model arithmetic."""

import argparse
import fcntl
from contextlib import nullcontext
import os
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from scripts import bench_qwen15b_value_ffn_capacity_runtime as runtime
from scripts.bench_qwen15b_value_ffn_matched_prefill import NativeTeacherInputs

FIRST_CAPTURE = runtime.REPORT / "prefill_stage_profile" / "protocol.json"
REPORT = FIRST_CAPTURE.parent / "eager_stage_replay"
CASES = ("b2_c4_ru_320_mixed", "b1_c4_1024")


@torch.inference_mode()
def run(device):
    source = runtime.REPORT / "protocol.json"
    original = runtime.read(source)
    cases = [c for c in original["cases"] if c["name"] in CASES]
    REPORT.mkdir(parents=True, exist_ok=True)
    file = REPORT / "protocol.json"
    plan = {"device": str(device), "cases": cases, "sources_sha256": {str(p): sha256(p) for p in
             (Path(__file__), source, FIRST_CAPTURE)},
            "method": "The direct capture instrumentation exited 139 without numerical or timing output. This "
                      "independent diagnostic runs eager native SDPA trunk with DynamicCache. Time CUDA events for "
                      "the actual token embedding, full native trunk, final exact vocabulary head, and argmax. "
                      "Verify first-token logits against native for each package. Eager phase durations don't "
                      "decompose the separately measured CUDA-graph prefill."}
    if file.exists():
        raise FileExistsError(file)
    save(file, plan)
    runtime.setup(device)
    teacher_source = Path(original["teacher"]["path"])
    for name, digest in original["teacher"]["sha256"].items():
        runtime.verify(teacher_source / name, digest)
    teacher = runtime.load_checkpoint(teacher_source, device)
    hybrid = load_qwen_rank128_compact_value(original["candidate"]["experimental_model_directory"], str(device))
    models = {"teacher": (teacher, NativeTeacherInputs(teacher)), "student": (hybrid, runtime.FastVocabulary(hybrid))}
    result = {}
    for case in cases:
        ids = torch.tensor(case["ids"], device=device)
        logits_reference = {role: model(input_ids=ids, use_cache=True, logits_to_keep=1).logits
                            for role, (model, _) in models.items()}

        def once(role, audit=False):
            model, route = models[role]
            with route.active() if role == "student" else nullcontext():
                events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                torch.cuda.synchronize(device)
                start = monotonic()
                events[0].record()
                embeds = route.original.prefill(ids, case["ids"], route.dispatch.logical_rows)
                events[1].record()
                hidden = model.model(inputs_embeds=embeds, use_cache=True).last_hidden_state
                events[2].record()
                logits = model.lm_head(hidden[:, -1:, :])
                events[3].record()
                tokens = logits[:, -1].argmax(-1)
                events[4].record()
                decoded = tokens.tolist()
                done = monotonic()
                if audit and not logits.view(torch.int16).equal(logits_reference[role].view(torch.int16)):
                    raise ValueError("The phase instrumentation changed the first BF16 logits")
                sizes = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
                return dict(zip(("embedding_gpu_ms", "trunk_gpu_ms", "head_gpu_ms", "argmax_gpu_ms"), sizes,
                                strict=True)) | {"host_delivery_ms": 1000*(done-start), "first_ids": decoded}

        reference = {k: once(k, audit=True)["first_ids"] for k in models}
        records = []
        for i in range(12):
            order = ["teacher", "student"] if i % 2 == 0 else ["student", "teacher"]
            row = {k: once(k) for k in order}
            if any(x["first_ids"] != reference[k] for k, x in row.items()):
                raise ValueError("Actual phase timing changed greedy output")
            records.append({"order": order, "roles": row})
        values = {role: {k: median(row["roles"][role][k] for row in records) for k in records[0]["roles"][role]
                         if k.endswith("_ms")} for role in models}
        result[case["name"]] = {"measured_median_ms": values, "rounds": records}
        print(case["name"], values, flush=True)
        torch.cuda.empty_cache()
    save(REPORT / "result.json", {"protocol_sha256": sha256(file), "cases": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))

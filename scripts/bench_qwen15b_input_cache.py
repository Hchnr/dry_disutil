"""Certify lossless decode caching of Qwen input complements on a frozen release."""

import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import checkpoint_manifest, load_qwen_input_complement
from drydistill.qwen_input_complement_cache import CachedDecodeInput
from scripts import bench_qwen15b_input_complement_release as release

INITIAL_LOCK = release.REPORT / "packed_decode_cache" / "protocol.json"
REPORT = INITIAL_LOCK.parent / "capture_recovery"
LOCK = REPORT / "protocol.json"
ROLES = ("teacher_a", "teacher_b", "native_optimized", "packed_cache")
read = release.read


def freeze():
    original = release.REPORT / "protocol.json"
    parent = read(original)
    folder = Path(parent["release"])
    info = checkpoint_manifest(folder)
    original_exactness = release.REPORT / "exactness.json"
    if not read(original_exactness)["passed"]:
        raise ValueError("The sidecar reference did not qualify its precision")
    p = {"initial_capture_protocol_sha256": sha256(INITIAL_LOCK),
         "original_benchmark_sha256": sha256(original), "original_exactness_sha256": sha256(original_exactness),
         "manifest_file_sha256": sha256(folder / "qwen_input_complement.json"), "model": str(folder),
         "parameters": info["parameters"], "source_hashes": {os.path.relpath(f): sha256(f) for f in (Path(__file__),
              Path("src/drydistill/qwen_input_complement.py"), Path("src/drydistill/qwen_input_complement_cache.py"),
              Path(release.__file__))}, "positions": ["one_row", "two_low_left", "two_low_right"],
         "partner_offsets_including_validation": [193, 977], "bind_site": "single-token B1 and B2 only",
         "proof": "Generate the singleton table from actual native fixed-shape CUDA replay, and record any "
                  "differences for each of the two low-low batch positions. Replay all physical rows in a distinct "
                  "pairing and require exact partner-invariance. Require exact decode of every singleton. "
                  "Use lossless BF16 mantissa/sign bytes, four-bit "
                  "exponent offsets with sparse escapes, and sparse batch-position patches. Evaluate both frozen B2 "
                  "requests in forced and free exactness, followed by complete four-arm teacher A/A timing.",
         "timing": "Compare only decode input replay with the already-qualified fixed decode and same fused head. "
                   "Both student arms share precisely the same deterministic prefill. Existing two frozen requests "
                   "and fairness conditions carry over. Derived GPU input storage is included in runtime memory."}
    if LOCK.is_file():
        if read(LOCK) != p:
            raise ValueError("Frozen packed cache inputs changed")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        save(LOCK, p)
    return p, parent


def representative_ids(original):
    entries = {}
    offset = len(original.weight)
    for tok, row in enumerate(original.logical_rows.cpu().tolist()):
        if row >= offset:
            entries.setdefault(row, tok)
    if sorted(entries) != list(range(offset, offset + len(original.coefficients))):
        raise ValueError("The logical mapping does not reach every physical tail row")
    return torch.tensor([entries[row] for row in sorted(entries)], device=original.weight.device)


def replay_reference(module, rows):
    one = rows[:1].reshape(1, 1).clone()
    two = rows[:2].reshape(2, 1).clone()
    # Warm both native reduction shapes before capture into independent graph pools.
    stream = torch.cuda.Stream(device=rows.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            module(one)
            module(two)
    torch.cuda.current_stream().wait_stream(stream)
    single_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(single_graph):
        out_one = module(one)
    pair_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(pair_graph):
        out_two = module(two)
    return one, two, single_graph, pair_graph, out_one, out_two


@torch.inference_mode()
def build(source, reference, p):
    rows = representative_ids(source)
    n = len(rows)
    one, two, a, b, output_one, output_two = replay_reference(reference, rows)
    print("Captured native reference graphs", flush=True)
    width = source.weight.size(1)
    singleton = torch.empty((n, width), dtype=torch.bfloat16, device=rows.device)
    left = torch.empty_like(singleton)
    right = torch.empty_like(singleton)
    start = monotonic()
    first_shift, second_shift = p["partner_offsets_including_validation"]
    indices_a = rows.roll(-first_shift)
    indices_b = rows.roll(-second_shift)
    pair_ids_a = torch.stack((rows, indices_a), dim=1).unsqueeze(-1)
    pair_ids_b = torch.stack((rows, indices_b), dim=1).unsqueeze(-1)
    for i in range(n):
        one.copy_(rows[i:i + 1, None])
        a.replay()
        singleton[i].copy_(output_one[0, 0])
        two.copy_(pair_ids_a[i])
        b.replay()
        left[i].copy_(output_two[0, 0])
        right[(i + first_shift) % n].copy_(output_two[1, 0])
        if (i + 1) % 8192 == 0:
            print("Native corrected rows recorded", i + 1, flush=True)
    torch.cuda.synchronize()
    built = monotonic() - start
    cache = CachedDecodeInput(reference, singleton, (left, right)).eval()
    print("Encoded corrected input rows", cache.cached_bytes(), flush=True)
    # Every physical near row is checked twice, once in either slot, with new partners.
    # Compile both Triton specializations before capturing their graphs.
    cache(one)
    cache(two)
    torch.cuda.synchronize()
    graph_single = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_single):
        reconstructed_one = cache(one)
    graph_cache = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_cache):
        reconstructed = cache(two)
    check_delta = torch.zeros((), device=rows.device, dtype=torch.int64)
    single_delta = torch.zeros_like(check_delta)
    for i in range(n):
        one.copy_(rows[i:i + 1, None])
        graph_single.replay()
        single_delta.add_((reconstructed_one.view(torch.int16)[0, 0] != singleton[i].view(torch.int16)).sum())
        two.copy_(pair_ids_b[i])
        b.replay()
        graph_cache.replay()
        check_delta.add_((reconstructed.view(torch.int16) != output_two.view(torch.int16)).sum())
        if (i + 1) % 8192 == 0:
            print("Corrected rows checked against native replay", i + 1, flush=True)
    native_large = source(rows[:, None]).reshape(n, width)
    delta_large = (native_large.view(torch.int16) != singleton.view(torch.int16)).sum().item()
    checks = {"exact_alternate_partners_b2_dimensions": 2 * singleton.numel(),
              "alternate_partner_unequal_dimensions": int(check_delta),
              "exact_b1_dimensions": singleton.numel(),
              "singleton_unequal_dimensions": int(single_delta),
              "bulk_vs_singleton_unequal_dimensions": int(delta_large),
              "row_class_specific_patches": [int((z.view(torch.int16) != singleton.view(torch.int16)).sum())
                                             for z in (left, right)],
              "two_low_slot_specific_bf16_differences": int((right.view(torch.int16) != left.view(torch.int16)).sum()),
              "physical_rows": n, "row_width": width, "packed_correction_bytes": cache.cached_bytes(),
              "raw_singleton_bytes": singleton.numel() * singleton.element_size(),
              "exponent_escape_count": cache.outliers.numel(),
              "materialization_seconds": built, "validation_seconds": monotonic() - start - built}
    save(REPORT / "cache_geometry.json", {"protocol_sha256": sha256(LOCK), **checks})
    print("Packed input exhaustive validation", checks, flush=True)
    if int(check_delta) or int(single_delta):
        raise ValueError("Partner-invariant exact cache proof failed; the timed candidate remains disabled")
    return cache


@torch.inference_mode()
def run(p, old, device):
    release.configure()
    model = load_qwen_input_complement(p["model"], str(device))
    print("Loaded qualified release", flush=True)
    source, logical, apply, ref = release.factory(model)
    packed = build(source, ref, p)
    checks, cases = {}, old["requests"]
    for case in cases:
        prefix, forced = release.requests(case)
        embedded = source.prefill(prefix, case["ids"], logical)
        checks[case["name"]] = {}
        for name, replay in (("forced", forced), ("free", None)):
            stock = release.trajectory(apply("native"), prefix, replay)
            apply("fixed_decode").set_input_embeddings(packed)
            candidate = release.trajectory(model, prefix, replay, embedded)
            status = release.parity(stock, candidate)
            checks[case["name"]][name] = status
            if not release.check_parity(status):
                raise ValueError(f"The deployed cached entry changed a BF16 result for {case['name']}/{name}")
            print("Full bitwise cache", case["name"], name, flush=True)
    save(REPORT / "exactness.json", {"protocol_sha256": sha256(LOCK), "cases": checks,
          "derived_cache_bytes": packed.cached_bytes()})
    release.check_files(Path(old["teacher"]["path"]), old["teacher"]["sha256"])
    teacher = release.load_checkpoint(Path(old["teacher"]["path"]), str(device))
    complete = []
    for case in cases:
        prefix, fixed = release.requests(case)
        forced = fixed if case["timing_mode"] == "forced" else None
        anchored = {"teacher": release.trajectory(teacher, prefix, forced)[1],
                    "student": release.trajectory(apply("native"), prefix, forced)[1]}
        mapping = {r: "teacher" if r.startswith("teacher") else "student" for r in ROLES}
        replay = {r: forced if forced is not None else anchored[k][:-1].contiguous() for r,k in mapping.items()}
        expected = {r: anchored[k].flatten().tolist() for r,k in mapping.items()}
        orders = [list(dict(zip(release.ROLES, ROLES, strict=True))[r] for r in order) for order in old["orders"]]
        rows = []
        with patch.multiple(release.timing, DEVICE=device, parent_prefill_embeddings=lambda vocab, ids, host, m:
                           vocab.prefill(ids, host, m)):
            for i, order in enumerate([orders[0], orders[-1], *orders]):
                result = {}
                for role in order:
                    if mapping[role] == "teacher":
                        net, vocab = teacher, None
                    else:
                        net, vocab = apply("fixed_decode"), source
                        if role == "packed_cache":
                            model.set_input_embeddings(packed)
                    result[role] = release.timing.measure(net, prefix, replay[role], case["ids"], vocab, logical)
                    if result[role]["ids"] != expected[role]:
                        raise ValueError("A timed route changed the exact generated IDs")
                if i >= 2:
                    rows.append({"order": order, "roles": result})
                    save(REPORT / "timing_progress.json", {"case": case["name"], "rows": rows})
        metrics = {}
        for name in release.METRICS:
            values = [{r: row["roles"][r][name] for r in ROLES} for row in rows]
            samples = {"aa": [(x["teacher_a"] / x["teacher_b"] - 1) * 100 for x in values],
                       "cache_vs_teacher": [(x["packed_cache"] / ((x["teacher_a"] + x["teacher_b"]) / 2) - 1) * 100
                                            for x in values],
                       "cache_vs_fixed": [(x["packed_cache"] / x["native_optimized"] - 1) * 100 for x in values]}
            results = {role: {"median_pct": release.median(v), "ci95_pct": release.interval(v, old["bootstrap"])}
                       for role, v in samples.items()}
            aa = results["aa"]["ci95_pct"]
            results["fair_teacher"] = aa[0] >= -5 and aa[1] <= 5
            results["cache_within_teacher_upper_5pct"] = (results["fair_teacher"]
                                                       and results["cache_vs_teacher"]["ci95_pct"][1] <= 5)
            metrics[name] = results
        complete.append({"case": case["name"], "metrics": metrics, "rows": rows})
        save(REPORT / "timing.json", {"protocol_sha256": sha256(LOCK), "completed": complete,
              "packed_cache_device_bytes": packed.cached_bytes(),
              "teacher_storage": release.row_storage(teacher), "student_storage": release.row_storage(apply("native"))})
        print(case["name"], metrics["wall_ms"], metrics["ttft_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease")
    with lease.open("r+") as lock, patch.object(release, "DEVICE", device):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(8)
        p, old = freeze()
        run(p, old, device)

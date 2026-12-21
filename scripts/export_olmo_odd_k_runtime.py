"""Package the audited long and short CUDA kernels and their deployment manifest."""

import argparse
import fcntl
import json
import shutil
from pathlib import Path

import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_odd_k_runtime import math_policy, projection_dispatch, stack_identity

ROOT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/"
            "matched_b2_odd_k_segment_replay/matched_dispatch_family")
SHORT = ROOT / "short_b2_portability"
TEMP = Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments")
LEASE = TEMP.parent / "cuda6.lease"
PINS = {"protocol.json": "45acb4e40111125694442b6509745731ece1aae9c5289f571a91f5c2d38cd52a",
        "short_b2_portability/protocol.json": "7a32a427cb84e05636cf6cb66415c847b74466f15b9fb327c75c171649c78294",
        "short_b2_portability/request_and_concurrency/protocol.json":
            "ccdee63a62571f9285f8cbba45f6e55e58387eb339962114fd643a8c8855292b"}
RECEIPTS = {"dispatch.json": "51131e18b29361086b86fe6a865dcfeb083db1a6afc9c20bfae5de4b3ff2b3e1",
            "serial_cutlass_gpu5/result.json": "d780d25175cb01227412055a531f28bf7a44fcf40be89cae7becb6bd9e37b067",
            "short_b2_portability/result.json": "f8d373f5748e386bd3efa166f26853fd6d8e662e59a902ae90a682f4c80aa045",
            "short_b2_portability/request_and_concurrency/result.json":
                "28a92f3153b3d2d50f5b401c13a7fe193bcdd4fc3328a8f0b6fdb0e545eccf0d"}
ROLE = "rank384_real_attention"


def open_json(path):
    return json.loads(path.read_text())


def layers(profiles, registered, *, native_key):
    result = []
    for i, (width, parts, tile) in registered.items():
        events = [{"cat": "kernel", **x} for x in profiles[i][native_key] if x["args"].get("block") is not None]
        dispatch = projection_dispatch(events)
        if dispatch is None or (dispatch["grid"][2], dispatch["tile"]) != (parts, tile):
            raise ValueError(f"Published native dispatch differs from the audited layer {i}")
        result.append({"layer": int(i), "width": width, "dispatch": dispatch})
    return result


def export(output):
    for name, digest in (PINS | RECEIPTS).items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Archived protocol has changed: {name}")
    base_plan = open_json(ROOT / "protocol.json")
    long = open_json(ROOT / "serial_cutlass_gpu5/result.json")
    short_proof = open_json(SHORT / "request_and_concurrency/result.json")
    short_dispatch = open_json(SHORT / "result.json")
    short_plan = open_json(SHORT / "request_and_concurrency/protocol.json")
    if not (long["protocol_sha256"] == sha256(ROOT / "protocol.json") and long["real_projection_gate"]
            and long["bitwise_gate"] and short_proof["protocol_sha256"] == sha256(SHORT / "request_and_concurrency/protocol.json")
            and all(r["exact"] for r in short_proof["cohorts"].values())):
        raise ValueError("Both embedded shape plans must have passed the archived correctness gates")
    source = {"model": base_plan["models"][ROLE],
              "long_profile": ROOT / "dispatch.json", "short_profile": SHORT / "result.json"}
    if source["model"] != short_plan["models"][ROLE]:
        raise ValueError("The two audited shape plans do not share a physical checkpoint")
    long_rows = layers(open_json(source["long_profile"])["profiles"], base_plan["layer_plan"], native_key="native")
    short_rows = layers({str(int(i) - 1): item for i, item in short_dispatch["dispatch"].items()},
                        short_plan["short_specs"], native_key="native")
    libs = (TEMP / "segment_replay.so", TEMP / "short_b2_portability/segment_1280_rows.so")
    expected = (base_plan["source_sha256"][str(libs[0])], short_plan["sources"][str(libs[1])])
    if tuple(sha256(f) for f in libs) != expected or (len(long_rows), len(short_rows)) != (15, 14):
        raise ValueError("The locally staged binaries or registered shapes differ from the verified artifacts")
    output.mkdir(parents=True, exist_ok=False)
    shapes = []
    for prefix, rows, lib, digest in zip((1280, 640), (long_rows, short_rows), libs, expected, strict=True):
        name = f"segment_b2_t{prefix}.so"
        shutil.copyfile(lib, output / name)
        shapes.append({"hidden_shape": [2, prefix, 4096], "layers": rows, "binary": name, "binary_sha256": digest})
    with LEASE.open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.use_deterministic_algorithms(True)
        stack = stack_identity(torch.device("cuda:6"))
    model = source["model"]
    manifest = {"schema": 1, "stack": stack, "math_policy": math_policy(), "parameters": model["params"],
                "model_sha256": model["sha256"], "shapes": shapes, "source_protocols_sha256": PINS}
    save(output / "manifest.json", manifest)
    print("runtime manifest", sha256(output / "manifest.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    export(parser.parse_args().output)

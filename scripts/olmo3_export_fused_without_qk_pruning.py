"""Export the fixed Q/K restoration with vocabulary and FFN compression."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file
import torch

from scripts import olmo3_compress_fused_teacher as core
from scripts.ifeval_run import sha, verify, write_json


REPORT = core.REPORT.with_name("physical_compression_transfer_qk_restored")
WORK = core.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLE = "restore_qk_physical"
AUDIT = core.REPORT.with_name("physical_compression_transfer_component_audit")
AUDIT_RAW = core.WORK.with_name(AUDIT.name)


def freeze():
    if LOCK.exists():
        plan = core.panel.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    parent = core.freeze()
    compact = core.panel.read(core.REPORT / "transferred_support.json")
    diagnostic = core.panel.read(AUDIT / "restore_qk_restoration.json")
    verify(AUDIT / "protocol.json", diagnostic["protocol_sha256"])
    inputs = (
        Path(__file__), Path(core.__file__), core.LOCK, core.REPORT / "transferred_support.json",
        AUDIT / "protocol.json", AUDIT / "restore_qk_restoration.json", AUDIT / "restore_qk_scores.json",
    )
    plan = {
        "pins": {str(f): sha(f) for f in inputs},
        "dense": parent["fused"], "compact": compact,
        "compressed_parameters": diagnostic["parameters"], "dense_parameters": parent["uncompressed_parameters"],
        "scope": "Export the known in-memory intervention. Reproduce its old 16+16 exposed tasks. "
                 "No held-out inputs or scores are used.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def build(plan):
    source = Path(plan["dense"]["path"])
    compact = Path(plan["compact"]["path"])
    for name, digest in plan["compact"]["files"].items():
        verify(compact / name, digest)
    cfg = core.panel.read(compact / "config.json")
    mapping = core.panel.read(compact / "mapping.json")
    data = load_file(compact / "model.safetensors")
    parts = [load_file(compact / name) for name in core.AUX]
    restored = []
    for name in core.PROJECTION_CONFIGS.values():
        cfg[name] = [None] * cfg["num_hidden_layers"]
    with ExitStack() as stack:
        tensors = core.readers(stack, source, plan["dense"]["shards"])
        for layer in range(cfg["num_hidden_layers"]):
            for side in ("q", "k"):
                for suffix in ("proj", "norm"):
                    key = f"model.layers.{layer}.self_attn.{side}_{suffix}.weight"
                    original = tensors[key].get_tensor(key)
                    if original.dtype != data[key].dtype:
                        raise ValueError(f"Q/K restoration changes dtype at {key}")
                    data[key] = original
                    restored.append(key)
        if len(restored) != 128:
            raise ValueError("Unexpected number of restored Q/K tensors")
        mapping["parameters"] = sum(w.numel() for w in data.values())
        mapping["effective_parameters"] = plan["compressed_parameters"]
        core.record_package(ROLE, data, parts, cfg, mapping, source, {
            "restored_tensors": restored, "fused_base": plan["dense"]["path"],
            "shared_compressed_input_and_ffn": plan["compact"]["path"],
        }, plan)


def verify_replay():
    matched = {}
    original_scores = core.panel.read(AUDIT / "restore_qk_scores.json")
    for d in core.DOMAINS:
        reference, raw = AUDIT_RAW / f"restore_qk_{d}.json", WORK / f"{ROLE}_{d}.json"
        verify(reference, original_scores["domains"][d]["sha256"])
        actual = core.panel.read(raw)["rows"]
        expected = {r["id"]:r for r in core.panel.read(reference)["rows"]}
        if set(expected) != {r["id"] for r in actual}:
            raise ValueError(f"Incompatible diagnostic and physical prompts for {d}")
        matched[d] = {
            "exact_tokens_and_finish": sum(expected[r["id"]]["tokens"] == r["tokens"]
                                           and expected[r["id"]]["finish"] == r["finish"] for r in actual),
            "n": len(actual), "strict": sum(r["strict"] for r in actual), "raw_sha256": sha(raw),
        }
    write_json(REPORT / "verification.json", {"protocol_sha256": sha(LOCK), "physical": matched})
    print(matched, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("build", "evaluate"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    with patch.multiple(core, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
        if args.operation == "build":
            build(plan)
        else:
            with (core.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.set_float32_matmul_precision("highest")
                core.evaluate(plan, ROLE, device)
            verify_replay()

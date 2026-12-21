"""Stage and verify the original native head state outside a flaky host BLAS process."""

import argparse
import os
from pathlib import Path
from hashlib import sha256 as tensor_hash
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from scripts import bench_qwen15b_weight_parent_runtime as bench
from scripts.ifeval_run import sha, verify, write_json
from scripts.resume_qwen15b_weight_parent_utility import exact_early_scale

from drydistill import qwen_weight_parent_tail_residual as decode
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_vocab_subspace import SubspaceInput

SCALE = Path("/tmp/dry_disutil_20261218/qwen15b_weight_parent_tail_residual/runtime_scale.safetensors")
STATE = SCALE.with_name("runtime_native_head.safetensors")
RECEIPT = bench.REPORT / "native_initialization_replay.json"


def evidence():
    plan = bench.checked()
    receipt = plan["student"]
    directory = Path(receipt["path"])
    for filename, digest in receipt["files"].items():
        verify(directory / filename, digest)
    return receipt, directory


def unpack(directory):
    arrays = load_file(directory / "vocabulary.safetensors")
    decoded, _, _, _ = decode.decode_weight_parent(arrays["coefficients"], arrays["basis"])
    return decoded, arrays["basis"]


def check_scale(scale):
    if scale.dtype != torch.float32 or tensor_hash(scale.numpy().tobytes()).hexdigest() != bench.SCALE_SHA256:
        raise ValueError("Coefficient scale differs from the native quality checkpoint")


def prepare_scale():
    _, directory = evidence()
    coef, basis = unpack(directory)
    scale = exact_early_scale(coef, basis)
    check_scale(scale)
    temporary = SCALE.with_suffix(".pending")
    save_file({"scale": scale}, temporary)
    temporary.replace(SCALE)
    print("Saved byte-identical native coefficient scale", sha(SCALE), flush=True)


@torch.inference_mode()
def prepare_head(device):
    checked, directory = evidence()
    c, b = unpack(directory)
    scale = load_file(SCALE)["scale"]
    check_scale(scale)

    def replay_scale(coef, basis):
        if not torch.equal(coef.view(torch.int16), c.view(torch.int16)) or not torch.equal(
            basis.view(torch.int16), b.view(torch.int16)
        ):
            raise ValueError("Native restoration used different input bytes")
        return scale

    original = bench.model_for(SimpleNamespace(device=device, work=directory.parent), directory.name)
    with patch.object(decode, "coefficient_scale", replay_scale):
        original = bench.restore(original)
    head = original.get_output_embeddings()
    if not isinstance(head, MorphologyTailOutput):
        raise ValueError("Unexpected original native output class")
    state = {name: getattr(head, name).detach().cpu().contiguous()
             for name in ("coefficients", "indices", "directions", "correction")}
    if not torch.equal(c.view(torch.int16), state["coefficients"].view(torch.int16)):
        raise ValueError("Saved temporary native coefficients differ from their deterministic decoding")
    temporary = STATE.with_suffix(".pending")
    save_file(state, temporary)
    temporary.replace(STATE)
    write_json(RECEIPT, {
        "benchmark_protocol_sha256": sha(bench.LOCK), "source_sha256": sha(Path(__file__)),
        "physical_artifact_sha256": checked["files"],
        "native_scale_f32_sha256": bench.SCALE_SHA256, "state_sha256": sha(STATE),
        "staged_tensors": {key: list(value.shape) for key, value in state.items()},
        "purpose": "Reopen the same verified native restoration buffers when the benchmark process "
                   "cannot run host BLAS reliably. Storage and latencies exclude this temporary test artifact.",
    })
    print("Saved the original native parent-head state", sha(STATE), flush=True)


@torch.inference_mode()
def prepared_student(receipt, device):
    checked, directory = evidence()
    proof = bench.read(RECEIPT)
    verify(bench.LOCK, proof["benchmark_protocol_sha256"])
    verify(STATE, proof["state_sha256"])
    if checked != receipt or proof["physical_artifact_sha256"] != receipt["files"]:
        raise ValueError("Native initialization state is from a different physical checkpoint")
    state = load_file(STATE, device=device)
    decoded, _ = unpack(directory)
    if not torch.equal(state["coefficients"].cpu().view(torch.int16), decoded.view(torch.int16)):
        raise ValueError("Staged input coefficients do not reproduce the original physical decoding")
    model = bench.model_for(SimpleNamespace(device=device, work=directory.parent), directory.name)
    source, head = model.get_input_embeddings(), model.get_output_embeddings()
    c = torch.nn.Parameter(state["coefficients"], requires_grad=False)
    model.set_input_embeddings(SubspaceInput(source.weight, source.basis, c, source.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(head.weight, head.basis, c, head.logical_rows,
                                                    state["directions"], state["indices"], state["correction"]))
    return model


def eager_long(device, deterministic=False):
    plan = bench.checked()
    archived = bench.read(bench.RESULT)
    verify(bench.LOCK, archived["protocol_sha256"])
    long_case, = [case for case in plan["cases"] if case["context"] == 320]
    observed, = [case for case in archived["cases"] if case["context"] == 320]
    if observed["parity_passed"]:
        raise ValueError("The long-context graph arm already qualified")
    mode = "deterministic_long" if deterministic else "eager_long"
    path = bench.REPORT / f"{mode}_protocol.json"
    result = bench.REPORT / f"{mode}_result.json"
    protocol = {
        "frozen_graph_protocol_sha256": sha(bench.LOCK),
        "failed_graph_proof_sha256": sha(bench.RESULT),
        "native_initialization_receipt_sha256": sha(RECEIPT),
        "source_sha256": sha(Path(__file__)),
        "case": long_case,
        "orders": plan["orders"],
        "scope": "Run the original long case with all three heads in eager mode because the common graph "
                 "boundary failed full parity. The same forced/free exact gate and full request timing apply.",
        "deterministic_algorithms": deterministic,
    }
    if deterministic:
        eager = bench.REPORT / "eager_long_result.json"
        if any(case["parity_passed"] for case in bench.read(eager)["cases"]):
            raise ValueError("The ordinary eager fallback already passed")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ValueError("Use the previously registered deterministic cuBLAS workspace")
        torch.use_deterministic_algorithms(True)
        protocol["ordinary_eager_proof_sha256"] = sha(eager)
        protocol["cublas_workspace_config"] = ":4096:8"
    elif path.exists():
        protocol.pop("deterministic_algorithms")
    if path.exists():
        if bench.read(path) != protocol:
            raise ValueError("Long eager fallback protocol changed")
    else:
        write_json(path, protocol)
    telemetry = bench.gpu_snapshot
    with patch.multiple(
        bench, load_student=prepared_student, gpu_snapshot=lambda dev: telemetry(torch.device(dev)),
        CapturedLastOnlyOutput=lambda head: head, checked=lambda: plan | {"cases": [long_case]},
        RESULT=result,
    ):
        bench.run(device)
    report = bench.read(result)
    report["eager_fallback_protocol_sha256"] = sha(path)
    write_json(result, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scale", "stage", "run", "eager_long", "deterministic_long"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if args.stage == "scale":
        prepare_scale()
    elif args.stage == "stage":
        torch.cuda.set_device(args.device)
        prepare_head(args.device)
    elif args.stage in ("eager_long", "deterministic_long"):
        eager_long(args.device, args.stage == "deterministic_long")
    else:
        telemetry = bench.gpu_snapshot
        write_json(bench.REPORT / "runtime_entry_replay.json", {
            "native_initialization_receipt_sha256": sha(RECEIPT),
            "source_sha256": sha(Path(__file__)),
            "action": "The telemetry adapter receives torch.device instead of a CUDA string. "
                      "The original frozen request, checkpoint, and timing implementation are reused.",
        })
        with patch.multiple(
            bench, load_student=prepared_student, gpu_snapshot=lambda device: telemetry(torch.device(device))
        ):
            bench.run(args.device)

from types import SimpleNamespace

import torch

from drydistill import olmo_odd_k_runtime as runtime


def test_native_serial_bf16_dispatch_requires_one_kernel():
    serial = {"cat": "kernel", "name": "cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_tn_align1",
              "args": {"grid": [80, 1, 3], "block": [256, 1, 1]}}
    assert runtime.projection_dispatch([{"cat": "gpu_memset"}, serial]) == {
        "tile": 256, "grid": [80, 1, 3], "block": [256, 1, 1]
    }
    reduce = {"cat": "kernel", "name": "cublasLt::splitKreduce_kernel", "args": {}}
    assert runtime.projection_dispatch([serial, reduce]) is None
    parallel = serial | {"name": "cutlass_75_tensorop_s1688gemm_bf16_256x128_tn_align1"}
    assert runtime.projection_dispatch([parallel]) is None


def test_cpu_loader_never_reads_cuda_bundle(monkeypatch, tmp_path):
    model = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(runtime, "load_paired_parent_vocab", lambda _path, _device: model)
    loaded = runtime.load_paired_parent_vocab_with_odd_k(tmp_path, "cpu", manifest=tmp_path / "not_present")
    assert loaded is model and loaded.odd_k_runtime is None and loaded.odd_k_status == "disabled"

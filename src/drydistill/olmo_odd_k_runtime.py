"""Opt-in, shape-certified odd K projection for native paired-parent OLMo inference."""

import ctypes
import json
import os
import re
from collections import defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from .eval_data import sha256
from .olmo_vocab_paired_parent import load_paired_parent_vocab
from .query_compact import CompactProjection

FAMILY = re.compile(r"cutlass_75_tensorop_bf16_s1688gemm_bf16_(128|256)x128_tn_align1")
ENVIRONMENT = ("CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "TORCH_BLAS_PREFER_CUBLASLT")
WORKSPACE_INTS = 4096


def math_policy():
    return {"deterministic": torch.are_deterministic_algorithms_enabled(),
            "reduced_bf16_and_split_k": list(torch._C._get_cublas_allow_bf16_reduced_precision_reduction()),
            "preferred_blas": str(torch.backends.cuda.preferred_blas_library()),
            "environment": {key: os.environ.get(key) for key in ENVIRONMENT}}


def stack_identity(device):
    from transformers import __version__ as transformers_version

    gpu = torch.cuda.get_device_properties(device)
    driver = Path("/proc/driver/nvidia/version")
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda, "transformers": transformers_version,
            "driver": driver.read_text().splitlines()[0] if driver.is_file() else None,
            "device": [gpu.name, gpu.major, gpu.minor, gpu.multi_processor_count,
                       gpu.total_memory, gpu.L2_cache_size]}


def projection_dispatch(events):
    """Accept the serial BF16 family only, including the real grid and block."""
    kernels = [entry for entry in events if entry.get("cat") == "kernel"]
    if len(kernels) != 1:
        return None
    event, = kernels
    match = FAMILY.search(event["name"])
    if match is None:
        return None
    args = event["args"]
    return {"tile": int(match[1]), "grid": args["grid"], "block": args["block"]}


def observe_native(action, trace_path, device):
    with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA)) as profile:
        result = action()
        torch.cuda.synchronize(device)
    profile.export_chrome_trace(str(trace_path))
    dispatch = projection_dispatch(json.loads(trace_path.read_text())["traceEvents"])
    return result, dispatch


class SegmentedProjection:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.segmented_k
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

    def __call__(self, hidden, weight, spec):
        # No live buffer is shared across streams, projections, or CUDA Graph private pools.
        output = hidden.new_empty((*hidden.shape[:2], weight.size(0)))
        scratch = hidden.new_empty(WORKSPACE_INTS, dtype=torch.int32)
        status = self.launch(hidden.data_ptr(), weight.data_ptr(), output.data_ptr(), scratch.data_ptr(),
                             weight.size(0), spec["grid"][2], spec["tile"],
                             torch.cuda.current_stream(hidden.device).cuda_stream)
        if status != 0:
            raise RuntimeError(f"The certified odd-K dispatch failed with CUDA/CUTLASS status {status}")
        return output


def bits_equal(x, y):
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


def supported_pair(q, k, width):
    return all(type(proj) is CompactProjection and proj.diagonal and proj.rank == 9
               and proj.out_features == proj.weight.size(1) == 4096
               and proj.weight.dtype == torch.bfloat16 and proj.weight.is_contiguous()
               and proj.weight.data_ptr() % 16 == 0 and proj.weight.device == k.weight.device
               for proj in (q, k)) and k.weight.size(0) == width + 1 and width % 2 == 1


class CertifiedOddK:
    """Model-local dispatch table. An unprepared stream always uses native K."""

    def __init__(self, model, manifest, directory):
        self.device = model.device
        self.policy = manifest["math_policy"]
        self._catalog = defaultdict(dict)
        self._streams = {}
        self._weights = {}
        self.certification = {}
        for record in manifest["shapes"]:
            shape = tuple(record["hidden_shape"])
            if shape not in ((2, 640, 4096), (2, 1280, 4096)) or shape in self._catalog:
                raise ValueError("Unexpected or duplicate odd-K manifest shape")
            library = (directory / record["binary"]).resolve()
            if library.parent != directory or sha256(library) != record["binary_sha256"]:
                raise ValueError("The certified CUDA binary differs from its manifest")
            kernel = SegmentedProjection(library)
            for entry in record["layers"]:
                i, spec = entry["layer"], entry["dispatch"]
                attention = model.model.layers[i].self_attn
                if not supported_pair(attention.q_proj, attention.k_proj, entry["width"]):
                    continue
                width = entry["width"]
                if (i in self._catalog[shape] or spec["tile"] not in (128, 256)
                        or not 1 <= spec["grid"][2] <= 4 or width % 2 != 1):
                    raise ValueError("Unexpected serial odd-K launch specification")
                projection = attention.k_proj
                self._weights[i] = (projection, projection.weight, projection.weight._version)
                self._catalog[shape][i] = (kernel, spec)

        for i, (projection, _, _) in self._weights.items():
            original = projection.forward

            def forward(hidden, i=i, projection=projection, original=original):
                certified = self._resolve(i, projection, hidden)
                if certified is None:
                    return original(hidden)
                kernel, spec = certified
                thin = kernel(hidden, projection.weight[:-1], spec)
                keep = projection.keep.numel()
                projected = thin.new_zeros((*thin.shape[:-1], projection.out_features))
                projected.index_copy_(-1, projection.keep, thin[..., :keep])
                energy = thin[..., keep:].float().square().sum(-1)
                energy = energy + hidden.float().square() @ projection.weight[-1].float().square()
                projected[..., projection.energy_slot] = energy.sqrt().to(projected.dtype)
                return projected

            projection.forward = forward

    def _resolve(self, layer, projection, hidden):
        if (projection.training or torch.is_grad_enabled() or torch.is_autocast_enabled("cuda")
                or hidden.dtype != torch.bfloat16
                or hidden.device != self.device or not hidden.is_contiguous() or hidden.data_ptr() % 16):
            return None
        shape = tuple(hidden.shape)
        if layer not in self._catalog.get(shape, {}):
            return None
        _, weight, version = self._weights[layer]
        if projection.weight is not weight or weight._version != version or math_policy() != self.policy:
            return None
        if torch.cuda.current_device() != self.device.index:
            return None
        stream = torch.cuda.current_stream(self.device)
        prepared = self._streams.get(stream)
        if prepared is None:
            return None
        capture = torch.cuda.is_current_stream_capturing()
        if (shape, layer, capture) not in prepared:
            return None
        return self._catalog[shape][layer]

    @torch.inference_mode()
    def prepare_stream(self, *, graph=False):
        """Certify the current stream before use, outside graph capture."""
        stream = torch.cuda.current_stream(self.device)
        if torch.cuda.is_current_stream_capturing() or math_policy() != self.policy:
            raise ValueError("Prepare an uncaptured stream under the frozen deterministic BF16 policy")
        if graph and stream == torch.cuda.default_stream(self.device):
            raise ValueError("Prepare CUDA Graph kernels on their actual nondefault capture stream")
        passing = set()
        notes = {}
        with TemporaryDirectory(prefix="drydistill-odd-k-") as temp:
            trace = Path(temp) / "kernel.json"
            random = torch.Generator(device=self.device).manual_seed(202612192115)
            for shape, layers in self._catalog.items():
                hidden = torch.randn(shape, generator=random, dtype=torch.bfloat16, device=self.device)
                checked = {}
                for layer, (engine, expected) in layers.items():
                    projection, original, _ = self._weights[layer]
                    if projection.weight is not original:
                        continue
                    weight = original[:-1]
                    F.linear(hidden, weight)
                    native, actual = observe_native(partial(F.linear, hidden, weight), trace, self.device)
                    exact = actual == expected and bits_equal(native, engine(hidden, weight, expected))
                    record = {"native_dispatch": actual, "passed": exact}
                    if exact:
                        passing.add((shape, layer, False))
                    if exact and graph:
                        captured = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(captured, stream=stream):
                            output = F.linear(hidden, weight)
                        _, captured_dispatch = observe_native(captured.replay, trace, self.device)
                        exact = captured_dispatch == expected and bits_equal(native, output)
                        record["graph_dispatch"] = captured_dispatch
                        record["graph_passed"] = exact
                        if exact:
                            passing.add((shape, layer, True))
                    checked[layer] = record
                notes[str(shape)] = checked
        self._streams[stream] = frozenset(passing)
        self.certification[str(stream.cuda_stream)] = notes
        return notes


def load_paired_parent_vocab_with_odd_k(path, device, *, manifest=None):
    """Load the normal checkpoint and optionally certify the registered K kernels."""
    # Access to a Tensor's version counter is needed to reject later weight mutations.
    with torch.inference_mode(False):
        model = load_paired_parent_vocab(path, device)
    model.odd_k_runtime = None
    model.odd_k_status = "disabled"
    if manifest is None or model.device.type != "cuda" or torch.version.hip is not None:
        return model
    manifest = Path(manifest).resolve()
    record = json.loads(manifest.read_text())
    if record["schema"] != 1 or record["stack"] != stack_identity(model.device) or record["math_policy"] != math_policy():
        model.odd_k_status = "unverified CUDA stack or math policy"
        return model
    if (sum(p.numel() for p in model.parameters()) != record["parameters"]
            or any(not (Path(path) / filename).is_file() or sha256(Path(path) / filename) != digest
                   for filename, digest in record["model_sha256"].items())):
        model.odd_k_status = "checkpoint does not match the certified identity"
        return model
    with torch.cuda.device(model.device):
        runtime = CertifiedOddK(model, record, manifest.parent)
        runtime.prepare_stream()
    model.odd_k_runtime = runtime
    model.odd_k_status = "certified per stream and shape"
    return model

"""Explicit FP32/BF16 split-K workspace and ordered reduction for OLMo 32B."""

import ctypes

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16(x):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }",
        constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit(do_not_specialize=["rows", "width", "pitch"])
def _reduce(workspace, output, rows, width, pitch, PARTS: tl.constexpr, ORDER: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < rows * width
    offset = i // width * pitch + i % width
    stride = rows * pitch
    result = tl.full((BLOCK,), 0., tl.float32)
    for p in tl.static_range(PARTS):
        if ORDER == "reverse":
            j = PARTS - 1 - p
        else:
            j = p
        v = tl.load(workspace + j * stride + offset, live, other=0).to(tl.float32)
        result = result + v
        if ORDER == "bf16_forward":
            result = _round_bf16(result)
    tl.store(output + i, result, live)


class ParallelSplit:
    def __init__(self, binary):
        self.handle = ctypes.CDLL(str(binary))
        self.call = self.handle.parallel_split_projection
        self.call.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        self.call.restype = ctypes.c_int

    def workspace(self, x, w, n, parts, span, precision, packed):
        rows = x.numel() // x.shape[-1]
        pitch = (n + 7) // 8 * 8 if packed else n
        bf16 = precision == "bf16"
        work = x.new_empty((parts, rows, pitch), dtype=torch.bfloat16 if bf16 else torch.float32)
        with torch.cuda.device(x.device):
            status = self.call(x.data_ptr(), w.data_ptr(), work.data_ptr(), rows, pitch,
                               x.shape[-1], parts, span, int(bf16), int(packed),
                               torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(f"Parallel split-K launch failed for rows={rows}, pitch={pitch}, span={span}: {status}")
        return work

    def reduce(self, work, shape, n, order):
        parts, rows, pitch = work.shape
        output = torch.empty((*shape, n), device=work.device, dtype=torch.bfloat16)
        with torch.cuda.device(work.device):
            _reduce[(triton.cdiv(rows*n, 256),)](work, output, rows, n, pitch, parts, order, 256,
                                                 enable_fp_fusion=False)
        return output

    def project(self, x, w, n, parts, span, precision, packed, order):
        partial = self.workspace(x, w, n, parts, span, precision, packed)
        return self.reduce(partial, x.shape[:-1], n, order)

"""Exact sparse and fixed-shape input lookups for two-parent OLMo embeddings."""

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import linear

from .olmo_parent_sparse_prefill import ParentSparsePrefill
from .olmo_vocab_paired_parent import PairedParentResidualInput


@triton.jit
def _factors(ids, mapping, coefficients, all_rows, one_row,
             BATCH: tl.constexpr, EXACT: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    row0 = tl.load(mapping + tl.load(ids))
    k0 = tl.maximum(row0 - EXACT, 0)
    a = tl.load(coefficients + k0 * RANK + col, col < RANK, 0)
    tl.store(all_rows + col, a, col < RANK)
    if BATCH == 2:
        row1 = tl.load(mapping + tl.load(ids + 1))
        k1 = tl.maximum(row1 - EXACT, 0)
        b = tl.load(coefficients + k1 * RANK + col, col < RANK, 0)
        tl.store(all_rows + RANK + col, b, col < RANK)
        tl.store(one_row + col, tl.where(row0 >= EXACT, a, b), col < RANK)


@triton.jit
def _add_two_parents(value, dense, p0, p1, alpha, beta, exact, use_tail, col,
                     WIDTH: tl.constexpr):
    first = tl.load(dense + tl.where(use_tail, p0, exact) * WIDTH + col, col < WIDTH, 0)
    second = tl.load(dense + p1 * WIDTH + col, use_tail & (col < WIDTH), 0)
    # Match the native FP32 arithmetic and its single final BF16 rounding.
    reconstructed = (value.to(tl.float32) + alpha * first.to(tl.float32)) + beta * second.to(tl.float32)
    return tl.where(use_tail, reconstructed.to(tl.bfloat16), first)


@triton.jit
def _restore_fixed(ids, mapping, dense, residual, single, parents, gain, parents2, gain2, output,
                   BATCH: tl.constexpr, EXACT: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(mapping + tl.load(ids + batch))
    local = row - EXACT
    tail = row >= EXACT
    p = tl.load(parents + local, tail, 0).to(tl.int64)
    t = tl.load(gain + local, tail, 0).to(tl.float32)
    p2 = tl.load(parents2 + local, tail, 0).to(tl.int64)
    t2 = tl.load(gain2 + local, tail, 0).to(tl.float32)
    x = tl.load(residual + batch * WIDTH + col, col < WIDTH, 0)
    if BATCH == 2:
        other = tl.load(mapping + tl.load(ids + (1 - batch)))
        one = tl.load(single + col, col < WIDTH, 0)
        x = tl.where(other >= EXACT, x, one)
    value = _add_two_parents(x,dense,p,p2,t,t2,row,tail,col,WIDTH)
    tl.store(output + batch * WIDTH + col,value,col < WIDTH)


@triton.jit
def _restore_sparse(meta, dense, residual, parents, gain, parents2, gain2, output,
                    TOKENS: tl.constexpr, EXACT: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(meta + token)
    tail = row >= EXACT
    local = row - EXACT
    ordinal = tl.load(meta + TOKENS + token, tail, 0)
    p = tl.load(parents + local, tail, 0).to(tl.int64)
    t = tl.load(gain + local, tail, 0).to(tl.float32)
    p2 = tl.load(parents2 + local, tail, 0).to(tl.int64)
    t2 = tl.load(gain2 + local, tail, 0).to(tl.float32)
    x = tl.load(residual + ordinal * WIDTH + col, tail & (col < WIDTH), 0)
    value = _add_two_parents(x,dense,p,p2,t,t2,row,tail,col,WIDTH)
    tl.store(output + token * WIDTH + col,value,col < WIDTH)


class FixedPairedParentInput(nn.Module):
    """Retain the native one- or two-tail-row BF16 GEMM at a fixed batch shape."""

    def __init__(self, original):
        super().__init__()
        if not isinstance(original, PairedParentResidualInput):
            raise TypeError("Expected the native two-parent vocabulary")
        self.original = original

    @property
    def weight(self):
        return self.original.weight

    def forward(self, ids):
        original = self.original
        if ids.shape not in ((1,1),(2,1)) or not ids.is_cuda or not ids.is_contiguous():
            return original(ids)
        tail = original.tail
        batch = ids.shape[0]
        exact,width = original.weight.shape
        rank = tail.coefficients.shape[1]
        rows = tail.coefficients.new_empty((batch,rank))
        one = tail.coefficients.new_empty((1,rank)) if batch == 2 else rows
        _factors[(1,)](ids,tail.logical_rows,tail.coefficients,rows,one,batch,exact,rank,triton.next_power_of_2(rank))
        residual = linear(rows,tail.basis.T)
        single = linear(one,tail.basis.T) if batch == 2 else residual
        result = residual.new_empty((batch,1,width))
        block = 512
        _restore_fixed[(batch,triton.cdiv(width,block))](
            ids,tail.logical_rows,original.weight,residual,single,original.parents,original.gain,
            original.second_parents,original.second_gain,result,batch,exact,width,block,enable_fp_fusion=False,
        )
        return result


class PairedParentSparsePrefill(ParentSparsePrefill):
    """Move only the CPU tokenizer metadata and keep native nonzero-row GEMM size."""

    def __init__(self, original, shape):
        if not isinstance(original, PairedParentResidualInput):
            raise TypeError("Expected the native two-parent vocabulary")
        super().__init__(original,shape)

    @torch.inference_mode()
    def __call__(self, tokens):
        if (tuple(tokens.shape) != self.shape or tokens.device.type != "cpu" or tokens.dtype != torch.long
                or torch.cuda.current_stream(self.device) != self.stream):
            raise ValueError("Expected fixed CPU tokenizer IDs on the original runtime stream")
        if self.pending_copy:
            self.copy_done.synchronize()
        packed = self.metadata_cpu.numpy()
        mapped = self.lookup[tokens.numpy().reshape(-1)]
        positions = np.flatnonzero(mapped >= self.exact)
        count = len(positions)
        packed[0] = mapped
        packed[1,positions] = np.arange(count)
        packed[2,:count] = mapped[positions] - self.exact
        self.metadata_gpu.copy_(self.metadata_cpu,non_blocking=True)
        self.copy_done.record()
        self.pending_copy = True

        m = self.original
        tail = m.tail
        residual = linear(tail.coefficients.index_select(0,self.metadata_gpu[2,:count]),tail.basis.T) if count else tail.weight
        output = tail.weight.new_empty((*self.shape,self.width))
        block = 512
        _restore_sparse[(mapped.size,triton.cdiv(self.width,block))](
            self.metadata_gpu,tail.weight,residual,m.parents,m.gain,m.second_parents,m.second_gain,
            output,mapped.size,self.exact,self.width,block,enable_fp_fusion=False,
        )
        return output

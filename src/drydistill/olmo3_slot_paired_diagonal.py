"""Keep native B1 energy reductions while sharing hidden reads between Q and K."""

import ctypes

import torch

from . import olmo3_slot_prefill_rotary as geometry
from .olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary, _RankPair


class PairedDiagonalKernel:
    def __init__(self, binary, device):
        self.device = torch.device(device)
        self.library = ctypes.CDLL(str(binary))
        self.launch = self.library.olmo3_slot_paired_diagonal
        self.launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

    def __call__(self, hidden, diagonal, thin=None, keep=None):
        if (hidden.dtype != torch.bfloat16 or hidden.device != self.device or not hidden.is_contiguous()
                or hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[2] != geometry.WIDTH):
            raise ValueError("The paired diagonal kernel requires native contiguous OLMo 3 B1 activations")
        rows = hidden.shape[1]
        energy = tuple(hidden.new_empty((1, rows), dtype=torch.float32) for _ in range(2))
        rank = tuple(torch.empty_like(e) for e in energy) if thin is not None else (None, None)
        pitch = tuple(t.stride(-2) for t in thin) if thin is not None else (0, 0)
        keep = keep if thin is not None else (0, 0)
        tensors = (hidden, *diagonal, *energy, *(thin or (None, None)), *rank)
        status = self.launch(*(t.data_ptr() if t is not None else None for t in tensors),
                             rows, *pitch, *keep, torch.cuda.current_stream(self.device).cuda_stream)
        if status:
            raise RuntimeError(f"Paired diagonal kernel launch failed with CUDA status {status}")
        return energy, rank


class _PairedDiagonalPair(_RankPair):
    def __init__(self, attention, kernel, diagonal_kernel, lengths):
        super().__init__(attention, kernel)
        self.diagonal_kernel = diagonal_kernel
        self.lengths = lengths
        self.paired_diagonal_calls = 0

    def normalized(self, hidden):
        if hidden.shape[1] not in self.lengths or not self.kernel.uses(hidden, self.position):
            return super().normalized(hidden)
        thin = tuple(geometry.F.linear(hidden, weight) for weight in self.weights)
        diagonal, rank = self.diagonal_kernel(hidden, self.diagonal, thin, self.active)
        out = tuple(torch.empty_like(hidden) for _ in thin)
        self.kernel(thin, self.inverse, rank, diagonal, self.gain, out, self.position, self.slots, self.eps, dense=False)
        self.rotated = out
        self.calls += 1
        self.fused_calls += 1
        self.paired_diagonal_calls += 1
        return out


class PairedDiagonalPrefill(Rank8SlotPrefillRotary):
    """Opt in only after the native FP32 diagonal reductions are qualified at a length."""

    @torch.inference_mode()
    def __init__(self, model, kernel, diagonal_kernel, lengths):
        if (not kernel.supported or not kernel.cooperative or model.training or model.device != kernel.device
                or diagonal_kernel.device != kernel.device or model.config.model_type != "olmo3"):
            raise ValueError("Expected the qualified H100 native-order OLMo 3 prefill")
        self.attentions = [layer.self_attn for layer in model.model.layers]
        self.pairs = [_PairedDiagonalPair(attention, kernel, diagonal_kernel, lengths)
                      for attention in self.attentions]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            tensor.nbytes for pair in self.pairs
            for tensor in (*pair.diagonal, *pair.inverse, *pair.gain)
        )

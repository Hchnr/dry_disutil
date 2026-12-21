"""Call the fixed split-K kernels and retain only the original logical columns."""

import ctypes

import torch


class VectorSplit:
    def __init__(self, binary):
        self.handle = ctypes.CDLL(str(binary))
        self.call = self.handle.vector_split_projection
        self.call.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        self.call.restype = ctypes.c_int

    @staticmethod
    def packed(weight, n):
        width = (n + 7) // 8 * 8
        matrix = weight.new_zeros((max(width, weight.shape[0]), weight.shape[1]))
        matrix[:weight.shape[0]].copy_(weight)
        return matrix

    def project(self, hidden, weight, n, tile, parts, store):
        width = (n + 7) // 8 * 8 if store == 8 else n
        d = hidden.shape[-1]
        m = hidden.numel() // d
        out = hidden.new_empty((*hidden.shape[:-1], width))
        workspace = torch.empty(((m + tile - 1) // tile) * ((width + 127) // 128),
                                dtype=torch.int32, device=hidden.device)
        with torch.cuda.device(hidden.device):
            status = self.call(hidden.data_ptr(), weight.data_ptr(), out.data_ptr(), workspace.data_ptr(),
                               m, width, d, parts, tile, store, torch.cuda.current_stream(hidden.device).cuda_stream)
        if status:
            raise RuntimeError(f"Fixed split-K kernel rejected {m}x{width}x{d}, tile {tile}, parts {parts}: {status}")
        return out[..., :n].contiguous() if width != n else out

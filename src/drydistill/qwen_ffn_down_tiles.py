"""Load Qwen's physical BF16 down-tile compression using native GEMM."""

from pathlib import Path

from accelerate import init_empty_weights
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
import triton
import triton.language as tl

from .qwen_input_complement import attach_input_complement
from .qwen_morphology_tail_residual import MorphologyTailOutput
from .qwen_rank128_compact_value import install_modules
from .qwen_vocab_subspace import SubspaceInput,restore_subspace_vocabulary


TILE=16
INDICES="down_tile_indices.safetensors"


@triton.jit
def _unpack(Packed,Lookup,Out,N:tl.constexpr,T:tl.constexpr,BLOCK:tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    rank = tl.load(Lookup+i//T,i<N,other=-1)
    p = rank*T + i%T
    values = tl.load(Packed+p,(i<N)&(rank>=0),other=0)
    tl.store(Out+i,values,i<N)


class PackedBF16Down(nn.Module):
    """Physically store remaining scalar blocks and reconstruct only for native GEMM."""

    def __init__(self,hidden,intermediate,removed,device=None):
        super().__init__()
        total=hidden*intermediate
        groups=(total+TILE-1)//TILE
        remove=removed.long()
        if not len(remove) or not torch.equal(remove,remove.unique(sorted=True)) or remove.min()<0 or remove.max()>=total//TILE:
            raise ValueError("Expected distinct complete physical removed down tiles")
        mask=torch.ones(groups,dtype=torch.bool)
        mask[remove.cpu()]=False
        step=torch.cumsum(mask.to(torch.int32),0,dtype=torch.int32)-1
        step.masked_fill_(~mask,-1)
        self.register_buffer("packed_index",step,persistent=False)
        self.weight=nn.Parameter(torch.empty(total-TILE*len(remove),dtype=torch.bfloat16,device=device),requires_grad=False)
        self.in_features=intermediate
        self.out_features=hidden

    def materialize(self):
        n=self.out_features*self.in_features
        if self.weight.is_cuda:
            full=self.weight.new_empty((self.out_features,self.in_features))
            _unpack[(triton.cdiv(n,1024),)](self.weight,self.packed_index,full,n,TILE,1024)
            return full
        ids=torch.arange(n)
        group=self.packed_index[ids//TILE]
        return self.weight[(group.clamp_min(0).long()*TILE+ids%TILE)].masked_fill(
            group<0,0).view(self.out_features,self.in_features)

    def forward(self,hidden):
        return F.linear(hidden,self.materialize())


@torch.inference_mode()
def load_ffn_down_tiles(path,device,native_vocab_state):
    """Combine saved sparse down weights, variable FFN widths and original GQA/V."""

    path=Path(path)
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    widths=cfg.intermediate_sizes
    by_layer=load_file(path/INDICES)
    if cfg.model_type!="qwen2" or not cfg.tie_word_embeddings or len(widths)!=cfg.num_hidden_layers:
        raise ValueError("Unsupported shape for Qwen down-tile compression")
    with init_empty_weights(include_buffers=False):
        model=AutoModelForCausalLM.from_config(cfg,attn_implementation="sdpa")
        for i,(layer,width) in enumerate(zip(model.model.layers,widths,strict=True)):
            mlp=layer.mlp
            if width!=cfg.intermediate_size:
                mlp.gate_proj=nn.Linear(cfg.hidden_size,width,bias=False,device="meta")
                mlp.up_proj=nn.Linear(cfg.hidden_size,width,bias=False,device="meta")
                mlp.down_proj=nn.Linear(width,cfg.hidden_size,bias=False,device="meta")
                mlp.intermediate_size=width
            if str(i) in by_layer:
                mlp.down_proj=PackedBF16Down(cfg.hidden_size,width,by_layer[str(i)],device="meta")
        install_modules(model,cfg.compact_value)
    state=load_file(path/"model.safetensors")
    missing,unexpected=model.load_state_dict(state,strict=False,assign=True)
    if set(missing)!={"lm_head.weight"} or unexpected or any(t.dtype!=torch.bfloat16 for t in state.values()):
        raise ValueError("Compact down vocabulary backbone differs from saved BF16 state")
    model.tie_weights()
    model.generation_config=GenerationConfig.from_pretrained(path,local_files_only=True)
    model=model.to(device).eval()
    model=restore_subspace_vocabulary(model,path)
    stage=load_file(native_vocab_state,device=device)
    vocab=model.get_input_embeddings()
    coef=nn.Parameter(stage["coefficients"],requires_grad=False)
    model.set_input_embeddings(SubspaceInput(vocab.weight,vocab.basis,coef,vocab.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(vocab.weight,vocab.basis,coef,vocab.logical_rows,
        stage["directions"],stage["indices"],stage["correction"]))
    attach_input_complement(model)
    return model.eval()

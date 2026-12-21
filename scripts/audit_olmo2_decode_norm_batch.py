"""Locate a rejected B2 joint reduction on the exact same projected tensors."""

import argparse
import os
from statistics import median

import torch
import torch.nn.functional as F

from bench_olmo2_decode_fusion import bitwise
from bench_olmo2_decode_norm_batch import BATCH, B2Graph, LOCK, OUT, ROOT, WORKSPACE, first_inputs, freeze
from olmo2_physical_qk_alignment import read
from scripts.olmo2_plane_validation import load_checkpoint

from drydistill.compact_decode_norm_batch import _BatchPair, _normalize_both, _square_both
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from scripts.bench_olmo2_whole_graph import PATHS


def paired_measure(functions, device):
    graphs, arrays = {}, {}
    caller = torch.cuda.current_stream(device)
    for label, func in functions.items():
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(caller)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(3):
                func()
        caller.wait_stream(stream)
        with torch.cuda.graph(graph,stream=stream):
            arrays[label] = func()
        graphs[label] = graph
    rows = []
    order = tuple(graphs)
    for i in range(9):
        result = {}
        for label in (order if i%2==0 else tuple(reversed(order))):
            start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(32):
                graphs[label].replay()
            end.record()
            end.synchronize()
            result[label] = start.elapsed_time(end)/32
        rows.append(result)
    return {"rows_ms":rows,"median_ms":{k:median(row[k] for row in rows) for k in graphs}}


@torch.inference_mode()
def run(device):
    plan, parent, cases = freeze()
    comparison = read(OUT)
    if "gpu_final" not in comparison:
        raise ValueError("Complete the previous fixed B2 run first")
    planned = comparison["modes"]["joint_reductions"]
    losses = {name:[(int(layer),side) for layer,items in row["layer_normalized_bitwise"].items()
                    for side,v in enumerate(items) if not v]
              for name,row in planned["cases"].items()}
    losses = {name:items for name,items in losses.items() if items}
    if not losses:
        raise ValueError("No joint-reduction disagreement to explain")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    path = PATHS["physical"]
    if sha256(path/"mapping.json") != parent["checkpoint_receipts"]["physical"]:
        raise ValueError("The source student changed")
    model = load_checkpoint(path,device)
    decoder = B2Graph(model)
    scope = CompactPrefillRows(model).active
    all_out = {}
    for name, lost in losses.items():
        prefix,suffix = cases[name]
        token = torch.tensor([[x[0]] for x in suffix],device=device)
        position = torch.full((BATCH,),len(prefix[0]),dtype=torch.int32,device=device)
        hidden_by_layer = first_inputs(model,decoder,prefix,token,position,scope)
        for layer_id, failed_side in lost:
            attn = model.model.layers[layer_id-1].self_attn
            pair = _BatchPair(attn,joint_reductions=False)
            hidden = hidden_by_layer[layer_id-1]
            thin = tuple(F.linear(hidden,w) for w in pair.weights)
            square = hidden.float().square()
            energy = tuple(((x[...,n:].float().square().sum(-1)) + (square @ d)).sqrt().to(hidden.dtype)
                           for x,n,d in zip(thin,pair.active,pair.diagonal,strict=True))
            squares = hidden.new_empty((2,BATCH,1,pair.width),dtype=torch.float32)
            stride = tuple(x.shape[-1] for x in thin)
            grid = 2,BATCH,pair.width//512
            _square_both[grid](*thin,*pair.inverse,*energy,squares,*stride,*pair.slots,BATCH,pair.width,512)
            var_sep = torch.stack([x.mean(-1,keepdim=True) for x in squares])
            var_joint = squares.mean(-1,keepdim=True)

            def separate():
                return tuple((x.mean(-1,keepdim=True)+e).rsqrt() for x,e in zip(squares,pair.eps,strict=True))

            def joint():
                return (squares.mean(-1,keepdim=True)+pair.eps[0]).rsqrt().unbind(0)

            def apply(scales):
                out = tuple(torch.empty_like(hidden) for _ in energy)
                _normalize_both[grid](
                    *thin,*pair.inverse,*energy,*scales,*pair.gain,*out,*stride,*pair.slots,pair.width,512,
                    enable_fp_fusion=False,
                )
                return out

            scale_sep,scale_joint = separate(),joint()
            y_sep,y_joint = apply(scale_sep),apply(scale_joint)
            ref = pair.direct(hidden)
            if not all(bitwise(a,b) for a,b in zip(ref,y_sep,strict=True)):
                raise ValueError("The replay did not match the admitted separate B2 runtime")
            delta = []
            for i,(a,b) in enumerate(zip(y_sep,y_joint,strict=True)):
                changed = (a.view(torch.int16)!=b.view(torch.int16)).nonzero()
                delta.append({"projection":("q","k")[i],"changed_elements":len(changed),
                              "max_absolute_delta":float((a.float()-b.float()).abs().max()),
                              "first_examples":[{"row":int(r),"coordinate":int(c),
                                  "native":float(a[r,0,c]),"joint":float(b[r,0,c])}
                                  for r,_,c in changed[:8]]})
            if delta[failed_side]["changed_elements"]==0:
                raise ValueError("The originally observed failure was not reproduced")
            all_out[f"{name}/layer_{layer_id}"] = {
                "FP32_variance_native":var_sep.squeeze().tolist(),"FP32_variance_joint":var_joint.squeeze().tolist(),
                "variance_abs_difference":(var_joint-var_sep).abs().squeeze().tolist(),
                "scales_native":torch.stack(scale_sep).squeeze().tolist(),"scales_joint":torch.stack(scale_joint).squeeze().tolist(),
                "normalized_differences":delta,"isolated_variance_and_rsqrt_timing":paired_measure(
                    {"separate":separate,"joint":joint},device),
                "shared": "Same materialized Q/K GEMMs, rank sums, diagonal FP32 dots, BF16 energy slots and FP32 coordinate squares.",
            }
    path = ROOT/"joint_reduction_audit.json"
    save(path,{"protocol_sha256":sha256(LOCK),"comparison_sha256":sha256(OUT),"cases":all_out})
    print(path,sha256(path),all_out,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:4")
    opts = parser.parse_args()
    torch.set_num_threads(4)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=WORKSPACE:
        raise ValueError("Use the frozen CUDA workspace")
    run(torch.device(opts.device))

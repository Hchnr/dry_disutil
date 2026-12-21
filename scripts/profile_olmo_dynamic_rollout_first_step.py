"""Locate the first native SDPA divergence after same-shape OLMo CUDA capture."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_dynamic_rollout import LOCK as PARENT_LOCK, OUT as PARENT_OUT, ROOT, freeze as parent_freeze
from bench_qwen15b_compiled_subspace import graph_trace, parity
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import read, seal, verify

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import CapturedDynamicDecode

LOCK, OUT = ROOT / "first_step_protocol.json", ROOT / "first_step_result.json"


def freeze():
    prior = parent_freeze()
    result = read(PARENT_OUT)
    if result["protocol_sha256"] != sha256(PARENT_LOCK) or any(x["qualified"] for x in result["cases"]):
        raise ValueError("Expected original two-batch negative rollout evidence")
    files = [Path(__file__),PARENT_LOCK,PARENT_OUT,Path("src/drydistill/qwen_vocab_subspace_runtime.py")]
    return seal(LOCK,{
        "source_sha256":{str(p):sha256(p) for p in files},
        "teacher":prior["teacher"],
        "cases":prior["cases"],
        "method":"On the unchanged teacher, reproduce first-token difference with a one-step DynamicCache graph. "
                 "Compare first-layer Q/K/V after RoPE and KV append and actual native SDPA outputs. Then "
                 "capture the SDPA call alone on the same native tensor pointers, compare bit patterns and "
                 "inspect the backend choice, CUDA dispatch and their storage strides. No latency benchmark.",
    })


def compare(x,y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return {"a_shape":list(x.shape),"b_shape":list(y.shape),"a_dtype":str(x.dtype),"b_dtype":str(y.dtype)}
    bits_type = torch.int16 if x.dtype == torch.bfloat16 else None
    a,b = (x.view(bits_type),y.view(bits_type)) if bits_type else (x,y)
    return {"shape":list(x.shape),"a_stride":list(x.stride()),"b_stride":list(y.stride()),
            "bitwise":bool(a.equal(b)),"different":int((a!=b).sum()),"elements":a.numel(),
            "max_abs":float((x.float()-y.float()).abs().max())}


@contextmanager
def inspect_first_layer(model):
    original = F.scaled_dot_product_attention
    seen = []
    step = -1

    def toplevel(*unused):
        nonlocal step
        step = 0

    def audited(query,key,value,**kwargs):
        nonlocal step
        out = original(query,key,value,**kwargs)
        if query.shape[2] == 1 and step == 0:
            seen.append(((query,key,value),kwargs,out))
        step += 1
        return out

    handle = model.model.register_forward_pre_hook(toplevel)
    try:
        F.scaled_dot_product_attention = audited
        yield seen
    finally:
        F.scaled_dot_product_attention = original
        handle.remove()


def native_choice(qkv, kwargs):
    try:
        choice = torch._fused_sdp_choice(*qkv,**kwargs)
        return {"id":choice, "name":str(torch.nn.attention.SDPBackend(choice))}
    except (TypeError,RuntimeError,ValueError) as exc:
        return {"error":str(exc)}


def capture_sdpa(qkv, kwargs, device):
    fn = lambda: F.scaled_dot_product_attention(*qkv,**kwargs)
    side = torch.cuda.Stream(device=device)
    parent = torch.cuda.current_stream(device)
    side.wait_stream(parent)
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    parent.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    choice = None
    with torch.cuda.graph(graph,stream=side):
        result = fn()
        choice = native_choice(qkv,kwargs)
    graph.replay()
    torch.cuda.synchronize(device)
    return graph,result,choice


def kernel_names(fn,device):
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize(device)
        return {"gpu":[e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA],
                "sdpa_aten":[e.name for e in p.events() if e.name.startswith("aten::") and "attention" in e.name]}
    except RuntimeError as exc:
        return {"error":str(exc)}


def kwargs_report(kwargs):
    return {name:{"shape":list(value.shape),"stride":list(value.stride()),"dtype":str(value.dtype)}
            if isinstance(value,torch.Tensor) else value for name,value in kwargs.items()}


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    protocol = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    state = {"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":{}}
    spec = protocol["teacher"]
    for name, digest in spec["sha256"].items():
        verify(Path(spec["path"])/name,digest)
    model = load_checkpoint(Path(spec["path"]),device)
    with olmo_layer_rope(model):
        for name, case in protocol["cases"].items():
            n = case["length"]
            ids = torch.tensor(case["measured"]["ids"][:n],device=device)[None]
            seed = torch.tensor(case["seed"]["ids"][:n],device=device)[None]
            token = torch.tensor(case["measured"]["ids"][n:n+1],device=device).view(-1,1,1)
            with inspect_first_layer(model) as got:
                baseline = wall_token_trace_with_one(model,ids,token)
            native_qkv,native_kw,native_out = got[0]
            with inspect_first_layer(model) as got:
                step = CapturedDynamicDecode(model,seed,1)
            captured_qkv,captured_kw,captured_out = got[-1]
            replay = graph_trace(step,model,ids,token)
            proof = parity(baseline,replay)
            first = {"parity":proof,"reentrant_first_layer":{}}
            for key,a,b in zip(("q","k","v"),native_qkv,captured_qkv,strict=True):
                first["reentrant_first_layer"][key] = compare(a,b)
            first["reentrant_first_layer"]["sdpa"] = compare(native_out,captured_out)
            first["sdpa_kwargs"] = {"native":kwargs_report(native_kw),"captured":kwargs_report(captured_kw)}
            if isinstance(native_kw.get("attn_mask"),torch.Tensor) and isinstance(captured_kw.get("attn_mask"),torch.Tensor):
                first["reentrant_first_layer"]["mask"] = compare(native_kw["attn_mask"],captured_kw["attn_mask"])
            native_direct = lambda:F.scaled_dot_product_attention(*native_qkv,**native_kw)
            original_direct = native_direct()
            graph, direct_out, captured_choice = capture_sdpa(native_qkv,native_kw,device)
            first["direct_sdpa"] = {
                "native_backend":native_choice(native_qkv,native_kw),"graph_backend":captured_choice,
                "same_native_call":compare(native_out,original_direct),
                "same_pointers_eager_vs_graph":compare(original_direct,direct_out),
                "eager_kernel":kernel_names(native_direct,device),"graph_kernel":kernel_names(graph.replay,device),
            }
            state["cases"][name] = first
            save(OUT,state)
            print(name, first["reentrant_first_layer"],first["direct_sdpa"],flush=True)
    state["gpu_final"] = gpu_snapshot(device)
    save(OUT,state)


def wall_token_trace_with_one(model, prefix, token):
    from drydistill.qwen_vocab_subspace_runtime import without_eos
    first = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
    wanted = model(input_ids=token[0],past_key_values=first.past_key_values,use_cache=True,logits_to_keep=1)
    return (
        torch.stack((first.logits,wanted.logits)),
        torch.stack((without_eos(first.logits,model.config.eos_token_id),
                     without_eos(wanted.logits,model.config.eos_token_id))),
        wanted.past_key_values,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:2")
    run(torch.device(parser.parse_args().device))

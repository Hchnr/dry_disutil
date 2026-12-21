"""Attribute the accepted OLMo 3 graph-to-graph latency in the native SDPA entry."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_mask_exact_rollout import LOCK as SOURCE_LOCK, OUT as SOURCE_RESULT
from bench_olmo_vocab_tail_qk_transfer import relative
from bench_olmo_vocab_tail_sides import qualify
from bench_qwen15b_compiled_subspace import graph_trace, measure, parity
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import read, seal, verify

from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput

ROOT = SOURCE_LOCK.parent.with_name("olmo3_vocab_tail_graph_decode_profile")
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
SL = "0d077fecdbd49bd0967ad896a05c4196f9722923178532a48b181bd09d8887ff"
SR = "3f029d146922ef94f39767820f221b68f1cf53e8a619d0d9ad3dc1ace963b58c"
ARMS = ("teacher","student","teacher_marked","student_marked")
ROTATIONS = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = tuple(o for x in ROTATIONS for o in (x,x[::-1]))
LAYERS = (0,15,31)


def freeze():
    verify(SOURCE_LOCK,SL)
    verify(SOURCE_RESULT,SR)
    source = read(SOURCE_LOCK)
    proof = read(SOURCE_RESULT)
    if proof["protocol_sha256"] != SL or not all(x["qualified"] for x in proof["cases"]):
        raise ValueError("Need the accepted exact same native-mask four-arm controlled result")
    f = (Path(__file__),SOURCE_LOCK,SOURCE_RESULT,Path("src/drydistill/olmo3_dynamic_rollout.py"),
         Path("src/drydistill/qwen_vocab_subspace_runtime.py"))
    ROOT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK,{
        **{key:source[key] for key in ("teacher","student","cases","steps_including_first","bootstrap")},
        "source_sha256":{str(p):sha256(p) for p in f},
        "orders":[list(o) for o in ORDERS],
        "local_layers_one_based":[i+1 for i in LAYERS],
        "precision":"Require same captured graphs with and without external events, all forced and free BF16 "
                    "vectors, IDs and occupied KV. Use unchanged native SDPA mask restoration for both.",
        "phases":"Mark first decode increment inside 31-step graph just before layer Q, V, FFN and final norm. "
                 "Q/K includes both native Q and K projection, expansion, repair and RMS. Rest attention includes "
                 "V, RoPE, cache append, SDPA, O and residual. FFN includes projection, norm and residual. "
                 "Also isolate Q/K plus RMS at a few actual hidden states; Kineto is layer16 only.",
        "conditional":"Proceed to same-mask exact grouped decode Q/K only if the observed Q/K stage explains "
                      "at least half of mean graph first-step student overhead in both cases.",
    })


class Markers:
    def __init__(self, model):
        self.model = model
        self.phase = -1
        self.events = {}

    def mark(self, key):
        if self.phase != 0:
            return
        if key not in self.events:
            self.events[key] = torch.cuda.Event(enable_timing=True,external=True)
        self.events[key].record()

    def active(self):
        stack = ExitStack()

        def first(_module,args,kwargs):
            ids = kwargs.get("input_ids")
            if torch.cuda.is_current_stream_capturing() and ids is not None and ids.shape == (1,1):
                self.phase += 1
            else:
                self.phase = -1

        def attach(module, key):
            def hook(*unused):
                self.mark(key)
            stack.callback(module.register_forward_pre_hook(hook).remove)

        stack.callback(self.model.register_forward_pre_hook(first,with_kwargs=True).remove)
        for i, layer in enumerate(self.model.model.layers):
            for name,module in (("q",layer.self_attn.q_proj),("v",layer.self_attn.v_proj),("ffn",layer.mlp)):
                attach(module,(i,name))
        attach(self.model.model.norm,"end")
        return stack

    def times(self):
        def value(a,b):
            return self.events[a].elapsed_time(self.events[b])
        return {
            "qk_ms":sum(value((i,"q"),(i,"v")) for i in range(32)),
            "attention_rest_ms":sum(value((i,"v"),(i,"ffn")) for i in range(32)),
            "ffn_ms":sum(value((i,"ffn"), "end" if i==31 else (i+1,"q")) for i in range(32)),
            "body_ms":value((0,"q"),"end"),
        }


def collect_hiddens(model, scope, prefix, token):
    state = {}
    stack = ExitStack()

    def bind(layer):
        def hook(_m,args):
            if args[0].shape[1] == 1:
                state[layer] = args[0].clone()
        return hook

    with stack:
        for index in LAYERS:
            q = model.model.layers[index].self_attn.q_proj
            stack.callback(q.register_forward_pre_hook(bind(index)).remove)
        with scope():
            seed = model(input_ids=prefix,use_cache=True,logits_to_keep=1)
        model(input_ids=token,past_key_values=seed.past_key_values,use_cache=True,logits_to_keep=1)
    return state


def kernels(step, device):
    try:
        with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA)) as p:
            step()
            torch.cuda.synchronize(device)
        return [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    except RuntimeError as exc:
        return {"error":str(exc)}


def projection_profile(model, scope, prefix, token):
    results = {}
    for i,h in collect_hiddens(model,scope,prefix,token).items():
        a = model.model.layers[i].self_attn

        def independent():
            return a.q_norm(a.q_proj(h)),a.k_norm(a.k_proj(h))

        side = torch.cuda.Stream(device=h.device)
        current = torch.cuda.current_stream(h.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            reference = independent()
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=side):
            captured = independent()
        graph.replay()
        torch.cuda.synchronize(h.device)
        exact = [a.view(torch.int16).equal(b.view(torch.int16)) for a,b in zip(reference,captured,strict=True)]
        elapsed = []
        if all(exact):
            for _ in range(8):
                start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(16):
                    graph.replay()
                end.record()
                end.synchronize()
                elapsed.append(start.elapsed_time(end)*1000/16)
        record = {"exact":exact,"replays_us":elapsed,"median_us":median(elapsed) if elapsed else None}
        if i == 15:
            record["kernel_trace"] = kernels(graph.replay,h.device)
        results[str(i+1)] = record
    return results


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    record = {"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":{}}
    for role in ("student","teacher"):
        for name, hash_ in lock[role]["sha256"].items():
            verify(Path(lock[role]["path"])/name,hash_)
    if torch.cuda.mem_get_info(device)[0] < 34*2**30:
        raise RuntimeError("Need two resident weights and their same-shape graph pools")
    student = load_vocab_tail(Path(lock["student"]["path"]),device)
    student.set_input_embeddings(SingleTokenSubspaceInput(student.get_input_embeddings()))
    runtime = CompactProjectionRuntime(student)
    teacher = load_checkpoint(Path(lock["teacher"]["path"]),device)
    print("verified both models",flush=True)
    models = {"teacher":teacher,"student":student}
    scopes = {"teacher":nullcontext,"student":runtime.active}
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model))
        for name,case in lock["cases"].items():
            n=case["length"]
            prefix=torch.tensor(case["measured"]["ids"][:n],device=device)[None]
            suffix=torch.tensor(case["measured"]["ids"][n:],device=device).view(-1,1,1)
            seed=torch.tensor(case["seed"]["ids"][:n],device=device)[None]
            row={"proof":{},"gpu_before":gpu_snapshot(device)}
            record["cases"][name]=row
            graphs,markers = {},{}
            for role,model in models.items():
                a=graphs[role]=CapturedOlmo3DynamicDecode(model,seed,len(suffix))
                probe=markers[role]=Markers(model)
                with probe.active():
                    b=graphs[role+"_marked"]=CapturedOlmo3DynamicDecode(model,seed,len(suffix))
                with scopes[role]():
                    row["proof"][role]={
                        p:parity(graph_trace(a,model,prefix,s),graph_trace(b,model,prefix,s))
                        for p,s in (("forced",suffix),("free",None))}
            row["qualified"]=all(qualify(x) for v in row["proof"].values() for x in v.values())
            save(OUT,record)
            print("parity",name,row["qualified"],flush=True)
            if not row["qualified"]:
                continue
            raw=[]
            for order in ORDERS:
                time={}
                for arm in order:
                    role=arm.split("_")[0]
                    with scopes[role]():
                        time[arm]=measure(models[role],prefix,suffix,graphs[arm],device)
                    if arm.endswith("marked"):
                        time[arm].update(markers[role].times())
                raw.append(time)
            row["raw"]=raw
            row["wall_medians"]={r:median(x[r]["wall_ms"] for x in raw) for r in ARMS}
            row["graph_marker_cost"] = {r:relative(raw,r+"_marked",r,"wall_ms",lock["bootstrap"]) for r in models}
            m=("qk_ms","attention_rest_ms","ffn_ms","body_ms")
            row["stages"]={k: {"median_ms":{r:median(x[r+"_marked"][k] for x in raw) for r in models},
                               "mean_student_minus_teacher_ms":sum(x["student_marked"][k]-x["teacher_marked"][k] for x in raw)/len(raw)}
                           for k in m}
            q=row["stages"]["qk_ms"]["mean_student_minus_teacher_ms"]
            all_=row["stages"]["body_ms"]["mean_student_minus_teacher_ms"]
            row["qk_share_of_body_gap"]=q/all_ if all_>0 else None
            print("stages",name,row["stages"],row["qk_share_of_body_gap"],flush=True)
            save(OUT,record)
            del graphs,a,b
            gc.collect()
            torch.cuda.empty_cache()
            row["local"]={r:projection_profile(m,scopes[r],prefix,suffix[0]) for r,m in models.items()}
            row["gpu_after"]=gpu_snapshot(device)
            print("local",name,{r:{k:v["median_us"] for k,v in p.items()} for r,p in row["local"].items()},flush=True)
            save(OUT,record)
    record["gpu_final"]=gpu_snapshot(device)
    save(OUT,record)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--device",default="cuda:2")
    run(torch.device(args.parse_args().device))

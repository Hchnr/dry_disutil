"""Profile labeled subregions inside the existing OLMo 2 whole-step graph."""
import argparse
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo2_whole_graph import Olmo2Decoder, PATHS, PLAN as PRIOR, ROLES, STEPS, WORKSPACE, checkpoint, freeze
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import seal

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.query_compact import CompactProjection

ROOT = Path("reports/query_compact/olmo2_decode_fusion")
PLAN = ROOT / "profile_protocol.json"
RESULT = ROOT / "hotspots.json"
LAYERS = (0, 15, 31)
POSITIONS = tuple(range(0, STEPS, 8))


class Spans:
    def __init__(self, device):
        self.device = device
        self.events = {}

    @contextmanager
    def mark(self, key):
        if key not in self.events:
            self.events[key] = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
        first, last = self.events[key]
        first.record()
        yield
        last.record()

    def durations(self):
        return {k: a.elapsed_time(b) for k,(a,b) in self.events.items()}


class ProfiledDecoder(Olmo2Decoder):
    def __init__(self, model, spans):
        self.profile = spans
        super().__init__(model)

    def forward(self, ids, slot, start, last=None):
        original = self.attend
        layer = 0

        def attend(*args, **kwargs):
            nonlocal layer
            index = layer
            layer += 1
            scope = self.profile.mark(f"{index+1}/flash_kv_attention") if index in LAYERS else nullcontext()
            with scope:
                return original(*args, **kwargs)

        self.attend = attend
        try:
            return super().forward(ids, slot, start, last)
        finally:
            self.attend = original


@contextmanager
def patch(region, module, forward):
    before = module.forward
    module.forward = forward(region, module, before)
    try:
        yield
    finally:
        module.forward = before


def instrument(model, spans):
    def project(name, module, original):
        if not isinstance(module, CompactProjection):
            def dense(hidden):
                with spans.mark(f"{name}/linear"):
                    return original(hidden)
            return dense

        def compact(hidden):
            with spans.mark(f"{name}/linear"):
                thin = F.linear(hidden, module.weight[:-1] if module.diagonal else module.weight)
            active = thin[..., :module.keep.numel()]
            with spans.mark(f"{name}/restore"):
                projected = thin.new_zeros((*thin.shape[:-1],module.out_features))
                projected.index_copy_(-1,module.keep,active)
            with spans.mark(f"{name}/energy"):
                if module.rank:
                    energy = thin[...,module.keep.numel():].float().square().sum(-1)
                    if module.diagonal:
                        energy = energy + hidden.float().square() @ module.weight[-1].float().square()
                    projected[...,module.energy_slot] = energy.sqrt().to(projected.dtype)
            return projected
        return compact

    def stamp(name, module, original):
        def run(*args, **kwargs):
            with spans.mark(name):
                return original(*args, **kwargs)
        return run

    stack = ExitStack()
    for pos in LAYERS:
        layer = model.model.layers[pos]
        attn = layer.self_attn
        for name in ("q_proj","k_proj"):
            stack.enter_context(patch(f"{pos+1}/{name}", getattr(attn,name), project))
        for name in ("q_norm","k_norm","v_proj","o_proj"):
            stack.enter_context(patch(f"{pos+1}/{name}",getattr(attn,name),stamp))
        for name in ("mlp","post_attention_layernorm","post_feedforward_layernorm"):
            stack.enter_context(patch(f"{pos+1}/{name}",getattr(layer,name),stamp))
    return stack


def packed(values):
    if not values:
        return {}
    return {k: {"median_us": float(np.median([r[k] for r in values])*1000),
                "min_us": float(min(r[k] for r in values)*1000),
                "max_us": float(max(r[k] for r in values)*1000)}
            for k in values[0] if k != "step"}


@torch.inference_mode()
def run(device):
    frozen, source = freeze()
    protocol = seal(PLAN, {
        "previous_whole_graph_protocol_sha256": sha256(PRIOR), "source_sha256": sha256(__file__),
        "profile": "CUDA external events on graph-captured operations at layers 1,16,32. Synchronized snapshots across traversing the original 64-token suffix.",
        "phases": "Q/K dense or compact linear; zero/scatter; low-rank+diagonal energy, sqrt and energy-slot write; Q/K norm, V/O, Flash KV append/attention, MLP and post-norms.",
        "separation": "Events can perturb latency. Use these regional timings for diagnosis only; compare uninstrumented scopes for performance.",
        "sampled_suffix_steps_zero_based": list(POSITIONS), "fixed_prompts": frozen["fixed_prompt_and_suffix"],
    })
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    result = {"protocol_sha256": sha256(PLAN),"gpu_start":gpu_snapshot(device),"cases":{}}
    for role in ROLES:
        model = checkpoint(role,device,frozen)
        simple = Olmo2Decoder(model)
        restore = nullcontext if role=="teacher" else CompactPrefillRows(model).active
        spans = Spans(device)
        with instrument(model,spans):
            profiled = ProfiledDecoder(model,spans)
        result["cases"][role] = {}
        for label,(prefix,suffix) in source.items():
            with restore():
                simple.prefill([prefix],[0])
                profiled.prefill([prefix],[0])
            tok = torch.tensor(suffix,device=device).view(STEPS,1,1)
            positions = torch.arange(len(prefix),len(prefix)+STEPS,device=device,dtype=torch.int32).view(STEPS,1)
            values = []
            agreement = True
            for i,(t,p) in enumerate(zip(tok,positions,strict=True)):
                simple.replay(t,p)
                profiled.replay(t,p)
                if i in POSITIONS:
                    torch.cuda.synchronize(device)
                    agreement &= simple.logits.equal(profiled.logits)
                    values.append({"step":i,**spans.durations()})
            if not agreement:
                raise ValueError("Instrumentation changed compared with the uninstrumented whole graph")
            report = {"sampled_output_logits_bitwise":agreement,"rows":values,"component_summary":packed(values)}
            result["cases"][role][label] = report
            print("profile completed",role,label,report["component_summary"],flush=True)
            save(RESULT,result)
        del profiled,simple,spans,model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    result["gpu_end"] = gpu_snapshot(device)
    save(RESULT,result)
    print("profile sealed",sha256(RESULT),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:4")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the previous frozen CUDA workspace")
    run(torch.device(args.device))

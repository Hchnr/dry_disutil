"""Restore only temporary Q GEMM shape on one fixed compact bundle checkpoint."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import score_qwen15b_bundled_rope_ffn_exchange as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = experiment.REPORT / "query_arithmetic_audit"
read = experiment.read
DEVICE = experiment.DEVICE


class DenseShapeQuery(nn.Module):
    def __init__(self, compact):
        super().__init__()
        self.weight = compact.weight
        self.bias = compact.bias
        self.register_buffer("keep",compact.keep,persistent=False)
        self.out_features = compact.out_features

    def forward(self, hidden):
        dense = self.weight.new_zeros((self.out_features,self.weight.shape[1]))
        dense.index_copy_(0,self.keep,self.weight)
        return F.linear(hidden,dense,self.bias)


@torch.inference_mode()
def compare():
    plan = read(experiment.REPORT / "plan.json")
    freeze = read(experiment.REPORT / "fit_schedule.json")
    schedule = {int(i):tuple(g) for i,g in freeze["12_KV_shared_bundles"].items()}
    known = read(experiment.REPORT / "generation_probe.json")
    sources = (Path(__file__),Path(experiment.__file__),experiment.REPORT/"plan.json",
               experiment.REPORT/"construction.json",experiment.REPORT/"fit_schedule.json",
               experiment.REPORT/"generation_probe.json")
    REPORT.mkdir(exist_ok=True)
    lock = REPORT/"plan.json"
    rule = {"source_sha256":{str(f):sha256(f) for f in sources},"scope":"Only 14 already-registered fit windows. "
            "No new construction, fit, scored evaluation data, or primary candidate modification. Same compact Q "
            "weight and bias parameters. Recreate a zero-filled dense query projection transient per forward and "
            "retain identically the original BF16 linear dimensions. Inactive Q rows still multiply zero K. "
            "Compare against dense Q with the same K-only mask and cropped native B14/B2/B1 input shapes, "
            "and verify original compact checkpoint replay on the B14 condition."}
    if lock.exists() and read(lock)!=rule:
        raise ValueError("Frozen precision counterfactual protocol changed")
    if not lock.exists():
        save(lock,rule)
    control = experiment.value_loader.load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,experiment.SOURCE.STATE)
    rows = {int(i):v for i,v in freeze["same_base_fixed_104_FFN"].items()}
    for i,remove in rows.items():
        layer = control.model.layers[i].mlp
        previous = {i:{name:getattr(layer,name).weight.detach() for name in experiment.EXCHANGE.NAMES}}
        experiment.previous.materialize(control,i,previous,remove)
    experiment.alter(control,schedule,False)
    candidate = experiment.native(DEVICE)
    old_modules = {i:candidate.model.layers[i].self_attn.q_proj for i in schedule}
    prompts = torch.tensor(list(experiment.VALUES.sequence_inputs(plan["data"]["fit"]).values()),device=DEVICE)
    results = {}
    for role,x in (("fit_B14_T96",prompts),("fit_B2_T96",prompts[:2]),("fit_B1_T64",prompts[:1,:64])):
        for i,q in old_modules.items():
            candidate.model.layers[i].self_attn.q_proj = q
        n = sum(p.numel() for p in candidate.parameters())
        a = control(input_ids=x,use_cache=True)
        compact = candidate(input_ids=x,use_cache=True)
        for i,q in old_modules.items():
            candidate.model.layers[i].self_attn.q_proj = DenseShapeQuery(q)
        padded = candidate(input_ids=x,use_cache=True)
        if sum(p.numel() for p in candidate.parameters())!=n or n!=plan["parameters"]:
            raise ValueError("Transient runtime operation added physical weights")
        value = {}
        for mode,state in (("compact",compact),("temporary_original_shape",padded)):
            reference,actual = a.logits,state.logits
            delta = actual.float()-reference.float()
            mask = reference.view(torch.int16)==actual.view(torch.int16)
            caches = [(layer.keys,layer.values) for layer in a.past_key_values.layers]
            nc = [(layer.keys,layer.values) for layer in state.past_key_values.layers]
            cache_equal = all(torch.equal(a.view(torch.int16),b.view(torch.int16)) for before,after in zip(caches,nc,strict=True)
                              for a,b in zip(before,after,strict=True))
            value[mode] = {"positions":x.numel(),"all_logit_coordinates":reference.numel(),
                           "different_BF16_values":int((~mask).sum()),"relative_logit_L2":float(delta.norm()/reference.float().norm()),
                           "max_absolute_delta":float(delta.abs().max()),
                           "top1_equal":int((reference.argmax(-1)==actual.argmax(-1)).sum()),
                           "all_key_and_value_cache_bitwise":cache_equal}
        if role=="fit_B14_T96" and value["compact"]["different_BF16_values"]!=known["K_only_vs_QK_unequal_logit_coordinates"]:
            raise ValueError("Original checkpoint's independent BF16 discrepancy did not reproduce")
        results[role]=value
        print(role,value,flush=True)
    save(REPORT/"summary.json",{"plan_sha256":sha256(lock),"persistent_parameter_count":n,
         "temporary_BF16_bytes_per_changed_layer":2*1536*1536,"cases":results})


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    compare()

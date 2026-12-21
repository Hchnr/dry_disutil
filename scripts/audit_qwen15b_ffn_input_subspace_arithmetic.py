"""Isolate geometric loss and BF16 reparameterization on a frozen Qwen input projection."""

from collections import defaultdict
import csv
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import score_qwen15b_ffn_input_subspace as stage
import torch
from torch import nn
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_ffn_input_subspace import from_weights
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

REPORT = stage.REPORT / "arithmetic_diagnostic"
DEVICE = stage.DEVICE
READOUT = stage.READOUT
ARM = stage.ARM


class OriginalOrderSwiGLU(nn.Module):
    """Evaluate original-axis projections in a specified arithmetic path."""

    def __init__(self, original, gate, up, weak=None, fp32=False):
        super().__init__()
        self.original = original
        self.gate = gate
        self.up = up
        self.weak = weak
        self.fp32 = fp32

    def forward(self, state):
        dtype = state.dtype
        x = state.float() if self.fp32 else state
        if self.weak is not None:
            x = x - (x @ self.weak) @ self.weak.T
        gate = F.linear(x, self.gate).to(dtype)
        up = F.linear(x, self.up).to(dtype)
        return self.original.down_proj(self.original.act_fn(gate)*up)


@torch.inference_mode()
def unrotated_weight(weight, y, product):
    full = F.pad(weight.float(), (y.shape[1], 0))
    return (full - (full @ y) @ product.T).to(torch.bfloat16).contiguous()


def lock(plan, registered, artifact):
    frozen = {
        "source_sha256": {str(p): sha256(p) for p in (Path(__file__), Path(stage.__file__),
            stage.REPORT / "plan.json", stage.REPORT / "construction.json", stage.REPORT / "fit_schedule.json",
            stage.REPORT / "static_rank_transfer.json", stage.REPORT / "new_blind_per_position.csv",
            stage.REPORT / "original_probe_per_position.csv")},
        "new_panel": {d: plan["data"]["blind"][d] for d in ("web","ar","en")},
        "original_panel": {d: registered[d]["probe"] for d in ("en","hi")},
        "physical_manifest_sha256": artifact["arms"][ARM]["input_manifest_sha256"],
        "selected_layer": artifact["selected_layer"], "device": DEVICE,
        "scope": "Already-measured C4/Arabic/English new panel and original English/Hindi. Compare exact same "
                 "tensors and IDs, preserve scientific failure at original gates, no construction or retuning.",
        "arms": {
            "qualified_parent": "Qualified 3.1762 native baseline.",
            "original_axes_fp32": "Original gate/up tensors and full input, IEEE FP32 reductions, then BF16 nonlinear path.",
            "drop_only_fp32": "Use mathematical complement of the fixed 48 stored-BF16-reflector directions, "
                              "using original gate/up tensors and FP32 reductions, then BF16 nonlinear path.",
            "same_pack_unrotated_bf16": "Same persistent BF16 rotated compact W and reflector bits, reconstructed "
                                       "once back in original coordinates (full-width BF16 transient), native BF16 projection.",
            "fullwidth_rotated_bf16": "Same projection geometry with all input directions retained, both W and "
                                      "input round to BF16 in rotated coordinates, native BF16 projection.",
            "packed_native_bf16": "Fixed physical projected package and its released native arithmetic.",
        }
    }
    path = REPORT/"protocol.json"
    if path.exists() and stage.read(path)!=frozen:
        raise ValueError("The arithmetic diagnostic was already frozen")
    save(path,frozen)
    return frozen


@torch.inference_mode()
def run():
    plan, registered = stage.freeze()
    artifact = stage.read(stage.REPORT/"construction.json")
    contract = lock(plan,registered,artifact)
    parent = load_qwen_rank128_compact_value(plan["start"]["path"], DEVICE, stage.SOURCE.STATE)
    refer = stage.OLD.EXCHANGE.QUALIFIED.native(DEVICE)
    physical = stage.native(DEVICE)
    l=artifact["selected_layer"]-1
    layer=parent.model.layers[l]
    original=layer.mlp
    compact=physical.model.layers[l].mlp
    Y, P = compact.runtime_y, compact.runtime_product
    pg, pu = original.gate_proj.weight.float(), original.up_proj.weight.float()
    full_weak = torch.eye(Y.shape[0],Y.shape[1],device=DEVICE) - P @ Y[:Y.shape[1]].T
    pair_error=float((full_weak.T @ full_weak - torch.eye(Y.shape[1],device=DEVICE)).abs().max())
    if pair_error > 2e-5:
        raise ValueError("Stored BF16-defined reflector complement is not orthogonal")
    stems = {"qualified_parent":original,
             "original_axes_fp32":OriginalOrderSwiGLU(original,pg,pu,fp32=True),
             "drop_only_fp32":OriginalOrderSwiGLU(original,pg,pu,full_weak,fp32=True),
             "same_pack_unrotated_bf16":OriginalOrderSwiGLU(original,
                unrotated_weight(compact.gate_proj.weight,Y,P),unrotated_weight(compact.up_proj.weight,Y,P)),
             "fullwidth_rotated_bf16":from_weights(original,compact.reflectors,full=True),
             "packed_native_bf16":compact}
    panels = {
        "new_blind":stage.VALUES.sequence_inputs(contract["new_panel"]),
        "original_probe":{(d,j+1):ids for d,rows in contract["original_panel"].items() for j,ids in enumerate(rows)},
    }
    outcomes={}
    for panel,seq in panels.items():
        rows=[]
        print("Arithmetic exact fixed-cohort attribution",panel,len(seq),flush=True)
        for (domain,j),ids in seq.items():
            labels, child = READOUT.stream_hidden(refer,ids,DEVICE)
            _, anchor = READOUT.stream_hidden(parent,ids,DEVICE)
            targets=labels[1:]
            alternatives={}
            for tag, module in stems.items():
                if tag=="qualified_parent":
                    alternatives[tag]=anchor
                    continue
                with patch.object(layer,"mlp",module):
                    _, alternatives[tag]=READOUT.stream_hidden(parent,ids,DEVICE)
            sums = {tag:np.zeros(3) for tag in stems}
            for start in range(0,len(targets),READOUT.CHUNK):
                end = min(start+READOUT.CHUNK,len(targets))
                actual = targets[start:end,None]
                fullp=refer.lm_head(child[start:end]).float().log_softmax(dim=-1)
                nearp=parent.lm_head(anchor[start:end]).float().log_softmax(dim=-1)
                true_nll=(-nearp.gather(-1,actual)).sum(dtype=torch.float64)
                for tag, h in alternatives.items():
                    candidate=parent.lm_head(h[start:end]).float().log_softmax(dim=-1)
                    if candidate.shape[-1]!=151936:
                        raise ValueError("Arithmetic diagnostic lost logical output support")
                    kl_full=(fullp.exp()*(fullp-candidate)).sum(dtype=torch.float64)
                    kl_near=(nearp.exp()*(nearp-candidate)).sum(dtype=torch.float64)
                    nll=(-candidate.gather(-1,actual)).sum(dtype=torch.float64)
                    sums[tag] += [float(kl_full),float(kl_near),float(nll-true_nll)]
            for tag, z in sums.items():
                rows.append({"arm":tag,"domain":domain,"doc":j,"targets":len(targets),
                             **dict(zip(("kl_vs_3p109334","kl_vs_3p1762","true_nll_change_vs_3p1762"),z/len(targets),strict=True))})
        out=REPORT/f"{panel}_per_document.csv"
        with out.open("w") as x:
            writer=csv.DictWriter(x,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        oldpath=stage.REPORT/f"{panel}_per_position.csv"
        measured=defaultdict(list)
        for row in csv.DictReader(oldpath.open()):
            if row["model"]==ARM and row["kl_reference_to_candidate_nats"]:
                measured[(row["domain"],int(row["probe_document_one_indexed"]))].append(
                    float(row["kl_reference_to_candidate_nats"]))
        for row in rows:
            if row["arm"]=="packed_native_bf16":
                values=measured[row["domain"],row["doc"]]
                if len(values)!=row["targets"] or abs(np.mean(values)-row["kl_vs_3p109334"])>3e-9:
                    raise ValueError("Fixed arithmetic diagnostic changed the observed packed endpoint")
        grouped=defaultdict(dict)
        for domain,_ in seq:
            for tag in stems:
                chosen=[x for x in rows if x["domain"]==domain and x["arm"]==tag]
                grouped[domain][tag]={field:sum(x[field]*x["targets"] for x in chosen)/sum(x["targets"] for x in chosen)
                                      for field in ("kl_vs_3p109334","kl_vs_3p1762","true_nll_change_vs_3p1762")}
        outcomes[panel]={"summaries":dict(grouped),"matrix_rows":len(rows),"per_document_sha256":sha256(out)}
    save(REPORT/"summary.json",{"fixed_original_endpoint_pairing":True,"projector_orthogonal_max_error":pair_error,
                                "same_pack_reconstructed_runtime_dense_bytes":
                                    2*(stems["same_pack_unrotated_bf16"].gate.numel()+stems["same_pack_unrotated_bf16"].up.numel()),
                                "outcomes":outcomes})
    print(outcomes,flush=True)


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    with (REPORT/"lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

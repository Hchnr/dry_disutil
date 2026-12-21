"""Keep a small common basis and matched local residuals at the rank-253 budget."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_global_control as common
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

grouped, anchors, witnesses, first = common.grouped, common.anchors, common.witnesses, common.first
base, shared = first.base, first.shared
REPORT = anchors.REPORT / "small_hybrid_basis"
OUT = anchors.OUT / "small_hybrid_basis"
ROLES = ("spectral_hybrid", "random_hybrid")
WIDTH, TAIL, GROUPS, GROUP_SIZE = 5120, 8192, 16, 512
GLOBAL, LOCAL, PREVIOUS = 192, 9, 253
GLOBAL_FACTOR_COUNT = GLOBAL * (WIDTH + TAIL)
LOCAL_FACTOR_COUNT = GROUPS * LOCAL * (WIDTH + GROUP_SIZE)
REFERENCE_FACTOR_COUNT = PREVIOUS * (WIDTH + TAIL)
DELTA = REFERENCE_FACTOR_COUNT - GLOBAL_FACTOR_COUNT - LOCAL_FACTOR_COUNT
PARTITIONS = dict(zip(ROLES, grouped.ROLES, strict=True))


class HybridReadout(anchors.AnchoredReadout):
    def __init__(self, weights, rows, parents):
        super().__init__(weights, rows, parents)
        self.local_basis = nn.Parameter(weights["lm_head.local_basis"], requires_grad=False)
        self.local_coefficients = nn.Parameter(weights["lm_head.local_coefficients"], requires_grad=False)
        if (self.basis.shape != (GLOBAL, WIDTH) or self.coefficients.shape != (TAIL, GLOBAL)
                or self.local_basis.shape != (GROUPS, LOCAL, WIDTH)
                or self.local_coefficients.shape != (GROUPS, GROUP_SIZE, LOCAL)
                or self.ancestors.shape != (TAIL, 4)):
            raise ValueError("The native model did not allocate the fixed common and local factors")

    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        shared_low = F.linear(F.linear(hidden, self.basis), self.coefficients)
        features = F.linear(hidden, self.local_basis.flatten(0, 1)).reshape(-1, GROUPS, LOCAL)
        local = torch.bmm(features.transpose(0, 1), self.local_coefficients.transpose(-1, -2)).transpose(0, 1)
        local = local.reshape(*hidden.shape[:-1], TAIL)
        anchor = dense.index_select(-1, self.ancestors.flatten()).unflatten(-1, self.ancestors.shape)
        tail = shared_low.float() + local.float() + (anchor.float() * self.anchor_gains.float()).sum(-1) + self.bias.float()
        return torch.cat((dense, tail.to(dense.dtype)), -1).index_select(-1, self.logical_rows)


def freeze(devices):
    lock = REPORT / "protocol.json"
    if lock.exists():
        fixed = base.read(lock)
        if fixed["devices"] != list(map(str,devices)):
            raise ValueError("Use the originally authorized split devices")
        for path, mark in fixed["source_sha256"].items():
            if shared.sha256(Path(path)) != mark:
                raise ValueError(f"Frozen source changed {path}")
        return fixed
    original, _ = anchors.freeze()
    local_old, _ = grouped.freeze()
    precise_order = {r: str(grouped.OUT / p) for r,p in PARTITIONS.items()}
    prior = base.read(witnesses.PARENT / first.accepted.MANIFEST)
    if (len(original["tail"]), original["rank"], local_old["groups"], DELTA) != (TAIL, PREVIOUS, GROUPS, 1024):
        raise ValueError("Unexpected previously sealed global or group budget")
    if original["tail"] != local_old["tail"] or prior["physical_parameters"] != original["parameters"]:
        raise ValueError("The hybrid must keep the same calibrated 8192-ID support")
    ref_reports = {
        "global253_same_budget": anchors.REPORT / "transferred_input_ancestors",
        "qualified_static_435173": first.accepted.REPORT / "static_refit",
        "qualified_global_441020": common.REPORT / common.ROLE,
    }
    paths = {Path(__file__),Path(common.__file__),Path(grouped.__file__),Path(anchors.__file__),Path(witnesses.__file__),
             Path(first.__file__),Path(shared.__file__),anchors.REPORT / "protocol.json",
             grouped.REPORT / "protocol.json",grouped.REPORT / "construction.json",
             first.PARENT / first.accepted.MANIFEST,witnesses.PARENT / first.accepted.MANIFEST,
             shared.REPORT / "protocol.json",first.accepted.GLOBAL / "protocol.json",
             first.accepted.GLOBAL / "teacher" / "fresh_c4.jsonl"}
    grouped_manifest = {}
    for role, folder in precise_order.items():
        path = Path(folder)
        grouped_manifest[role] = str(path / first.accepted.MANIFEST)
        paths.update((path / first.accepted.MANIFEST,path / first.LAYOUT))
    for folder in ref_reports.values():
        paths |= {folder/"development"/f"{task}.jsonl" for task in shared.TASKS}
        paths.add(folder/"fresh_c4.jsonl")
    contract = {
        "source_sha256": {str(f):shared.sha256(f) for f in sorted(paths)},
        "devices": list(map(str,devices)),"roles": list(ROLES),"rare_output_ids": original["tail"],
        "fit": original["fit"],"reference_global_253_parameters": prior["physical_parameters"],
        "parameters": prior["physical_parameters"] - DELTA, "parameter_difference": DELTA,
        "common_rank": GLOBAL,"local_rank_per_group": LOCAL,"groups": GROUPS,"rows_per_group": GROUP_SIZE,
        "common_factor_parameters": GLOBAL_FACTOR_COUNT,"local_factor_parameters": LOCAL_FACTOR_COUNT,
        "reference_factor_parameters": REFERENCE_FACTOR_COUNT,"partition_manifests": grouped_manifest,
        "references": {role:str(f) for role,f in ref_reports.items()},
        "fit_tokens_reused":8192,"fit_hidden_rows":8188,"new_calibration_tokens":0,
        "method":"Keep 192 common global directions, approximately three quarters of the old shared rank. "
                 "Spend the remaining factor budget on up to nine equal directions per 512-row group. "
                 "Use prior frozen spectral and random partitions by logical ID. Fit common basis from "
                 "the covariance-whitened original residual, then local basis from each group's residual "
                 "after the initial BF16 common reconstruction. Refit both factors' coefficients jointly "
                 "under their actual rounded basis matrices. No extra pseudo-data or known test targets. "
                 "Budget remainder 1024 stays unused. Equal-parameter same-structure random arm.",
        "bias":"Use the same registered two-domain training calibrated probability-mass offsets as rank253.",
        "gates":original["gate"],"frozen_clean_c4_documents":96,
        "continuation":"Complete three original independent text holdouts only after frozen development and "
                       "96 clean C4 pass. Apply original general utility only after all three holdouts pass.",
    }
    shared.save(lock,contract)
    return contract


def partition_order(role, tail, old_head):
    source=grouped.OUT / PARTITIONS[role]
    manifest=base.read(source / first.accepted.MANIFEST)
    index=base.read(source / first.INDEX)["weight_map"]
    for filename in (first.LAYOUT,index["lm_head.weight"]):
        if shared.sha256(source/filename)!=manifest["files"][filename]:
            raise ValueError("Changed physical grouped reference")
    device=tail.device
    table=load_file(source/first.LAYOUT,device=str(device))["output_logical_rows"].long()
    vocab=old_head.logical_rows.numel()
    layout=table[:vocab]
    retained=len(old_head.weight)
    canonical=layout[tail]-retained
    if (not canonical.sort().values.equal(torch.arange(TAIL,device=device))
            or not layout.argsort()[:retained].equal(old_head.logical_rows.argsort()[:retained])
            or not table[vocab:].reshape(TAIL,4)[canonical].equal(old_head.ancestors)):
        raise ValueError("Grouped order does not preserve canonical exact vocabulary/anchor map")
    with safe_open(source/index["lm_head.weight"],framework="pt",device=str(device)) as f:
        gain=f.get_tensor("lm_head.anchor_gains")[canonical]
        if not gain.view(torch.int16).equal(old_head.anchor_gains.view(torch.int16)):
            raise ValueError("Frozen matching BF16 anchor gains differ")
    return canonical.argsort()


def local_refit(y, common_basis, local_bases, factor, order):
    projected_common = common_basis.float() @ factor
    coefficients, local_rows = [], []
    error, minimum = 0., float("inf")
    for rows, basis in zip(order.chunk(GROUPS),local_bases,strict=True):
        common_and_local=torch.cat((projected_common,basis.float() @ factor),0)
        chol=torch.linalg.cholesky(common_and_local @ common_and_local.T)
        coef=torch.cholesky_solve((y[rows] @ common_and_local.T).T,chol).T.bfloat16().contiguous()
        coefficients.append(coef[:,:GLOBAL])
        local_rows.append(coef[:,GLOBAL:])
        error+=float((y[rows]-coef.float() @ common_and_local).square().sum())
        minimum=min(minimum,float(chol.diagonal().min()))
    return torch.cat(coefficients),torch.stack(local_rows),error,minimum


@torch.inference_mode()
def materialize(plan, model, device):
    start = monotonic()
    original=base.read(first.PARENT / first.accepted.MANIFEST)
    prior=witnesses.stored_head(witnesses.PARENT,device)
    rare=torch.tensor(plan["rare_output_ids"],device=device)
    if not prior.logical_rows.argsort()[-TAIL:].equal(rare):
        raise ValueError("The inherited rare output rows changed")
    states,_ = first.capture(model,plan["fit"])
    if sum(map(len,states.values()))!=plan["fit_hidden_rows"]:
        raise ValueError("New or replaced calibration inputs")
    _,z=first.posterior(states,model.lm_head.weight)
    true=model.lm_head.weight[rare]
    exact_component=(prior.weight[prior.ancestors].float()*prior.anchor_gains.float()[...,None]).sum(1)
    L=torch.linalg.cholesky(anchors.metric(states))
    whitened=(true.float()-exact_component) @ L
    total=float(whitened.square().sum())
    with patch.object(common,"RANK",GLOBAL):
        main_basis,main_coef,common_stats=common.global_factors(whitened,L)
    approximation=main_coef.float() @ (main_basis.float() @ L)
    missing=whitened-approximation
    dense_ids=prior.logical_rows.argsort()[:-TAIL]
    evidence={}
    with patch.object(grouped,"RANK",LOCAL):
        for role in ROLES:
            order=partition_order(role,rare,prior)
            local_bases,_,local_only=grouped.group_factors(missing,L,order)
            coef, local_coef, error, condition=local_refit(whitened,main_basis,local_bases,L,order)
            layout=torch.cat((dense_ids,rare[order])).argsort()
            parent, gain = prior.ancestors[order], prior.anchor_gains[order]
            tensors={"lm_head.weight":prior.weight.detach(),"lm_head.basis":main_basis,
                     "lm_head.coefficients":coef.contiguous(),"lm_head.local_basis":local_bases,
                     "lm_head.local_coefficients":local_coef,"lm_head.anchor_gains":gain,
                     "lm_head.bias":torch.zeros_like(gain[:,0])}
            if sum(tensors[f"lm_head.{name}"].numel() for name in ("basis","coefficients","local_basis","local_coefficients"))!=GLOBAL_FACTOR_COUNT+LOCAL_FACTOR_COUNT:
                raise ValueError("New factor arrays have the wrong exact byte budget")
            head=HybridReadout(tensors,layout,parent)
            fitted=anchors.moments(states,z,true[order],head)
            bias=first.correction(fitted)[first.ROLES[1]]
            tensors["lm_head.bias"]=bias
            installed=sum(t.numel() for t in tensors.values())+original["physical_parameters"]-model.lm_head.weight.numel()
            if installed!=plan["parameters"] or not bias.isfinite().all():
                raise ValueError("Wrong native parameter count or invalid probability bias")
            with patch.object(first,"OUT",OUT):
                files=first.export(role,original,tensors,torch.cat((layout,parent.flatten())).int(),installed)
            path=OUT/role
            evidence[role]={
                "manifest":files,"parameters":installed,"weighted_joint_bf16_residual":error,
                "joint_unexplained_fraction":error/total,"unexplained_before_joint_refit":local_only/total,
                "joint_projector_min_cholesky_diagonal":condition,"matched_all_four_anchors_and_BF16_gain_per_8192":True,
                "fit_mass_summary":first.mass_summary(fitted,{"probability_mass_bias":bias}),
                "tensor_bytes":sum(p.stat().st_size for p in path.glob("*.safetensors")),
                "directory_bytes":sum(p.stat().st_size for p in path.iterdir() if p.is_file()),
            }
            print("Saved native hybrid",role,evidence[role],flush=True)
            del fitted,tensors,head
    shared.save(REPORT/"construction.json",{
        "protocol_sha256":shared.sha256(REPORT/"protocol.json"),"common_global_only":common_stats,
        "roles":evidence,"fit_and_export_seconds":monotonic()-start})


def score_comparisons(plan,role):
    root=REPORT/role
    own=base.read(root/"admission.json")
    ref_tables={name:Path(value) for name,value in plan["references"].items()}
    metrics={}
    for task in (*shared.TASKS,"fresh_c4"):
        rel=Path("fresh_c4.jsonl") if task=="fresh_c4" else Path("development")/f"{task}.jsonl"
        out=root/rel
        metrics[task]={key:shared.compare(path/rel,out) for key,path in ref_tables.items()}
    files=(root/"holdout.json",root/"admission.json")
    shared.save(root/"comparisons.json",{"matched_development_vs_frozen_references":metrics,
                                        "native_original_qualification":own,
                                        "admitted_original_independent":own["admitted"],
                                        "files_sha256":{str(p):shared.sha256(p) for p in files if p.is_file()}})
    print("Frozen hybrid native language outcomes",role,own,flush=True)


def load_physical(folder,devices):
    with patch.object(anchors,"AnchoredReadout",HybridReadout):
        return anchors.load(folder,devices)


@torch.inference_mode()
def run(plan,devices):
    original = first.PARENT
    with patch.object(first.multi,"ROLE","static_refit"):
        model=first.multi.load_multi(original,devices)
    with shared.olmo_layer_rope(model):
        file=REPORT/"construction.json"
        if not file.exists():
            materialize(plan,model,devices[0])
        built=base.read(file)
        if built["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json"):
            raise ValueError("Packed hybrid does not match the pre-score lock")
        for role in ROLES:
            path=OUT/role
            if built["roles"][role]["manifest"]["manifest_sha256"]!=shared.sha256(path/first.accepted.MANIFEST):
                raise ValueError("Physical hybrid checkpoint changed")
            (REPORT/role).mkdir(exist_ok=True)
            with patch.object(anchors,"AnchoredReadout",HybridReadout):
                model.set_output_embeddings(witnesses.stored_head(path,devices[0]))
            if sum(p.numel() for p in model.parameters())!=plan["parameters"]:
                raise ValueError("Original physical budget excluded a hybrid parameter")
            gc.collect()
            torch.cuda.empty_cache()
            with patch.object(first,"REPORT",REPORT):
                first.score(model,role,plan)
            score_comparisons(plan,role)
    direct={}
    for task in (*shared.TASKS,"fresh_c4"):
        rel=Path("fresh_c4.jsonl") if task=="fresh_c4" else Path("development")/f"{task}.jsonl"
        direct[task]=shared.compare(REPORT/ROLES[1]/rel,REPORT/ROLES[0]/rel)
    shared.save(REPORT/"matched_hybrids.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                             "spectral_vs_random_paired":direct})
    print("Exact same-budget hybrid direct comparisons",direct,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--devices",type=int,nargs=2,default=(1,3))
    args=parser.parse_args()
    if len(set(args.devices))!=2:
        parser.error("Two distinct CUDA devices are required")
    REPORT.mkdir(parents=True,exist_ok=True)
    devices=[torch.device(f"cuda:{i}") for i in args.devices]
    with ExitStack() as locks:
        session=locks.enter_context((REPORT/"run.lock").open("a"))
        fcntl.flock(session,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=freeze(devices)
        if args.stage=="run":
            for gpu in sorted(args.devices):
                lease=locks.enter_context((base.ROOT.parent/f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            print("Locked small hybrid matched test",shared.sha256(REPORT/"protocol.json"),flush=True)
            run(plan,devices)


if __name__=="__main__":
    main()

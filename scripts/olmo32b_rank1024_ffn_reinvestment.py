"""Trade compact 32B output rank for exact teacher FFN restoration."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

import olmo32b_ffn_signed_teacher_residual as body
import olmo32b_rank1024_projected_readout as rank


base, shared, first, anchors = rank.base, rank.shared, rank.first, rank.anchors
exporter, accepted = body.exporter, body.accepted
REPORT = rank.REPORT.with_name("rank1024_ffn_reinvestment")
OUT = rank.OUT.with_name(REPORT.name)
PARENT = rank.OUT / rank.ROLES[0]
PARENT_REPORT = rank.REPORT / rank.ROLES[0]
APPROVED_REPORT = accepted.REPORT / accepted.ROLES[1]
ROLES = ("weight_reinvestment", "native_reinvestment")
GROUPS, LAYERS_PER_GROUP, PACKET, WINDOW = 8, 8, 16, 256
TARGET = rank.TARGET + GROUPS * PACKET * 3 * rank.WIDTH


def short_windows(domains, offset):
    windows = []
    for name, documents in domains.items():
        for j, item in enumerate(documents):
            ids = item["ids"][offset:offset + WINDOW + 1]
            if len(ids) != WINDOW + 1:
                raise ValueError("Pinned training excerpt is too short")
            windows.append({"domain": name, "document": j, "offset": offset, "ids": ids})
    return windows


def freeze(devices):
    manifest = base.read(PARENT / first.accepted.MANIFEST)
    origin = base.read(rank.REPORT / "protocol.json")
    approval = base.read(accepted.REPORT / "outcome.json")
    if manifest["physical_parameters"] != rank.TARGET or origin["rank"] != 1024 or approval["original_utility"] != "pass":
        raise ValueError("Expected frozen rank-1024 and approved rank-1280 sources")
    references = (Path(__file__), Path(body.__file__), Path(exporter.__file__), Path(accepted.__file__),
                  rank.REPORT / "protocol.json", rank.REPORT / "outcome.json", accepted.REPORT / "outcome.json",
                  PARENT / first.accepted.MANIFEST, PARENT / first.INDEX, PARENT / "overlay.json", PARENT / "tokenizer.json",
                  body.SOURCE / "source.json", body.SOURCE / first.INDEX, shared.REPORT / "protocol.json",
                  first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
                  *(report / relative for report in (PARENT_REPORT, APPROVED_REPORT) for relative in
                    (Path("fresh_c4.jsonl"), *(Path("development") / f"{key}.jsonl" for key in shared.TASKS))))
    plan = {"devices": list(map(str, devices)), "parameters": TARGET, "roles": list(ROLES),
            "base_parameters": rank.TARGET, "approved_parameters": accepted.TARGET,
            "fit": short_windows(origin["fit"], 384), "check": short_windows(origin["check"], 384),
            "groups": GROUPS, "layers_per_group": LAYERS_PER_GROUP, "restored_per_group": PACKET,
            "weight_score": "For each omitted exact teacher channel multiply squared row norms of gate and up "
                            "and squared RMS-gain-weighted down column norm. Normalize the packet average by "
                            "the median same-layer channel score. One candidate per layer, top two layers per "
                            "eight-layer group, one 16-channel packet per group. The first packet is the control.",
            "native_score": "Start from the weight-only control. Visit groups in increasing depth one time. "
                            "Compare replacing the selected group packet by its second candidate with all "
                            "other groups at their current full dose. Use four old 256-target TRAIN FIT windows. "
                            "Accept only a reduction in mean domain NLL plus worse domain NLL relative to the "
                            "unmodified rank-1024 source. Both trials use actual BF16 expanded weight shapes.",
            "selection": "Score both distinct frozen artifacts on original development. Prefer eligible native "
                         "arm, then eligible weight-only arm. Only that selection proceeds to original holdout "
                         "and full downstream quality. Historical TRAIN CHECK only supplies diagnosis.",
            "source_sha256": {str(p): shared.sha256(p) for p in references}}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("Frozen FFN reinvestment protocol changed")
    if not path.exists():
        shared.save(path, plan)
    return plan


def candidates(model, dense):
    packets = []
    for i, layer in enumerate(model.model.layers):
        weights = dense.layer(i)
        retained, missing = body.native_coordinates(layer.mlp, weights)
        if len(missing) < PACKET:
            continue
        device = layer.mlp.down_proj.weight.device
        gain = layer.post_feedforward_layernorm.weight.detach().float()
        scores = []
        for ids in torch.arange(len(weights[0])).split(1024):
            gate, up = (matrix[ids].to(device, torch.float32).square().sum(1) for matrix in weights[:2])
            down = (weights[2][:,ids].to(device, torch.float32) * gain[:,None]).square().sum(0)
            scores.append((gate * up * down).cpu())
        strength = torch.cat(scores)
        chosen = missing[strength[missing].argsort(descending=True, stable=True)[:PACKET]].sort().values
        packets.append({"layer":i,"ids":chosen.tolist(),"score":float(strength[chosen].mean()/strength.median()),
                        "expanded_ids":torch.cat((retained,chosen)).sort().values})
        if (i+1)%8 == 0:
            print("Exact weight candidates through layer",i+1,flush=True)
    groups = [sorted([p for p in packets if p["layer"] // LAYERS_PER_GROUP == group],
                     key=lambda p: (-p["score"],p["layer"]))[:2] for group in range(GROUPS)]
    if any(len(group) != 2 for group in groups):
        raise ValueError("Need two viable layers in each preassigned depth group")
    for group in groups:
        for packet in group:
            ids=packet.pop("expanded_ids")
            packet["weights"]=[(matrix[ids] if j < 2 else matrix[:,ids]).contiguous()
                               for j,matrix in enumerate(dense.layer(packet["layer"]))]
    return groups


def projection(weight, device):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=torch.bfloat16)
    layer.weight = nn.Parameter(weight.to(device), requires_grad=False)
    return layer.eval()


@contextmanager
def placed(model, packets):
    with ExitStack() as stack:
        for packet in packets:
            mlp = model.model.layers[packet["layer"]].mlp
            for name,weight in zip(body.PROJECTIONS,packet["weights"],strict=True):
                key = f"{name}_proj"
                replacement = projection(weight, getattr(mlp,key).weight.device)
                stack.enter_context(patch.object(mlp,key,replacement))
            stack.enter_context(patch.object(mlp,"intermediate_size",len(packet["weights"][0])))
        yield


def losses(model, windows):
    result = []
    device = model.get_input_embeddings().weight.device
    for window in windows:
        ids = torch.tensor([window["ids"]],device=device)
        raw = model(input_ids=ids[:,:-1],use_cache=False).logits
        result.append(float(F.cross_entropy(raw[0].float(),ids[0,1:])))
    return result


def objective(scores, baseline, windows):
    averages=[]
    for name in dict.fromkeys(w["domain"] for w in windows):
        paired=[a-b for a,b,w in zip(scores,baseline,windows,strict=True) if w["domain"] == name]
        averages.append(sum(paired)/len(paired))
    return sum(averages)/len(averages)+max(averages)


def layers(packets):
    return [{k:v for k,v in p.items() if k != "weights"} for p in packets]


def build(model,plan):
    start=perf_counter()
    with ExitStack() as files:
        groups=candidates(model,body.DenseRows(files))
    weight=[pair[0] for pair in groups]
    native=weight.copy()
    base_fit=losses(model,plan["fit"])
    with placed(model,weight):
        weight_fit=losses(model,plan["fit"])
    active_loss=objective(weight_fit,base_fit,plan["fit"])
    trials=[]
    for i,pair in enumerate(groups):
        trial=native.copy()
        trial[i]=pair[1]
        with placed(model,trial):
            values=losses(model,plan["fit"])
        score=objective(values,base_fit,plan["fit"])
        take=score<active_loss
        trials.append({"group":i,"levels":[p["layer"] for p in pair],"active_score":active_loss,
                       "trial_score":score,"trial_losses":values,"chosen":take})
        if take:
            native,active_loss=trial,score
        print("Full-dose FIT group",i,"layers",trials[-1]["levels"],"objective",score,"accept",take,flush=True)
    selected=dict(zip(ROLES,(weight,native),strict=True))
    built_roles=list(ROLES) if layers(weight)!=layers(native) else [ROLES[0]]
    shared.save(REPORT/"construction_selection.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                "groups":[layers(group) for group in groups],"decisions":{k:layers(v) for k,v in selected.items()},
                "baseline_fit_losses":base_fit,"weight_fit_losses":weight_fit,"trials":trials})
    check_base=losses(model,plan["check"])
    widths0=[layer.mlp.intermediate_size for layer in model.model.layers]
    evidence={}
    for role in built_roles:
        packets=selected[role]
        widths=widths0.copy()
        changed={}
        for packet in packets:
            i=packet["layer"]
            widths[i]+=len(packet["ids"])
            for label,tensor in zip(body.PROJECTIONS,packet["weights"],strict=True):
                changed[f"model.layers.{i}.mlp.{label}_proj.weight"]=tensor
        if sum(widths)-sum(widths0)!=GROUPS*PACKET:
            raise ValueError("Different restored count than planned")
        with patch.multiple(exporter,PARENT=PARENT,OUT=OUT,ROLE=role):
            stat=exporter.export(plan,changed,widths)
        evidence[role]={**stat,"widths":widths,"restoration":layers(packets)}
        with patch.object(body,"OUT",OUT),body.physical_variant(model,role,evidence[role],plan):
            evidence[role]["check_losses"]=losses(model,plan["check"])
    receipt={"protocol_sha256":shared.sha256(REPORT/"protocol.json"),"roles":evidence,
             "baseline_check_losses":check_base,"fit_tokens":len(plan["fit"])*WINDOW,
             "check_tokens":len(plan["check"])*WINDOW,"seconds":perf_counter()-start}
    shared.save(REPORT/"construction.json",receipt)


@torch.inference_mode()
def run(plan,devices):
    if (REPORT/"outcome.json").exists():
        print("Frozen reinvestment evaluation already finished",flush=True)
        return
    model=anchors.load(PARENT,devices)
    tokenizer=Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    scoring=base.read(shared.REPORT/"protocol.json")
    with shared.olmo_layer_rope(model):
        path=REPORT/"construction.json"
        if not path.exists():
            build(model,plan)
        built=base.read(path)
        if built["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json"):
            raise ValueError("Physical artifacts do not correspond to the active protocol")
        for role,receipt in built["roles"].items():
            if receipt["manifest_sha256"] != shared.sha256(OUT/role/first.accepted.MANIFEST):
                raise ValueError("Written candidate identity changed")
            if (REPORT/role/"admission.json").exists():
                continue
            with patch.object(body,"OUT",OUT),body.physical_variant(model,role,receipt,plan),patch.object(accepted,"REPORT",REPORT):
                accepted.native_development(model,role,tokenizer,scoring)
        pairs={}
        for name in (*shared.TASKS,"fresh_c4"):
            relative=Path("fresh_c4.jsonl") if name == "fresh_c4" else Path("development") / f"{name}.jsonl"
            evidence={f"{role}_vs_{label}":shared.compare(source/relative,REPORT/role/relative)
                      for role in built["roles"] for label,source in (("1024",PARENT_REPORT),("1280",APPROVED_REPORT))}
            if all(role in built["roles"] for role in ROLES):
                evidence["native_vs_weight"]=shared.compare(REPORT/ROLES[0]/relative,REPORT/ROLES[1]/relative)
            pairs[name]=evidence
        shared.save(REPORT/"paired_development.json",pairs)
        selected=next((role for role in ROLES[::-1] if role in built["roles"] and
                       base.read(REPORT/role/"admission.json")["admitted"]),None)
        selection=REPORT/"selection.json"
        if selection.exists() and base.read(selection)["role"] != selected:
            raise ValueError("Frozen development decision changed")
        shared.save(selection,{"role":selected,"precedence":ROLES[::-1],"after_development_only":True})
        if selected and not (REPORT/selected/"holdout.json").exists():
            with patch.object(body,"OUT",OUT),body.physical_variant(model,selected,built["roles"][selected],plan),patch.object(shared,"REPORT",REPORT):
                held=shared.evaluate(model,tokenizer,scoring,selected,"holdout")
            shared.save(REPORT/selected/"holdout.json",held)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    held=base.read(REPORT/selected/"holdout.json") if selected else {}
    passed=len(held)==3 and all(row["passes_2pct"] for row in held.values())
    verdict=None
    if passed:
        with patch.multiple(accepted.prior.reference,REPORT=REPORT,OUT=OUT):
            accepted.prior.reference.utility([selected],devices)
        gate=REPORT/selected/"original_utility/quality_gate_decisions.json"
        verdict=base.read(gate)[selected]["qualification"]
    shared.save(REPORT/"outcome.json",{"selected":selected,"independent_pass":passed,
                                      "original_utility":verdict,"finished":True})
    print("Frozen reinvestment evaluation finished",selected,passed,verdict,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices",type=int,nargs=2,default=(5,6))
    args=parser.parse_args()
    if set(args.devices)!={5,6}:
        parser.error("Use the allocated GPU 5/6 pair")
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(args.devices):
            file=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[torch.device(f"cuda:{i}") for i in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)

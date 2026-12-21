"""Measure one physical three-row change at two distinct teacher-certified states."""

from pathlib import Path

from safetensors import safe_open
import torch

from scripts import audit_olmo3_conditional_body_transport as geometry
from scripts import fit_olmo3_state_control as physical
from scripts.ifeval_run import sha, verify, write_json


study,prior=physical.study,physical.prior
OUT=study.receipt("matched_row_geometry")


@torch.inference_mode()
def run():
    if OUT.exists():
        return prior.pinned(OUT)
    fit=prior.pinned(physical.FIT)
    if not fit["published"]:
        return {"available":False}
    verify(physical.MODEL,fit["pins"][str(physical.MODEL)])
    model=prior.READ(physical.MODEL)
    weights=Path(model["path"])/"model.safetensors"
    freeze=prior.pinned(physical.LOCK)
    p=study.freeze()
    rows=prior.READ(study.CAL)
    baseline=study.saved(study.receipt("student"))
    edited=freeze["editable"]
    measurements={}
    alignment={}
    with prior.gpu_lease(freeze["fit_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{"student":p["model"]}},"student",device)
        ids=torch.tensor(edited,device=device)
        old=net.lm_head.weight.index_select(0,ids).clone()
        with safe_open(weights,framework="pt",device="cpu") as tensor_file:
            slices=tensor_file.get_slice("lm_head.weight")
            changed=torch.cat([slices[k:k+1] for k in edited]).to(device)
        delta=(changed.double()-old.double())
        for shape in (4,1):
            traces=[]
            for key in freeze["anchors"]:
                i=next(j for j,q in enumerate(rows) if q["id"]==key)
                local=study.saved(physical.native.OUT)["qualified"][key]["states"][str(shape)]["release"]
                action=local["actions"][0]
                lane=i%shape
                start=i-lane
                step=action["offset"]
                layout={"step":step,"lane":lane,"group":rows[start:start+shape],"prefixes":
                        [study.driver.words(r)[:step] for r in baseline[str(shape)][start:start+shape]]}
                trace=geometry.capture(net,tok,p,layout)
                old_scores=trace.head
                h=trace.hidden[lane,-1].double()
                if int(old_scores.argmax())!=action["native"]:
                    raise ValueError("The matched physical probe lost the genuine original token")
                net.lm_head.weight.index_copy_(0,ids,changed)
                new_scores=net.lm_head(trace.hidden)[lane,-1].float()
                net.lm_head.weight.index_copy_(0,ids,old)
                a,b=action["native"],action["target"]
                before=float(old_scores[b]-old_scores[a])
                after=float(new_scores[b]-new_scores[a])
                measurements.setdefault(key,{})[str(shape)]={"offset":step,"old_top":a,"new_top":int(new_scores.argmax()),
                    "desired":b,"before_gap":before,"after_gap":after,"row_dot":dict(zip(edited,(delta@h).tolist())),
                    "desired_minus_native_dot":float((delta[edited.index(b)]-delta[edited.index(a)])@h)}
                traces.append((key,h))
            if len(traces)==2:
                alignment[str(shape)]={"cases":[a for a,_ in traces],"hidden_cosine":float(
                    torch.nn.functional.cosine_similarity(traces[0][1],traces[1][1],dim=0))}
    deps=(Path(__file__),Path(geometry.__file__),physical.LOCK,physical.FIT,physical.MODEL,physical.native.OUT)
    result={"pins":{str(f):sha(f) for f in deps},"available":True,"states":measurements,"alignment":alignment,
            "scope":"Independent full-vocabulary matched-layout readout with physically saved BF16 rows. No held scores."}
    write_json(OUT,result)
    return result


if __name__=="__main__":
    print({k:v for k,v in run().items() if k!="pins"},flush=True)

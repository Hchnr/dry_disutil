"""Test actual teacher FFN directions at a native initialization fork."""

import itertools
from pathlib import Path

import torch

from scripts import audit_olmo3_presence_teacher_geometry as prior_geometry
from scripts import eval_olmo3_presence_teacher_frontier as original
from scripts.ifeval_run import sha, verify, write_json


prior,graft = original.prior,original.graft
REPORT = original.REPORT/"upstream_initialization"
WORK = original.WORK/REPORT.name
LOCK,OUT = (REPORT/f"{name}.json" for name in ("causal_protocol","causal_outcome"))
LAYERS = (27,29,31)
GROUPS = ((31,),(29,31),LAYERS)
DOSES = (0.05,0.15,0.30)


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    inspected = prior_geometry.freeze()
    files = (Path(__file__),Path(prior_geometry.__file__),Path(original.__file__),original.LOCK,
             original.RELEASE,prior_geometry.LOCK,prior_geometry.OUT,graft.MODEL)
    plan = {"pins":{str(path):sha(path) for path in files},"gpu":3,"profiles":inspected["paths"],
            "b4_baselines":inspected["b4_native_baselines"],"layers":list(LAYERS),
            "layer_groups":[list(group) for group in GROUPS],"doses":list(DOSES),
            "controlled_rank":12,"permutation_seed":17972254,
            "scope":"Reuse one certified calibration source. Collect normalized actual teacher and receiver FFN branch "
                    "outputs at fixed late layers with the identical true native prompt, exact active prefix and B4 "
                    "sibling prefixes, separately for B1/B4. At the sole registered receiver step, add raw teacher "
                    "differences clipped to fixed relative branch norms, or project the actual final teacher difference "
                    "onto the receiver target gradient orthogonal to top native rival gradients. Test actual full-vocab "
                    "wins on both shapes. If a condition makes target native top in both, replay the first minimum dose "
                    "condition fully unassisted after the single branch activation update with matched opposite and "
                    "scrambled controls. Never change the head, choose a token, touch weights, or open prospective scores."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    return plan


class Branch:
    def __init__(self,step,lane,directions):
        self.step,self.lane,self.directions = step,lane,directions
        self.offset = 0
        self.vectors,self.realized = {},{}
        self.head,self.residual = None,None

    def ff(self,layer):
        def visit(_module,_args,tensor):
            if self.offset!=self.step:
                return None
            hidden = tensor[self.lane,-1]
            self.vectors[layer] = hidden.detach().float().clone()
            if layer not in self.directions:
                return None
            delta = self.directions[layer]
            output = torch.empty_strided(tensor.shape,tensor.stride(),dtype=tensor.dtype,device=tensor.device)
            output.copy_(tensor)
            output[self.lane,-1] = (hidden.float()+delta).to(hidden.dtype)
            self.realized[layer] = float((output[self.lane,-1].float()-hidden.float()).norm())
            return output
        return visit

    def before_norm(self,_module,args):
        if self.offset==self.step:
            self.residual = args[0][self.lane,-1].detach().float().clone()

    def lm_head(self,_module,_args,scores):
        if self.offset==self.step:
            self.head = scores[self.lane,-1].detach().float().clone()
        self.offset+=1


def run_branch(net,tok,plan,group,lane,step,layers,delta,anchors=None,full=False):
    watch = Branch(step,lane,delta)
    hooks = [net.model.layers[i].post_feedforward_layernorm.register_forward_hook(watch.ff(i)) for i in layers]
    hooks.extend((net.model.norm.register_forward_pre_hook(watch.before_norm),
                  net.lm_head.register_forward_hook(watch.lm_head)))
    try:
        rows,_ = original.generate(net,tok,plan if full else plan|{"cap":step+1},group,anchors=anchors,
                                   scored=[lane] if full else [])
    finally:
        for hook in hooks:
            hook.remove()
    if watch.head is None or watch.residual is None:
        raise ValueError("The body intervention did not see the registered native state")
    return watch,rows.get(lane)


def relation(vector, opponent):
    return float(torch.nn.functional.cosine_similarity(vector,opponent,dim=0))


def top(scores,target):
    rank = 1+int((scores>scores[target]).sum())+int((scores[:target]==scores[target]).sum())
    return {"argmax":int(scores.argmax()),"rank":rank,"target_logit":float(scores[target]),
            "top_logit":float(scores.max()),"target_minus_winner":float(scores[target]-scores.max())}


def project_final(net,watch,teacher_vector,target,rival_count):
    current = watch.residual
    variance = current.square().mean()
    factor = torch.rsqrt(variance+net.model.norm.variance_epsilon)
    gamma = net.model.norm.weight.float()
    rivals = [int(i) for i in torch.topk(watch.head,rival_count+1).indices if int(i)!=target][:rival_count]
    rows = net.lm_head.weight[[target,*rivals]].float()*gamma
    jacobians = rows*factor - ((rows@current)/(current.numel())*factor.pow(3))[:,None]*current[None,:]
    basis = torch.linalg.qr(jacobians[1:].T,mode="reduced").Q
    vector = jacobians[0] - basis@(basis.T@jacobians[0])
    unit = vector/vector.norm()
    contribution = torch.dot(teacher_vector,unit)
    return unit*torch.clamp(contribution,min=0.),{"competitors":rivals,"signed_teacher_projection":float(contribution),
                                                   "raw_teacher_norm":float(teacher_vector.norm())}


def clipped(vector,dose,scale):
    radius = dose*float(scale.norm())
    magnitude = float(vector.norm())
    return vector if magnitude<=radius else vector*(radius/magnitude)


def verify_check(data):
    proof = prior.pinned(OUT)
    verify(Path(proof["raw"]),proof["raw_sha256"])
    return proof


@torch.inference_mode()
def run():
    data = freeze()
    if OUT.exists():
        return verify_check(data)
    plan = original.freeze()
    original_teachers = prior.pinned(original.source.LOCK)
    shapes, probe, released = {}, [],[]
    with prior.gpu_lease(data["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        teacher,teacher_tok = original.source.open_role(original_teachers,data["profiles"][0]["teacher"],device)
        for profile in data["profiles"]:
            shape = profile["shape"]
            group = profile["batch_cases"]
            lane = profile["batch_ids"].index(profile["id"])
            action, = profile["actions"]
            step,target = action["offset"],action["target"]
            pre = [data["b4_baselines"][key] for key in profile["batch_ids"]] if shape==4 else [profile["baseline"]]
            anchors = {i:r["tokens"][:step] for i,r in enumerate(pre)}
            if any(len(v)!=step for v in anchors.values()):
                raise ValueError("At least one original sibling ended before the measured branch")
            if any(tok.decode(c["input_ids"]+anchors[i],skip_special_tokens=False)!=teacher_tok.decode(
                    c["input_ids"]+anchors[i],skip_special_tokens=False) for i,c in enumerate(group)):
                raise ValueError("The critical cached prefix differs in tokenizer semantics")
            student,_ = run_branch(net,tok,plan,group,lane,step,data["layers"],{},anchors=anchors)
            source,_ = run_branch(teacher,teacher_tok,plan,group,lane,step,data["layers"],{},anchors=anchors)
            if int(student.head.argmax())!=action["native"] or int(source.head.argmax())!=target:
                raise ValueError("The true native teacher/receiver competition did not replicate on this device")
            raw = {layer:source.vectors[layer]-student.vectors[layer] for layer in data["layers"]}
            projected, spectrum = project_final(net,student,raw[31],target,data["controlled_rank"])
            shapes[shape] = {"profile":profile,"group":group,"lane":lane,"step":step,"target":target,"anchors":anchors,
                             "student":student,"raw":raw,"projected":projected,"spectrum":spectrum}
            print("native teacher and receiver",shape,top(student.head,target),top(source.head,target), spectrum,
                  "FFN cosines",{k:relation(source.vectors[k],student.vectors[k]) for k in raw},flush=True)
        eligible = None
        options = [(float(dose),"raw",tuple(layer_group)) for dose,layer_group in itertools.product(
            data["doses"],data["layer_groups"])]
        options.extend((float(level),"projected",(31,)) for level in data["doses"])
        options.sort(key=lambda row:(row[0],row[1]!="raw",len(row[2])))
        for dose,style,layers in options:
            per_shape, directions = {},{}
            for shape,s in shapes.items():
                proposed = s["raw"] if style=="raw" else {31:s["projected"]}
                scale = s["student"].vectors
                delta = {layer:clipped(proposed[layer],dose,scale[layer]) for layer in layers}
                sampled,_ = run_branch(net,tok,plan,s["group"],s["lane"],s["step"],data["layers"],delta,s["anchors"])
                per_shape[shape] = top(sampled.head,s["target"])|{"relative":{layer:sampled.realized[layer]/float(
                    scale[layer].norm()) for layer in layers}}
                directions[shape] = delta
            winning = all(row["rank"]==1 for row in per_shape.values())
            row = {"dose":dose,"kind":style,"layers":layers,"shapes":per_shape,"target_won_both":winning}
            probe.append(row)
            print("bounded body",row,flush=True)
            if winning and eligible is None:
                eligible = (row,directions)
        if eligible:
            row,directions = eligible
            for shape,s in shapes.items():
                delta = directions[shape]
                permuted = {}
                for layer,vector in delta.items():
                    generator = torch.Generator(device="cpu").manual_seed(data["permutation_seed"]+layer)
                    permuted[layer] = vector[torch.randperm(vector.numel(),generator=generator).to(device)]
                for role,edit in (
                        ("teacher_direction",delta),("opposite",{k:-v for k,v in delta.items()}),("permuted",permuted)):
                    sampled,final = run_branch(net,tok,plan,s["group"],s["lane"],s["step"],data["layers"],edit,full=True)
                    tokens = original.words(final)
                    matched = tokens[:s["step"]]==s["anchors"][s["lane"]]
                    released.append({"shape":shape,"role":role,"edited_layer_norms":sampled.realized,
                                     "registered_step":top(sampled.head,s["target"]),"prefix_same":matched,
                                     "strict":matched and final["strict"],"tokens":tokens,
                                     "natural_eos":final["terminal"],"score":final["score"]})
                    print("full native activation control",shape,role,matched,final["strict"],
                          len(tokens),final["terminal"],flush=True)
    raw = WORK/"body_causal.raw.json"
    report = {"probes":probe,"released":released,"replay":{"B"+str(k):v["spectrum"] for k,v in shapes.items()},
              "first_shared_winning_condition":None if eligible is None else eligible[0]}
    original.scoring.source.fixed.reserved.write_private(raw,report)
    write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"raw":str(raw),"raw_sha256":sha(raw),
                    "conditions":len(probe),"shared_target_wins":sum(p["target_won_both"] for p in probe),
                    "successful_free_teacher_direction_shapes":[r["shape"] for r in released if r["role"]=="teacher_direction" and r["strict"]]})
    return verify_check(data)


if __name__=="__main__":
    run()

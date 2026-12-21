"""Fit two teacher actions on presence traces and transfer to different native operations."""

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from scripts import audit_olmo3_presence_shared_residual as support
from scripts import audit_olmo3_residue_marker_crossed_archive as target
from scripts import audit_olmo3_residue_marker_crossed_reconcile as measured
from scripts.ifeval_run import sha, verify, write_json


source, prior = support.source, support.prior
study = target.study
REPORT, WORK = source.REPORT/"conditional_body_transport", source.WORK/"conditional_body_transport"
LOCK, TRAIN, OUT = (REPORT/f"{name}.json" for name in ("protocol","training","outcome"))
LAYERS = (29,31)
ARM = ("student_W_student_h","student_W_teacher_h","teacher_W_student_h","teacher_W_teacher_h")
FEATURE_RIDGE, MAX_GAP, MAX_RANK = .15, 3., 8


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    training = prior.pinned(support.LOCK)
    proof = prior.pinned(support.OUT)
    verify(Path(proof["raw"]), proof["raw_sha256"])
    if len(training["examples"])!=2 or not all(sorted(proof["strict_shapes"][key])==[1,4]
                                                for key in training["examples"]):
        raise ValueError("Rank-two transport requires both certified native training actions")
    external = prior.pinned(target.LOCK)
    observed = prior.pinned(measured.OUT)
    if len(observed["rows"])!=observed["n"]:
        raise ValueError("Independent operation and flank registry is incomplete")
    records = []
    for row in observed["rows"]:
        if row["stratum"]=="archive_wrap":
            continue
        key, shape = row["id"], row["shape"]
        event = external["proposals"][key]["shapes"][str(shape)]
        old = {r["id"]:r for r in external["native_source_rows"][str(shape)]}
        prefix = [old[case["id"]]["tokens"][:event["offset"]] for case in event["batch"]]
        if prefix[event["lane"]]!=event["prefix"]:
            raise ValueError("Existing operation history changed under the same geometry")
        records.append({"id":key,"shape":shape,"step":event["offset"],"lane":event["lane"],
                        "group":event["batch"],"prefixes":prefix,"stratum":row["stratum"],
                        "native":event["native"],"expected_action":row["correct"],
                        "native_baseline":old[key]})
    counts = Counter(x["stratum"] for x in records)
    if counts!={"operation_repair":4,"literal":4}:
        raise ValueError(f"Unexpected independent operation roster: {counts}")
    shards = prior.pinned(source.source.LOCK)
    model = external["models"][study.STUDENT]
    dependencies = (Path(__file__),Path(support.__file__),Path(target.__file__), support.LOCK,support.OUT,
                    target.LOCK,measured.OUT,study.LOCK,source.source.LOCK)
    result = {"pins":{str(path):sha(path) for path in dependencies},"gpu":3,"layers":list(LAYERS),
              "student":model,"teachers":{r:shards["models"][r] for r in ("code31","think")},
              "fit_teacher":"code31","secondary_teacher":"think",
              "training":training["examples"],"independent_operations":records,
              "cap":384,"stops":external["stops"],"body_layers":list(LAYERS),"feature_ridge":FEATURE_RIDGE,
              "maximum_proposed_gap":MAX_GAP,"maximum_proposed_rank":MAX_RANK,
              "parameters":model["parameters"],
              "policy":"Only the two prior certified presence programs supply fit state, action labels and residuals. "
                       "Rebase both at exact shared histories on the same 6.93B receiver used for the distinct earlier "
                       "operation calibration. Train a rank-two body map of receiver FFN features, and separately a "
                       "nonnegative three-coefficient teacher action map. Never supply test correct actions during either "
                       "transfer. Use test correct actions only for evaluation and clearly labeled direct-pair oracle "
                       "and action-informed residual controls. This is a separate-operation native intervention probe "
                       "at frozen positions, not a newly scored held-out system. No residue holdout data or outputs."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,result)
    return result


class Trace:
    def __init__(self,profile):
        self.step,self.lane = profile["step"],profile["lane"]
        self.offset = 0
        self.residual,self.hidden,self.head = None,None,None
        self.vectors = {}

    def ff(self,layer):
        def observe(_module,_args,value):
            if self.offset==self.step:
                self.vectors[layer] = value[self.lane,-1].float().detach().clone()
        return observe

    def norm(self,_module,args):
        if self.offset==self.step:
            self.residual=args[0][self.lane,-1].float().detach().clone()

    def readout(self,_module,args,logits):
        if self.offset==self.step:
            previous=args[0]
            new=torch.empty_strided(previous.shape,previous.stride(),device=previous.device,dtype=previous.dtype)
            new.copy_(previous)
            self.hidden=new
            self.full=logits.detach().clone()
            self.head=logits[self.lane,-1].float().detach().clone()
        self.offset+=1


def capture(net,tok,plan,profile):
    trace = Trace(profile)
    attached = [net.model.layers[i].post_feedforward_layernorm.register_forward_hook(trace.ff(i)) for i in LAYERS]
    attached.extend((net.model.norm.register_forward_pre_hook(trace.norm),net.lm_head.register_forward_hook(trace.readout)))
    try:
        source.generate(net,tok,plan|{"cap":profile["step"]+1},profile["group"],
                        anchors=dict(enumerate(profile["prefixes"])),scored=[])
    finally:
        for hook in attached:
            hook.remove()
    if trace.head is None or trace.residual is None or set(trace.vectors)!=set(LAYERS):
        raise ValueError("Frozen native state missed the exact intervention offset")
    if not torch.equal(net.lm_head(trace.hidden),trace.full):
        raise ValueError("Own native head failed the full-vocabulary stride-preserved A/A check")
    return trace


def profile_tokens_shared(tokenizers,profile):
    for case,stem in zip(profile["group"],profile["prefixes"],strict=True):
        ids=case["input_ids"]+stem
        if len(stem)!=profile["step"] or any(t.decode(ids,skip_special_tokens=False)!=
                                           tokenizers[0].decode(ids,skip_special_tokens=False) for t in tokenizers[1:]):
            raise ValueError("Student and teachers disagree about the exact compiled program prefix")


def cross(student,teacher,actual,donor,profile):
    lane = profile["lane"]
    value = (actual.head,student.lm_head(donor.hidden)[lane,-1].float(),
             teacher.lm_head(actual.hidden)[lane,-1].float(),donor.head)
    if any(z.shape!=actual.head.shape for z in value):
        raise ValueError("Incompatible vocabulary geometry")
    return value


def feature(state):
    parts = [state.vectors[layer]/state.vectors[layer].norm() for layer in LAYERS]
    return torch.cat(parts)/(len(parts)**.5)


def contrast(bundle):
    a,b,c,d = bundle
    return torch.stack((b-a,c-a,d-b-c+a),dim=1)


def top(scores,action):
    reading = support.upstream.top(scores,action)
    margin,rival = support.margin(scores,action)
    return reading|{"margin_over_other":margin,"rival":rival}


def fit_logits(training):
    cached = [(case["target"],bundle[0].double().cpu().numpy(),contrast(bundle).double().cpu().numpy())
              for case,bundle in training]
    active = set()
    for i,(desired,base,diff) in enumerate(cached):
        for vector in (base,base+diff.sum(axis=1)):
            active.update((i,int(k)) for k in np.argpartition(vector,-16)[-16:] if k!=desired)
    history = []
    for repeat in range(5):
        points = []
        required = []
        for i,k in sorted(active):
            wanted,base,diff = cached[i]
            points.append(diff[wanted]-diff[k])
            required.append(float(base[k]-base[wanted]+.0625))
        A,y = np.stack(points),np.array(required)
        result = minimize(lambda x:(0.5*x@x,x),np.ones(3),jac=True,method="SLSQP",
                          bounds=[(0,2.5)]*3,constraints={"type":"ineq","fun":lambda v:A@v-y,"jac":lambda v:A},
                          options={"maxiter":500,"ftol":1e-12})
        beta = result.x
        missing, measured = [],[]
        for i,(target,constant,design) in enumerate(cached):
            score = constant+design@beta
            winner = int(np.argmax(score))
            s=score.copy()
            s[target]=-np.inf
            rival=int(s.argmax())
            margin=float(score[target]-s[rival])
            measured.append({"winner":winner,"target":target,"margin":margin,"rival":rival})
            if margin<.0625-1e-7:
                missing.append((i,rival))
        history.append({"weights":beta.tolist(),"positions":measured,"solver_success":bool(result.success)})
        if not missing:
            return beta,history
        if not set(missing)-active:
            break
        active.update(missing)
    return None,history


def cap_patch(delta, bound):
    norm=float(delta.norm())
    return delta if norm<=bound else delta*(bound/norm)


@torch.inference_mode()
def run():
    config = freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    teacher_protocol = {"models":config["teachers"]}
    original_geometry = {key:{r["shape"]:r for r in value} for key,value in config["training"].items()}
    operations = {}
    for row in config["independent_operations"]:
        operations.setdefault(row["id"],{})[row["shape"]] = row
    training, results = {},{}
    with prior.gpu_lease(config["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        student,st = prior.model({"models":{graft.ROLE:config["student"]}},graft.ROLE,device)
        code,ct = source.source.open_role(teacher_protocol,"code31",device)
        think,tt = source.source.open_role(teacher_protocol,"think",device)
        vote_training = []
        for key,registered in original_geometry.items():
            state = {}
            for shape,profile in registered.items():
                profile_tokens_shared((st,ct),profile)
                receiver = capture(student,st,config,profile)
                teacher = capture(code,ct,config,profile)
                paired = cross(student,code,receiver,teacher,profile)
                if int(teacher.head.argmax())!=profile["target"]:
                    raise ValueError("Authenticated teacher action changed under the original program prefix")
                state[shape] = (receiver,teacher)
                vote_training.append((profile,paired))
            want = registered[1]["target"]
            base = {shape:arm[0] for shape,arm in state.items()}
            residual,record = support.shared_fit(student,st,config,registered,base,want)
            if residual is None:
                raise ValueError("Verified source correction became infeasible in the reloaded receiver")
            training[key] = {"f":torch.stack([feature(x[0]) for x in state.values()]).mean(0),"patch":residual,
                             "record":record,"native":{shape:top(v[0].head,want) for shape,v in state.items()}}
            print("conditional transport training",key,float(residual.norm()),training[key]["native"],flush=True)
        basis = torch.stack([r["f"] for r in training.values()])
        directions = torch.stack([r["patch"] for r in training.values()])
        gram = basis@basis.T
        regularizer = config["feature_ridge"]*float(torch.diagonal(gram).mean())
        G = gram+torch.eye(len(gram),device=device)*regularizer
        beta,learned = fit_logits(vote_training)
        if beta is None:
            print("conditional score model cannot separate its source actions",flush=True)
        weights = None if beta is None else torch.tensor(beta,device=device,dtype=torch.float32)
        limit = float(directions.norm(dim=1).max())
        report = {"pins":{str(LOCK):sha(LOCK)},"training":{key:{"norm":float(r["patch"].norm()),
                  "native":r["native"],"oracle":r["record"]} for key,r in training.items()},
                  "gram":gram.cpu().tolist(),"beta":None if beta is None else beta.tolist(),"beta_training":learned,
                  "parameters":config["parameters"]}
        write_json(TRAIN,report)
        print("sealed fitted models",report["beta"],report["gram"],flush=True)
        for key,registered in operations.items():
            states,signals = {},{}
            rows = {"stratum":registered[1]["stratum"],"native":{},"conditioned":{},"arms":{}}
            for shape,profile in registered.items():
                profile_tokens_shared((st,ct,tt),profile)
                actual = capture(student,st,config,profile)
                c,c2 = capture(code,ct,config,profile),capture(think,tt,config,profile)
                states[shape] = actual
                signals[shape] = (cross(student,code,actual,c,profile),cross(student,think,actual,c2,profile))
                rows["native"][shape] = top(actual.head,profile["expected_action"])
            # Shape-averaged, teacher-free activation mapping does not inspect target actions.
            pooled = torch.stack([feature(v) for v in states.values()]).mean(0)
            coefficients = torch.linalg.solve(G,basis@pooled)
            residual = cap_patch(coefficients@directions,limit)
            same_dose = cap_patch(directions.mean(0),float(residual.norm()))
            if float(same_dose.norm())>0:
                same_dose *= residual.norm()/same_dose.norm()
            interventions = {"rank2_student_body":residual,"mean_source_body":same_dose}
            rows["rank2_coefficients"] = coefficients.cpu().tolist()
            if weights is not None:
                for index,teacher_name in enumerate(("code31","think")):
                    decisions = {}
                    for shape,bundles in signals.items():
                        combined = bundles[index][0]+contrast(bundles[index])@weights
                        proposed = int(combined.argmax())
                        control = top(states[shape].head,proposed)
                        decisions[shape] = {"action":proposed,"old_action":control["argmax"],
                                            "rank_in_student":control["rank"],"gap":-control["target_minus_winner"]}
                    vals=list(decisions.values())
                    permitted=vals[0]["action"]==vals[1]["action"] and all(
                        v["action"]!=v["old_action"] and v["action"] not in config["stops"]
                        and v["rank_in_student"]<=MAX_RANK and v["gap"]<=MAX_GAP and st.id_to_token(v["action"]) is not None
                        for v in vals)
                    member={"proposals":decisions,"admitted":permitted}
                    rows["conditioned"][teacher_name]=member
                    if permitted:
                        chosen=vals[0]["action"]
                        delta,steps=support.shared_fit(student,st,config,registered,states,chosen)
                        member["student_geometry_fit"]=steps
                        if delta is not None:
                            interventions[f"teacher_aligned_{teacher_name}"]=delta
            wanted = registered[1]["expected_action"]
            # The correct-action oracle is reported separately and cannot select transfer methods.
            if rows["stratum"]=="operation_repair" and all(r["correct_rank"]<=MAX_RANK if "correct_rank" in r else
                    r["rank"]<=MAX_RANK for r in rows["native"].values()) and all(
                    r["target_minus_winner"]>=-MAX_GAP for r in rows["native"].values()):
                delta,steps=support.shared_fit(student,st,config,registered,states,wanted)
                rows["direct_body_oracle"]=steps
                if delta is not None:
                    interventions["direct_pair_body_oracle"]=delta
            for label,correction in interventions.items():
                out = {}
                for shape,profile in registered.items():
                    probe,_ = support.native_state(student,st,config,profile,correction)
                    record=top(probe.head,wanted)|{"original_winner":int(states[shape].head.argmax()),
                              "actual_norm":probe.realized[31],"patch_l2":float(correction.norm())}
                    # Follow actual native continuation when the body intervention really changes a decision, 
                    # or for the explicit target-informed control.
                    if record["argmax"]!=record["original_winner"] or label=="direct_pair_body_oracle":
                        _,finished=support.native_state(student,st,config,profile,correction,full=True)
                        tokens=source.words(finished)
                        prefix_ok=tokens[:profile["step"]]==profile["prefixes"][profile["lane"]]
                        record["full"]={"prefix_exact":prefix_ok,"strict":prefix_ok and finished["strict"],
                                        "eos":finished["terminal"],"tokens":len(tokens),"score":finished["score"]}
                    out[shape]=record
                rows["arms"][label]=out
                print("separate native operation",key,label,{s:(r["argmax"],r["rank"],r["margin_over_other"],
                                                               r.get("full")) for s,r in out.items()},flush=True)
            results[key]=rows
            audit={"pins":{str(LOCK):sha(LOCK),str(TRAIN):sha(TRAIN)},"same_parameter_count":config["parameters"],
                   "operations":results,"holds_old_public_panels_sealed":True}
            write_json(OUT,audit)
    return prior.pinned(OUT)


if __name__=="__main__":
    run()

"""Fit a BF16 noninterference margin over complete native arithmetic trajectories."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.ffn_margin_floor import margin_floor_update
from scripts import olmo31_long_math_guard as track
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo31_signature_body_readout import linear_b8

fit, parent, prior = track.fit, track.parent, track.prior
public, physical = track.public, track.physical
REPORT, WORK, BUILD, BUNDLE = track.REPORT, track.WORK, track.RESULT, track.BUNDLE
LOCK, MODELS = REPORT / "fit_protocol.json", REPORT / "physical.json"
READ, SAVE = track.READ, track.SAVE


def freeze():
    base, plan = track.freeze()
    recordings = {}
    for group in track.GROUPS:
        path = REPORT / f"{group}_capture.json"
        capture = READ(path)
        verify(track.LOCK,capture["protocol_sha256"])
        verify(capture["bundle"],capture["bundle_sha256"])
        verify(capture["raw"],capture["raw_sha256"])
        recordings[group] = capture
    sources = (Path(__file__),track.LOCK,track.ROWS,prior.OUT,prior.RECEIPT,
               *[REPORT/f"{g}_capture.json" for g in track.GROUPS])
    frozen = {"pins":{str(f):sha(f) for f in sources},"data":recordings,
              "minimum_source_body":3,"ridge":.0001,"ulp_padding":.0078125,
              "broad_rms_limit":READ(prior.LOCK)["bounds"]["broad_rms_limit"],
              "maximum_unprogrammed_ties":0,"dose_match_relative":.005,
              "scope":"Minimum per-row update confined to the nullspace of known code fits, hard protection "
                      "states and previous arithmetic anchors. Use first-choice competition along full "
                      "correctly completed native arithmetic trajectories. Recompute BF16 full-head logits "
                      "in physical B8 and add deterministic worst margins in rounds. The final "
                      "source code rollout is a gate, not a source of new constraints."}
    if LOCK.exists() and READ(LOCK)!=frozen:
        raise ValueError("The long arithmetic solver protocol changed")
    if not LOCK.exists():
        write_json(LOCK,frozen)
    return base,plan,frozen


def load_trace(frozen, device):
    states, stats = [], []
    for group in track.GROUPS:
        recorded = frozen["data"][group]
        with safe_open(recorded["bundle"],framework="pt",device="cpu") as data:
            if data.metadata()["protocol_sha256"]!=sha(track.LOCK):
                raise ValueError("The native activations used another capture protocol")
            states.append(data.get_tensor("hidden").to(device))
            stats.append(data.get_tensor("related").to(device))
    return torch.cat(states),torch.cat(stats)


def native_rows(h, whole, indices):
    result = [linear_b8(x,whole).index_select(1,indices) for x in h.split(128)]
    return torch.cat(result)


def competing(scores, ids, target, target_pos):
    wanted = scores.gather(1,target_pos[:,None]).flatten()
    rival_scores = scores.masked_fill(ids==target[:,None],-torch.inf)
    top = rival_scores.amax(1)
    sentinel = torch.iinfo(ids.dtype).max
    rival = ids.masked_fill(rival_scores!=top[:,None],sentinel).amin(1)
    difference = wanted-top
    wrong = (difference<0)|((difference==0)&(target>rival))
    return difference,rival,wrong


def choose_constraints(active, h, initial_scores, initial_ids, math_score, target, target_pos, before_gaps,
                       delta, ix, plan, rules):
    actual,rival,wrong = competing(math_score,initial_ids,target,target_pos)
    chosen = torch.where(wrong)[0]
    order = torch.argsort(actual[chosen],stable=True)
    widest = chosen[order[:plan["active_per_round"]]].tolist()
    by_id = {token:i for i,token in enumerate(ix.tolist())}
    for a in widest:
        top,k = int(target[a]),int(rival[a])
        key = (a,k)
        row = torch.zeros(len(ix),device=h.device)
        if top in by_id:
            row[by_id[top]] += 1
        if k in by_id:
            row[by_id[k]] -= 1
        if not row.any():
            raise ValueError("An immutable pair changed its preference")
        want = min(float(before_gaps[a]),plan["math_margin"])
        original = float(initial_scores[a,target_pos[a]]-initial_scores[a][initial_ids[a]==k][0])
        approximated = float((row @ delta) @ h[a].float())
        proposed = max(want-original,approximated+want-float(actual[a])+rules["ulp_padding"])
        previous = active[key][1] if key in active else -float("inf")
        active[key] = row,max(proposed,previous)
    return int(wrong.sum()),widest


def solve(active, h, basis, ridge):
    indices = torch.tensor([r[0] for r in active],device=h.device)
    xx = h[indices].double()
    norm = xx.norm(dim=1).clamp_min(1e-12)
    xx = xx/norm[:,None]
    remaining = xx-(xx@basis)@basis.T
    comp = torch.stack([r for r,_ in active.values()])
    bound = torch.tensor([v for _,v in active.values()],device=h.device)
    solved, nonzero = margin_floor_update(xx,remaining,norm,comp,bound,ridge)
    return solved,nonzero


def guards(net, base):
    code,count,wanted,broad = prior.code_states(net,base)
    _, definitions = prior.freeze()
    anchors = []
    for g,data in definitions["anchors"].items():
        step = data["position"]
        case = {"key":g,"ids":data["prompt"]["input_ids"],"forced":data["history"],"record":{step}}
        saved = parent.trace_cases(net,data["shape"],base["batch"],[case])
        anchors.append(saved[(g,step)][0])
    return torch.cat((code,torch.stack(anchors))),count,wanted,broad


def load_seed_rows(device, ix):
    with safe_open(prior.BUNDLE,framework="pt",device="cpu") as data:
        if not torch.equal(data.get_tensor("row_ids"),ix.cpu()):
            raise ValueError("The seen-guard seed uses different changed rows")
        return data.get_tensor("guard").to(device)


def score_on_source(net,tok,base,plan,frozen):
    result,criteria = {},{}
    n = base["batch"]
    inputs = READ(track.ROWS)
    scorer = public.public_math.evaluation.native
    for group in track.GROUPS:
        packet = inputs[group]
        layout = base | {"shape":{"math_canonical":plan["shape"][group]}}
        rows = [q for i in range(0,len(packet),n) for q in scorer.packet(net,tok,packet[i:i+n],layout,"math_canonical")]
        older = {q["id"]:q for q in READ(frozen["data"][group]["raw"])}
        accepted = {q["id"] for q in rows if q["strict"]}
        known = {k for k,q in older.items() if q["strict"]}
        stable = sum((q["tokens"],q["finish"])==(older[q["id"]]["tokens"],older[q["id"]]["finish"])
                     for q in rows)
        result[group] = rows
        criteria[group] = {"anchor":len(known),"candidate":len(accepted),"gains":sorted(accepted-known),
                           "losses":sorted(known-accepted),"identical_tokens_stop":stable}
    return result,criteria


def source_code(net,tok,base):
    sparse = READ(fit.RESULT)
    chosen, = [q for q in sparse["attempts"] if q["scale"] == sparse["scale"]]
    verify(chosen["source_raw"],chosen["source_raw_sha256"])
    existing = {v:{q["id"]:q for q in rows} for v,rows in READ(chosen["source_raw"]).items()}
    phase_base, _ = parent.phase.freeze()
    coded = base | {"shape":phase_base["shape"]}
    return parent.compare_rollout(net,tok,coded,READ(parent.phase.ROWS),existing)


@torch.inference_mode()
def fit_rows(base, plan, frozen, device):
    if BUILD.exists():
        verify(LOCK,READ(BUILD)["protocol_sha256"])
        return
    net,tok = parent.study.load(base,plan["source"],device)
    protected,length,targets,broad = guards(net,base)
    basis = parent.metric_basis(protected)
    h, raw = load_trace(frozen,device)
    ix = torch.tensor(plan["support"],device=device)
    n = len(ix)
    winner = raw[:,n].long()
    fixed_id = raw[:,n+2].long()
    fixed_score = raw[:,n+3,None]
    ids = torch.cat((ix.expand(len(h),n),fixed_id[:,None]),dim=1)
    found = ids == winner[:,None]
    if not (found.sum(1)==1).all():
        raise ValueError("The recorded mutable and immutable top rows do not identify the native winner")
    wanted_pos = found.int().argmax(1)
    original_scores = torch.cat((raw[:,:n],fixed_score),dim=1)
    before_gaps,_,before_wrong = competing(original_scores,ids,winner,wanted_pos)
    if before_wrong.any():
        raise ValueError("Native metadata reconstructed another top1 prediction")
    head = net.lm_head.weight.detach()
    old = head[ix].clone()
    seed = load_seed_rows(device,ix)
    head[ix] = seed
    fixed_code = parent.sample_logits(protected,head).argmax(1)
    known_targets = torch.tensor(targets,device=device)
    known_code_fit = int((fixed_code[:length]==known_targets).sum())
    reference_broad = parent.sample_logits(broad,head)
    reference_norm = reference_broad.norm()
    seed_scores = torch.cat((native_rows(h,head,ix),fixed_score),dim=1)
    _,_,start_wrong = competing(seed_scores,ids,winner,wanted_pos)
    max_correction = float((seed.float()-old.float()).norm())*plan["relative_correction_limit"]
    best, attempts, active = None,[],{}
    step_count = plan["analytic_iterations"]
    delta = torch.zeros_like(seed,dtype=torch.float32)
    report = {"protocol_sha256":sha(LOCK),"admitted":False,"reference_visited_math_states":len(h),
              "seed_changes":int(start_wrong.sum()),"protected_state_count":len(protected),
              "hard_rank":basis.shape[1],"code_fit_seed":known_code_fit,"attempts":attempts}
    print({k:x for k,x in report.items() if k!="attempts"},flush=True)

    for step in range(step_count+1):
        moved = (seed.float()+delta).to(seed.dtype)
        head[ix] = moved
        native = seed_scores if step==0 else torch.cat((native_rows(h,head,ix),fixed_score),dim=1)
        mismatch,new_constraints = choose_constraints(active,h,seed_scores,ids,native,winner,wanted_pos,
                                                      before_gaps,delta,ix,plan,frozen)
        protected_now = parent.sample_logits(protected,head).argmax(1)
        misses = int((protected_now != fixed_code).sum())
        size = float((moved.float()-seed.float()).norm())
        text_drift = float((parent.sample_logits(broad,head)-reference_broad).norm()/reference_norm)
        choice = {"iteration":step,"math_decisions_changed":mismatch,"code_math_hard_changes":misses,
                  "protected_text_rel_logit_difference":text_drift,"correction_frobenius":size,
                  "fraction_of_correction_limit":size/max_correction if max_correction else 0.,
                  "active_constraints":len(active)}
        attempts.append(choice)
        print(choice,flush=True)
        if not misses and size<=max_correction and text_drift<=frozen["broad_rms_limit"] and step:
            if best is None or (mismatch,size)<best[0]:
                best = (mismatch,size), moved.clone(),delta.clone(),choice
            if not mismatch:
                break
        if not new_constraints or step==step_count:
            break
        delta, binding = solve(active,h,basis,frozen["ridge"])
        choice["active_dual"] = binding

    if best is not None:
        _,selected,change,chosen = best
        head[ix] = selected
        outputs, math = score_on_source(net,tok,base,plan,frozen)
        raw = WORK / "development_math.json"
        SAVE(raw,outputs)
        report |= {"selected_native":chosen,"source_math":math,"source_math_raw":str(raw),"source_math_sha256":sha(raw)}
        print("math",math,flush=True)
        if not any(z["losses"] for z in math.values()):
            writer,coded = source_code(net,tok,base)
            src = WORK / "development_code.json"
            SAVE(src,writer)
            report |= {"source_code":coded,"source_code_raw":str(src),"source_code_sha256":sha(src)}
            print("code",coded,flush=True)
            if not any(z["loss_ids"] for z in coded.values()):
                dose = float((selected.float()-seed.float()).square().sum())
                scale = 1.
                inverse = (seed.float()-scale*change).to(seed.dtype)
                for _ in range(4):
                    anti = float((inverse.float()-seed.float()).square().sum())
                    if anti and abs(anti/dose-1)<frozen["dose_match_relative"]:
                        break
                    if not anti:
                        raise ValueError("The reverse control lost its physical weight displacement")
                    scale *= (dose/anti)**.5
                    inverse = (seed.float()-scale*change).to(seed.dtype)
                else:
                    raise ValueError("The exact BF16 dose control failed")
                save_file({"row_ids":ix.cpu(),"long_guard":selected.cpu(),"reverse":inverse.cpu()},
                          str(BUNDLE),metadata={"protocol_sha256":sha(LOCK)})
                report |= {"admitted":True,"tensor_bundle":str(BUNDLE),"tensor_bundle_sha256":sha(BUNDLE),
                           "forward_squared_correction":dose,"reverse_squared_correction":anti}
    write_json(BUILD,report)


def export(plan):
    proof = READ(BUILD)
    verify(LOCK,proof["protocol_sha256"])
    if not proof["admitted"]:
        print("The registered long-trajectory source gate rejected this candidate.",flush=True)
        return
    verify(BUNDLE,proof["tensor_bundle_sha256"])
    reference = READ(parent.study.transplant.REPORT/"portable_forward.json")
    source = Path(plan["source"]["path"])
    models = {}
    with safe_open(BUNDLE,framework="pt",device="cpu") as payload:
        if payload.metadata()["protocol_sha256"] != sha(LOCK):
            raise ValueError("The exported sparse bundle did not use the admitted fit")
        for role in ("long_guard","reverse"):
            models[role] = physical.publish_sparse(source,WORK/f"standalone_{role}",reference["shards_and_sidecars"],
                                                   payload.get_tensor("row_ids"),payload.get_tensor(role),
                                                   physical.PARAMETERS)
    receipt = {"protocol_sha256":sha(LOCK),"construction_sha256":sha(BUILD),"models":models}
    if MODELS.exists() and READ(MODELS)!=receipt:
        raise ValueError("The physical long-trajectory checkpoint changed")
    write_json(MODELS,receipt)
    print(MODELS,{k:v["path"] for k,v in models.items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","fit","export"))
    cli.add_argument("--gpu",type=int,default=2)
    args = cli.parse_args()
    base,plan,protocol = freeze()
    if args.stage=="freeze":
        print(sha(LOCK),flush=True)
    elif args.stage=="export":
        export(plan)
    else:
        lease = parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            fit_rows(base,plan,protocol,device)

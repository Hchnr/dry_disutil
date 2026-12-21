"""Fold a guarded same-history prompt-state transport into the BF16 readout."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import audit_olmo31_completion_phase_donor as donor
from scripts import fit_olmo31_opening_readout as opening
from scripts import fit_olmo31_output_contract as earlier
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo31_signature_body_readout import linear_b8

phase = donor.phase
study = phase.study
READ, SAVE = phase.READ, phase.SAVE
REPORT = phase.REPORT / "static_body_transport"
WORK = phase.WORK / REPORT.name
LOCK, RESULT = REPORT/"protocol.json", REPORT/"construction.json"
WEIGHTS = WORK/"readout_candidates.safetensors"


def freeze():
    base, decision, archived = donor.freeze()
    origin = donor.REPORT/"paired_controls.json"
    if not origin.is_file():
        raise FileNotFoundError(origin)
    prompts = opening.freeze()
    paths = (Path(__file__), donor.LOCK, phase.LOCK, phase.ROWS, origin, opening.LOCK)
    frozen = {
        "pins": {str(p): sha(p) for p in paths}, "source": base["models"]["math_forward"],
        "contexts": donor.VIEWS, "body_positions": 4, "math_positions": 6,
        "ridge": .018, "broad_cost": 5., "scales": [.35, .65, 1., 1.35],
        "broad_rms_limit": .003, "relative_dose_limit": .012, "minimum_gain": 3,
        "scope": "Fit the four same-prefix post-norm donor states using all available source pairs, without "
                 "choosing donors by assertions or injecting any donor token during evaluation. Keep common "
                 "prefixes, native math and existing executable donor trajectories as linear protection. "
                 "Use broad unlabeled text to penalize drift. Fold the linear solution into the native BF16 "
                 "weight and select scale only on unforced development trajectories.",
    }
    if LOCK.exists() and READ(LOCK) != frozen:
        raise ValueError("Static body transport protocol changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, frozen)
    return base, frozen, decision, archived, prompts


def trace_cases(net, config, batch, items):
    """Capture native states at registered histories, without changing model weights."""
    captures, recorded = [], {}
    with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(lambda _, rows: captures.append(rows[0])):
        decoder = FixedShapeDecoder(net, batch=batch, physical_batch=batch, context=config["context"],
                                    max_prompt=config["prompt_width"])
        recurrent = captures[-1]
        for begin in range(0, len(items), batch):
            pack = items[begin:begin+batch]
            inputs = [entry["ids"] for entry in pack]
            counts = [max(entry["record"]) for entry in pack]
            captures.clear()
            scores = decoder.prefill(inputs, list(range(len(pack))))
            hidden = earlier.by_prefill_position(captures, inputs, recurrent.dtype, recurrent.device)
            for step in range(max(counts)+1):
                winners = scores[:len(pack)].argmax(-1).tolist()
                moves, offsets = [0]*batch, [0]*batch
                for i, x in enumerate(pack):
                    if step in x["record"]:
                        recorded[(x["key"], step)] = (hidden[i].clone(), winners[i])
                    if step < counts[i]:
                        moves[i] = winners[i] if x["forced"] is None else x["forced"][step]
                        offsets[i] = len(inputs[i])+step
                if step < max(counts):
                    decoder.step(moves, offsets)
                    hidden, scores = recurrent, decoder.decode_logits
    return recorded


def corpora(views, archived, decision, limit):
    items, pairs, hard, successful = [], [], [], {}
    for left, right in donor.VIEWS.items():
        _, alternate = donor.native(right)
        for view, variant in ((left, archived[left]), (right, alternate)):
            for q in views[view]:
                k = q["id"]
                native = variant[k]
                key = (view, k)
                hard.append((key, 0))
                protect = [0]
                if native["strict"] and native["strict_format"]:
                    protect += list(range(1, min(len(native["tokens"]), 256), 4))
                    if len(native["tokens"]) <= 256:
                        protect.append(len(native["tokens"]))
                    successful[key] = native["tokens"]
                hard.extend((key, i) for i in protect[1:])
                items.append({"key": key, "ids": q["input_ids"], "forced": native["tokens"], "record": set(protect)})
        cases = {v: {q["id"]: q for q in views[v]} for v in (left,right)}
        for k, action in decision["actions"][left].items():
            if not action:
                continue
            prefix = action["common"]
            width = len(prefix)
            tail = action["forced_tokens"][:limit]
            for view in (left, right):
                key = (view, k, "matched")
                protect = list(range(width)) if view == left else []
                hard.extend((key, i) for i in protect)
                items.append({"key": key, "ids": cases[view][k]["input_ids"], "forced": prefix+tail,
                              "record": set(protect+[width+i for i in range(len(tail))])})
            pairs.extend((((left,k,"matched"), width+i), ((right,k,"matched"), width+i), t)
                         for i,t in enumerate(tail))
    return items, pairs, hard, successful


def metric_basis(rows):
    # Gram eigensolve avoids an arbitrary QR direction for exact duplicate states.
    rows = F.normalize(rows.double(), dim=-1)
    vals, vecs = torch.linalg.eigh(rows @ rows.T)
    live = vals > vals.max()*1e-9
    return rows.T @ (vecs[:, live] / vals[live].sqrt())


def protected_transport(x, y, guard, broad, ridge, broad_cost):
    """Solve the regularized linear map without constructing a dense hidden-by-hidden matrix."""
    d = x.double().norm(dim=-1,keepdim=True).clamp_min(1)
    x = x.double()/d
    change = y.double()/d-x
    basis = metric_basis(guard)
    q = x.T - basis @ (basis.T @ x.T)
    soft = F.normalize(broad.double(), dim=-1)
    soft = soft - (soft @ basis) @ basis.T
    regular = soft @ soft.T
    regular.diagonal().add_(1/broad_cost)
    q = q - soft.T @ torch.linalg.solve(regular, soft @ q)
    gram = x @ q
    gram = (gram+gram.T)*.5
    gram.diagonal().add_(ridge)
    u = torch.linalg.solve(gram, q.T).T
    info = {"hard_rank": basis.shape[1], "relative_train_fit_error": float((x@u@change-change).norm()/change.norm()),
            "hard_mapping_max": float((F.normalize(guard.double(),dim=-1) @ u @ change).abs().max()),
            "residual_state_energy": float((x.double() @ u @ change).square().sum())}
    return u.float(), change.float(), info


def sample_logits(x, head):
    return torch.cat([linear_b8(batch, head) for batch in x.split(128)])


def changed_head(head, u, delta, scale):
    updated = torch.empty_like(head)
    magnitude = 0.
    for i in range(0, len(head), 2048):
        part = head[i:i+2048].float()
        changed = (part + scale*((part @ delta.T) @ u.T)).to(head.dtype)
        updated[i:i+2048] = changed
        magnitude += float((changed.float()-part).square().sum())
    return updated, magnitude


def compare_rollout(net, tok, base, views, native):
    results, scores = {}, {}
    n = base["batch"]
    with decoder_layer_rope():
        dec = study.native_decoder(net, base, "fresh")
        for name, data in views.items():
            result = [r for i in range(0,len(data),n) for r in study.packet(dec,tok,data[i:i+n],base,"fresh")]
            for q in result:
                text = tok.decode(q["tokens"],skip_special_tokens=False)
                q["strict_format"] = phase.strict.matching_format("fenced",text)
            good = {q["id"] for q in result if q["strict"] and q["strict_format"]}
            known = {k for k,q in native[name].items() if q["strict"] and q["strict_format"]}
            results[name] = result
            scores[name] = {"opening":sum(q["requested_opening"] for q in result),
                            "execution":sum(q["correct"] for q in result),
                            "joint":len(good),"gain_ids":sorted(good-known),"loss_ids":sorted(known-good)}
    return results, scores


@torch.inference_mode()
def construct(base, plan, decision, archived, priors, device):
    if RESULT.exists():
        verify(LOCK, READ(RESULT)["protocol_sha256"])
        return
    net,tok = study.load(base,plan["source"],device)
    views = READ(phase.ROWS)
    batch = base["batch"]
    items,pairs,hard,successful = corpora(views,archived,decision,plan["body_positions"])
    records = trace_cases(net,base["shape"]["fresh"],batch,items)
    print("captured",len(records),"strict development protections",len(successful),flush=True)
    for _, key, donor_token in pairs:
        if records[key][1] != donor_token:
            raise ValueError(f"A registered alternate native token diverged in replay: {key}")
    for key, seq in successful.items():
        if (key,len(seq)) in records and records[(key,len(seq))][1] not in base["stops"]:
            raise ValueError("A protected source trajectory no longer naturally stops")
    x = torch.stack([records[a][0] for a,_,_ in pairs])
    y = torch.stack([records[b][0] for _,b,_ in pairs])
    wanted = torch.tensor([t for _,_,t in pairs],device=device)
    guard = torch.stack([records[k][0] for k in hard])
    math_rows = priors["math"]
    width = (max(len(q["input_ids"]) for q in math_rows)+63)//64*64
    depth = plan["math_positions"]
    math = [{"key":q["id"], "ids":q["input_ids"], "forced":None, "record":set(range(depth))}
            for q in math_rows]
    shape = {"prompt_width":width,"context":(width+depth+127)//128*128}
    math_states = torch.stack([x[0] for x in trace_cases(net,shape,batch,math).values()])
    guard = torch.cat((guard,math_states))
    broad = opening.guard_text(net,priors["broad_guards"])[::4].contiguous()
    u, delta, stats = protected_transport(x,y,guard,broad,plan["ridge"],plan["broad_cost"])
    head = net.lm_head.weight.detach().clone()
    original = sample_logits(x,head)
    native = sample_logits(y,head)
    broad_before = sample_logits(broad,head)
    guard_before = sample_logits(guard,head).argmax(1)
    scale_free = (x.float() @ u @ delta)/x.float().norm(dim=1,keepdim=True).clamp_min(1)
    stats |= {"pairs":len(pairs),"fit_native_agreements":int((original.argmax(1)==wanted).sum()),
              "reference_agreements":int((native.argmax(1)==wanted).sum()),"guards":len(guard),
              "broad_positions":len(broad),"source_statistic":float(scale_free.norm())}
    print(stats,flush=True)
    original_norm = sum(float(t.float().square().sum()) for t in head.split(2048))**.5
    native_programs = archived | {v:donor.native(v)[1] for v in donor.VIEWS.values()}
    tries, winner = [], None
    for scale in plan["scales"]:
        physical, dose = changed_head(head,u,delta,scale)
        after = sample_logits(x,physical)
        b_after = sample_logits(broad,physical)
        outcome = {"scale":scale,"rank_bound":len(pairs),"physical_squared_dose":dose,
                   "relative_frobenius_dose":dose**.5/original_norm,
                   "protected_top1_changes":int((sample_logits(guard,physical).argmax(1) != guard_before).sum()),
                   "broad_rel_logits_rms":float((b_after-broad_before).norm()/broad_before.norm()),
                   "fit_aligned_top1":int((after.argmax(1)==wanted).sum()),
                   "fit_aligned_delta_rms":float((after-original).norm()/original.norm())}
        tries.append(outcome)
        print(outcome,flush=True)
        if (outcome["relative_frobenius_dose"] > plan["relative_dose_limit"]
                or outcome["broad_rel_logits_rms"] > plan["broad_rms_limit"]
                or outcome["protected_top1_changes"]):
            continue
        net.lm_head.weight.copy_(physical)
        captured, scored = compare_rollout(net,tok,base,views,native_programs)
        dest = WORK/f"source_{scale}.json"
        SAVE(dest,captured)
        outcome |= {"free_generation":scored,"source_raw":str(dest),"source_raw_sha256":sha(dest)}
        print("rollout",scale,scored,flush=True)
        if (sum(len(scored[v]["gain_ids"]) for v in donor.VIEWS) >= plan["minimum_gain"]
                and not any(value["loss_ids"] for value in scored.values())
                and min(q["opening"] for q in scored.values()) == phase.READ(phase.LOCK)["per_view"]):
            winner = scale, dose, physical
            break

    result = {"protocol_sha256":sha(LOCK),"geometry":stats,"attempts":tries,"admitted":False}
    if winner is not None:
        from safetensors.torch import save_file

        scale,dose,physical = winner
        reverse_scale = scale
        reverse, negative = changed_head(head,u,delta,-reverse_scale)
        for _ in range(3):
            if abs(negative/dose-1.) <= .001:
                break
            reverse_scale *= (dose/negative)**.5
            reverse,negative = changed_head(head,u,delta,-reverse_scale)
        if abs(negative/dose-1.) > .005:
            raise ValueError("The opposite-direction BF16 control failed dose matching")
        save_file({"forward":physical.cpu().contiguous(),"reverse":reverse.cpu().contiguous()},
                  str(WEIGHTS),metadata={"protocol_sha256":sha(LOCK)})
        result |= {"admitted":True,"scale":scale,"negative_scale":reverse_scale,"negative_dose":negative,
                   "tensor_bundle":str(WEIGHTS),"tensor_bundle_sha256":sha(WEIGHTS)}
    write_json(RESULT,result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","construct"))
    cli.add_argument("--gpu",type=int,default=2)
    args = cli.parse_args()
    base,plan,decision,archived,priors = freeze()
    if args.stage == "freeze":
        print(sha(LOCK),flush=True)
    else:
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            construct(base,plan,decision,archived,priors,device)

"""Test actual reciprocal teacher residuals at the full native decoder boundary."""

import argparse
from pathlib import Path

import torch

from scripts import audit_olmo3_fallback_memory_forks as forks
from scripts import audit_olmo3_state_control_forks as causal
from scripts.ifeval_run import sha, write_json


study, prior, driver = forks.study, forks.prior, forks.driver
LOCK, OUT = study.receipt("full_state_protocol"), study.receipt("full_state_causal")
LAYERS = (30, 28)
DOSES = (.1, .2, .35)
SALT = 708130


def profile(item, rows, baseline, index, shape):
    words = driver.words(baseline[str(shape)][index])
    donor = item["tokens"]
    offset = next((i for i, (a, b) in enumerate(zip(words, donor)) if a != b), None)
    if offset is None or offset < 6:
        return None
    start, lane = index - index % shape, index % shape
    group = rows[start:start + shape]
    return {"group": group, "lane": lane, "position": offset, "target": donor[offset], "incumbent": words[offset],
            "prefixes": [driver.words(r)[:offset] for r in baseline[str(shape)][start:start + shape]]}


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    base, rows = study.saved("student"), prior.READ(study.SOURCE)
    donors = study.saved("donors")["eligible"]
    plan = study.freeze()
    records = []
    for index, q in enumerate(rows):
        candidates = []
        for item in donors.get(q["id"], []):
            shapes = {str(b): profile(item, rows, base, index, b) for b in (4, 1)}
            if any(v is None or v["target"] in plan["stops"] for v in shapes.values()):
                continue
            a, b = shapes.values()
            if (a["target"], a["incumbent"]) != (b["target"], b["incumbent"]):
                continue
            candidates.append((min(a["position"], b["position"]), item["teacher"], item, shapes))
        if candidates:
            _, _, chosen, shapes = max(candidates, key=lambda x: (x[0], x[1]))
            records.append({"i":index, "id": q["id"], "family":q["family"], "teacher":chosen["teacher"],
                            "training_example": chosen["anchor"].endswith("_training_example"),
                            "reciprocal": rows[index^1], "shapes":shapes})
    # One representative of each new state family, with deterministic input ordering.
    used, picked = set(), []
    for q in records:
        if q["family"] not in used:
            picked.append(q)
            used.add(q["family"])
    pins = (Path(__file__), study.LOCK, study.receipt("student"), forks.DONORS)
    lock = {"pins": {str(p):sha(p) for p in pins},"profiles":picked,"layers":LAYERS,"doses":DOSES,"salt":SALT,
            "scope":"At identical natural source prefixes, extract complete Code/Think teacher decoder-layer outputs "
                    "for correct and reciprocal instructions. Move one native current-token state before later decoder layers. "
                    "Use one B1/B4-shared vector and match its absolute residual magnitude between direction, reverse and "
                    "permuted controls. No output token is forced. Test natural full execution and actual EOS at the "
                    "first shared local-dose success only. No held text, output, or score is consumed."}
    write_json(LOCK,lock)
    return lock


class LayerWatch:
    def __init__(self, profile, layer, move):
        self.profile, self.layer, self.move = profile, layer, move
        self.offset, self.state, self.logits, self.dose = 0, None, None, 0.

    def position(self, _module, _inputs, output):
        if self.offset != self.profile["position"]:
            return None
        lane = self.profile["lane"]
        subset = output[lane, -1]
        self.state = subset.detach().float().clone()
        if self.move is None:
            return None
        updated = torch.empty_strided(output.shape, output.stride(), dtype=output.dtype, device=output.device)
        updated.copy_(output)
        updated[lane, -1] = (self.state + self.move).to(output.dtype)
        self.dose = float((updated[lane, -1].float() - self.state).norm())
        return updated

    def head(self, _module, _inputs, logits):
        if self.offset == self.profile["position"]:
            self.logits = logits[self.profile["lane"], -1].detach().float().clone()
        self.offset += 1


def record(model, tok, plan, profile, layer, direction=None, full=False):
    watch = LayerWatch(profile, layer, direction)
    hooks = (model.model.layers[layer].register_forward_hook(watch.position),
             model.lm_head.register_forward_hook(watch.head))
    try:
        config = plan if full else plan | {"cap": profile["position"]+1}
        anchors = None if full else dict(enumerate(profile["prefixes"]))
        output, _ = driver.generate(model,tok,config,profile["group"],anchors=anchors,scored=[profile["lane"]] if full else [])
    finally:
        for handle in hooks:
            handle.remove()
    if watch.state is None or watch.logits is None:
        if full:
            return watch,output[profile["lane"]]
        raise ValueError("The exact teacher or student state was not reached")
    return watch, output.get(profile["lane"])


def teacher_profile(tok, profile, item, opposite):
    group = list(profile["group"])
    lane = profile["lane"]
    case = item["reciprocal"] if opposite else group[lane]
    if item["training_example"]:
        case = case | {"question": case["question"] + " For example, " + case["tests"][0].removeprefix("assert ") + "."}
    prompt = prior.OLD.prior.code_prompt(case)
    group[lane] = case | {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids}
    return profile | {"group": group}


def margin(watch, profile):
    if watch.logits is None:
        return None
    scores=watch.logits
    expected=profile["target"]
    top=int(scores.argmax())
    return {"top":top,"rank":1+int((scores>scores[expected]).sum())+
            int((scores[:expected]==scores[expected]).sum()), "target_gap":float(scores[top]-scores[expected]),
            "target_vs_incumbent":float(scores[expected]-scores[profile["incumbent"]])}


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.saved("full_state_causal")
    lock, plan = freeze(), study.freeze()
    source = prior.pinned(driver.source.LOCK)
    cases = prior.READ(study.SOURCE)
    trials, qualified = [], {}
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model({"models":{"pupil":plan["model"]}},"pupil",device)
        for role in forks.TEACHERS:
            group = [q for q in lock["profiles"] if q["teacher"] == role]
            if not group:
                continue
            teacher, ttok = driver.source.open_role(source,role,device)
            for item in group:
                states = []
                for layer in lock["layers"]:
                    snapshots, shifts = {},[]
                    for shape, shape_plan in item["shapes"].items():
                        local,_ = record(net,tok,plan,shape_plan,layer)
                        peer = [record(teacher,ttok,plan,teacher_profile(ttok,shape_plan,item,x),layer)[0]
                                for x in (False,True)]
                        if int(local.logits.argmax()) != shape_plan["incumbent"]:
                            raise ValueError("Archived pupil did not reappear at source A/A state")
                        snapshots[shape] = local,peer
                        shifts.append(peer[0].state-peer[1].state)
                    vector = torch.stack(shifts).mean(0)
                    if not torch.isfinite(vector).all() or float(vector.norm()) == 0.:
                        continue
                    source_context = {shape: {"native":margin(data[0],item["shapes"][shape]),
                                              "teacher_own":margin(data[1][0],item["shapes"][shape]),
                                              "teacher_inverse":margin(data[1][1],item["shapes"][shape])}
                                      for shape,data in snapshots.items()}
                    limit = min(float(data[0].state.norm()) for data in snapshots.values())
                    for level in lock["doses"]:
                        delta = vector * (min(limit*level,float(vector.norm())) / float(vector.norm()))
                        small = {}
                        for shape,q in item["shapes"].items():
                            changed,_ = record(net,tok,plan,q,layer,delta)
                            small[shape] = margin(changed,q) | {"measured_l2":changed.dose}
                        result={"id":item["id"],"family":item["family"],"layer":layer,"fraction":level,
                                "context":source_context,"measure":small}
                        states.append(result)
                        print("fallback full-state",item["id"],layer,level,small,flush=True)
                        if not all(x["rank"]==1 for x in small.values()):
                            continue
                        directions = {"correct":delta,"reverse":-delta}
                        seed = torch.Generator().manual_seed(lock["salt"]+layer)
                        directions["permuted"] = delta[torch.randperm(delta.numel(),generator=seed).to(device)]
                        check = {}
                        for shape,q in item["shapes"].items():
                            lane=q["lane"]
                            tested={}
                            for tag,v in directions.items():
                                watch,r = record(net,tok,plan,q,layer,v,full=True)
                                words = driver.words(r)
                                exact = words[:q["position"]]==q["prefixes"][lane]
                                tested[tag]={"exact_prefix":exact,"semantic_strict":exact and causal.semantic(
                                    tok,cases,item["i"],r),"dose":watch.dose,"tokens":words,
                                    "terminal":r["terminal"],"step":margin(watch,q)}
                            check[shape]=tested
                        result["release"] = check
                        accepted=all(v["correct"]["semantic_strict"] and all(
                            p["exact_prefix"] and not p["semantic_strict"] and abs(
                                p["dose"]-v["correct"]["dose"])<=.02*max(v["correct"]["dose"],1e-5)
                            for k,p in v.items() if k!="correct") for v in check.values())
                        result["qualified"] = accepted
                        if accepted:
                            qualified[item["id"]]=result
                        break
                    if item["id"] in qualified:
                        break
                trials.extend(states)
            del teacher
            torch.cuda.empty_cache()
    value={"qualified":qualified,"trials":trials}
    study.store("full_state_causal",value,(LOCK,))
    return value


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,default=3)
    q=p.parse_args()
    print(list(run(q.gpu)["qualified"]),flush=True)

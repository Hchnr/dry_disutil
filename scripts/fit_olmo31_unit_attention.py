"""Fit the frozen unit-action witnesses through one real attention output matrix."""

import argparse
import shutil
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_semantic_arithmetic_writeback as prior
from scripts import audit_olmo31_unit_action_support as evidence
from scripts import probe_olmo31_unit_semantics as source
from scripts.ifeval_run import sha, verify, write_json

BASE, PILOT = source.original, source.original.prior
REPORT, WORK = source.REPORT / "protected_earlier_attention", source.WORK / "protected_earlier_attention"
LOCK, REPORT_FIT = REPORT / "protocol.json", REPORT / "fit.json"
MODEL, QUALIFICATION = REPORT / "materialized.json", REPORT / "cold.json"
CHECKPOINT = WORK / "candidate"
LAYERS = (20, 24, 28)
STEPS = 32
CAP_FRACTION = .015


def freeze():
    if LOCK.exists():
        lock = source.read(LOCK)
        for path, digest in lock["pins"].items():
            verify(Path(path), digest)
        return lock
    supported = source.read(evidence.OUT)
    verify(evidence.LOCK, supported["protocol_sha256"])
    verify(evidence.FRAMES, supported["frame_sha256"])
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    refs = [Path(__file__), source.LOCK, evidence.LOCK, evidence.OUT, prior.code.LOCK, prior.CODE_ACTIVATIONS]
    lock = {"pins": {str(p): sha(p) for p in refs}, "witnesses": supported["strict_true_only_witness_ids"],
            "layers": list(LAYERS), "rank_ceiling": 8, "steps": STEPS, "cap_fraction": CAP_FRACTION,
            "scope": "Author-train causal actions only. Use the earliest layers 20/24/28; select the smallest "
                     "worst per-donor relative dose estimate from true gradients and protected inputs. "
                     "Project donor inputs away from matched whole-onset and sampled writer anchors. "
                     "Fit a bounded low-rank incumbent-vs-donor margin in actual BF16 remaining layers. "
                     "Compare a matched opposite one-token control at equal actual BF16 weight displacement. "
                     "Native full source and 32 original author-MBPP guard trajectories precede held scoring."}
    write_json(LOCK, lock)
    return lock


def attach(net, name, retain):
    values = {}
    def hook(_module, args):
        values[name] = args[0][0].float().detach().clone()
    return values, retain.register_forward_pre_hook(hook)


def recorded_math():
    plan = source.freeze()
    raw = source.read(source.REPORT / "source_fixed_masked.json")
    verify(source.LOCK, raw["protocol_sha256"])
    records = {q["id"]: q for q in raw["rows"]}
    return [(q, records[q["id"]]) for q in plan["cases"] if records[q["id"]]["strict"]]


def subset_guards():
    groups = defaultdict(list)
    for q,r in recorded_math():
        groups[q["family"]].append((q,r))
    math = [pair for pairs in groups.values() for pair in pairs[:6]]
    settings = PILOT.READ(prior.code.LOCK)
    rows = {q["id"]:q for q in prior.code.cases(settings,"fit")}
    history = {q["id"]:q for q in PILOT.READ(prior.CODE_ACTIVATIONS)["rows"]}
    kept_code = [(r, history[k]) for k,r in rows.items() if history[k]["correct"]]
    return math + kept_code, settings, list(rows.values()), history


@torch.no_grad()
def protected(net, layers, items, guard):
    snapshots = {}
    hooks = []
    for k, layer in layers.items():
        def stash(_layer, args, n=k):
            snapshots[n] = args[0][0].detach().float()
        hooks.append(layer.register_forward_pre_hook(stash))
    selected = {k: [] for k in layers}
    stops = set(source.freeze()["stops"])
    try:
        with olmo_layer_rope(net):
            for q, raw in guard:
                suffix = [t for t in raw["tokens"] if t not in stops]
                ids = q["input_ids"]
                positions = torch.linspace(len(ids)-1, len(ids)+len(suffix)-1, 6).long()
                net.model(input_ids=torch.tensor([ids+suffix], device=net.device), use_cache=False)
                for k in layers:
                    selected[k].append(snapshots[k][positions].clone())
            for item in items:
                q, prefix = item["case"], item["prefix"]
                # Every historical token preceding this exact recipient decision.
                earlier = q["input_ids"] + prefix[:-1]
                net.model(input_ids=torch.tensor([earlier], device=net.device), use_cache=False)
                for k in layers:
                    selected[k].append(snapshots[k].clone())
    finally:
        for hook in hooks:
            hook.remove()
    return {k:torch.cat(v) for k,v in selected.items()}


@torch.no_grad()
def native_cache(step, item):
    prefix = item["prefix"]
    state, bad = evidence.shared.same_state_prefix(step, item["case"], prefix[:-1], True)
    if state is None or int(state.logits[0,-1].argmax()) != prefix[-1]:
        raise ValueError(f"Original source prefix drifted for {item['case']['id']} at {bad}")
    return state.past_key_values


def leverage(net, step, layers, items, guards):
    activations = {i:[] for i in layers}
    gradient = {i:[] for i in layers}
    caches = []
    initial = []
    for item in items:
        q = item["option"]
        cache = native_cache(step, item)
        caches.append(cache)
        shifts = {i: torch.zeros(module.out_features, device=net.device, requires_grad=True)
                  for i, module in layers.items()}
        features, hooks = {}, []
        for i, module in layers.items():
            def shift(_module, args, value, index=i, store=features, moves=shifts):
                store[index] = args[0][0,-1].detach().float().clone()
                return (value.float() + moves[index]).to(value.dtype)
            hooks.append(module.register_forward_hook(shift))
        try:
            scores = step([item["prefix"][-1]], deepcopy(cache)).logits[0,-1].float()
            margin = scores[q["target"]] - scores[q["native"]]
            g = torch.autograd.grad(margin, tuple(shifts.values()))
            if int(scores.argmax()) != q["native"]:
                raise ValueError("Zero intervention changed the upcoming source action")
            initial.append(float(margin.detach()))
            for layer, vector in zip(shifts, g, strict=True):
                activations[layer].append(features[layer])
                gradient[layer].append(vector.detach())
        finally:
            for hook in hooks:
                hook.remove()
    basis, stats = {}, {}
    for k, module in layers.items():
        z = torch.stack(activations[k])
        wall = guards[k]
        wall = wall / wall.norm(dim=-1, keepdim=True).clamp_min(1.e-9)
        eigen, vectors = torch.linalg.eigh(wall @ wall.T)
        keep = eigen > eigen[-1] * 5.e-6
        anchors = (vectors[:,keep].T @ wall) / eigen[keep].sqrt()[:,None]
        projected = z - (z @ anchors.T) @ anchors
        ratios = projected.norm(dim=1) / z.norm(dim=1).clamp_min(1.e-9)
        needed = torch.as_tensor(initial, device=z.device).neg().add(.25)
        gain = projected.norm(dim=1) * torch.stack(gradient[k]).norm(dim=1)
        dose = needed / gain.clamp_min(1.e-9) / module.weight.float().norm()
        basis[k] = torch.linalg.qr(projected.T).Q.T.contiguous()
        stats[k] = {"wall_rank": int(keep.sum()), "relative_leverage": ratios.tolist(),
                    "estimated_relative_doses": dose.tolist(), "worst": float(dose.max())}
    chosen = min(layers, key=lambda k: (stats[k]["worst"], k))
    print("conditioned competition", initial, stats, "layer", chosen, flush=True)
    return chosen, basis[chosen], caches, stats


def tune(step, module, q, caches, items, alternative, allowance):
    variable = torch.nn.Parameter(torch.zeros(module.out_features, q.size(0), device=q.device))
    optimizer = torch.optim.Adam([variable], lr=.015)
    trajectory = []
    def perturb(_module,args,value):
        z = F.linear(args[0].float(), q)
        return (value.float() + F.linear(z, variable)).to(value.dtype)
    handle = module.register_forward_hook(perturb)
    try:
        for iteration in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            margins = []
            for item, cache in zip(items, caches, strict=True):
                target = item["option"][alternative]
                scores = step([item["prefix"][-1]], deepcopy(cache)).logits[0,-1].float()
                rival = torch.cat((scores[:target], scores[target+1:])).max()
                margin = scores[target] - rival
                margins.append(float(margin.detach()))
                (F.relu(.375 - margin) / len(items)).backward()
            trajectory.append(margins)
            if min(margins) >= .375:
                break
            optimizer.step()
            with torch.no_grad():
                variable.mul_(torch.clamp(allowance/variable.norm().clamp_min(1.e-9), max=1.))
            if iteration in (0,7,15,23,31):
                print(alternative, iteration, margins, flush=True)
    finally:
        handle.remove()
    return variable.detach()@q, trajectory


@torch.no_grad()
def tests(model, tok, items, settings):
    rows = []
    with evidence.NATIVE.steppable(model) as step:
        for item in items:
            q, prefix = item["case"], item["prefix"]
            trace, _, _ = evidence.NATIVE.greedy_trace(step, tok, q, settings)
            actual = PILOT.all_tokens(trace)
            rows.append({"id":q["id"], "trace":trace, "exact_prefix":actual[:len(prefix)]==prefix})
    return rows


def materialize(plan, layer, values):
    origin = Path(plan["models"]["fixed_masked"]["path"])
    key = f"model.layers.{layer}.self_attn.o_proj.weight"
    if not CHECKPOINT.exists():
        with TemporaryDirectory(dir=WORK, prefix="unit-o-") as folder:
            stage = Path(folder) / "model"
            stage.mkdir()
            for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                         "special_tokens_map.json", "merges.txt", "vocab.json"):
                asset = origin / name
                if asset.exists():
                    shutil.copy2(asset, stage / name)
            with safe_open(origin / "model.safetensors", framework="pt", device="cpu") as original:
                keys = original.keys()
                tensors = {k: original.get_tensor(k) for k in keys}
                if tensors[key].shape != values.shape or values.dtype != torch.bfloat16:
                    raise ValueError("The proposed matrix changed the physical layout")
                tensors[key] = values
                save_file(tensors, stage / "model.safetensors", metadata=original.metadata())
            stage.rename(CHECKPOINT)
    count, changed = 0, 0
    with safe_open(origin / "model.safetensors", framework="pt", device="cpu") as base, \
         safe_open(CHECKPOINT / "model.safetensors", framework="pt", device="cpu") as new:
        if set(base.keys()) != set(new.keys()):
            raise ValueError("Checkpoint changed the parameter inventory")
        keys = new.keys()
        for name in keys:
            a,b = base.get_tensor(name), new.get_tensor(name)
            expected = a if name != key else values
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(
                expected.view(torch.uint8), b.view(torch.uint8)
            ):
                raise ValueError(f"Unexpected physical value for {name}")
            count += a.numel()
            if name == key:
                changed = int((a != b).sum())
    if not changed or count != BASE.models.PARAMS:
        raise ValueError("No same-size BF16 edit")
    spec = BASE.freeze()["models"]["fixed_masked"]
    for path, field in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
        verify(CHECKPOINT / path, spec[field])
    receipt = {"path": str(CHECKPOINT), "weights_sha256": sha(CHECKPOINT / "model.safetensors"),
               "parent_weights_sha256": spec["weights_sha256"], "tokenizer_sha256":spec["tokenizer_sha256"],
               "config_sha256":spec["config_sha256"],"parameters":count,"changed_tensor":key,
               "changed_coordinates":changed,"fit_protocol_sha256":sha(LOCK)}
    write_json(MODEL, receipt)
    return receipt


@torch.inference_mode()
def native_panel(net, tok, plan, settings, code_cases):
    math, code = [], []
    with olmo_layer_rope(net):
        for start in range(0,len(plan["cases"]),plan["batch"]):
            batch = plan["cases"][start:start+plan["batch"]]
            math.extend(PILOT.TRIAL.run_batch(net,tok,batch,plan))
            print("native math training guard",len(math),flush=True)
    code, _, _ = prior.code.generate(net,tok,code_cases,settings,plan["stops"])
    return math,code


@torch.no_grad()
def realize(module, original, movement, guards):
    update = (original.float() + movement).to(original.dtype)
    actual = update.float() - original.float()
    module.weight.copy_(update)
    return {"l2": float(actual.norm()), "fraction": float(actual.norm()/original.float().norm()),
            "changed_coordinates": int((update != original).sum()),
            "max_guard_preact_l2": float((guards @ actual.T).norm(dim=-1).max())}


def go(gpu):
    lock = freeze()
    if REPORT_FIT.exists():
        verify(LOCK, source.read(REPORT_FIT)["protocol_sha256"])
        return source.read(REPORT_FIT)
    frames = torch.load(evidence.FRAMES, weights_only=True)
    items = [frames[key] for key in lock["witnesses"][:lock["rank_ceiling"]]]
    if not items:
        result = {"protocol_sha256":sha(LOCK),"eligible":False,"reason":"no true-only native source witness"}
        write_json(REPORT_FIT,result)
        return result
    plan, assay = source.freeze(), evidence.freeze()
    guard, code_plan, code_cases, code_base = subset_guards()
    with BASE.models.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = BASE.models.open_role(plan,"fixed_masked",device)
        net.requires_grad_(False)
        layers = {n:net.model.layers[n].self_attn.o_proj for n in LAYERS}
        guards = protected(net,layers,items,guard)
        with evidence.NATIVE.steppable(net) as step:
            k,basis,caches,scores=leverage(net,step,layers,items,guards)
            module=layers[k]
            original = module.weight.detach().clone()
            limit = original.float().norm()*CAP_FRACTION
            true,right = tune(step,module,basis,caches,items,"target",limit)
            foil,wrong = tune(step,module,basis,caches,items,"foil",limit)
        foil *= true.norm()/foil.norm().clamp_min(1.e-12)
        both, shifts = {}, {}
        for label, movement in (("teacher_action",true),("alternative",foil)):
            with torch.no_grad():
                shifts[label] = realize(module, original, movement, guards[k])
                both[label] = tests(net,tok,items,assay)
        filtered = [a["id"] for a,b in zip(both["teacher_action"],both["alternative"],strict=True)
                    if a["exact_prefix"] and a["trace"]["strict"] and not b["trace"]["strict"]]
        outcome = {"protocol_sha256":sha(LOCK),"selected_layer":k,"source_design":scores,"gpu":gpu,
                   "matched_source_actions":len(items),"physical":shifts,"witnesses":both,
                   "strict_true_only_after_writeback":filtered,"margin_fit":{"true":right,"foil":wrong},
                   "eligible":False}
        if filtered:
            with torch.no_grad():
                module.weight.copy_((original.float()+true).to(original.dtype))
            src_math,src_code = native_panel(net,tok,plan,code_plan,code_cases)
            score = {r["id"]:r for r in src_math}
            old_math = {r["id"]:r for r in source.read(source.REPORT/"source_fixed_masked.json")["rows"]}
            math_kept = all(score[k]["strict"] for k,r in old_math.items() if r["strict"])
            code_kept = all(r["correct"] for r in src_code if code_base[r["id"]]["correct"]) and all(
                r["strict"] for r in src_code if code_base[r["id"]]["strict"])
            outcome["training_counts"] = {"old_math_strict":sum(q["strict"] for q in old_math.values()),
                                          "new_math_strict":sum(q["strict"] for q in src_math),
                                          "old_code_correct":sum(q["correct"] for q in code_base.values()),
                                          "new_code_correct":sum(q["correct"] for q in src_code),
                                          "old_math_kept":math_kept,"old_code_kept":code_kept}
            raw = WORK/"fitted_training_rows.json"
            write_json(raw,{"math":src_math,"code":src_code})
            outcome["training_raw_sha256"] = sha(raw)
            outcome["eligible"] = bool(math_kept and code_kept)
            if outcome["eligible"]:
                model = materialize(plan,k,module.weight.detach().cpu())
                outcome["model_sha256"] = sha(MODEL)
                outcome["model_parameters"] = model["parameters"]
        write_json(REPORT_FIT,outcome)
        return outcome


def cold(gpu):
    result = source.read(REPORT_FIT)
    verify(LOCK, result["protocol_sha256"])
    if not result["eligible"]:
        raise ValueError("Author math/code guards did not qualify")
    if QUALIFICATION.exists():
        return source.read(QUALIFICATION)
    spec = source.read(MODEL)
    verify(MODEL, result["model_sha256"])
    plan = source.freeze()
    items = torch.load(evidence.FRAMES, weights_only=True)
    selected = [items[k] for k in result["strict_true_only_after_writeback"]]
    expected = {r["id"]:r["trace"] for r in result["witnesses"]["teacher_action"]}
    code_plan = PILOT.READ(prior.code.LOCK)
    guards = prior.code.cases(code_plan,"fit")
    raw_path = WORK/"fitted_training_rows.json"
    verify(raw_path, result["training_raw_sha256"])
    code_baseline = source.read(raw_path)["code"][:code_plan["batch"]]
    with BASE.models.leases.gpu_lease(gpu) as device:
        check = plan | {"models":plan["models"] | {"fixed_masked":spec}}
        model,tok = BASE.models.open_role(check,"fixed_masked",device)
        raw = tests(model,tok,selected,evidence.freeze())
        math = {q["id"]: q["exact_prefix"] and q["trace"]["strict"] and q["trace"]==expected[q["id"]] for q in raw}
        code,_,_ = prior.code.generate(model,tok,guards[:code_plan["batch"]],code_plan,plan["stops"])
    report = {"model_sha256":sha(MODEL),"fit_sha256":sha(REPORT_FIT),"gpu":gpu,"native_math_exact":math,
              "first_code_batch_exact":code==code_baseline,"cold_source_preserved":all(math.values()) and
              bool(math) and code==code_baseline}
    write_json(QUALIFICATION,report)
    print(report,flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","fit","cold"))
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "fit":
        go(args.gpu)
    else:
        cold(args.gpu)

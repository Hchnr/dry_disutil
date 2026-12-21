"""Fit attention output updates orthogonal to measured code input directions."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from scripts import eval_olmo3_think_progressive_ffn as prior
from scripts.ifeval_run import sha, verify, write_json


panel, closed, students = prior.panel, prior.closed, prior.students
REPORT = panel.REPORT / "native_attention_code_null"
WORK = panel.WORK / "native_attention_code_null"
BASELINE_REPORT = panel.REPORT / "weight_only_row_transport" / "anchor_alias_rows"
BASELINE_RAW = panel.WORK / "weight_only_row_transport" / "anchor_alias_rows"
DEST = WORK / "model"
LOCK = REPORT / "protocol.json"
ROLE = "interp75_math_attention_code_null"
LAYERS = tuple(range(4, 16))
DOMAINS = ("math", "code")
MAX_RANK, RIDGE, CAP, CODE_RELATIVE_SPECTRAL_CUTOFF = 64, 0.08, 0.03, 1e-6
COUNT = 4


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    primary = panel.freeze()
    code = closed.freeze(primary)
    base_receipt = BASELINE_REPORT / "interpolate_75.json"
    baseline_lock = BASELINE_REPORT / "protocol.json"
    verify(baseline_lock, panel.read(base_receipt)["protocol_sha256"])
    baseline = panel.read(base_receipt)
    models = {"anchor": students.freeze()["roles"]["anchor"], "think": primary["models"]["think"],
              "interp75": baseline["model"]}
    source_histories = {d: prior.source.references()[prior.TEACHER[d]][d] for d in DOMAINS}
    raw = prior.source.references() | {"interp75": {d: BASELINE_RAW / f"interpolate_75_{d}.json" for d in DOMAINS}}
    partition, cases, counts = {}, [], {}
    aliases = set(primary["vocabulary_differences_from_math31"]["code31"])
    for domain, rows in (("math", primary["rows"]["math"]), ("code", code["rows"])):
        traces = panel.read(source_histories[domain])
        verify(students.LOCK if domain == "math" else closed.LOCK, traces["protocol_sha256"])
        by_id = {row["id"]: row for row in traces["rows"]}
        ranked = sorted(rows, key=lambda row: hashlib.sha256(
                        f"olmo3-attn-null-native-v1/{domain}/{row['id']}".encode()).digest())
        chosen = []
        for row in ranked[:COUNT]:
            trace = by_id[row["id"]]
            question, completion = row["input_ids"], trace["tokens"]
            if set(question + completion).intersection(aliases):
                raise ValueError("An individual archived calibration history used a remapped rare special ID")
            positions, treatment = prior.frozen_positions(len(question), len(completion))
            item = {"id": row["id"], "domain": domain, "input_ids": question, "teacher_tokens": completion,
                    "teacher_finish": trace["finish"], "token_positions": positions, "fit": treatment}
            chosen.append(item)
        cases.extend(chosen)
        partition[domain] = {"touched": [row["id"] for row in chosen], "not_touched": [row["id"] for row in ranked[COUNT:]]}
        counts[domain] = {"prompt_tokens": sum(len(row["input_ids"]) for row in chosen),
                          "teacher_tokens": sum(len(row["teacher_tokens"]) for row in chosen),
                          "native_positions": sum(len(row["input_ids"]) + len(row["teacher_tokens"]) for row in chosen),
                          "fit_positions": 120 if domain == "math" else 0,
                          "code_null_guard_positions": sum(len(row["input_ids"]) + len(row["teacher_tokens"])
                                                           for row in chosen) if domain == "code" else 0}
    paths = {Path(__file__), Path(prior.__file__), Path(prior.source.__file__), Path(panel.__file__), Path(closed.__file__),
             panel.LOCK, closed.LOCK, students.LOCK, base_receipt, baseline_lock, BASELINE_REPORT/"interpolate_75_scores.json",
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path("scripts/ifeval_rollout_margin.py")}
    paths |= {path for role in raw.values() for path in role.values()}
    for spec in models.values():
        folder = Path(spec["path"])
        paths |= {folder/"config.json", folder/"tokenizer.json"}
    paths.add(Path(baseline["model"]["path"])/"model.safetensors.index.json")
    tokenizer = Tokenizer.from_file(str(Path(baseline["model"]["path"])/"tokenizer.json"))
    for domain, records in (("math", primary["rows"]["math"]), ("code", code["rows"])):
        for row in records:
            if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Original interpolation tokenizer changes frozen development inputs: {domain}/{row['id']}")
    plan = {
        "pins": {str(path): sha(path) for path in sorted(paths)}, "role": ROLE, "models": models,
        "parameters": primary["params"], "layers": list(LAYERS), "histories": cases,
        "case_partition": partition, "counts": counts, "preserved_alias_rows": baseline["exact_anchor_alias_rows"],
        "baseline_raw": {name: {d: str(p) for d,p in paths.items()} for name,paths in raw.items()},
        "closed_and_math_evaluation": {"caps": {"math": primary["caps"]["math"], "code": code["cap"]},
                                      "batch": primary["batch"], "stop_ids": primary["stops"]},
        "exposure_scope": "Freeze on old exposed 16 math + 16 code only. Hash eight IDs independently of outcomes "
                          "for teacher trajectories. No reserved prompts, labels, results, or files read here.",
        "geometry": "Begin with the exact alias-row-aligned interpolate_75 packed BF16 model, retaining all "
                    "embeddings, output weights, token semantics, attention Q/K/V, FFN, normalization, "
                    "and other layers. The one physical candidate changes O only in layers 4 through 15.",
        "teacher_replay": "The anchor and Think each prefill the same eight complete historical token IDs with "
                          "native Flash and per-layer RoPE. Use pre-registered prompt/interior/tail positions "
                          "to measure both post-attention RMSNorm responses. Fit Math only to the anchor. "
                          "Think is a forward-matched comparison for the code response, not an added term.",
        "code_constraint": "At the actual sequential student states, every valid position of the four "
                           "Think code trajectories contributes its O input to a unit-row code covariance. "
                           "Keep its identifiable Euclidean span at a fixed relative spectral cutoff of 1e-6 "
                           "and solve the Math update only in the orthogonal complement. This does not enforce "
                           "bitwise BF16 equality or preservation on unknown histories; measure actual leakage.",
        "math_fit": "Per-layer progressive native FFN-independent update of only O. Pull the anchor post-normal "
                    "attention output back through the fixed affine RMSNorm with the current student radius. "
                    "Hold components with affine gain below 1e-4. Use the 120 old Math fit positions, equal "
                    "each case, normalized by student pre-norm RMS. Solve one rank<=64 minimum-motion ridge "
                    "in eligible O-input space with .08 average retained Gram eigenvalue and a fixed .03 "
                    "relative O Frobenius update cap. Retain full BF16 matrix with one rounding. Check "
                    "Math on 24 nonfit positions of the same histories and score all not-touched cases.",
    }
    write_json(LOCK, plan)
    print("Frozen code-null native attention repair", sha(LOCK), counts, flush=True)
    return plan


@torch.inference_mode()
def capture(plan, name, gpu):
    model, device = prior.begin(plan["models"][name], gpu)
    if sum(w.numel() for w in model.parameters()) != plan["parameters"]:
        raise ValueError("Teacher physical parameter count differs")
    histories, ids, positions, _, _ = prior.replay_arrays(plan, device)
    recorded = {}
    with ExitStack() as stack:
        for i in LAYERS:
            def note(_, __, value, layer=i):
                if value.dtype != torch.bfloat16:
                    raise ValueError("Unexpected native attention normalization dtype")
                recorded[str(layer)] = value[ids, positions].cpu().contiguous()

            stack.callback(model.model.layers[i].post_attention_layernorm.register_forward_hook(note).remove)
        prior.decode_native(model, histories)
    if set(recorded) != set(map(str, LAYERS)) or any(len(t) != len(ids) for t in recorded.values()):
        raise ValueError("Incomplete teacher attention capture")
    target = WORK / f"{name}_native_attention.safetensors"
    save_file(recorded, target)
    write_json(REPORT / f"{name}_capture.json", {"protocol_sha256": sha(LOCK), "sha256": sha(target),
               "gpu": gpu, "native_positions": sum(map(len,histories)), "recorded_positions_per_layer": len(ids)})
    print("Complete native attention capture", name, gpu, len(ids), flush=True)


def code_span(values):
    rows = F.normalize(values.float(), dim=-1, eps=1e-8)
    gram = rows @ rows.T
    sigma, left = torch.linalg.eigh((gram+gram.T)*0.5)
    valid = sigma >= sigma[-1] * CODE_RELATIVE_SPECTRAL_CUTOFF
    if not valid.any():
        raise ValueError("The live code feature constraint has no numerical rank")
    span = (rows.T @ left[:,valid]) * sigma[valid].rsqrt()[None]
    return torch.linalg.qr(span, mode="reduced").Q, float(sigma[valid].sum()/sigma.clamp_min(0).sum())


def without(x, guard):
    return x-(x@guard)@guard.T


def corrective_weight(weight, features, response, code):
    span, mass = code_span(code)
    x = without(features, span)
    gram = x @ x.T
    values, axis = torch.linalg.eigh((gram+gram.T)*.5)
    rank = min(MAX_RANK, int((values >= values[-1]*1e-6).sum()))
    if rank == 0 or not values.isfinite().all() or values[-1] <= 0:
        raise ValueError("Math has no available fit directions outside the observed code span")
    top, axes = values[-rank:], axis[:, -rank:]
    penalty = RIDGE * top.mean()
    right = without((axes.T @ x)/(top+penalty)[:,None], span)
    delta = (response.T @ axes) @ right
    weight_scale = float(weight.float().norm())
    dose = min(1., CAP*weight_scale/max(float(delta.norm()),1e-12))
    exact = (weight.float()+delta*dose).bfloat16().contiguous()
    actual = exact.float()-weight.float()
    amount = float(actual.norm()) / weight_scale
    if amount > CAP+0.0002 or not exact.isfinite().all():
        raise ValueError("Real BF16 attention write exceeds the frozen tolerance")
    stats = {"code_guard_rank": span.shape[1], "code_guard_kept_feature_energy": mass,
             "math_rank": rank, "ridge": float(penalty), "cap_factor": dose, "actual_delta_over_weight": amount,
             "math_fraction_feature_energy_outside_code_span": float(x.square().sum()/features.square().sum()),
             "code_guard_fp32_residual_relative": float((delta @ span).norm()/delta.norm().clamp_min(1e-12)),
             "code_guard_bf16_residual_relative": float((actual @ span).norm()/actual.norm().clamp_min(1e-12))}
    return exact, stats


def memory_target(model, layer, raw, target):
    gamma = model.model.layers[layer].post_attention_layernorm.weight.float()
    keep = gamma.abs() >= 1e-4
    current = raw.float()
    direction = target.float() / torch.where(keep, gamma, 1)
    direction *= keep
    old_energy = (current*keep).norm(dim=1, keepdim=True)
    unit = F.normalize(direction, dim=1)
    return torch.where(keep, unit*old_energy, current)


def export(plan, replacements):
    source = Path(plan["models"]["interp75"]["path"])
    name = "model.safetensors.index.json"
    index = panel.read(source/name)["weight_map"]
    DEST.mkdir(exist_ok=True)
    receipt, exact_names, size = {}, [], 0
    for shard in sorted(set(index.values())):
        with safe_open(source/shard, framework="pt", device="cpu") as stock:
            keys = stock.keys()
            if set(keys) & set(replacements):
                save_file({k: replacements[k] if k in replacements else stock.get_tensor(k) for k in keys},
                          DEST/shard, metadata={"format":"pt"})
            else:
                prior.source.copy_same_disk(source/shard, DEST/shard)
            with safe_open(DEST/shard, framework="pt", device="cpu") as stored:
                if set(keys) != set(stored.keys()):
                    raise ValueError("Weight inventory changed")
                for key in keys:
                    expected = replacements[key] if key in replacements else stock.get_tensor(key)
                    actual = stored.get_tensor(key)
                    if expected.dtype != torch.bfloat16 or not expected.equal(actual):
                        raise ValueError(f"BF16 write/read error in {key}")
                    size += actual.numel()
                    if key not in replacements:
                        exact_names.append(key)
        receipt[shard] = sha(DEST/shard)
    metadata = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json",
                "chat_template.jinja", "merges.txt", "vocab.json", name)
    for file in metadata:
        if (source/file).is_file():
            shutil.copy2(source/file,DEST/file)
            receipt[file] = sha(DEST/file)
    if size != plan["parameters"] or len(replacements) != len(LAYERS) or set(prior.VOCAB_KEYS) - set(exact_names):
        raise ValueError("Dense size, vocabulary or output interface changed")
    return {"parameters": size, "files": receipt, "safetensors_bytes": sum((DEST/k).stat().st_size for k in set(index.values())),
            "new_attention_weights": sorted(replacements), "exact_interp75_tensors": exact_names}


@torch.inference_mode()
def fit(plan, gpu):
    start = monotonic()
    release = REPORT/"construction.json"
    if release.exists():
        old = panel.read(release)
        verify(LOCK, old["protocol_sha256"])
        for name,digest in old["files"].items():
            verify(DEST/name,digest)
        return
    teacher, capture_sha = {}, {}
    model, device = prior.begin(plan["models"]["interp75"], gpu)
    histories, item, pos, used, math = prior.replay_arrays(plan, device)
    code_item = torch.cat([torch.full((len(seq),), i, device=device, dtype=torch.long) for i,seq in
                           enumerate(histories) if plan["histories"][i]["domain"]=="code"])
    code_pos = torch.cat([torch.arange(len(seq),device=device) for i,seq in enumerate(histories)
                          if plan["histories"][i]["domain"]=="code"])
    domain_fit = math & used
    diag = math & ~used
    for name in ("anchor", "think"):
        old = panel.read(REPORT / f"{name}_capture.json")
        p = WORK / f"{name}_native_attention.safetensors"
        verify(LOCK, old["protocol_sha256"])
        verify(p, old["sha256"])
        capture_sha[name] = old["sha256"]
        teacher[name] = load_file(p, device=str(device))
    details = {}
    with ExitStack() as handles:
        for i in LAYERS:
            def before(module, args, layer=i):
                identity = str(layer)
                if identity in details:
                    raise ValueError("An O correction was revisited during the sequential fit")
                h = args[0]
                x = h[item,pos]
                code = h[code_item,code_pos]
                current_raw = F.linear(x,module.weight)
                norm = model.model.layers[layer].post_attention_layernorm
                current = norm(current_raw)
                goal = teacher["anchor"][identity]
                code_goal = teacher["think"][identity]
                desired = memory_target(model, layer, current_raw, goal)
                energy = current_raw.float().square().mean(1,keepdim=True).sqrt().clamp_min(1e-8)
                normalized = x.float()/energy
                target = (desired-current_raw.float())/energy
                old_code = F.linear(code,module.weight).float()
                updated, stats = corrective_weight(module.weight,normalized[domain_fit],target[domain_fit],code)
                module.weight.copy_(updated)
                new_value = norm(F.linear(x,module.weight))
                new_code = F.linear(code,module.weight).float()
                stats["actual_bf16_all_code_positions_relative_l2"] = float(
                    (new_code-old_code).norm()/old_code.norm().clamp_min(1e-12))
                stats["all_code_guard_positions"] = len(code)
                groups = {"math_fit": (goal,domain_fit), "math_diagnostic": (goal,diag), "code_diagnostic":(code_goal,~math)}
                for name, (ref, select) in groups.items():
                    stats[name] = {"count": int(select.sum()), "before": prior.relative(ref,current,select),
                                   "after": prior.relative(ref,new_value,select)}
                details[identity] = stats
                print("Sequential code-null O fit", layer, stats, flush=True)

            hook = model.model.layers[i].self_attn.o_proj.register_forward_pre_hook(before)
            handles.callback(hook.remove)
        prior.decode_native(model,histories)
    if set(details) != set(map(str,LAYERS)):
        raise ValueError("Not all locked layers visited exactly once")
    weights = {f"model.layers.{i}.self_attn.o_proj.weight":
               model.model.layers[i].self_attn.o_proj.weight.detach().cpu().contiguous() for i in LAYERS}
    built = export(plan,weights)
    write_json(release,built | {"protocol_sha256": sha(LOCK), "teacher_capture_hashes": capture_sha,
                               "native_progressive_diagnostics": details, "duration_seconds": monotonic()-start})
    print("Completed dense native attention artifact", built["parameters"], flush=True)


@torch.inference_mode()
def evaluate(plan, domain, gpu):
    built = panel.read(REPORT/"construction.json")
    verify(LOCK,built["protocol_sha256"])
    for p,checksum in built["files"].items():
        verify(DEST/p,checksum)
    torch.cuda.set_device(gpu)
    torch.set_float32_matmul_precision("highest")
    model = panel.common.load_model(DEST,torch.device(f"cuda:{gpu}"))
    if sum(t.numel() for t in model.parameters()) != plan["parameters"]:
        raise ValueError("The physical dense native count changed")
    tok = Tokenizer.from_file(str(DEST/"tokenizer.json"))
    p = panel.freeze()
    if domain == "code":
        c = closed.freeze(p)
        p = p | {"rows":{"code":c["rows"]},"caps":{"code":c["cap"]}}
    for row in p["rows"][domain]:
        if tok.encode(row["prompt"],add_special_tokens=False).ids != row["input_ids"]:
            raise ValueError("Original native evaluation prompt IDs changed")
    start = monotonic()
    got = panel.generate(model,tok,p,ROLE,domain,"shared")
    write_json(WORK/f"{ROLE}_{domain}.json",{"protocol_sha256":sha(LOCK),"model_sha256":sha(REPORT/"construction.json"),
               "domain":domain,"gpu":gpu,"role":ROLE,"rows":got})
    print("Native exposed candidate",domain,prior.counts(got),monotonic()-start,flush=True)


def collect(plan):
    splits = ("touched", "not_touched", "exposed_all")
    rng = np.random.default_rng(panel.SEED)
    evidence, macro = {}, {part:{} for part in splits}
    for domain in DOMAINS:
        src = WORK/f"{ROLE}_{domain}.json"
        candidate = panel.read(src)
        verify(LOCK,candidate["protocol_sha256"])
        verify(REPORT/"construction.json",candidate["model_sha256"])
        current = {row["id"]:row for row in candidate["rows"]}
        prior_rows = {}
        files = {r:Path(parts[domain]) for r,parts in plan["baseline_raw"].items()}
        for role, path in files.items():
            old = panel.read(path)
            lock = (BASELINE_REPORT/"protocol.json" if role == "interp75" else students.LOCK if role == "anchor"
                    else panel.LOCK if domain == "math" else closed.LOCK)
            verify(lock,old["protocol_sha256"])
            prior_rows[role] = {row["id"]:row for row in old["rows"]}
            if len(current)!=16 or set(current)!=set(prior_rows[role]):
                raise ValueError("Exposed archived IDs differ")
        evidence[domain] = {"this_sha256":sha(src),"baseline_sha256":{str(p):sha(p) for p in files.values()},"splits":{}}
        for part in splits:
            ids = list(current) if part=="exposed_all" else plan["case_partition"][domain][part]
            trial = [current[i] for i in ids]
            strict = np.array([row["strict"] for row in trial],float)
            picked = rng.integers(0,len(ids),(10000,len(ids)))
            contrast = {}
            for name,rows in prior_rows.items():
                ordered = [rows[i] for i in ids]
                delta = strict-np.array([r["strict"] for r in ordered])
                one = 100*delta[picked].mean(1)
                contrast[name] = {"counts":prior.counts(ordered),"delta_pp":float(100*delta.mean()),
                                  "ci95_pp":np.quantile(one,[.025,.975]).tolist(),
                                  "new_strict_ids":[i for i,change in zip(ids,delta,strict=True) if change==1],
                                  "lost_strict_ids":[i for i,change in zip(ids,delta,strict=True) if change==-1]}
                macro[part].setdefault(name,[]).append((100*strict.mean(),100*delta.mean(),one))
            source_name = "anchor" if domain=="math" else "think"
            macro[part].setdefault("separate_domain_sources",[]).append(
                (100*strict.mean(),contrast[source_name]["delta_pp"],macro[part][source_name][-1][2]))
            evidence[domain]["splits"][part] = {"counts":prior.counts(trial),"pairings":contrast}
    package = {}
    for part, groups in macro.items():
        package[part] = {name: {"candidate_macro_pct":float(np.mean([v[0] for v in rows])),
                                "candidate_minus_reference_pp":float(np.mean([v[1] for v in rows])),
                                "ci95_pp":np.quantile(np.mean([v[2] for v in rows],axis=0),[.025,.975]).tolist()}
                         for name,rows in groups.items()}
    write_json(REPORT/"result.json",{"protocol_sha256":sha(LOCK),"model_sha256":sha(REPORT/"construction.json"),
               "same_development_panel":evidence,"paired_macro":package})
    print(package,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","capture","fit","math","code","report"))
    parser.add_argument("--gpu",type=int,choices=(1,3))
    parser.add_argument("--teacher",choices=("anchor","think"))
    opts = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    plan = freeze()
    if opts.stage == "report":
        collect(plan)
    elif opts.stage != "freeze":
        if opts.gpu is None or (opts.stage=="capture" and opts.teacher is None):
            parser.error("Select GPU and teacher role for capture")
        with (panel.WORK.parent/f"cuda{opts.gpu}.lease").open("r+") as file:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if opts.stage == "capture":
                capture(plan,opts.teacher,opts.gpu)
            elif opts.stage == "fit":
                fit(plan,opts.gpu)
            else:
                evaluate(plan,opts.stage,opts.gpu)


if __name__ == "__main__":
    main()

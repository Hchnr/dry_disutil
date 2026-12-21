"""Dose-matched coordinate-rotated protection for the native attention repair."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from scripts import eval_olmo3_think_attention_guard as paired
from scripts.ifeval_run import sha, verify, write_json


prior, panel, closed = paired.prior, paired.panel, paired.closed
REPORT = panel.REPORT / "native_attention_rotated_guard"
WORK = panel.WORK / "native_attention_rotated_guard"
DEST = WORK / "model"
LOCK = REPORT / "protocol.json"
ROLE = "interp75_math_attention_rotated_guard"
SEED = 20261220517
MATCH_TOLERANCE = 1e-5


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for p,digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    source = paired.freeze()
    exposed = paired.REPORT / "result.json"
    receipt = paired.REPORT / "construction.json"
    built = panel.read(receipt)
    verify(paired.LOCK, built["protocol_sha256"])
    old = panel.read(exposed)
    verify(paired.LOCK, old["protocol_sha256"])
    baseline = {"true_code_guard": {d: str(paired.WORK / f"{paired.ROLE}_{d}.json") for d in paired.DOMAINS},
                "interp75": source["baseline_raw"]["interp75"]}
    targets = {layer: {"code_rank": raw["code_guard_rank"], "math_rank": raw["math_rank"],
                       "absolute_ridge": raw["ridge"], "receipt_bf16_relative_dose": raw["actual_delta_over_weight"]}
               for layer, raw in built["native_progressive_diagnostics"].items()}
    if (set(targets) != set(map(str, paired.LAYERS))
            or any(q["code_rank"] != 633 or q["math_rank"] != 64 for q in targets.values())):
        raise ValueError("The actual source constraint and fit ranks changed")
    capture = {d: paired.REPORT / f"{d}_capture.json" for d in ("anchor","think")}
    p = {Path(__file__), Path(paired.__file__), Path(prior.__file__), paired.LOCK, panel.LOCK, closed.LOCK,
         receipt, exposed, *capture.values(), Path("src/drydistill/olmo_decode.py")}
    p |= {Path(item) for subjects in baseline.values() for item in subjects.values()}
    plan = {
        "pins": {str(f): sha(f) for f in sorted(p)}, "models": source["models"], "role": ROLE,
        "parameters": source["parameters"], "layers": source["layers"],
        "original_code_guard_receipt": str(receipt), "original_code_guard_model": str(paired.DEST),
        "histories": source["histories"], "case_partition": source["case_partition"],
        "baseline_raw": baseline, "counts": source["counts"], "layer_matches": targets,
        "seed": SEED, "bf16_relative_dose_tolerance": MATCH_TOLERANCE,
        "orientation": "At the actual sequential student state extract exactly the same rank 633 live "
                       "code feature space, using all 699 frozen positions. Replace only its orientation by "
                       "a seeded uniformly sampled row-coordinate permutation and independently sampled "
                       "coordinate Rademacher signs. The transform is orthogonal and keeps the exact rank "
                       "and singular spectrum. A different frozen seed is used at each layer. No new labels.",
        "matched_solve": "Compute the same normalized Math native output target and fit in the permitted "
                         "complement, fixing the effective mathematical rank 64 and the numerical ridge "
                         "coefficient to each original layer's realized value. Use one scalar per layer "
                         "to match the exact FP64 Frobenius delta between archived BF16 original-code-guard "
                         "O and the identically initialized physical interpolate75 O. Match the BF16 "
                         "endpoint, not the unrounded direction.",
        "same_state_probe": "On these same random-arm student states also solve the original true guard "
                            "at the same rank, same ridge and same physical BF16 dose. Read the relative "
                            "Math target error and true-code output leakage for both. Write only the "
                            "rotated-guard candidate and let its earlier updates propagate forward.",
        "scope": "Exposed development 16 math + 16 closed programs only and fixed 12 + 12 outside all "
                 "calibration histories. No reserved prompts, old 80, other new panel data or outcomes read.",
    }
    write_json(LOCK, plan)
    print("Frozen code-space rotation control", sha(LOCK), flush=True)
    return plan


def weight_key(layer):
    return f"model.layers.{layer}.self_attn.o_proj.weight"


def native_span(features, rank):
    x = F.normalize(features.float(), dim=-1, eps=1e-8)
    gram = x @ x.T
    energy, vectors = torch.linalg.eigh((gram + gram.T) * 0.5)
    top = energy[-rank:]
    if rank > len(x) or top[0] <= 0:
        raise ValueError("Actual code-input space cannot sustain the original protected rank")
    q = (x.T @ vectors[:, -rank:]) * top.rsqrt()[None]
    return torch.linalg.qr(q, mode="reduced").Q


def rotate(q, layer):
    rng = torch.Generator().manual_seed(SEED + layer)
    order = torch.randperm(len(q), generator=rng).to(q.device)
    sign = torch.randint(0, 2, (len(q),), generator=rng).to(q.device).float().mul(2).sub(1)
    return q[order] * sign[:, None]


def direction(inputs, goal, guard, rank, ridge):
    permitted = paired.without(inputs, guard)
    gram = permitted @ permitted.T
    energy, vectors = torch.linalg.eigh((gram + gram.T) * 0.5)
    if len(energy) < rank or energy[-rank] < energy[-1]*1e-6 or not energy.isfinite().all():
        raise ValueError("The matched Math numerical rank is not available")
    y = vectors[:, -rank:]
    right = paired.without((y.T @ permitted) / (energy[-rank:] + ridge)[:,None], guard)
    return (goal.T @ y) @ right


def measured_dose(endpoint, original):
    return float((endpoint.double() - original.double()).norm())


def match_rounding(w, delta, target):
    initial = w.float()
    maximum = 2 * target / max(float(delta.norm()), 1e-20)
    left, right = 0., maximum
    if target <= 0:
        raise ValueError("A nonpositive physical target cannot match the intervention")
    if float(((initial + right*delta).bfloat16().float()-initial).norm()) < target:
        raise ValueError("Unknown high boundary for BF16 amplitude matching")
    for _ in range(22):
        mid = (left+right) * 0.5
        dose = float(((initial+mid*delta).bfloat16().float() - initial).norm())
        if dose < target:
            left = mid
        else:
            right = mid
    choices = []
    for scale in (left,right):
        rounded = (initial+scale*delta).bfloat16().contiguous()
        actual = measured_dose(rounded,w)
        choices.append((abs(actual-target), rounded, actual, scale))
    error, rounded, achieved, scale = min(choices,key=lambda x:x[0])
    if not rounded.isfinite().all() or error/target > MATCH_TOLERANCE:
        raise ValueError(f"Physical BF16 match tolerance missed, actual {achieved}, target {target}")
    return rounded, {"absolute_frobenius":achieved, "scale":scale, "relative_error_to_target":error/target}


@torch.inference_mode()
def fit(plan, gpu):
    start = monotonic()
    model, device = prior.begin(plan["models"]["interp75"], gpu)
    traces, items, positions, mask, math = prior.replay_arrays(plan,device)
    target_receipt = panel.read(Path(plan["original_code_guard_receipt"]))
    target_path = Path(plan["original_code_guard_model"])
    weight_map = panel.read(target_path/"model.safetensors.index.json")["weight_map"]
    relevant = sorted({weight_map[weight_key(i)] for i in paired.LAYERS})
    for shard in relevant:
        verify(target_path/shard, target_receipt["files"][shard])
    code_item = torch.cat([torch.full((len(s),), i, device=device,dtype=torch.long)
                           for i,s in enumerate(traces) if plan["histories"][i]["domain"] == "code"])
    code_pos = torch.cat([torch.arange(len(s),device=device) for i,s in enumerate(traces)
                          if plan["histories"][i]["domain"] == "code"])
    teacher, teacher_hashes = {}, {}
    for name in ("anchor","think"):
        evidence = panel.read(paired.REPORT/f"{name}_capture.json")
        p = paired.WORK/f"{name}_native_attention.safetensors"
        verify(paired.LOCK, evidence["protocol_sha256"])
        verify(p, evidence["sha256"])
        teacher[name] = load_file(p,device=str(device))
        teacher_hashes[name] = evidence["sha256"]
    selected, diagnostic = mask&math, ~mask&math
    history = {}
    with ExitStack() as hooks:
        saved = {shard:hooks.enter_context(safe_open(target_path/shard,framework="pt",device="cpu")) for shard in relevant}
        for i in paired.LAYERS:
            def update(module, args, layer=i):
                if str(layer) in history:
                    raise ValueError("Cannot update one layer twice in a sequential pass")
                h = args[0]
                features = h[items, positions]
                code = h[code_item, code_pos]
                original = module.weight
                code_old = F.linear(code,original).float()
                endpoint = saved[weight_map[weight_key(layer)]].get_tensor(weight_key(layer)).to(device)
                target = measured_dose(endpoint,original)
                norm_w = float(original.float().norm())
                matches = plan["layer_matches"][str(layer)]
                if abs(target/norm_w - matches["receipt_bf16_relative_dose"]) > 2e-6:
                    raise ValueError("The original written guard does not agree with its measured-dose receipt")
                raw = F.linear(features, original)
                formula_norm = model.model.layers[layer].post_attention_layernorm
                before = formula_norm(raw)
                want = teacher["anchor"][str(layer)]
                want_code = teacher["think"][str(layer)]
                desired = paired.memory_target(model, layer, raw, want)
                radius = raw.float().square().mean(1,keepdim=True).sqrt().clamp_min(1e-8)
                X = (features.float() / radius)[selected]
                Y = ((desired-raw.float()) / radius)[selected]
                genuine = native_span(code,matches["code_rank"])
                shuffled = rotate(genuine,layer)
                diagnostics = {}
                next_weight = None
                for role, guard in (("true_guard_here",genuine),("rotated_guard",shuffled)):
                    motion = direction(X,Y,guard,matches["math_rank"],matches["absolute_ridge"])
                    candidate, dosage = match_rounding(original,motion,target)
                    student = formula_norm(F.linear(features,candidate))
                    code_now = F.linear(code,candidate).float()
                    teacher_now = prior.relative(want_code,student,~math)
                    diagnostics[role] = dosage | {
                        "math_fit_after": prior.relative(want,student,selected),
                        "math_diagnostic_after": prior.relative(want,student,diagnostic),
                        "code_teacher_response_after": teacher_now,
                        "code_true_position_relative_l2": float((code_now-code_old).norm()/code_old.norm().clamp_min(1e-12)),
                        "math_input_energy_in_allowed_complement": float(paired.without(X,guard).square().sum()/X.square().sum()),
                    }
                    if role == "rotated_guard":
                        next_weight = candidate
                original.copy_(next_weight)
                history[str(layer)] = {
                    "target_fp64_frobenius":target,"target_relative":target/norm_w,
                    "code_rank":matches["code_rank"],"math_rank":matches["math_rank"],"ridge":matches["absolute_ridge"],
                    "normalized_projection_overlap":float((genuine.T @ shuffled).square().sum()/genuine.shape[1]),
                    "math_fit_before":prior.relative(want,before,selected),
                    "math_diagnostic_before":prior.relative(want,before,diagnostic),
                    "code_teacher_response_before":prior.relative(want_code,before,~math),
                    "same_student_state":diagnostics,
                }
                print("Same-state matched guard rotation", layer, history[str(layer)], flush=True)

            hook = model.model.layers[i].self_attn.o_proj.register_forward_pre_hook(update)
            hooks.callback(hook.remove)
        prior.decode_native(model,traces)
    if set(history) != set(map(str,paired.LAYERS)):
        raise ValueError("Progressive matched intervention was incomplete")
    changed = {weight_key(i):model.model.layers[i].self_attn.o_proj.weight.detach().cpu().contiguous() for i in paired.LAYERS}
    with patch.object(paired,"DEST",DEST):
        written = paired.export(plan,changed)
    write_json(REPORT/"construction.json",written | {"protocol_sha256":sha(LOCK),
               "teacher_capture_hashes":teacher_hashes,"layerwise_matched_control":history,"seconds":monotonic()-start})
    print("Matched rotation reloaded every physical tensor", written["parameters"], flush=True)


@torch.inference_mode()
def score(plan, domain, gpu):
    receipt = panel.read(REPORT/"construction.json")
    verify(LOCK,receipt["protocol_sha256"])
    for name, digest in receipt["files"].items():
        verify(DEST/name,digest)
    torch.cuda.set_device(gpu)
    torch.set_float32_matmul_precision("highest")
    model = panel.common.load_model(DEST,torch.device(f"cuda:{gpu}"))
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Physical same-parameter count lost")
    tok = Tokenizer.from_file(str(DEST/"tokenizer.json"))
    setup = panel.freeze()
    if domain == "code":
        config = closed.freeze(setup)
        setup = setup | {"rows":{"code":config["rows"]},"caps":{"code":config["cap"]}}
    for item in setup["rows"][domain]:
        if tok.encode(item["prompt"],add_special_tokens=False).ids != item["input_ids"]:
            raise ValueError("Generated prompt IDs differ from the previous exact panel")
    begin = monotonic()
    rows = panel.generate(model,tok,setup,ROLE,domain,"shared")
    write_json(WORK/f"{ROLE}_{domain}.json",{"protocol_sha256":sha(LOCK),"model_sha256":sha(REPORT/"construction.json"),
               "domain":domain,"gpu":gpu,"rows":rows})
    print("Rotated protection exact exposed score", domain, prior.counts(rows), monotonic()-begin, flush=True)


def collect(plan):
    split = ("touched","not_touched","all_exposed")
    rng = np.random.default_rng(panel.SEED)
    macro = {part:{} for part in split}
    report = {}
    for domain in paired.DOMAINS:
        our = WORK/f"{ROLE}_{domain}.json"
        content = panel.read(our)
        verify(LOCK,content["protocol_sha256"])
        verify(REPORT/"construction.json",content["model_sha256"])
        candidate = {r["id"]:r for r in content["rows"]}
        archives, targets = {}, {}
        for name,mapping in plan["baseline_raw"].items():
            path = Path(mapping[domain])
            raw = panel.read(path)
            verify(paired.LOCK if name=="true_code_guard" else paired.BASELINE_REPORT/"protocol.json",
                   raw["protocol_sha256"])
            archives[str(path)] = sha(path)
            targets[name] = {row["id"]:row for row in raw["rows"]}
            if len(candidate)!=16 or set(targets[name])!=set(candidate):
                raise ValueError("Candidate and exact archived question IDs differ")
        report[domain] = {"candidate_raw_sha256":sha(our),"baseline_raw_sha256":archives,"splits":{}}
        for part in split:
            ids = list(candidate) if part=="all_exposed" else plan["case_partition"][domain][part]
            data = [candidate[k] for k in ids]
            shifted = np.array([r["strict"] for r in data],dtype=float)
            draws = rng.integers(0,len(ids),(10000,len(ids)))
            compared = {}
            for name,base in targets.items():
                rows = [base[k] for k in ids]
                delta = shifted-np.array([r["strict"] for r in rows],dtype=float)
                change = 100*delta[draws].mean(1)
                compared[name] = {"counts":prior.counts(rows),"point_pp":float(100*delta.mean()),
                                  "paired_ci95_pp":np.quantile(change,[.025,.975]).tolist(),
                                  "new_successes":[k for k,d in zip(ids,delta,strict=True) if d==1],
                                  "lost_successes":[k for k,d in zip(ids,delta,strict=True) if d==-1]}
                macro[part].setdefault(name,[]).append((float(100*shifted.mean()),float(100*delta.mean()),change))
            report[domain]["splits"][part] = {"candidate":prior.counts(data),"compared":compared}
    overall = {part:{name:{"candidate_macro_percent":float(np.mean([s[0] for s in both])),
                            "candidate_minus_reference_pp":float(np.mean([s[1] for s in both])),
                            "paired_95_pp":np.quantile(np.mean([s[2] for s in both],axis=0),[.025,.975]).tolist()}
                     for name,both in group.items()} for part,group in macro.items()}
    write_json(REPORT/"result.json",{"protocol_sha256":sha(LOCK),"model_sha256":sha(REPORT/"construction.json"),
               "native_panels":report,"macro":overall})
    print(overall,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","math","code","report"))
    parser.add_argument("--gpu",type=int,choices=(1,3))
    options = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    plan = freeze()
    if options.stage == "report":
        collect(plan)
    elif options.stage != "freeze":
        if options.gpu is None:
            parser.error("Provide an authorized GPU for fit or scoring")
        with (panel.WORK.parent/f"cuda{options.gpu}.lease").open("r+") as file:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if options.stage == "fit":
                fit(plan,options.gpu)
            else:
                score(plan,options.stage,options.gpu)


if __name__ == "__main__":
    main()

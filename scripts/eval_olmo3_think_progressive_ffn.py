"""Fit a single dense Think FFN map to fixed native math and code histories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_think_ffn_graft as source
from scripts.ifeval_run import sha, verify, write_json


panel, closed, students = source.panel, source.closed, source.students
REPORT = panel.REPORT / "progressive_native_ffn"
WORK = panel.WORK / "progressive_native_ffn"
DEST = WORK / "model"
LOCK = REPORT / "protocol.json"
ROLE = "think_anchor_progressive_ffn"
LAYERS = tuple(range(16, 32))
DOMAINS = ("math", "code")
TEACHER = {"math": "anchor", "code": "think"}
N_FIT = 4
MAX_RANK = 64
GEOMETRY_MIX_CAP, GEOMETRY_FROBENIUS_BUDGET, PATCH_CAP = 0.125, 0.025, 0.02
RIDGE_FRACTION = 0.05


def frozen_positions(context, continuation):
    total = context + continuation
    prefix = list(range(context-4, context))
    center = np.linspace(context, total-9, 24).round().astype(int).tolist()
    tail = list(range(total-8, total))
    points = prefix + center + tail
    if len(points) != 36 or len(set(points)) != 36 or min(points) < 0 or max(points) >= total:
        raise ValueError("Source history too short for the fixed replay positions")
    fit = [index % 6 != 2 for index in range(len(points))]
    return points, fit


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for path, mark in plan["pins"].items():
            verify(Path(path), mark)
        return plan
    original = panel.freeze()
    code = closed.freeze(original)
    model_specs = {"anchor": students.freeze()["roles"]["anchor"], "think": original["models"]["think"]}
    baseline_paths = source.references()
    sets = {"math": original["rows"]["math"], "code": code["rows"]}
    aliases = set(original["vocabulary_differences_from_math31"]["code31"])
    input_rules = {}
    chosen_records = []
    for domain, choices in sets.items():
        records = panel.read(baseline_paths[TEACHER[domain]][domain])
        teacher_lock = students.LOCK if TEACHER[domain] == "anchor" else closed.LOCK
        verify(teacher_lock, records["protocol_sha256"])
        outcomes = {row["id"]: row for row in records["rows"]}
        order = sorted(choices, key=lambda row: hashlib.sha256(
            f"olmo3-native-branch-fit-v1/{domain}/{row['id']}".encode()).digest())
        chosen = {row["id"] for row in order[:N_FIT]}
        for item in order[:N_FIT]:
            archived = outcomes[item["id"]]
            prefix, continuation = item["input_ids"], archived["tokens"]
            positions, fit = frozen_positions(len(prefix), len(continuation))
            if set(prefix+continuation).intersection(aliases):
                raise ValueError(f"No remapped reserved IDs allowed in calibration history {item['id']}")
            chosen_records.append({"id": item["id"], "domain": domain, "target_teacher": TEACHER[domain],
                                   "input_ids": prefix, "teacher_tokens": continuation,
                                   "teacher_finish": archived["finish"], "token_positions": positions, "fit": fit})
        input_rules[domain] = {"fit": sorted(chosen), "not_fit": sorted(row["id"] for row in choices if row["id"] not in chosen)}
    tokenizers = {name: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for name, spec in model_specs.items()}
    dictionary = {name: {idx: word for word, idx in tok.get_vocab().items()} for name,tok in tokenizers.items()}
    if (set(dictionary["think"]) != set(dictionary["anchor"]) or {i for i in dictionary["think"]
             if dictionary["think"][i] != dictionary["anchor"][i]} != aliases):
        raise ValueError("Official input/output ID coordinates changed")
    for domain, rows in sets.items():
        for item in rows:
            if any(tok.encode(item["prompt"], add_special_tokens=False).ids != item["input_ids"] for tok in tokenizers.values()):
                raise ValueError(f"Prompt ID disagreement for {domain}/{item['id']}")
    paths = {Path(__file__), Path(source.__file__), panel.LOCK, closed.LOCK, students.LOCK, Path(panel.__file__),
             Path(closed.__file__), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path("scripts/ifeval_rollout_margin.py")}
    paths |= {path for mapping in baseline_paths.values() for path in mapping.values()}
    for spec in model_specs.values():
        folder = Path(spec["path"])
        paths |= {Path(spec["receipt"]), folder/"config.json", folder/"tokenizer.json"}
    histories = {
        d: {"cases": sum(row["domain"]==d for row in chosen_records),
            "prompt_tokens": sum(len(row["input_ids"]) for row in chosen_records if row["domain"]==d),
            "teacher_label_tokens": sum(len(row["teacher_tokens"]) for row in chosen_records if row["domain"]==d),
            "fit_positions": sum(sum(row["fit"]) for row in chosen_records if row["domain"]==d),
            "diagnostic_only_positions": sum(sum(not f for f in row["fit"]) for row in chosen_records if row["domain"]==d)}
        for d in DOMAINS
    }
    plan = {
        "pins": {str(p): sha(p) for p in sorted(paths)}, "models": model_specs, "graft_role": ROLE,
        "parameters": original["params"], "layers": list(LAYERS), "histories": chosen_records,
        "registered_case_partition": input_rules, "counts": histories,
        "isolation": "Selection hashes case ID within each observed domain, without teacher correctness. "
                     "Only the eight chosen cases' source-generated token histories feed either capture or fit. "
                     "All selected histories are replayed in full, include no remapped special ID, and the "
                     "archived free-generation API excludes the EOS token itself. Its final witness is thus "
                     "the native state after the last text token before the source ends. The remaining 12 "
                     "cases per domain are not used in fit but were already exposed in teacher comparisons.",
        "spanned_positions": "Each history uses four prompt-tail positions, 24 evenly spaced interior "
                             "continuation positions and its last eight positions. Exclude ordinal 2 mod 6 "
                             "from fitting and retain these positions only for within-history diagnosis.",
        "source_target": "Every exact history and position is replayed in both complete teachers with native "
                         "Flash Decoder prefill and frozen per-layer RoPE. Fit actual anchor post-FFN RMSNorm "
                         "for math histories, and actual Think post-FFN RMSNorm for code histories.",
        "basis": "On each chosen late layer mix all three FFN matrices towards the anchor by one factor "
                 "min(1/8, .025 * norm(Think complete FFN triplet)/norm(anchor-minus-Think triplet)). "
                 "This leaves a shared, small perturbation of Think. Think embedding, attention, all "
                 "normalizations, tokenizer, final output and all other tensors remain literally fixed.",
        "solve": "Run one native Flash prefill on the student. Each later layer receives the actual states "
                 "after all earlier BF16 fits. Pull the desired teacher post-norm response back through "
                 "the fixed student affine RMSNorm and set its radius to the student current pre-norm RMS. "
                 "At coordinates where absolute affine gain is below 1e-4, hold the current pre-norm value "
                 "and solve the target radial constraint on the remaining coordinates only. "
                 "Normalize input features and raw response residual by that RMS. The 240 measured rows "
                 "have equal history/domain mass. Solve an up-to-rank64 reduced representer ridge with "
                 "regularization .05 of the retained average Gram eigenvalue and clip the full corrective "
                 "down-matrix Frobenius norm to .02 of the mixed weight. Round once to BF16, store it, "
                 "and measure normalized responses before and after. No extra inference branch.",
        "evaluation": {"math_protocol": str(panel.LOCK), "code_protocol": str(closed.LOCK),
                       "caps": {"math": original["caps"]["math"], "code": code["cap"]},
                       "stops": original["stops"], "batch": original["batch"], "no_old_holdout": True},
        "baseline_raw": {role: {d: str(p) for d,p in both.items()} for role,both in baseline_paths.items()},
    }
    if (REPORT / "preflight_v1/protocol.json").is_file():
        old = REPORT / "preflight_v1/protocol.json"
        if panel.read(old)["histories"] != chosen_records:
            raise ValueError("Recovery changed one or more fixed training histories")
        plan["preflight_recovery"] = {
            "preflight_protocol_sha256": sha(old),
            "failure": "The old defensive check aborted before writing a candidate because one row of fixed "
                       "post-FFN gain in layer 19 is below 1e-4. Preserve that coordinate while projecting "
                       "the target on the measured well-conditioned affine directions.",
        }
    write_json(LOCK, plan)
    print("Frozen calibration case evidence and token counts", sha(LOCK), histories, flush=True)
    return plan


def replay_arrays(plan, device):
    histories = [row["input_ids"] + row["teacher_tokens"] for row in plan["histories"]]
    size = len(histories)
    item = torch.arange(size, device=device).repeat_interleave(36)
    pos = torch.tensor([p for row in plan["histories"] for p in row["token_positions"]], device=device)
    mask = torch.tensor([x for row in plan["histories"] for x in row["fit"]], device=device)
    math = torch.tensor([row["domain"] == "math" for row in plan["histories"]], device=device).repeat_interleave(36)
    return histories, item, pos, mask, math


def begin(spec, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    for file, digest in spec["shards"].items():
        verify(Path(spec["path"]) / file, digest)
    return panel.common.load_model(Path(spec["path"]), device), device


def decode_native(model, histories):
    context = ((max(map(len, histories)) + 127) // 128) * 128
    with decoder_layer_rope():
        return Decoder(model, batch=len(histories), context=context, graph=False).prefill(histories, list(range(len(histories))))


@torch.inference_mode()
def capture(plan, name, gpu):
    model, device = begin(plan["models"][name], gpu)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Wrong exact full teacher parameter count")
    histories, item, pos, _, _ = replay_arrays(plan, device)
    features = {}
    with ExitStack() as handles:
        for i in LAYERS:
            def keep(_module, _args, response, layer=i):
                if response.dtype != torch.bfloat16:
                    raise ValueError("Non-BF16 native post-FFN teacher capture")
                features[str(layer)] = response[item, pos].cpu().contiguous()

            hook = model.model.layers[i].post_feedforward_layernorm.register_forward_hook(keep)
            handles.callback(hook.remove)
        decode_native(model, histories)
    if set(features) != set(map(str, LAYERS)) or any(x.shape != (len(item),4096) for x in features.values()):
        raise ValueError("Incomplete or mismatched teacher capture")
    p = WORK / f"teacher_{name}.safetensors"
    save_file(features, p)
    write_json(REPORT / f"teacher_{name}.json", {"protocol_sha256": sha(LOCK), "capture_sha256": sha(p),
               "gpu": gpu, "positions": len(item), "layers": list(LAYERS), "native_input_tokens": sum(map(len,histories))})
    print("Native teacher capture", name, len(item), "positions across", len(LAYERS), "layers", flush=True)


def compact_update(x, target, weight):
    gram = x @ x.T
    eigenvalues, eigenvectors = torch.linalg.eigh((gram + gram.T)*.5)
    positive = eigenvalues >= eigenvalues[-1] * 1e-6
    rank = min(int(positive.sum()), MAX_RANK)
    if rank < 1 or not torch.isfinite(eigenvalues).all():
        raise ValueError("Empty or invalid measured state span")
    eig = eigenvalues[-rank:]
    u = eigenvectors[:, -rank:]
    ridge = RIDGE_FRACTION * eig.mean()
    right = (u.T @ x) / (eig+ridge)[:, None]
    motion = (target.T @ u) @ right
    size = weight.float().norm()
    dose = min(1.0, PATCH_CAP*float(size)/max(float(motion.norm()), 1e-10))
    final = (weight.float() + motion*dose).bfloat16().contiguous()
    actual = (final.float() - weight.float()).norm() / size
    if not final.isfinite().all() or float(actual) > PATCH_CAP + 0.0002:
        raise ValueError("Actual BF16 min-motion update exceeded the fixed cap")
    return final, {
        "rank": rank, "ridge": float(ridge), "applied_cap_factor": dose,
        "bf16_delta_over_mixed": float(actual), "retained_gram_energy": float(eig.sum()/eigenvalues.clamp_min(0).sum()),
    }


def relative(reference, prediction, use):
    residual = (reference[use].float() - prediction[use].float()).square().sum()
    squared = reference[use].float().square().sum()
    return float((residual/squared.clamp_min(1e-20)).sqrt())


@torch.inference_mode()
def fit(plan, gpu):
    export_receipt = REPORT / "construction.json"
    if export_receipt.exists():
        current = panel.read(export_receipt)
        verify(LOCK, current["protocol_sha256"])
        for file, checksum in current["files"].items():
            verify(DEST/file, checksum)
        return
    start = monotonic()
    torch.set_num_threads(6)
    model, device = begin(plan["models"]["think"], gpu)
    histories, item, pos, train, math = replay_arrays(plan, device)
    teacher, capture_hash = {}, {}
    for name in ("anchor", "think"):
        path = WORK / f"teacher_{name}.safetensors"
        record = panel.read(REPORT / f"teacher_{name}.json")
        verify(LOCK, record["protocol_sha256"])
        verify(path, record["capture_sha256"])
        capture_hash[name] = record["capture_sha256"]
        teacher[name] = load_file(path, device=str(device))
    anchor_file = Path(plan["models"]["anchor"]["path"]) / "model.safetensors"
    verify(anchor_file, plan["models"]["anchor"]["shards"][anchor_file.name])
    mixed, solver = {}, {}
    with safe_open(anchor_file, framework="pt", device=str(device)) as anchor:
        for i in LAYERS:
            mlp = model.model.layers[i].mlp
            pairs = [(getattr(mlp, handle).weight, anchor.get_tensor(source.key(i, handle)))
                     for handle in source.BRANCH]
            norms = sum(float(host.float().square().sum()) for host,_ in pairs)
            delta = sum(float((donor.float()-host.float()).square().sum()) for host,donor in pairs)
            factor = min(GEOMETRY_MIX_CAP, GEOMETRY_FROBENIUS_BUDGET * (norms/max(delta,1e-10))**.5)
            real = 0.
            for host, donor in pairs:
                replacement = (host.float() + factor*(donor.float()-host.float())).bfloat16()
                real += float((replacement.float()-host.float()).square().sum())
                host.copy_(replacement)
            mixed[str(i)] = {"anchor_weight_fraction": factor, "actual_ffn_frob_displacement": (real/norms)**.5}
    with ExitStack() as stack:
        for i in LAYERS:
            def fit_before(module, args, layer=i):
                if str(layer) in solver:
                    raise ValueError("Progressive fitter must visit each layer once")
                exact_anchor = teacher["anchor"][str(layer)]
                exact_think = teacher["think"][str(layer)]
                target = torch.where(math[:, None], exact_anchor, exact_think)
                x = args[0][item, pos]
                norm = model.model.layers[layer].post_feedforward_layernorm
                gamma = norm.weight.float()
                before_raw = F.linear(x, module.weight)
                before = norm(before_raw)
                sigma = before_raw.float().square().mean(1, keepdim=True).sqrt().clamp_min(1e-8)
                conditioned = gamma.abs() >= 1e-4
                safe_gamma = torch.where(conditioned, gamma, 1.0)
                target_direction = (target.float() / safe_gamma) * conditioned
                active_before = before_raw.float() * conditioned
                keep_radius = active_before.square().sum(1, keepdim=True).sqrt()
                target_radius = target_direction.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
                pre = torch.where(conditioned, target_direction * (keep_radius/target_radius), before_raw.float())
                normalized_x = x.float() / sigma
                desired = (pre - before_raw.float()) / sigma
                update, facts = compact_update(normalized_x[train], desired[train], module.weight)
                module.weight.copy_(update)
                after = norm(F.linear(x, module.weight))
                groups = {"math_fit": math & train, "code_fit": ~math & train,
                          "math_diagnostic": math & ~train, "code_diagnostic": ~math & ~train}
                solver[str(layer)] = facts | {"tiny_affine_coordinates": int((~conditioned).sum())} | {name: {
                    "positions": int(mask.sum()), "source_disagreement_l2": relative(exact_anchor, exact_think, mask),
                    "before_relative_l2": relative(target, before, mask),
                    "after_relative_l2": relative(target, after, mask)} for name,mask in groups.items()}
                print("Sequential native BF16 update", layer, facts, "fit M/C",
                      solver[str(layer)]["math_fit"]["after_relative_l2"], solver[str(layer)]["code_fit"]["after_relative_l2"],
                      flush=True)

            hook = model.model.layers[i].mlp.down_proj.register_forward_pre_hook(fit_before)
            stack.callback(hook.remove)
        decode_native(model, histories)
    if set(solver) != set(map(str, LAYERS)):
        raise ValueError("Not every locked layer was fitted in native execution order")
    current = model.state_dict()
    replacements = {source.key(i, name): current[source.key(i, name)].cpu().contiguous()
                    for i in LAYERS for name in source.BRANCH}
    receipt = export(plan, replacements)
    write_json(export_receipt, receipt | {"protocol_sha256": sha(LOCK), "teacher_capture_hashes": capture_hash,
                                         "fixed_basis": mixed, "progressive_solver": solver,
                                         "elapsed_fit_and_export_seconds": monotonic()-start, "gpu": gpu})
    print("Fit and physically wrote progressive checkpoint", receipt["parameters"], flush=True)


def export(plan, replacements):
    original = Path(plan["models"]["think"]["path"])
    original_index = "model.safetensors.index.json"
    index = panel.read(original / original_index)["weight_map"]
    if not set(replacements).issubset(index):
        raise ValueError("Replacements do not match genuine physical tensor names")
    DEST.mkdir(exist_ok=True)
    names_unmodified = []
    count, files = 0, {}
    for shard in sorted(set(index.values())):
        with safe_open(original / shard, framework="pt", device="cpu") as old:
            names = sorted(old.keys())
            if set(names) & set(replacements):
                data = {name: replacements[name] if name in replacements else old.get_tensor(name) for name in names}
                save_file(data, DEST / shard, metadata={"format": "pt"})
            else:
                source.copy_same_disk(original / shard, DEST / shard)
            with safe_open(DEST / shard, framework="pt", device="cpu") as new:
                if set(new.keys()) != set(names):
                    raise ValueError("Written tensor inventory changed")
                for k in names:
                    expected = replacements[k] if k in replacements else old.get_tensor(k)
                    tensor = new.get_tensor(k)
                    if expected.dtype != torch.bfloat16 or not tensor.equal(expected):
                        raise ValueError(f"Physical readback mismatch: {k}")
                    count += tensor.numel()
                    if k not in replacements:
                        names_unmodified.append(k)
        files[shard] = sha(DEST / shard)
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                  "special_tokens_map.json", "chat_template.jinja", "merges.txt", "vocab.json", original_index):
        shutil.copy2(original/fname, DEST/fname)
        files[fname] = sha(DEST/fname)
    if count != plan["parameters"] or set(VOCAB_KEYS) - set(names_unmodified):
        raise ValueError("Untouched dense IO or total parameter count differs")
    return {"path": str(DEST), "parameters": count, "files": files, "unchanged_think_tensors": names_unmodified,
            "physically_replaced_tensors": sorted(replacements),
            "safetensors_bytes": sum((DEST/name).stat().st_size for name in set(index.values()))}


VOCAB_KEYS = ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight")


@torch.inference_mode()
def evaluate(plan, domain, gpu):
    built = panel.read(REPORT / "construction.json")
    verify(LOCK, built["protocol_sha256"])
    for filename,digest in built["files"].items():
        verify(DEST/filename, digest)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    model = panel.common.load_model(DEST, device)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Actual reloaded dense parameter count is wrong")
    tokenizer = Tokenizer.from_file(str(DEST / "tokenizer.json"))
    p = panel.freeze()
    if domain == "code":
        code = closed.freeze(p)
        p = p | {"rows": {"code": code["rows"]}, "caps": {"code": code["cap"]}}
    for row in p["rows"][domain]:
        if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
            raise ValueError("The original evaluation prompt input changed")
    started = monotonic()
    rows = panel.generate(model, tokenizer, p, ROLE, domain, "shared")
    write_json(WORK / f"{ROLE}_{domain}.json", {"protocol_sha256": sha(LOCK), "model_sha256": sha(REPORT/"construction.json"),
               "role": ROLE, "domain": domain, "gpu": gpu, "rows": rows})
    print("Full exposed panel", domain, "strict", sum(r["strict"] for r in rows), "correct", sum(r["correct"] for r in rows),
          "eos", sum(r["finish"]=="eos" for r in rows), "seconds", monotonic()-started, flush=True)


def counts(rows):
    return {"n": len(rows), "strict": sum(x["strict"] for x in rows), "raw_correct": sum(x["correct"] for x in rows),
            "natural_eos": sum(x["finish"]=="eos" for x in rows),
            "median_generated_tokens": float(np.median([len(x["tokens"]) for x in rows]))}


def summarize(plan):
    rng = np.random.default_rng(panel.SEED)
    result, macro = {}, {}
    for domain in DOMAINS:
        artifact = WORK / f"{ROLE}_{domain}.json"
        output = panel.read(artifact)
        verify(LOCK, output["protocol_sha256"])
        verify(REPORT/"construction.json", output["model_sha256"])
        all_ids = plan["registered_case_partition"][domain]
        pupils = {x["id"]: x for x in output["rows"]}
        if len(pupils) != 16 or set(pupils) != set(all_ids["fit"] + all_ids["not_fit"]):
            raise ValueError("Wrong fitted/unfitted scoring partitions")
        all_sources = {who: Path(row[domain]) for who,row in plan["baseline_raw"].items()}
        references = {}
        for who, path in all_sources.items():
            prior = panel.read(path)
            lock = students.LOCK if who == "anchor" else panel.LOCK if domain == "math" else closed.LOCK
            verify(lock, prior["protocol_sha256"])
            references[who] = {x["id"]: x for x in prior["rows"]}
            if set(references[who]) != set(pupils):
                raise ValueError("Prior raw trace IDs changed")
        result[domain] = {"student_raw_sha256": sha(artifact),
                          "old_raw_sha256": {str(path): sha(path) for path in all_sources.values()}, "split": {}}
        for split, ids in (("fit", all_ids["fit"]), ("not_fit", all_ids["not_fit"]), ("whole_exposed", list(pupils))):
            current = [pupils[i] for i in ids]
            changed = np.array([x["strict"] for x in current], dtype=float)
            samples = rng.integers(0, len(ids), (10000,len(ids)))
            comparison = {}
            for who, case in references.items():
                old = [case[i] for i in ids]
                delta = changed - np.array([x["strict"] for x in old])
                compare = {"anchor_source_counts": counts(old), "paired_delta_pp": 100*float(np.mean(delta)),
                           "paired_ci95_pp": (100*np.quantile(delta[samples].mean(1), [.025,.975])).tolist(),
                           "source_only_ids": [i for i,x in zip(ids,delta,strict=True) if x == -1],
                           "candidate_only_ids": [i for i,x in zip(ids,delta,strict=True) if x == 1]}
                comparison[who] = compare
                if who == TEACHER[domain]:
                    macro.setdefault(split, []).append((changed.mean(), delta.mean(), delta[samples].mean(1)))
            result[domain]["split"][split] = {"student_counts": counts(current), "baseline_pairings": comparison}
    rates = {split: {"student_macro_percent": float(100*np.mean([x[0] for x in rows])),
                     "vs_matched_source_macro_pp": float(100*np.mean([x[1] for x in rows])),
                     "vs_matched_source_ci95_pp": (100*np.quantile(np.mean([x[2] for x in rows],axis=0), [.025,.975])).tolist()}
             for split, rows in macro.items()}
    write_json(REPORT/"result.json", {"protocol_sha256": sha(LOCK), "model_sha256": sha(REPORT/"construction.json"),
                                      "same_exposed_panel": result, "split_macro": rates})
    print(rates, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "capture", "fit", "math", "code", "report"))
    p.add_argument("--gpu", type=int, choices=(1,3))
    p.add_argument("--teacher", choices=("anchor","think"))
    a = p.parse_args()
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    plan = freeze()
    if a.stage == "report":
        summarize(plan)
    elif a.stage != "freeze":
        if a.gpu is None or (a.stage == "capture" and a.teacher is None):
            p.error("Set authorized GPU and, for capture, the teacher role")
        with (panel.WORK.parent/f"cuda{a.gpu}.lease").open("r+") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if a.stage == "capture":
                capture(plan, a.teacher, a.gpu)
            elif a.stage == "fit":
                fit(plan, a.gpu)
            else:
                evaluate(plan, a.stage, a.gpu)


if __name__ == "__main__":
    main()

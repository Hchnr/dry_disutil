"""Compose the two accepted Qwen structures and test extra FFN pruning by readout risk."""

import argparse
import gc
import math
import shutil
from contextlib import ExitStack
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from report_query_quality_gate import checked_runs, run as quality_report, row_result
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_ridge_fold import HIDDEN, TOTAL, token_hash
from score_qwen15b_tied_tail import EMBED, candidate, hash_weight, read
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import paired_accuracy, read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

BASE = Path("reports/query_compact/qwen15b_ffn_ridge_fold")
VOCAB = Path("reports/query_compact/qwen15b_full_vocab_dedup")
TEACHER_CACHE = Path("results/qwen15b_ffn_ridge_general")
REPORT = Path("reports/query_compact/qwen15b_ffn_tied_readout")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_ffn_tied_readout")
TRAIN = Path("data/eval/wiki_train.jsonl")
ARMS = ("anchor_exact", "local", "readout")
ANCHOR_WIDTH, CUT, POOL, LENGTH, FIT, PROBE = 8832, 32, 512, 256, 4, 2


def calibration(base, teacher):
    tokenizer = Tokenizer.from_file(str(teacher / "tokenizer.json"))
    manifest = TRAIN.parent / "manifest.json"
    if sha256(TRAIN) != read(manifest)["wiki_train"]["sha256"]:
        raise ValueError("Changed official WikiText train snapshot")
    excluded = {row["id"] for row in base["calibration"]["segments"]} | {f"train-{i:04d}" for i in range(4)}
    docs = sorted(read_jsonl(TRAIN), key=lambda r: digest(f"qwen-ffn-readout/{r['id']}".encode()).digest())
    rows, inputs = [], []
    for row in docs:
        if row["id"] in excluded or not row["id"].startswith("train-"):
            continue
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids[:LENGTH]
        if len(tokens) != LENGTH:
            continue
        rows.append({"id": row["id"], "use": "fit" if len(rows) < FIT else "probe", "tokens": LENGTH, "token_sha256": token_hash(tokens)})
        inputs.append(tokens)
        if len(rows) == FIT + PROBE:
            break
    if len(rows) != FIT + PROBE:
        raise ValueError("Need disjoint WikiText train windows")
    return {"path": str(TRAIN), "sha256": sha256(TRAIN), "manifest_sha256": sha256(manifest), "rows": rows,
            "positions": len(rows) * LENGTH, "next_token_targets": len(rows) * (LENGTH - 1),
            "ordered_tokens_sha256": token_hash(inputs)}, inputs


def freeze(args):
    base_path, base_build, base_quality, base_gate = (BASE / p for p in ("plan.json", "construction.json", "general_quality/protocol.json", "general_quality/quality_gate_decisions.json"))
    vocab_path, vocab_build, vocab_gate = (VOCAB / p for p in ("plan.json", "construction.json", "independent/decision.json"))
    base, body, formal, approved, vocab, lexicon, vpass = map(read, (base_path, base_build, base_quality, base_gate, vocab_path, vocab_build, vocab_gate))
    anchor = Path(base["work"]) / "uniform"
    dictionary = Path(lexicon["model_path"])
    if (body["plan_sha256"] != sha256(base_path) or approved["uniform"]["qualification"] != "pass"
            or lexicon["plan_sha256"] != sha256(vocab_path) or vpass["passed"] != ["logical"]
            or formal["model_paths"]["uniform"] != str(anchor) or base["source_sha256"] != vocab["source_sha256"]
            or read(anchor / "config.json")["intermediate_size"] != ANCHOR_WIDTH
            or lexicon["unchanged_prefix_size"] != 0 or lexicon["logical_size"] != 151936):
        raise ValueError("The two accepted Qwen controls are not the registered compatible artifacts")
    tokenizer = base["source_sha256"]["tokenizer.json"]
    if any(sha256(model / "tokenizer.json") != tokenizer for model in (anchor, dictionary)):
        raise ValueError("Changed shared official tokenizer")
    train, ids = calibration(base, Path(base["source"]))
    paths = (base_path, base_build, base_quality, base_gate, vocab_path, vocab_build, vocab_gate)
    code = (Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/score_qwen15b_tied_tail.py"),
            Path("scripts/report_query_frontier.py"), Path("scripts/report_query_quality_gate.py"), Path("src/drydistill/qwen_tied_tail.py"),
            Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_score.py"), Path("src/drydistill/eval_report.py"))
    cache = {}
    for task in formal["datasets"]:
        cache[task] = {}
        for role in ("teacher", "uniform"):
            checked_runs(formal, TEACHER_CACHE, role, task)
            directory = TEACHER_CACHE / task / role
            cache[task][role] = {name: sha256(directory / name) for name in ("collected.json", f"{task}.jsonl")}
    for cohort, spec in base["independent"].items():
        prior = Path(vocab["work"]) / "raw" / "independent" / cohort / "teacher"
        read_run(prior)
        spec["cached_teacher_reference"] = str(prior)
        spec["cached_teacher_hashes"] = {name: sha256(prior / name) for name in ("collected.json", f"{spec['task']}.jsonl")}
    counts = {"anchor_exact": base["parameters"] - vocab["saved_parameters"]}
    counts.update(dict.fromkeys(ARMS[1:], counts["anchor_exact"] - TOTAL * 3 * HIDDEN * CUT))
    return {**{k: base[k] for k in ("source", "source_sha256", "teacher_parameters", "window", "development", "independent",
                                   "paired_ratio_upper", "bootstrap")}, "device": args.device, "work": str(args.work), "arms": list(ARMS),
            "parameters": counts, "initial_ffn_removed_per_layer": 128, "additional_removed_per_layer": CUT,
            "anchor": str(anchor), "anchor_files": body["arms"]["uniform"], "dictionary": str(dictionary),
            "dictionary_files": {"model.safetensors": lexicon["model_sha256"], "mapping.json": lexicon["mapping_sha256"],
                                 "config.json": lexicon["config_sha256"], "tokenizer.json": tokenizer},
            "train": train, "new_calibration_positions": {"anchor_exact": 0, "local": train["positions"], "readout": train["positions"]},
            "fit_risk": "local: normalized channel activation power times down norm; readout: 512 least local-risk candidates then average normalized squared product of retained activations and true downstream NLL gradients",
            "probe_rule": "accept a readout layer only if both separate training documents improve and summed squared signed first-order NLL perturbation decreases at least five percent",
            "no_parameter_updates": True, "formal_original_teacher_cache": str(TEACHER_CACHE), "formal_cache_hashes": cache,
            "references": {str(path): sha256(path) for path in paths}, "scorers": {str(path): sha256(path) for path in code}}, ids


def keep_from(cut):
    keep = torch.ones(ANCHOR_WIDTH, dtype=torch.bool)
    keep[cut] = False
    return torch.where(keep)[0]


def gradients(net, ids):
    net.requires_grad_(False)
    records, activations, local, signed = {}, {}, {}, {}

    def attach(i, layer, stack):
        def down(_module, args):
            h = args[0]
            activations[i] = h.detach()

            @torch.no_grad()
            def backward(g):
                features = h.detach().float() * g.detach().float()
                signed[i] = features.cpu()

            h.register_hook(backward)

        @torch.no_grad()
        def block(_module, _args, output):
            residual = output[0] if isinstance(output, tuple) else output
            scale = residual[:FIT].float().square().sum(-1).clamp_min(1e-12).rsqrt()
            h = activations.pop(i)[:FIT].float() * scale[:, :, None]
            local[i] = (h.square().mean((0, 1)) * layer.mlp.down_proj.weight.float().square().sum(0)).cpu()

        stack.callback(layer.mlp.down_proj.register_forward_pre_hook(down).remove)
        stack.callback(layer.register_forward_hook(block).remove)

    with ExitStack() as hooks:
        for idx, layer in enumerate(net.model.layers):
            attach(idx, layer, hooks)
        embedded = net.get_input_embeddings()(ids).detach().requires_grad_(True)
        hidden = net.model(inputs_embeds=embedded, use_cache=False).last_hidden_state[:, :-1].reshape(-1, HIDDEN)
        targets = ids[:, 1:].reshape(-1)
        losses = [cross_entropy(net.lm_head(values).float(), y, reduction="sum") for values, y in zip(hidden.split(256), targets.split(256), strict=True)]
        torch.stack(losses).sum().backward()
        records["average_existing_anchor_training_token_nll"] = float(torch.stack([item.detach() for item in losses]).sum() / len(targets))
    if len(local) != TOTAL or len(signed) != TOTAL or activations or any(p.grad is not None for p in net.parameters()):
        raise ValueError("Expected one fixed backward to hidden activations, with all model parameters frozen")
    records.update(teacher_body_calls=1, vocabulary_head_chunks=len(losses), model_backwards=1, parameter_updates=0)
    masks, details = {}, []
    for i in range(TOTAL):
        cost, score = local[i], signed.pop(i)
        if score.shape != (*ids.shape, ANCHOR_WIDTH) or not score.isfinite().all() or not cost.isfinite().all():
            raise ValueError("Unexpected true output sensitivity shape or precision")
        feasible = cost.argsort(stable=True)[:POOL]
        ordinary = feasible[:CUT].sort().values
        fit = score[:FIT].square().mean(1)
        fit = (fit / fit.sum(-1, keepdim=True).clamp_min(1e-18)).mean(0)
        proposal = feasible[fit[feasible].argsort(stable=True)[:CUT]].sort().values
        probes = score[FIT:]
        before, after = [probes.index_select(-1, cut).sum(-1).square().mean(-1) for cut in (ordinary, proposal)]
        saving = float(1 - after.sum() / before.sum().clamp_min(1e-20))
        accept = bool((after < before).all() and saving >= 0.05)
        masks[i] = {"local": ordinary, "readout": proposal if accept else ordinary}
        details.append({"layer": i + 1, "accepted": accept, "probe_local": before.tolist(), "probe_proposed": after.tolist(),
                        "probe_actual": (after if accept else before).tolist(), "probe_saving": saving,
                        "written_mask_exchanges": CUT - int(torch.isin(ordinary, masks[i]["readout"]).sum()),
                        "fit_readout_local_energy": float(fit[ordinary].sum()), "fit_readout_proposed_energy": float(fit[proposal].sum())})
    return masks, {**records, "layers": details}


def export(args, plan, lock):
    anchor, dictionary = Path(plan["anchor"]), Path(plan["dictionary"])
    for marker, root in (("anchor_files", anchor), ("dictionary_files", dictionary)):
        if any(hash_weight(root / name) != value for name, value in plan[marker].items()):
            raise ValueError("One of the two exact starting artifacts has changed")
    state = load_file(anchor / "model.safetensors")
    mapping = read(dictionary / "mapping.json")
    with safe_open(dictionary / "model.safetensors", framework="pt", device="cpu") as reduced:
        previous = reduced.get_tensor(EMBED)
    ids = torch.tensor(mapping["tail_to_prototype"])
    for start in range(0, ids.numel(), 4096):
        selected = ids[start:start + 4096]
        if not previous.index_select(0, selected).view(torch.int16).equal(state[EMBED][start:start + len(selected)].view(torch.int16)):
            raise ValueError("Existing exact dictionary cannot reconstruct the physical anchor rows")
    cfg = {**read(anchor / "config.json"), "vocab_size": mapping["physical_size"]}
    records, masks = {}, None
    for arm in ARMS:
        if arm != "anchor_exact" and masks is None:
            net = load_checkpoint(anchor, args.device)
            token_ids = torch.tensor(lock, device=args.device)
            masks, audit = gradients(net, token_ids)
            save(args.report / "readout_audit.json", {"plan_sha256": sha256(args.report / "plan.json"), **audit})
            print("Readout measured", sum(row["accepted"] for row in audit["layers"]), "layers accepted", flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
        model = args.work / arm
        model.mkdir(exist_ok=True)
        changed = {**state, EMBED: previous}
        cuts, width = [], ANCHOR_WIDTH if arm == "anchor_exact" else ANCHOR_WIDTH - CUT
        if arm != "anchor_exact":
            for i in range(TOTAL):
                cut = masks[i][arm]
                cut = cut.sort().values
                ids = keep_from(cut)
                cuts.append({"layer": i + 1, "extra_deleted_anchor_coordinates": cut.tolist()})
                for part, axis in (("gate", 0), ("up", 0), ("down", 1)):
                    key = f"model.layers.{i}.mlp.{part}_proj.weight"
                    changed[key] = state[key].index_select(axis, ids)
        path = model / "model.safetensors"
        pending = path.with_suffix(".partial")
        save_file(changed, pending, metadata={"format": "pt"})
        pending.replace(path)
        with safe_open(path, framework="pt", device="cpu") as physical:
            count = sum(math.prod(physical.get_slice(k).get_shape()) for k in physical.keys())
            if count != plan["parameters"][arm] or set(physical.keys()) != set(state) or "lm_head.weight" in physical.keys():
                raise ValueError("Changed deployed physical weights and tied parameter count")
            if any(not physical.get_tensor(k).view(torch.int16).equal(v.view(torch.int16)) for k, v in changed.items()):
                raise ValueError("A raw BF16 weight slice changed during serialization")
        save(model / "config.json", {**cfg, "intermediate_size": width})
        for name in ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            shutil.copyfile(anchor / name, model / name)
        manifest = {**{key: mapping[key] for key in ("encoded_size", "tail_to_prototype", "logical_size", "physical_size")},
                    "plan_sha256": sha256(args.report / "plan.json"), "parameters": count, "width": width, "layers": cuts,
                    "new_calibration_positions": plan["new_calibration_positions"][arm], "model_sha256": hash_weight(path)}
        save(model / "mapping.json", manifest)
        records[arm] = {key: sha256(model / key) for key in ("config.json", "mapping.json", "tokenizer.json")}
        records[arm]["model.safetensors"] = manifest["model_sha256"]
        print("Qwen composed artifact", arm, count, manifest["model_sha256"], flush=True)
    save(args.report / "construction.json", {"plan_sha256": sha256(args.report / "plan.json"), "arms": records})


@torch.inference_mode()
def collect(args, plan, arm, group, spec, cached):
    teacher_meta, original = read_run(cached)
    task, settings = spec["task"], teacher_meta["protocol"]
    path = args.work / arm
    target = args.work / "scores" / group / task / arm
    if (target / "collected.json").is_file():
        return read_run(target)[1][task]
    data = Path(spec["data"])
    if sha256(data / f"{task}.jsonl") != teacher_meta["data"][task]["sha256"]:
        raise ValueError("Changed held-out corpus")
    tokenizer = Tokenizer.from_file(str(Path(plan["source"]) / "tokenizer.json"))
    net = candidate(path, args.device, "logical")
    count = sum(p.numel() for p in net.parameters())
    if (count != plan["parameters"][arm] or net.dtype != torch.bfloat16 or net.config.vocab_size != 151936
            or net.get_input_embeddings().weight is not net.lm_head.weight):
        raise ValueError("Loaded student physical parameters, tie, or full logits shape changed")
    inputs = task_inputs(data, task, tokenizer, settings, settings, None)
    rows = score_task(net, inputs, settings["logits_chunk"], settings["fused_cross_entropy"])
    if [(r["id"], r["tokens"], r.get("label")) for r in rows] != [(r["id"], r["tokens"], r.get("label")) for r in original[task]]:
        raise ValueError("Question IDs and token boundary mismatch")
    target.mkdir(parents=True, exist_ok=True)
    raw = target / f"{task}.jsonl"
    save(raw, rows, lines=True)
    save(target / "collected.json", {"protocol": settings, "tokens": len(rows), "alias": arm, "checkpoint": str(path),
         "data": teacher_meta["data"], "parameters": count, "tokenizer_sha256": teacher_meta["tokenizer_sha256"], "limit": None,
         "source_hashes": {name: sha256(path / name) for name in ("config.json", "mapping.json", "tokenizer.json")},
         "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
    del net
    gc.collect()
    torch.cuda.empty_cache()
    print("Qwen readout scored", group, arm, task, len(rows), flush=True)
    return rows


def language(args, plan, group, arms):
    path = args.report / group
    path.mkdir(exist_ok=True)
    summaries, per_doc, direct = [], [], []
    for spec in plan[group].values():
        task = spec["task"]
        folder = Path(spec["teacher_cache" if group == "development" else "cached_teacher_reference"])
        roots = spec["teacher_files" if group == "development" else "cached_teacher_hashes"]
        if any(sha256(folder / name) != value for name, value in roots.items()):
            raise ValueError("Changed previously sealed teacher cache")
        original = read_run(folder)[1][task]
        scores = {arm: collect(args, plan, arm, group, spec, folder) for arm in arms}
        for arm, rows in scores.items():
            ppl, delta, lower, upper = relative(rows, original)
            summaries.append({"task": task, "arm": arm, "ppl": ppl, "relative_percent": delta, "lower": lower, "upper": upper, "documents": len(rows)})
        if "readout" in scores and "local" in scores:
            _, delta, lower, upper = relative(scores["readout"], scores["local"])
            direct.append({"task": task, "arm": "readout", "reference": "local", "relative_percent": delta, "lower": lower, "upper": upper})
        for pos, row in enumerate(original):
            per_doc.append({"task": task, "id": row["id"], "tokens": row["tokens"], "teacher_nll": row["nll"],
                            **{f"{name}_nll": details[pos]["nll"] for name, details in scores.items()}})
    csv_save(path / "summary.csv", summaries)
    csv_save(path / "per_document.csv", per_doc)
    if direct:
        csv_save(path / "paired_same_budget.csv", direct)
    limit = 100 * (plan["paired_ratio_upper"] - 1)
    chosen = [name for name in arms if max(r["upper"] for r in summaries if r["arm"] == name) <= limit]
    save(path / "decision.json", {"passed": chosen, "upper_limit": limit, "summary_sha256": sha256(path / "summary.csv")})
    return chosen


def formal_lock(args, plan, construction):
    old = read(BASE / "general_quality/protocol.json")
    return {"model_paths": {"teacher": plan["source"], **{name: str(args.work / name) for name in ARMS}},
            "frozen_files": {"teacher": old["frozen_files"]["teacher"],
                             **{name: {key: {"sha256": val} for key, val in row.items()} for name, row in construction["arms"].items()}},
            "settings": old["settings"], "gate": old["gate"], "datasets": old["datasets"],
            "scorer": {**plan["scorers"], "src/drydistill/olmo_rope.py": "native-qwen2"},
            "plan_sha256": sha256(args.report / "plan.json"), "construction_sha256": sha256(args.report / "construction.json")}


def formal(args, plan, lock, path):
    settings, gate = lock["settings"], lock["gate"]
    stage = args.work / "scores" / "formal"
    scores, comparisons = {}, []
    for task, spec in lock["datasets"].items():
        refs = {}
        for role, evidence in plan["formal_cache_hashes"][task].items():
            old = TEACHER_CACHE / task / role
            if any(sha256(old / name) != val for name, val in evidence.items()):
                raise ValueError("Changed formal cached Qwen scores")
            refs[role] = old
        target = stage / task / "teacher"
        if not target.exists():
            shutil.copytree(refs["teacher"], target)
        scores[task] = {arm: collect(args, plan, arm, "formal", {**spec, "task": task}, refs["teacher"]) for arm in ARMS}
        scores[task]["prior_anchor"] = read_run(refs["uniform"])[1][task]
    quality_report(SimpleNamespace(protocol=path / "protocol.json", output=path, results=stage))
    for new, old in (("anchor_exact", "prior_anchor"), ("readout", "local")):
        rng, by_task = np.random.default_rng(settings["seed"]), []
        for task, candidates in scores.items():
            a, b = candidates[old], candidates[new]
            if [(r["id"], r["tokens"], r.get("label")) for r in a] != [(r["id"], r["tokens"], r.get("label")) for r in b]:
                raise ValueError("Unpaired same-budget formal control")
            if task == "wiki_test":
                ppl, delta, lo, hi = relative(b, a)
                comparisons.append({"task": task, "candidate": new, "reference": old, "delta": delta, "lower": lo, "upper": hi})
                continue
            aa, bb = ([row["correct"] for row in data] for data in (a, b))
            draw = paired_accuracy(bb, aa, settings["paired_bootstrap"], rng)
            lo, hi = np.quantile(draw, [0.025, 0.975])
            delta = 100 * (np.mean(bb) - np.mean(aa))
            by_task.append((delta, draw))
            comparisons.append({"task": task, "candidate": new, "reference": old, "delta": delta, "lower": lo, "upper": hi})
        means, draws = zip(*by_task, strict=True)
        lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
        comparisons.append({"task": "accuracy_macro", "candidate": new, "reference": old, "delta": float(np.mean(means)), "lower": lo, "upper": hi})
    csv_save(path / "paired_controls.csv", comparisons)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.report / "plan.json"
    plan, inputs = freeze(args)
    if path.exists() and read(path) != plan:
        raise ValueError("The frozen Qwen composition changed")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    build = args.report / "construction.json"
    if not build.exists():
        export(args, plan, inputs)
    construction = read(build)
    if (construction["plan_sha256"] != sha256(path) or set(construction["arms"]) != set(ARMS)
            or any(hash_weight(args.work / arm / name) != value for arm, files in construction["arms"].items() for name, value in files.items())):
        raise ValueError("Changed physically deployed composition")
    formal_path = args.report / "general_quality"
    formal_path.mkdir(exist_ok=True)
    locked = formal_lock(args, plan, construction)
    registered = formal_path / "protocol.json"
    if registered.exists() and read(registered) != locked:
        raise ValueError("The original quality protocol changed")
    if not registered.exists():
        save(registered, locked)
    passed = language(args, plan, "development", ARMS)
    if passed:
        language(args, plan, "independent", passed)
    formal(args, plan, locked, formal_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    run(parser.parse_args())

"""Protect the Q/K layers that change real Math-forward development trajectories."""

import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.query_compact import CompactProjection, read_weights
from drydistill.width_search import load_variable
from scripts import eval_olmo31_sparse_body_disjoint_math as held
from scripts import olmo31_math_forward_gain_transfer as approximate
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts.ifeval_run import sha, verify, write_json


READ = overlay.READ
REPORT = overlay.REPORT.with_name("static_body_sensitive_compact")
WORK = overlay.WORK.with_name(REPORT.name)
ROLE = "math_forward_static_sensitive_compact"
OUT, LOCK, PATHS = WORK / ROLE, REPORT / "protocol.json", WORK / "development_trajectories.json"
CAP, SAMPLE_POS = 256, (0, 1, 3, 7, 15, 31, 47, 63, 95, 127, 191, 255)
WIDE_CUTS = (1.10, 1.35, 1.65)
GROUPS, OLD = held.GROUPS, approximate.old


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    source = overlay.freeze()
    dense = source["dense_static"]
    _, check = held.freeze()
    mask = READ(approximate.REPORT / "physical_audit.json")
    old_cut = READ(approximate.REPORT / "public_quality.json")
    if old_cut["domains"]["math"]["passed"]:
        raise ValueError("The source mask is the previously high-budget arithmetic-negative arm")
    checked = READ(held.ROWS)
    archive = READ(held.source.CASES)
    excluded = {x["id"] for x in archive[GROUPS[0]]} | set(check["excluded"]) | {x["id"] for x in checked[GROUPS[0]]}
    corpus = Path("data/diagnostics/gsm8k.jsonl")
    entries = [json.loads(line) for line in corpus.read_text().splitlines()]
    rows = [r for r in entries if r["id"] not in excluded and not held.source.EXCLUDED.search(r["question"])]
    rows.sort(key=lambda r: hashlib.sha256(("olmo31-static-structural-math-development-v1/" + r["id"]).encode()).digest())
    tok = Tokenizer.from_file(str(Path(dense["path"]) / "tokenizer.json"))
    panes = {}
    for split, pool in (("layer_fit", rows[:8]), ("combination_fit", rows[8:16])):
        names = {}
        for group in GROUPS:
            names[group] = []
            for q in pool:
                text = ("Solve the following math problem step by step. Give the exact final value on a separate "
                        "line headed Answer:.\n\n" + q["question"] + "\n") if group == GROUPS[0] else (
                            q["question"] + "\n\nShow the calculations needed to solve this problem. On the last line "
                            "write Answer: followed by the exact final number.\n")
                names[group].append({"id": q["id"], "input_ids": tok.encode(text, add_special_tokens=False).ids})
        panes[split] = names
    if any(len(r) != 8 for group in panes.values() for r in group.values()):
        raise ValueError("Need eight independent development source IDs per split")
    paths = (Path(__file__), overlay.LOCK, overlay.REPORT / "physical_audit.json", approximate.LOCK,
             approximate.REPORT / "physical_audit.json", approximate.REPORT / "public_quality.json",
             held.LOCK, held.ROWS, held.source.CASES, corpus, held.public.LOCK,
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/query_compact.py"))
    plan = {"pins": {str(p): sha(p) for p in paths}, "tokenizer_sha256": source["tokenizer_sha256"],
            "dense_static": dense, "mask": mask, "development": panes, "held_subset_size": check["cases"],
            "held_lower_pp": check["noninferiority_lower_pp"], "held_check_protocol_sha256": sha(held.LOCK),
            "physical_levels_percent": list(WIDE_CUTS), "native_development_token_budget": CAP,
            "positions": list(SAMPLE_POS), "held_shapes": check["shapes"],
            "selection": "Reuse the physical target recomputed gain/PCA Q/K bank. On the new dense 25-row body, "
                         "collect native B8 greedy math trajectories on two disjoint development partitions. "
                         "Evaluate 32 single-layer native BF16 interventions by replaying held teacher histories "
                         "up to 256 generated tokens with the same kernels. Score first-token flips, all top1 "
                         "flips, positively worsened target NLL, KL, and top-one margin shifts. Rank layers once "
                         "on the first partition by early flips, other flip count, weighted tail calibration cost "
                         "per removed parameter, then layer index. For the 1.10/1.35/1.65 targets take the first prefix "
                         "that reaches that real storage budget. Admit only a combination with no first-token "
                         "flips, at most 2% other-position flips, average KL <= 0.002 and largest per-document "
                         "mean teacher-choice NLL growth <= 0.025 on the second partition, then choose the largest "
                         "eligible physical reduction. Only that model can open held 48 both formats, official "
                         "full-code two forms, and original three-task common utility. The 48 set is never read "
                         "beyond case identifiers/metadata before selection, and previous released scores or "
                         "raw sequences cannot inform layer ranking."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def dense(plan, device, verify_files=True):
    parent = plan["dense_static"]
    root = Path(parent["path"])
    if verify_files:
        for name, h in parent["shards"].items():
            verify(root / name, h)
        verify(root / "tokenizer.json", plan["tokenizer_sha256"])
    return approximate.prior.compression_nll.load_checkpoint(root, device)


@torch.inference_mode()
def capture(plan, device):
    parent = dense(plan, device)
    frozen = READ(held.source.LOCK)
    paths = {}
    with decoder_layer_rope():
        for group in GROUPS:
            rows = [r for pane in plan["development"].values() for r in pane[group]]
            width = max(192, (max(len(r["input_ids"]) for r in rows) + 63) // 64 * 64)
            dec = FixedShapeDecoder(parent, batch=8, context=width + CAP + 64, max_prompt=width)
            for partition, group_rows in plan["development"].items():
                cohort = group_rows[group]
                first = dec.prefill([q["input_ids"] for q in cohort], list(range(8))).argmax(-1).tolist()
                histories = [[i] for i in first]
                sizes = [len(r["input_ids"]) for r in cohort]
                stops = set(frozen["stops"])
                for j in range(CAP - 1):
                    if all(x[-1] in stops for x in histories):
                        break
                    nxt = dec.step([x[-1] for x in histories], [m + j for m in sizes])
                    for history, token in zip(histories, nxt, strict=True):
                        if history[-1] not in stops:
                            history.append(token)
                paths.setdefault(partition, {})[group] = [r | {"teacher_ids": history}
                    for r, history in zip(cohort, histories, strict=True)]
                print("native disjoint development", partition, group, sum(map(len, histories)), flush=True)
    held.SAVE(PATHS, paths)
    write_json(REPORT / "development_capture.json", {"protocol_sha256": sha(LOCK), "raw": str(PATHS),
               "raw_sha256": sha(PATHS), "dense_teacher_sha256": plan["dense_static"]["shards"]})


def banks(plan, device):
    path = Path(plan["mask"]["checkpoint"])
    verify(path / "model.safetensors", plan["mask"]["model_sha256"])
    cfg = READ(path / "config.json")
    data = {}
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        for i in range(32):
            data[i] = {}
            for s, conf in (("q", "compact_query"), ("k", "compact_key")):
                info = cfg[conf][i]
                if info["rank"] != 16 or info["diagonal"]:
                    raise ValueError("Expected the original rank16 low gain support")
                root = f"model.layers.{i}.self_attn.{s}"
                w, g = [f.get_tensor(root + suffix).to(device) for suffix in ("_proj.weight", "_norm.weight")]
                data[i][s] = (w, g, info)
    return data


def install(model, bank, layers):
    from contextlib import ExitStack

    stack = ExitStack()
    for i in layers:
        block = model.model.layers[i].self_attn
        for s, (w, g, option) in bank[i].items():
            module = CompactProjection(w.shape[1], g.numel(), option["keep"], option["rank"],
                                       w.device, w.dtype, option["diagonal"])
            module.weight = torch.nn.Parameter(w, requires_grad=False)
            stack.enter_context(patch.object(block, s + "_proj", module))
            norm = getattr(block, s + "_norm")
            stack.enter_context(patch.object(norm, "weight", torch.nn.Parameter(g, requires_grad=False)))
    return stack


def inputs(paths, device):
    series = []
    for g in GROUPS:
        rows = paths[g]
        for begin in range(0, len(rows), 4):
            packet = rows[begin:begin + 4]
            seq = [r["input_ids"] + r["teacher_ids"][:-1] for r in packet]
            width = max(map(len, seq))
            valid = [[1] * len(a) + [0] * (width - len(a)) for a in seq]
            ids = [a + [0] * (width - len(a)) for a in seq]
            locations = [(j, len(r["input_ids"]) - 1 + k, k) for j, r in enumerate(packet)
                         for k in SAMPLE_POS if k < len(r["teacher_ids"])]
            ii, jj, horizon = (torch.tensor(v, device=device) for v in zip(*locations, strict=True))
            series.append((torch.tensor(ids, device=device), torch.tensor(valid, device=device), ii, jj, horizon))
    return series


def logs(model, samples):
    output = []
    with OLD.olmo_layer_rope(model):
        for ids, attention, row, positions, _ in samples:
            h = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state[row, positions]
            output.append(model.lm_head(h).float().log_softmax(-1))
    return output


def compare(a, b, samples):
    results, all_flips, kls, deltas, margin_changes = [], [], [], [], []
    first_flips = 0
    for aa, bb, (_, _, row, _, horizon) in zip(a, b, samples, strict=True):
        leader = aa.argmax(-1, keepdim=True)
        previous = aa.gather(-1, leader).flatten()
        current = bb.gather(-1, leader).flatten()
        top_b, ids_b = bb.topk(2, dim=-1)
        alternate_b = torch.where(ids_b[:, 0] == leader.flatten(), top_b[:, 1], top_b[:, 0])
        original_margin = previous - aa.topk(2, dim=-1).values[:, 1]
        delta = previous - current
        margin = original_margin - (current - alternate_b)
        flipped = ids_b[:, 0] != leader.flatten()
        kl = (aa.exp() * (aa - bb)).sum(-1, dtype=torch.float64).clamp_min(0)
        first_flips += int(flipped[horizon == 0].sum())
        all_flips.append(flipped)
        kls.append(kl)
        deltas.append(delta)
        margin_changes.append(margin)
        results.extend(float(delta[row == j].double().mean()) for j in row.unique().tolist())
    flips, kl, delta, margin = map(torch.cat, (all_flips, kls, deltas, margin_changes))
    return {"first_token_flips": first_flips, "token_flips": int(flips.sum()), "positions": len(kl),
            "mean_kl": float(kl.mean()), "top_choice_nll_positive_p95": float(torch.quantile(delta.clamp_min(0), .95)),
            "mean_choice_worst_document": max(results), "worsened_margin_p95": float(torch.quantile(margin.clamp_min(0), .95))}


def remove_count(bank, layers):
    return sum((g.numel() - len(w)) * w.shape[1] for i in layers for w, g, _ in bank[i].values())


@torch.inference_mode()
def select(plan, device):
    stored = READ(REPORT / "development_capture.json")
    verify(LOCK, stored["protocol_sha256"])
    verify(PATHS, stored["raw_sha256"])
    ds = READ(PATHS)
    net = dense(plan, device)
    bank = banks(plan, device)
    cases = inputs(ds["layer_fit"], device)
    gold = logs(net, cases)
    metrics = {}
    for i in bank:
        with install(net, bank, [i]):
            score = compare(gold, logs(net, cases), cases)
        cut = remove_count(bank, [i])
        metrics[i] = score | {"parameters_removed": cut}
        print("layer risk", i, score["first_token_flips"], score["token_flips"], score["mean_kl"], flush=True)
    del gold, cases
    order = sorted(metrics, key=lambda i: (metrics[i]["first_token_flips"], metrics[i]["token_flips"],
        (metrics[i]["top_choice_nll_positive_p95"] + metrics[i]["worsened_margin_p95"] + metrics[i]["mean_kl"]) /
        metrics[i]["parameters_removed"], i))
    validate = inputs(ds["combination_fit"], device)
    native = logs(net, validate)
    params = plan["dense_static"]["parameters"]
    results = {}
    for cut_percent in plan["physical_levels_percent"]:
        layers = next(order[:i] for i in range(1, len(order) + 1) if 100 * remove_count(bank, order[:i]) >= cut_percent * params)
        with install(net, bank, layers):
            score = compare(native, logs(net, validate), validate)
        admit = (score["first_token_flips"] == 0 and score["token_flips"] <= .02 * score["positions"] and
                 score["mean_kl"] <= .002 and score["mean_choice_worst_document"] <= .025)
        results[str(cut_percent)] = {"layers": sorted(layers), "parameters_removed": remove_count(bank, layers),
                                     "passes": admit, "score": score}
        print("native real trajectory combination", cut_percent, results[str(cut_percent)], flush=True)
    wins = [v for v in results.values() if v["passes"]]
    winner = max(wins, key=lambda r:r["parameters_removed"]) if wins else None
    write_json(REPORT / "selection.json", {"protocol_sha256": sha(LOCK), "capture_sha256": sha(PATHS),
              "layer_fit": metrics, "frozen_order": order, "prespecified_grid": results, "selected": winner})
    if winner:
        cold = {i: {s: (w.cpu(), g.cpu(), opt) for s, (w, g, opt) in bank[i].items()} for i in winner["layers"]}
        del net, bank, native
        gc.collect()
        torch.cuda.empty_cache()
        export(plan, cold, winner)


def export(plan, chosen, winner):
    origin = Path(plan["dense_static"]["path"])
    base = read_weights(origin)
    tensors = dict(base)
    cfg = READ(origin / "config.json")
    for s, name in (("q", "compact_query"), ("k", "compact_key")):
        supports = [None] * len(cfg["layer_types"])
        for i, sides in chosen.items():
            w, g, opt = sides[s]
            key = f"model.layers.{i}.self_attn.{s}"
            mat, norm = key + "_proj.weight", key + "_norm.weight"
            points = opt["keep"]
            if not torch.equal(w[:len(points)].view(torch.int16), base[mat][points].view(torch.int16)):
                raise ValueError("A retained coefficient differs from the dense 25-row source")
            if not torch.equal(g[points].view(torch.int16), base[norm][points].view(torch.int16)):
                raise ValueError("A retained gain differs from the dense 25-row source")
            tensors[mat], tensors[norm], supports[i] = w, g, opt
        cfg[name] = supports
    expected = plan["dense_static"]["parameters"] - winner["parameters_removed"]
    if sum(x.numel() for x in tensors.values()) != expected or tensors["lm_head.weight"] is not base["lm_head.weight"]:
        raise ValueError("Physical reduction changed the 25-row output head or count")
    staging = OUT.with_name(OUT.name + ".partial")
    staging.mkdir()
    for name in plan["dense_static"]["sidecars"]:
        if name not in ("config.json", "model.safetensors.index.json"):
            copyfile(origin / name, staging / name)
    write_json(staging / "config.json", cfg)
    save_file(tensors, staging / "model.safetensors", metadata={"format": "pt"})
    with safe_open(staging / "model.safetensors", framework="pt", device="cpu") as stream:
        for k, values in tensors.items():
            if not torch.equal(stream.get_tensor(k).view(torch.int16), values.view(torch.int16)):
                raise ValueError(f"Cold safetensors readback differs at {k}")
    h = sha(staging / "model.safetensors")
    r = {"checkpoint": str(OUT), "protocol_sha256": sha(LOCK), "physical_parameters": expected,
         "parameters_removed": winner["parameters_removed"], "model_sha256": h, "layers": sorted(chosen),
         "whole_static_lm_head_bit_exact": True, "tokenizer_sha256": sha(staging / "tokenizer.json")}
    write_json(staging / "mapping.json", r | {"checkpoint": "."})
    staging.rename(OUT)
    write_json(REPORT / "physical_audit.json", r | {"package_bytes": sum(p.stat().st_size for p in OUT.iterdir())})
    print("frozen physical math sensitive compact", expected, h, flush=True)


def load_selected(device):
    x = READ(REPORT / "physical_audit.json")
    verify(LOCK, x["protocol_sha256"])
    verify(OUT / "model.safetensors", x["model_sha256"])
    verify(OUT / "tokenizer.json", x["tokenizer_sha256"])
    net = load_variable(OUT, device)
    if sum(p.numel() for p in net.parameters()) != x["physical_parameters"]:
        raise ValueError("Cold math held path expanded the physical candidate")
    return net, Tokenizer.from_file(str(OUT / "tokenizer.json")), x


@torch.inference_mode()
def evaluate(plan, device, stage):
    net, tok, a = load_selected(device)
    base, study = held.freeze()
    qk, archive = overlay.public.freeze()[1:]
    if stage in GROUPS:
        sets = {stage: (READ(held.ROWS)[stage], study["shapes"][stage], "math_canonical")}
    else:
        sets = {g: (z[0], z[1], z[2]) for g, z in overlay.public.cases(qk, archive, stage).items()}
    by = {}
    for g, (rows, shape, scorer) in sets.items():
        layout = base | {"shape": {scorer: shape}}
        by[g] = []
        for begin in range(0, len(rows), base["batch"]):
            block = rows[begin:begin + base["batch"]]
            if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in block):
                raise ValueError("Input tokenization changed in final shape")
            score = held.public.public_math.evaluation.native.packet(net, tok, block, layout, scorer)
            by[g].extend(score)
            print(stage, g, begin, len(score), sum(q["strict"] for q in score), flush=True)
    raw = WORK / f"{stage}.json"
    held.SAVE(raw, by)
    write_json(REPORT / f"{stage}.json", {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
               "model_sha256": a["model_sha256"], "strict_counts": {g: sum(r["strict"] for r in d) for g, d in by.items()}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "capture", "select", *GROUPS, "code", "signature"))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        lease = overlay.author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.device}.lease"
        with lease.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "capture":
                capture(plan, device)
            elif args.stage == "select":
                select(plan, device)
            else:
                evaluate(plan, device, args.stage)

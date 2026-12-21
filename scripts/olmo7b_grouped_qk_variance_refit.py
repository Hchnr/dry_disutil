"""Refit the existing paired Q/K RMS carriers without increasing physical width."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import olmo2_ffn_tail_fidelity_support as corpus
import olmo7b_value_head_response as old


REPORT = old.REPORT.with_name("grouped_qk_variance_refit")
WORK = old.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_grouped_qk_variance_refit"
TEACHER = old.original.source.TEACHER
FIT_SOURCE = corpus.REPORT / "protocol.json"
SIDES = ("q", "k")
DEPTHS = range(32)
FIT_BOUNDS, CHECK_BOUNDS = old.FIT_GATES, old.CHECK_GATES
DOSES = (6, 12)
MIN_PAGE_GAIN = .02
MIN_C4_GAIN = .00008
COEF_LIMIT = .15
RIDGE = .025
read, digest, save = old.read, old.digest, old.save


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    previous = read(FIT_SOURCE)
    previous_7b = (old.REPORT / "protocol.json", old.REPORT.with_name("value_head_response_single31") / "protocol.json")
    old_fit, old_check = (read(p) for p in previous_7b)
    seen = {k: {r[k] for r in [*old_fit["windows"]["fit"], *old_fit["windows"]["check"], *old_check["training_windows"],
                            *previous["core_fit"], *previous["extra_c4_fit"], *previous["independent_train"]] if k in r}
            for k in ("id", "source_sha256", "host")}
    official = old.original.source.read(old.original.LOCK)
    seen["host"].update(r["host"] for part in ("fresh_c4", "previous_c4") for r in official[part]["records"] if "host" in r)
    seen["host"].update(r["canonical_hostname"] for r in read(Path("data/query_c4_host_holdout/provenance.json")))
    fit = [r for r in previous["core_fit"] + previous["extra_c4_fit"]
           if r.get("host") not in {q.get("host") for part in ("fresh_c4", "previous_c4")
                                   for q in official[part]["records"] if "host" in q}]
    unused = []
    for f in corpus.BANK:
        obj = read(f)
        unused.extend(obj.get("archive_windows", []))
        unused.extend(r for group in obj.get("windows", {}).values() for r in group)
    check = []
    for domain in old.DOMAINS:
        available = sorted((r for r in unused if r["domain"] == domain and len(r["ids"]) >= 65),
                           key=lambda r: hashlib.sha256(f"olmo7b-qkv-pages/{r['id']}/{len(r['ids'])}".encode()).digest())
        chosen = []
        for row in available:
            if any(row.get(k) in v for k, v in seen.items()):
                continue
            chosen.append(row)
            for k in seen:
                if k in row:
                    seen[k].add(row[k])
            if len(chosen) == 10:
                break
        if len(chosen) != 10:
            raise ValueError(f"Need ten new independent official TRAIN pages, got {len(chosen)} {domain}")
        check.extend(chosen)
    parent = read(old.original.RECEIPT)["model"]
    if parent["parameters"] != old.SOURCE_PARAMS or digest(TEACHER / "tokenizer.json") != digest(old.PARENT / "tokenizer.json"):
        raise ValueError("Expected the certified 7B student and matching tokenizer teacher")
    cfg = read(old.PARENT / "config.json")
    if any(x["rank"] != 9 or not x["diagonal"] for role in ("compact_query", "compact_key") for x in cfg[role]):
        raise ValueError("Expected all preset 8+one denominator carriers")
    pins = (Path(__file__), Path(old.__file__), FIT_SOURCE, *previous_7b, *corpus.BANK, old.original.RECEIPT,
            old.original.LOCK, old.original.REPORT / "extended/decision.json", TEACHER / "model.safetensors.index.json")
    plan = {"sources_sha256": {str(p): digest(p) for p in pins}, "parent_files": parent["sha256"],
            "teacher_files": official["teacher_files"], "fit": fit, "check": check, "parameters": old.SOURCE_PARAMS,
            "fit_bounds": list(FIT_BOUNDS), "check_bounds": list(CHECK_BOUNDS), "minimum_c4_mean_gain": MIN_C4_GAIN,
            "depth_doses": list(DOSES), "minimum_each_domain_qk_page_gain": MIN_PAGE_GAIN,
            "coefficient_max_variance_change": COEF_LIMIT, "ridge_relative": RIDGE,
            "role": "Calibrate both compact Q/K variance carriers together by depth. Range-limited variance "
                    "coefficients multiply only eight existing sketch rows and the existing diagonal row. No active "
                    "projection, gain, width or original tokenizer changes. Score actual omitted dense BF16 residual "
                    "energy on fixed authentic student inputs. Rank by two-domain leave-one-page-out p90 joint "
                    "relative variance errors (64 scored positions per page maximum). Require minimum gains in both "
                    "domains. Native FIT compares the 6/12 leading eligible group prefixes with parent, requires all "
                    "same 7B training metrics and positive C4 mean gain, then ranks by C4 mean, PG19 page risk and KL. "
                    "One arm may enter new independent TRAIN and the unchanged original quality gates. If FIT rejects "
                    "both, export the lowest-risk fixed arm for physical evidence with both later panels sealed."}
    path = REPORT / "protocol.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The frozen variance fit protocol changed")
    if not path.exists():
        save(path, plan)
    return plan


def capture(model, windows):
    probes, baseline = {i: [] for i in DEPTHS}, {}

    def gather(_, args, i):
        x = args[0][0]
        positions = torch.linspace(x.shape[0] // 2, x.shape[0]-1, min(64, x.shape[0] - x.shape[0] // 2),
                                   dtype=torch.float64, device=x.device).round().long()
        probes[i].append(x.index_select(0, positions).cpu())

    with ExitStack() as scope:
        for i in DEPTHS:
            hook = model.model.layers[i].self_attn.q_proj.register_forward_pre_hook(lambda module, args, v=i: gather(module, args, v))
            scope.callback(hook.remove)
        for active in windows:
            scores, targets = old.language(model, active)
            baseline[active["id"]] = scores, scores.exp(), scores.gather(-1, targets)
    return probes, baseline


def learn(model, states, windows, device):
    inventory = read(TEACHER / "model.safetensors.index.json")["weight_map"]
    ranks, weights = {}, {}
    cfg = read(old.PARENT / "config.json")
    with ExitStack() as store:
        shards = {name: store.enter_context(safe_open(TEACHER / name, framework="pt", device="cpu"))
                  for name in set(inventory.values())}
        for i in DEPTHS:
            per_side, changes = {}, {}
            x = torch.cat(states[i]).to(device)
            sizes = [len(y) for y in states[i]]
            domains = [r["domain"] for r in windows]
            for role, side in zip(("compact_query", "compact_key"), SIDES, strict=True):
                name = f"model.layers.{i}.self_attn.{side}_proj.weight"
                original = shards[inventory[name]].get_tensor(name).to(device=device, dtype=x.dtype)
                proj = getattr(model.model.layers[i].self_attn, side + "_proj")
                cfg_side = cfg[role][i]
                keep = torch.tensor(cfg_side["keep"], device=device)
                drop = torch.ones(original.shape[0], dtype=torch.bool, device=device)
                drop[keep] = False
                ref = F.linear(x, original).float().square()
                target = ref[:, drop].sum(-1)
                variance = ref.sum(-1).clamp_min(1e-10)
                components = F.linear(x, proj.weight[:-1])[:, -8:].float().square()
                diag = x.float().square() @ proj.weight[-1].float().square()
                powers = torch.cat((components, diag[:, None]), dim=-1).double()
                denom = variance.double()
                design = (powers / denom[:, None]).split(sizes)
                remaining = ((target - powers.sum(1)) / denom).split(sizes)
                cross = torch.stack([a.T @ a / len(a) for a in design])
                shift = torch.stack([a.T @ y / len(a) for a, y in zip(design, remaining, strict=True)])
                doc = torch.tensor([1 / domains.count(d) for d in domains], dtype=torch.float64, device=device)
                cov, b = (cross*doc[:, None, None]).sum(0), (shift*doc[:, None]).sum(0)

                def fit_one(k, d):
                    k = k.clone()
                    k.diagonal().add_(RIDGE * k.diagonal().mean().clamp_min(1e-18))
                    return (1 + torch.linalg.solve(k, d)).clamp(1 - COEF_LIMIT, 1 + COEF_LIMIT)

                fitted = fit_one(cov, b)
                pages = []
                for j, (features, delta) in enumerate(zip(design, remaining, strict=True)):
                    omitted = fit_one(cov-cross[j]*doc[j], b-shift[j]*doc[j])
                    before = float(delta.square().mean().sqrt())
                    after = float(((features @ (omitted-1))-delta).square().mean().sqrt())
                    pages.append({"before": before, "after": after})
                tail = (proj.weight[-9:].float() * fitted.float().sqrt()[:, None]).bfloat16()
                changes[side] = torch.cat((proj.weight[:-9], tail)).contiguous()
                per_side[side] = {"name": name, "coefficients": fitted.tolist(), "pages": pages}
            joint = {}
            for domain in old.DOMAINS:
                indexes = [j for j, d in enumerate(domains) if d == domain]
                p = [float(np.quantile([np.hypot(*[per_side[s]["pages"][j][metric] for s in SIDES]) for j in indexes],.9))
                     for metric in ("before", "after")]
                joint[domain] = {"p90_parent_error": p[0], "p90_calibrated_error": p[1],
                                 "relative_gain": 1-p[1]/max(p[0],1e-15)}
            ranks[i] = {"sides": per_side, "domains": joint, "min_gain": min(j["relative_gain"] for j in joint.values())}
            weights[i] = changes
    return ranks, weights


@contextmanager
def install(model, rows, selection):
    with ExitStack() as scope:
        for i in selection:
            for s in SIDES:
                proj = getattr(model.model.layers[i].self_attn, f"{s}_proj")
                scope.enter_context(patch.object(proj, "weight", torch.nn.Parameter(rows[i][s], requires_grad=False)))
        yield


@torch.inference_mode()
def fit(plan, device):
    net = old.load_paired_parent_vocab(old.PARENT, device)
    with old.olmo_layer_rope(net):
        samples, base = capture(net, plan["fit"])
        print("Collected native fit pages", len(plan["fit"]), flush=True)
        ranks, weights = learn(net, samples, plan["fit"], device)
        safe = sorted((i for i in ranks if ranks[i]["min_gain"] >= MIN_PAGE_GAIN),
                      key=lambda i: (-ranks[i]["min_gain"], i))
        cut = {str(n): safe[:n] for n in DOSES if len(safe) >= n}
        if not cut and safe:
            cut[str(len(safe))] = safe
        scores, proposed = {}, {}
        for name, ids in cut.items():
            with install(net, weights, ids):
                line = old.measure(net, plan["fit"], base, {}, {}, {})
            out = old.summaries({name: line}, plan["fit_bounds"])[name]
            scores[name] = out | {"page_advantage": out["domains"]["c4_train"]["mean_nll"] <= -MIN_C4_GAIN}
            proposed[name] = {ranks[i]["sides"][s]["name"]: weights[i][s].cpu() for i in ids for s in SIDES}
            print("Native variance FIT", name, scores[name]["passed"], scores[name]["page_advantage"], out["domains"], flush=True)
    def priority(name):
        value = scores[name]
        return value["domains"]["c4_train"]["mean_nll"], *old.priority(value)

    candidates = [name for name, x in scores.items() if x["passed"] and x["page_advantage"]]
    winner = min(candidates, key=priority, default=None)
    research = winner or min(scores, key=priority, default=None)
    record = {"protocol_sha256": digest(REPORT / "protocol.json"), "page_replays": ranks, "depth_groups": cut,
              "native": scores, "winner": winner, "written_shape_group": research}
    save(REPORT / "fit_selection.json", record)
    return winner, proposed.get(research, {})


def export(plan, updates):
    partial = OUT.with_name(OUT.name + ".partial")
    partial.mkdir()
    source = old.PARENT / "model.safetensors"
    if digest(source) != plan["parent_files"][source.name]:
        raise ValueError("Changed original parent checkpoint")
    before = load_file(source)
    after = before | updates
    dest = partial / source.name
    save_file(after, dest)
    for path in old.PARENT.iterdir():
        if path.is_file() and path.name != source.name:
            (partial / path.name).hardlink_to(path)
    relative = {}
    with safe_open(dest, framework="pt", device="cpu") as stored:
        for key,value in after.items():
            live = stored.get_tensor(key)
            if live.shape != before[key].shape or not torch.equal(live.view(torch.int16), value.view(torch.int16)):
                raise ValueError("Unexpected BF16 runtime shape/storage change")
            if key in updates:
                if not torch.equal(live[:-9].view(torch.int16), before[key][:-9].view(torch.int16)):
                    raise ValueError("A live Q/K projection row changed")
                relative[key] = float((live[-9:].float()-before[key][-9:].float()).norm() / before[key][-9:].float().norm())
    hashes = {p.name: digest(p) for p in partial.iterdir() if p.is_file()}
    partial.rename(OUT)
    result = {"candidate": str(OUT), "parameters": plan["parameters"], "body_parameters": sum(w.numel() for w in after.values()),
              "unchanged_body_tensors": len(after)-len(updates), "changed_denominator_only": relative, "files": hashes,
              "unchanged_package_bytes": (OUT / source.name).stat().st_size == source.stat().st_size,
              "fit_sha256": digest(REPORT / "fit_selection.json")}
    save(REPORT / "physical_audit.json", result)
    print("Actual equal-budget variance checkpoint", plan["parameters"], len(relative), flush=True)
    return result


@torch.inference_mode()
def check(plan, device, audit):
    parent = old.load_paired_parent_vocab(old.PARENT, device)
    with old.olmo_layer_rope(parent):
        gold, _ = old.baseline(parent, plan["check"], False)
    del parent
    gc.collect()
    torch.cuda.empty_cache()
    net = old.load_paired_parent_vocab(OUT, device)
    if sum(p.numel() for p in net.parameters()) != plan["parameters"]:
        raise ValueError("Wrong cold physical parameter budget")
    with old.olmo_layer_rope(net):
        rows = old.measure(net, plan["check"], gold, {}, {}, {})
    scores = old.summaries({"cold": rows}, plan["check_bounds"])["cold"]
    scores["original_bound_pass"] = scores["passed"]
    scores["page_advantage"] = scores["domains"]["c4_train"]["mean_nll"] <= -MIN_C4_GAIN
    scores["passed"] &= scores["page_advantage"]
    scores["model_sha256"] = audit["files"]["model.safetensors"]
    save(REPORT / "archive_check.json", scores)
    print("Cold independent variance check", scores["passed"], scores["page_advantage"], scores["domains"], flush=True)
    return scores["passed"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=4)
    args = cli.parse_args()
    plan = freeze()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    lease_path = old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REPORT / "outcome.json").exists():
            return
        selected, weights = fit(plan, device)
        gc.collect()
        torch.cuda.empty_cache()
        audit = export(plan, weights) if weights else None
        independent = selected is not None and check(plan, device, audit)
        save(REPORT / "outcome.json", {"native_fit_pass": selected is not None, "archive_pass": independent,
             "physical_export": audit is not None, "original_gates_open": independent})


if __name__ == "__main__":
    main()

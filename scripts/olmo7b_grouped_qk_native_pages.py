"""Combine frozen Q/K carrier directions using paired native page loss."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open

import olmo7b_grouped_qk_variance_refit as refit


old = refit.old
REPORT = refit.REPORT.with_name("grouped_qk_native_pages")
WORK = refit.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_grouped_qk_native_pages"
POOL = 12
DOSES = (2, 4, 6)
read, digest, save = refit.read, refit.digest, refit.save


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    earlier = refit.REPORT / "protocol.json"
    selection = refit.REPORT / "fit_selection.json"
    outcome = refit.REPORT / "outcome.json"
    physical = refit.REPORT / "physical_audit.json"
    previous = read(earlier)
    status = read(outcome)
    if status["native_fit_pass"] or status["archive_pass"] or (refit.REPORT / "archive_check.json").exists():
        raise ValueError("The variance-fit candidate and its original checks must remain sealed")
    if read(selection)["protocol_sha256"] != digest(earlier) or read(physical)["fit_sha256"] != digest(selection):
        raise ValueError("The prior material variance directions changed")
    directions = read(selection)["page_replays"]
    pins = (Path(__file__), Path(refit.__file__), Path(old.__file__), earlier, selection, outcome, physical)
    record = {"source_sha256": {str(p): digest(p) for p in pins}, "fit": previous["fit"], "check": previous["check"],
              "parent_files": previous["parent_files"], "parameters": previous["parameters"],
              "fit_bounds": previous["fit_bounds"], "check_bounds": previous["check_bounds"],
              "min_c4_mean_gain": previous["minimum_c4_mean_gain"], "shortlist": POOL,
              "doses": list(DOSES), "variance_control_groups": read(selection)["depth_groups"]["6"],
              "frozen_directions": {depth: {side: row["sides"][side]["coefficients"]
                                             for side in refit.SIDES} for depth, row in directions.items()},
              "rule": "The existing positive/negative coefficient changes are frozen. Score each joined Q/K group "
                      "individually in full native BF16 on identical FIT pages. Retain the twelve best by the fixed "
                      "language objective. Greedily add each remaining candidate to the current selected combination "
                      "and execute actual native BF16 for every choice. Candidate budgets are 2, 4, and 6 groups. "
                      "Require the prior mean/worst/KL gates and minimum positive C4 gain. Among eligible candidates "
                      "prefer smallest worst-domain relative threshold fraction, then C4 one-trimmed NLL and worst "
                      "page, rather than maximizing improvement on an isolated page. Re-evaluate the equal-dose "
                      "additive singleton-based control and previously variance-ranked groups on FIT. Freeze one "
                      "actual native primary based only on FIT. Export it, or the closest failed realized candidate, "
                      "at identical 8+1 widths for evidence. Independent TRAIN and all original gates never select "
                      "directions, controls or dose."}
    path = REPORT / "protocol.json"
    if path.exists() and read(path) != record:
        raise ValueError("The frozen native pages protocol changed")
    if not path.exists():
        save(path, record)
    return record


def reconstructed(model, plan):
    packets = {}
    for key, side_scales in plan["frozen_directions"].items():
        i = int(key)
        attn = model.model.layers[i].self_attn
        new = {}
        for side, raw in side_scales.items():
            w = getattr(attn, side + "_proj").weight
            coeff = torch.tensor(raw, device=w.device, dtype=torch.float32)
            tail = (w[-9:].float()*coeff.sqrt()[:, None]).bfloat16()
            new[side] = torch.cat((w[:-9], tail)).contiguous()
        packets[i] = new
    return packets


def previous_parity(packets, plan):
    source = read(refit.REPORT / "physical_audit.json")
    with safe_open(Path(source["candidate"]) / "model.safetensors", framework="pt", device="cpu") as store:
        for group in plan["variance_control_groups"]:
            for side in refit.SIDES:
                path = f"model.layers.{group}.self_attn.{side}_proj.weight"
                if not torch.equal(store.get_tensor(path).view(torch.int16), packets[group][side].cpu().view(torch.int16)):
                    raise ValueError("The exact existing direction/scale replay changed the prior chosen control weight")


def native(model, baseline, plan, packets, ids):
    with refit.install(model, packets, ids):
        rows = old.measure(model, plan["fit"], baseline, {}, {}, {})
    return score_rows(rows, plan)


def score_rows(rows, plan):
    result = old.summaries({"role": rows}, plan["fit_bounds"])["role"]
    domain = result["domains"]
    web = sorted(r["nll_delta_nats"] for r in rows.values() if r["domain"] == "c4_train")
    fractions = [d[key] / limit for d in domain.values() for key, limit in
                 zip(("mean_nll", "worst_document_nll", "mean_kl"), plan["fit_bounds"], strict=True)]
    advantages = domain["c4_train"]["mean_nll"] <= -plan["min_c4_mean_gain"]
    fractions.append(1 + (domain["c4_train"]["mean_nll"] + plan["min_c4_mean_gain"]) / plan["fit_bounds"][0])
    return result | {"full_gate_pass": result["passed"] and advantages, "c4_positive_gain": advantages,
                     "constraint_fraction": max(fractions), "c4_single_trimmed_mean_nll": float(np.mean(web[1:-1]))}


def priority(row):
    return (not row["full_gate_pass"], row["constraint_fraction"], row["c4_single_trimmed_mean_nll"],
            row["domains"]["c4_train"]["worst_document_nll"], row["domains"]["pg19_train"]["worst_document_nll"])


@torch.inference_mode()
def singletons(plan, part, device):
    path = REPORT / f"fit_singletons_{part}.json"
    if path.exists():
        return
    net = old.load_paired_parent_vocab(old.PARENT, device)
    packets = reconstructed(net, plan)
    outputs = {}
    with old.olmo_layer_rope(net):
        baseline, _ = old.baseline(net, plan["fit"], False)
        for i in range(part, 32, 2):
            row = native(net, baseline, plan, packets, [i])
            outputs[str(i)] = row
            print("Singleton", i, row["full_gate_pass"], row["constraint_fraction"], row["domains"], flush=True)
    save(path, {"protocol_sha256": digest(REPORT / "protocol.json"), "rows": outputs})


def additive(single, selected, plan):
    raw = [single[i]["documents"] for i in selected]
    a = raw[0]
    records = {key: {"domain": row["domain"], "tokens": row["tokens"],
                     "nll_delta_nats": sum(d[key]["nll_delta_nats"] for d in raw), "kl_nats": sum(d[key]["kl_nats"] for d in raw)}
               for key, row in a.items()}
    return score_rows(records, plan)


@torch.inference_mode()
def choose(plan, device):
    path = REPORT / "fit_selection.json"
    if path.exists():
        record = read(path)
        net = old.load_paired_parent_vocab(old.PARENT, device)
        return record, extract(reconstructed(net, plan), record["written_groups"])
    source = [REPORT / f"fit_singletons_{p}.json" for p in (0, 1)]
    data = [read(p) for p in source]
    if any(x["protocol_sha256"] != digest(REPORT / "protocol.json") for x in data):
        raise ValueError("The per-page native screening protocol changed")
    single = {int(i): r for part in data for i, r in part["rows"].items()}
    if set(single) != set(range(32)):
        raise ValueError("Expected all frozen carrier group responses")
    pool = sorted(single, key=lambda i: (priority(single[i]), i))[:POOL]
    net = old.load_paired_parent_vocab(old.PARENT, device)
    packets = reconstructed(net, plan)
    previous_parity(packets, plan)
    exact, shortcuts, traces = [], [], []
    with old.olmo_layer_rope(net):
        base, _ = old.baseline(net, plan["fit"], False)
        for step in range(DOSES[-1]):
            real = {}
            for i in pool:
                if i not in exact:
                    real[i] = single[i] if not exact else native(net, base, plan, packets, [*exact, i])
            added = min(real, key=lambda i: (priority(real[i]), i))
            exact.append(added)
            approx = {i: additive(single, [*shortcuts, i], plan) for i in pool if i not in shortcuts}
            other = min(approx, key=lambda i: (priority(approx[i]), i))
            shortcuts.append(other)
            traces.append({"dose": step+1, "selected_group": added, "conditional_native": {str(k): row for k,row in real.items()},
                           "additive_group": other, "additive_winner_estimate": approx[other]})
            print("Cumulative native FIT", exact, real[added]["full_gate_pass"], real[added]["domains"], flush=True)
        scores = {str(n): traces[n-1]["conditional_native"][str(exact[n-1])] for n in DOSES}
        dose = min(DOSES, key=lambda n: (priority(scores[str(n)]), n))
        written = exact[:dose]
        control = shortcuts[:dose]
        variance = plan["variance_control_groups"][:dose]
        raw = {"additive": native(net, base, plan, packets, control) if control != written else scores[str(dose)],
               "variance": native(net, base, plan, packets, variance) if variance != written else scores[str(dose)]}
    record = {"protocol_sha256": digest(REPORT / "protocol.json"), "singleton_sha256": {str(p): digest(p) for p in source},
              "shortlist": pool, "fixed_search": traces, "native_fit_by_dose": scores, "written_groups": written,
              "winner": written if scores[str(dose)]["full_gate_pass"] else None, "written_dose": dose,
              "controls": {"additive": control, "variance": variance}, "predicted_additive": additive(single, control, plan),
              "actual_same_dose_controls": raw, "prior_export_bitwise_exact": True}
    save(path, record)
    print("Locked actual and controls", written, record["winner"], record["controls"], flush=True)
    return record, extract(packets, written)


def extract(packets, ids):
    return {f"model.layers.{i}.self_attn.{side}_proj.weight": packets[i][side].cpu() for i in ids for side in refit.SIDES}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "singletons", "finish"))
    cli.add_argument("--device", type=int, default=4)
    cli.add_argument("--part", choices=(0, 1), type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    lease = old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
    with lease.open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "singletons":
            singletons(plan, args.part, device)
            return
        if (REPORT / "outcome.json").exists():
            return
        result, updates = choose(plan, device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(refit, REPORT=REPORT, OUT=OUT):
            audit_path = REPORT / "physical_audit.json"
            audit = read(audit_path) if audit_path.exists() else refit.export(plan, updates)
            qualified = result["winner"] is not None and refit.check(plan, device, audit)
        save(REPORT / "outcome.json", {"native_fit_pass": result["winner"] is not None, "archive_pass": qualified,
             "original_gates_open": qualified, "physical_groups": result["written_groups"], "parameters": old.SOURCE_PARAMS})


if __name__ == "__main__":
    main()

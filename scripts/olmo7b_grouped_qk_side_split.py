"""Redistribute a fixed physical variance dose between Q and K within each group."""

import argparse
import fcntl
import gc
import math
from pathlib import Path
from unittest.mock import patch

import torch

import olmo7b_grouped_qk_damped_pages as last


prior, refit, old = last.prior, last.refit, last.old
REPORT = last.REPORT.with_name("grouped_qk_side_split")
WORK = last.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_grouped_qk_side_split"
BETAS = (-.15, 0., .15)
DOSE_RELATIVE_LIMIT = .0025
read, digest, save = last.read, last.digest, last.save


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    base_path = last.REPORT / "protocol.json"
    decision = last.REPORT / "outcome.json"
    prior_fit = prior.REPORT / "fit_selection.json"
    if read(decision)["independent_train_open"] or (last.REPORT / "archive_check.json").exists():
        raise ValueError("The new independent pages must remain untouched")
    plan = last.freeze()
    if plan["groups"] != read(prior_fit)["winner"] or len(plan["groups"]) != 2:
        raise ValueError("The paired original FIT selection changed")
    sources = (Path(__file__), Path(last.__file__), Path(prior.__file__), base_path, decision, prior_fit,
               last.REPORT / "fit_selection.json", last.REPORT / "fit_grid_0.json", last.REPORT / "fit_grid_1.json")
    state = plan | {"source_sha256": {str(p): digest(p) for p in sources}, "beta": list(BETAS),
                    "relative_realized_layer_dose_limit": DOSE_RELATIVE_LIMIT,
                    "objective": "For the two fixed groups, skew the relative alpha of the original Q and K variance "
                                 "rays by exp(beta) and exp(-beta). Fit a shared positive multiplier per layer only "
                                 "to match the original BF16 squared displacement of that layer. This changes the "
                                 "direction of the physical edit, rather than arbitrarily tapering both sides. Score "
                                 "nine 2-D beta pairs in native BF16 on exactly the old FIT pages. The unchanged "
                                 "0/0 split serves only as reference and is never eligible to proceed again. Require "
                                 "the old native means, worst-page and full-KL bounds, positive mean C4 improvement, "
                                 "and C4 mean after omitting the best page at most zero. Minimize two-domain upper "
                                 "FIT KL quantile among eligible genuinely new splits. Only the frozen winning "
                                 "physical candidate may open the untouched damped-run CHECK with unchanged gates."}
    path = REPORT / "protocol.json"
    if path.exists() and read(path) != state:
        raise ValueError("The frozen Q/K split protocol changed")
    if not path.exists():
        save(path, state)
    return state


def build_splits(model, plan):
    inventory, movement = {}, {}
    for i in plan["groups"]:
        attn = model.model.layers[i].self_attn
        previous = {s: getattr(attn, f"{s}_proj").weight for s in refit.SIDES}
        correction = {s: torch.tensor(plan["frozen_directions"][str(i)][s], device=previous[s].device,
                                      dtype=torch.float32) - 1 for s in refit.SIDES}
        base_tail = {s: w[-9:].float() for s,w in previous.items()}

        def write(alpha):
            result = {s: (base_tail[s] * (1 + a*correction[s]).sqrt()[:, None]).bfloat16()
                      for s, a in zip(refit.SIDES, alpha, strict=True)}
            power = sum(float((result[s].float()-base_tail[s]).double().square().sum()) for s in refit.SIDES)
            return result, power

        reference, power = write((1., 1.))
        inventory[i], movement[i] = {}, {}
        for beta in BETAS:
            if beta == 0.:
                revised, physical, multipliers = reference, power, (1., 1.)
            else:
                tilt = (math.exp(beta), math.exp(-beta))
                low, high = math.exp(-abs(beta)), math.exp(abs(beta))
                for _ in range(16):
                    middle = .5*(low+high)
                    _, amount = write(tuple(middle*a for a in tilt))
                    if amount < power:
                        low = middle
                    else:
                        high = middle
                bounds = []
                for scale in (low, high):
                    alpha = tuple(scale*a for a in tilt)
                    after, realized = write(alpha)
                    bounds.append((after, realized, alpha))
                revised, physical, multipliers = min(bounds, key=lambda x: abs(x[1]-power))
            inventory[i][beta] = {s: torch.cat((previous[s][:-9], revised[s])).contiguous() for s in refit.SIDES}
            change = int(sum((revised[s].view(torch.int16) != reference[s].view(torch.int16)).sum() for s in refit.SIDES))
            deviation = physical / power - 1
            if abs(deviation) > DOSE_RELATIVE_LIMIT or (beta != 0 and change == 0):
                raise ValueError(f"Layer {i} cannot realize split {beta} at the frozen dose")
            movement[i][str(beta)] = {"component_amplitudes_q_k": list(multipliers), "reference_dose": power,
                    "realized_dose": physical, "relative_budget_difference": deviation, "changed_bits_vs_reference": change}
    return inventory, movement


@torch.inference_mode()
def native_fit(plan, device):
    model = old.load_paired_parent_vocab(old.PARENT, device)
    inventory, dose = build_splits(model, plan)
    results = {}
    with old.olmo_layer_rope(model):
        baseline, _ = old.baseline(model, plan["fit"], False)
        for left in BETAS:
            for right in BETAS:
                pair = [left, right]
                chosen = {i: inventory[i][b] for i,b in zip(plan["groups"], pair, strict=True)}
                record = last.robust_page_score(prior.native(model, baseline, plan, chosen, plan["groups"]), plan)
                key = f"{left}/{right}"
                results[key] = {"betas": pair, "score": record}
                print("Q/K split actual FIT", key, record["fit_guard_pass"], record["domains"],
                      record["remaining_c4_mean_without_best_page"], record["bootstrap_95pct_page_mean_kl"], flush=True)
    control = results["0.0/0.0"]
    prior_full = read(last.REPORT / "fit_grid_0.json")["grid"]["1.0/1.0"]["score"]["documents"]
    if prior_full != control["score"]["documents"]:
        raise ValueError("The unchanged zero split must reproduce the existing FIT reference")
    options = [(k,r) for k,r in results.items() if k != "0.0/0.0"]
    selected = [(k,r) for k,r in options if r["score"]["fit_guard_pass"]]
    if selected:
        mode, best = min(selected, key=lambda x: last.rank(x[1]["score"], x[1]["betas"]))
    else:
        mode, best = min(options, key=lambda x: (prior.priority(x[1]["score"]), *last.rank(x[1]["score"], x[1]["betas"])))
    record = {"protocol_sha256": digest(REPORT / "protocol.json"), "matched_physical_doses": dose, "native_fit": results,
              "admitted": bool(selected), "written_arm": mode, "admitted_arm": mode if selected else None,
              "old_fit_pages_bitwise_reproduced": True}
    save(REPORT / "fit_selection.json", record)
    actual = {i: inventory[i][b] for i,b in zip(plan["groups"], best["betas"], strict=True)}
    print("Split primary", mode, bool(selected), flush=True)
    return record, prior.extract(actual, plan["groups"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=5)
    args = cli.parse_args()
    plan = freeze()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    lease = old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REPORT / "outcome.json").exists():
            return
        fit, candidate = native_fit(plan, dev)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(refit, REPORT=REPORT, OUT=OUT):
            receipt = refit.export(plan, candidate)
            admitted = fit["admitted"] and refit.check(plan, dev, receipt)
        save(REPORT / "outcome.json", {"native_fit_pass": fit["admitted"], "archive_pass": admitted,
             "original_gates_open": admitted, "parameters": old.SOURCE_PARAMS, "physically_written": fit["written_arm"]})


if __name__ == "__main__":
    main()

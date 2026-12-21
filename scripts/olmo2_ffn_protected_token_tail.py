"""Select a physically narrower final OLMo 2 FFN using positionwise logit guards."""

import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import olmo2_ffn_native_window_allocation as study
from drydistill.eval_data import sha256


ROOT = study.ROOT / "32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits"
SHORT = ROOT / "peak_width_rms_rebalance/training_windows.json"
LONG = tuple(ROOT / name / "protocol.json" for name in ("k_denominator_rank_pairs", "k_denominator_native_tiles",
                                                        "k_denominator_normalized_exact"))
REPORT = study.REPORT.with_name("olmo2_ffn_protected_token_tail")
WORK = study.WORK.with_name("ffn_protected_token_tail")
OUT = WORK / "ffn_protected_tail_384"
LAYER = 31
CUT = 384
POOL = 1536
TARGET = study.PARENT_PARAMS - CUT * 3 * study.HIDDEN
RARE_LOGP = math.log(0.01)
TOP = 32
POINT_CAP = 0.45
FLIP_CAP = 0.01
MARGIN = 0.20
LENGTHS = (127, 129, 191, 197, 223, 255, 256, 128, 129, 255)


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    earlier = study.REPORT / "protocol.json"
    previous = study.read(earlier)
    exclusion = {k: {r[k] for s in ("fit", "check") for r in previous[s] if k in r}
                 for k in ("id", "source_sha256", "host")}

    def choose(rows, domain, limit, salt, lengths=()):
        eligible = sorted((r for r in rows if r["domain"] == domain),
                          key=lambda r: hashlib.sha256(f"ffn-tail-384/{salt}/{r['id']}".encode()).digest())
        taken = []
        for row in eligible:
            if any(row.get(k) in seen for k, seen in exclusion.items()):
                continue
            sample = row if not lengths else row | {"ids": row["ids"][:lengths[len(taken)] + 1]}
            taken.append(sample)
            for key, used in exclusion.items():
                if key in row:
                    used.add(row[key])
            if len(taken) == limit:
                return taken
        raise ValueError(f"Need {limit} disjoint official TRAIN windows for {salt}/{domain}")

    data = study.read(SHORT)["windows"]
    extended = [row for path in LONG for row in study.read(path)["archive_windows"] if len(row["ids"]) > 1200]
    fit = [row for domain in study.DOMAINS for row in choose(data["fit"], domain, 10, "fit", LENGTHS)]
    fit.extend(choose(extended, "pg19_train", 1, "long_fit"))
    check = [row for domain in study.DOMAINS for row in choose(data["check"], domain, 10, "check", LENGTHS[::-1])]
    check.extend(choose(extended, "pg19_train", 2, "long_check"))
    assert all(set(Counter(r["domain"] for r in rows)) == set(study.DOMAINS) for rows in (fit, check))
    refs = (Path(__file__), Path(study.__file__), earlier, SHORT, *LONG, study.PARENT_GENERAL / "protocol.json")
    plan = {"code_and_input_sha256": {str(path): sha256(path) for path in refs}, "fit": fit, "check": check,
            "parent_files": previous["parent_files"], "gate_bounds": previous["gate_bounds"], "layer": LAYER,
            "number_of_channels_removed": CUT, "physical_parameters": TARGET, "rare_prediction_probability": .01,
            "confident_margin": MARGIN, "rare_top4_positive_nll_cap": POINT_CAP, "confident_top1_flip_cap": FLIP_CAP,
            "shortlist_channels": POOL, "top_vocab_size": TOP,
            "definition": "Use OLMo 2 qualified parents' full BF16 vocabulary at FIT token suffixes. Pull back the exact "
                          "target log probability, original top-1 to top-2 margin, and tail-vs-top32 log probability mass "
                          "row gradients analytically through both final RMS norms. Multiply by actual native SwiGLU "
                          "activations and down weights to get signed per-channel token responses. Balance a physically "
                          "fixed 384-channel deletion against all response coordinates, with extra weight for rare targets "
                          "and accumulating high response coordinates. Keep all surviving parent tensors bitwise as BF16.",
            "selection": "Compare fixed count native protected and energy-only masks on FIT. Original NLL and KL thresholds "
                         "plus rare baseline-probability <=1% worst-four mean positive NLL and confident >=.20 logit margin "
                         "top-1 flip rate apply in both domains at FIT and independent TRAIN. Select passing arm with smallest "
                         "worst-domain rare worst-four mean, then lower confident flip fraction, then original native priority. "
                         "Only one research candidate is written, with the protected arm frozen for evidence if neither passes. "
                         "Run independent TRAIN only for an admitted FIT and keep original gates sealed unless it passes."}
    study.stable_save(REPORT / "protocol.json", plan)
    return plan


def rms_pullback(cotangent, state, norm):
    x = state.float()[:, None, :]
    inv = (x.square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
    weighted = cotangent * norm.weight.float()
    return (weighted - x * (weighted * x).mean(-1, keepdim=True) * inv.square()) * inv


def protected_rows(logp, target, head):
    values, columns = logp.topk(TOP, dim=-1)
    p_top = values.exp()
    p_tail = logp.exp()
    p_tail.scatter_(1, columns, 0)
    ids = head[columns]
    weighted_top = (ids * p_top[:, :, None]).sum(1)
    weighted_tail = p_tail @ head
    parent_expectation = weighted_top + weighted_tail
    gold = head[target]
    gold_logp = logp.gather(1, target[:, None]).flatten()
    rare_weight = 1 + ((RARE_LOGP - gold_logp) / 4).clamp(min=0, max=1)
    head_margin = values[:, 0] - values[:, 1]
    return torch.stack(((gold - parent_expectation) * rare_weight[:, None],
                        (ids[:, 0] - ids[:, 1]) / (1 + head_margin[:, None]),
                        0.50 * (weighted_tail / p_tail.sum(1, keepdim=True).clamp_min(1e-20) -
                                weighted_top / p_top.sum(1, keepdim=True).clamp_min(1e-20))), dim=1)


def collect(model, rows):
    layer = model.model.layers[LAYER]
    head = model.lm_head.weight.float()
    down = layer.mlp.down_proj.weight.float()
    weighted_norms = (down * layer.post_feedforward_layernorm.weight.float()[:, None]).square().sum(0)
    hidden, references, responses, energy, docs = {}, {}, [], [], []

    def down_hook(_, args, out):
        hidden["activation"] = args[0][0, args[0].shape[1] // 2:]
        hidden["down"] = out[0, out.shape[1] // 2:]

    def final_hook(_, args):
        hidden["residual"] = args[0][0, args[0].shape[1] // 2:]

    with ExitStack() as scope:
        scope.callback(layer.mlp.down_proj.register_forward_hook(down_hook).remove)
        scope.callback(model.model.norm.register_forward_pre_hook(final_hook).remove)
        for row in rows:
            native, gold = study.logits(model, row)
            logp, targets = native[0], gold.flatten()
            guard = protected_rows(logp, targets, head)
            guard = rms_pullback(guard, hidden["residual"], model.model.norm)
            guard = rms_pullback(guard, hidden["down"], layer.post_feedforward_layernorm)
            act = hidden["activation"].float()
            influence = (guard @ down) * act[:, None, :]
            power = (act.square() / hidden["down"].float().square().sum(-1, keepdim=True).clamp_min(1e-8)) * weighted_norms
            local_energy = power.mean(0) + .2 * power.amax(0)
            energy.append(local_energy / local_energy.median().clamp_min(1e-12))
            responses.append(influence.reshape(-1, down.shape[1]))
            docs.extend([len(responses) - 1] * (3 * len(targets)))
            references[row["id"]] = native
    return references, torch.cat(responses), torch.stack(energy).amax(0), docs


def choose_mask(response, energies, doc_ids):
    device = response.device
    maximum = response.abs().amax(0)
    initial = maximum / maximum.median().clamp_min(1e-12) + .2 * energies / energies.median().clamp_min(1e-12)
    pool = initial.argsort(stable=True)[:POOL]
    columns = response[:, pool].T.contiguous()
    squares = columns.square()
    selected = torch.zeros(len(pool), device=device, dtype=torch.bool)
    accumulator = torch.zeros(response.shape[0], device=device, dtype=torch.float32)
    index = torch.tensor(doc_ids, device=device)
    fixed_weights = index.bincount()[index].float().reciprocal()
    fixed_weights /= fixed_weights.mean()
    penalty = initial[pool] / initial[pool].median().clamp_min(1e-12)
    dose = ((squares @ fixed_weights).median() * .08).clamp_min(1e-12)
    for _ in range(CUT):
        emphasis = 1 + 6 * (accumulator.abs() / accumulator.abs().amax().clamp_min(1e-9)).square()
        weights = emphasis * fixed_weights
        change = (squares @ weights) + 2 * (columns @ (weights * accumulator)) + dose * penalty
        next_column = change.masked_fill(selected, torch.inf).argmin()
        selected.scatter_(0, next_column.reshape(1), True)
        accumulator += columns.index_select(0, next_column.reshape(1))[0]
    picks = pool[selected]
    control = energies.argsort(stable=True)[:CUT]

    def info(indexes):
        net = response[:, indexes].sum(-1).view(-1, 3).abs()
        return {"guard_mean_abs": net.mean(0).tolist(), "guard_p99_abs": torch.quantile(net, .99, dim=0).tolist(),
                "guard_max_abs": net.amax(0).tolist()}

    return {"protected": picks.sort().values.tolist(), "energy": control.sort().values.tolist()}, {
            "protected": info(picks), "energy": info(control), "overlap": int(torch.isin(picks, control).sum())}


def evaluate(model, rows, references, bounds):
    documents = {}
    for row in rows:
        key, dom = row["id"], row["domain"]
        logits, targets = study.logits(model, row)
        old = references[key]
        token_change = (old - logits).gather(-1, targets).flatten()
        gold = old.gather(-1, targets).flatten()
        top, ids = old.topk(2, dim=-1)
        confident = (top[..., 0] - top[..., 1]).flatten() >= MARGIN
        flip = logits.argmax(-1).flatten() != ids[..., 0].flatten()
        rare = gold <= RARE_LOGP
        rare_delta = token_change[rare].clamp_min(0)
        worst = rare_delta.topk(min(4, rare_delta.numel())).values.double().tolist()
        kl = (old.exp() * (old - logits)).sum(-1, dtype=torch.float64).flatten()
        documents[key] = {"domain": dom, "tokens": targets.numel(), "nll": float(token_change.double().mean()),
                          "kl": float(kl.mean()), "rare_positions": int(rare.sum()), "rare_worst_positive": worst,
                          "confident_positions": int(confident.sum()), "confident_flip": int((confident & flip).sum()),
                          "worst_single_nll": float(token_change.max()), "worst_single_kl": float(kl.max())}
    result = study.summarize(documents, bounds)
    guards = {}
    for domain in study.DOMAINS:
        points = [value for value in documents.values() if value["domain"] == domain]
        rare = sorted((loss for row in points for loss in row["rare_worst_positive"]), reverse=True)[:4]
        denom = sum(row["confident_positions"] for row in points)
        count = sum(row["confident_flip"] for row in points)
        guards[domain] = {"rare_top4_mean": float(np.mean(rare)), "confident_top1_flip_rate": count / max(1, denom),
                          "eligible_confident_positions": denom, "confident_flips": count,
                          "rare_positions": sum(row["rare_positions"] for row in points)}
    admitted = result["passed"] and all(x["rare_top4_mean"] <= POINT_CAP and x["confident_top1_flip_rate"] <= FLIP_CAP
                                     for x in guards.values())
    return result | {"passed": admitted, "guards": guards, "documents": documents}


def priority(x):
    return (max(row["rare_top4_mean"] for row in x["guards"].values()),
            max(row["confident_top1_flip_rate"] for row in x["guards"].values()), *study.priority(x))


@torch.inference_mode()
def fit(plan, device):
    path = REPORT / "fit_selection.json"
    if path.exists():
        return study.read(path)
    model = study.native.load_checkpoint(study.PARENT, str(device))
    rows = plan["fit"]
    base, response, energy, doc_ids = collect(model, rows)
    print("Archived native FIT response", len(rows), list(response.shape), flush=True)
    masks, approximate = choose_mask(response, energy, doc_ids)
    scores = {}
    for name, removed in masks.items():
        with study.narrowed(model, {LAYER: removed}):
            scores[name] = evaluate(model, rows, base, plan["gate_bounds"])
        print("Native protected-mask FIT", name, scores[name]["passed"], scores[name]["domains"], scores[name]["guards"],
              flush=True)
    eligible = [name for name, value in scores.items() if value["passed"]]
    winner = min(eligible, key=lambda name: (priority(scores[name]), name != "protected"), default=None)
    selected = winner or "protected"
    complete = {str(i): masks[selected] if i == LAYER else [] for i in range(32)}
    result = {"winner": winner, "written_arm": selected, "masks": complete, "candidate_masks": masks,
              "linear_position_responses": approximate, "native": scores, "protocol_sha256": sha256(REPORT / "protocol.json")}
    study.stable_save(path, result)
    return result


@torch.inference_mode()
def archive(plan, audit, device):
    path = REPORT / "archive_check.json"
    if path.exists():
        return study.read(path)
    model = study.native.load_checkpoint(study.PARENT, str(device))
    baseline, _ = study.capture(model, plan["check"], ())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = study.load_variable(OUT, str(device))
    if sum(p.numel() for p in model.parameters()) != TARGET or audit["parameters"] != TARGET:
        raise ValueError("The cold model must instantiate the frozen physical width")
    scores = evaluate(model, plan["check"], baseline, plan["gate_bounds"])
    scores["physical_sha256"] = sha256(REPORT / "physical_audit.json")
    study.stable_save(path, scores)
    print("Cold independent native protected-mask gate", scores["passed"], scores["domains"], scores["guards"], flush=True)
    return scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", nargs="?", choices=("freeze", "run"), default="run")
    cli.add_argument("--device", type=int, default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    with study.lease(device):
        selected = fit(plan, device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(study, REPORT=REPORT, OUT=OUT, TARGET=TARGET, CHANNELS=CUT):
            receipt = study.export(plan, selected)
        passed = selected["winner"] is not None
        admitted = passed and archive(plan, receipt, device)["passed"]
        study.stable_save(REPORT / "outcome.json", {"fit_pass": passed, "archive_pass": admitted,
                    "status": "eligible for original gates" if admitted else "independent TRAIN rejected" if passed else "FIT rejected"})


if __name__ == "__main__":
    main()

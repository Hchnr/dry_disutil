"""Separate native nonlinear ranking from corpus coverage under a fixed FFN cut."""

import argparse
from collections import Counter
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import olmo2_ffn_protected_token_tail as guard
from drydistill.eval_data import sha256


study = guard.study
REPORT = guard.REPORT.with_name("olmo2_ffn_tail_fidelity_support")
WORK = guard.WORK.with_name("ffn_tail_fidelity_support")
OUT = WORK / "ffn_tail_fidelity_support_384"
BANK = (*tuple(guard.ROOT / name / "training_windows.json" for name in
                 ("distributed_ffn_native_packets", "last_ffn_author_robust", "peak_width_rms_rebalance")),
        *tuple(guard.ROOT / name / "protocol.json" for name in
               ("k_denominator_rank_pairs", "k_denominator_rank_bound", "k_denominator_native_tiles",
                "k_denominator_normalized_exact", "k_denominator_block45")))
FAMILY = {"balanced": (1., 1., 1., 6.), "target": (2., 1., 1., 6.), "margin": (1., 2., 1., 6.),
          "tail": (1., 1., 2., 6.), "hard_doc": (1.6, 1.4, 1.4, 12.)}
PRIMARY = "broad_native"


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    prior = (guard.REPORT / "protocol.json", study.REPORT / "protocol.json")
    seen = {k: set() for k in ("id", "source_sha256", "host")}

    def record(row):
        for k, ids in seen.items():
            if k in row:
                ids.add(row[k])

    for path in prior:
        p = study.read(path)
        for row in p["fit"] + p["check"]:
            record(row)
    sources = []
    for path in BANK:
        data = study.read(path)
        sources.extend(data.get("archive_windows", []))
        sources.extend(x for rows in data.get("windows", {}).values() for x in rows)

    def pool(domain, count, low, high, name):
        def key(r):
            return hashlib.sha256(f"olmo2-tail-factorial-v1/{name}/{r['id']}/{len(r['ids'])}".encode()).digest()

        eligible = sorted((r for r in sources if r["domain"] == domain and low <= len(r["ids"]) - 1 <= high), key=key)
        output = []
        for row in eligible:
            if any(row.get(k) in already for k, already in seen.items()):
                continue
            if domain == "c4_train" and not row["id"].startswith("official-c4-en-train-00000/"):
                raise ValueError("Expected only official C4 TRAIN text sources")
            output.append(row)
            record(row)
            if len(output) == count:
                return output
        raise ValueError(f"No disjoint {domain} inventory for {name}: {len(output)} of {count}")

    pg, c4 = study.DOMAINS
    # Set aside long, rare texts and longer independent C4 sources before sampling the short pools.
    fit_pg = pool(pg, 1, 1200, 1600, "fit_long_pg") + pool(pg, 10, 127, 512, "fit_pg")
    dev_pg = pool(pg, 1, 1200, 1600, "separate_long_pg") + pool(pg, 14, 127, 512, "separate_pg")
    dev_long = pool(c4, 7, 127, 512, "separate_long_c4")
    core_long = pool(c4, 5, 127, 512, "core_long_c4")
    more_long = pool(c4, 4, 127, 512, "wide_long_c4")
    core = fit_pg + core_long + pool(c4, 7, 48, 126, "core_short_c4")
    added = more_long + pool(c4, 14, 48, 126, "wide_short_c4")
    independent = dev_pg + dev_long + pool(c4, 17, 48, 126, "separate_short_c4")
    old = study.read(prior[0])
    paths = (Path(__file__), Path(guard.__file__), Path(study.__file__), *prior, *BANK,
             guard.REPORT / "outcome.json", study.PARENT_GENERAL / "protocol.json")
    plan = {"source_sha256": {str(p): sha256(p) for p in paths}, "core_fit": core, "extra_c4_fit": added,
            "independent_train": independent, "parent_files": old["parent_files"], "bounds": old["gate_bounds"],
            "rare_top4_positive_nll_cap": guard.POINT_CAP, "confident_top1_flip_cap": guard.FLIP_CAP,
            "channels_removed": guard.CUT, "physical_parameters": guard.TARGET, "primary": PRIMARY,
            "proposal_guard_scales_and_tail_doses": {name: list(value) for name, value in FAMILY.items()},
            "design": "A 2x2 comparison of core vs core+18 C4 hosts and analytic-vs-native ranking. Both support groups "
                      "generate the same six proposal types, with both domains given equal total weight in analytic "
                      "search. Five native-response guard profiles and one energy-only control each remove 384 complete "
                      "channels. In each support group choose one by exact tangent and one by exact native response from "
                      "the identical proposal family. Native uses exact cached final-MLP entrance and full native "
                      "BF16 suffix logits, with a required bitwise unmodified parent replay. Freeze all four before "
                      "independent TRAIN. Write the predeclared broader+native arm; preserve all original gates.",
            "selection": "Rank first on gate compatibility, then worst-domain rare target top-four mean positive NLL, "
                         "confident top-1 flip fraction and worst-document native NLL. Analytic uses a linearized original "
                         "top-1/top-2 comparison and the same target NLL gates, with no analytic full-KL gate. "
                         "The independent test compares all four previously fixed arms as controls only, if the one "
                         "predeclared primary arm passed the frozen native FIT gates. Only the actual written primary "
                         "arm can open the unchanged original gates. No failed previous CHECK windows are used."}
    study.stable_save(REPORT / "protocol.json", plan)
    return plan


def guards_search(response, energies, doc_ids, rows, profile):
    d = response.device
    center = max(torch.finfo(torch.float32).tiny, float(energies.median()))
    scale = torch.tensor(profile[:3], device=d)
    adjusted = (response.view(-1, 3, response.shape[-1]) * scale[None, :, None]).view_as(response)
    maxima = adjusted.abs().amax(0)
    penalty = maxima / maxima.median().clamp_min(1e-12) + 0.2 * energies / center
    shortlist = penalty.argsort(stable=True)[:guard.POOL]
    candidates = adjusted[:, shortlist].T.contiguous()
    square = candidates.square()
    local = penalty[shortlist] / penalty[shortlist].median().clamp_min(1e-12)
    ids = torch.tensor(doc_ids, device=d)
    domain_counts = Counter(r["domain"] for r in rows)
    inv_domain_counts = torch.tensor([1 / domain_counts[row["domain"]] for row in rows], device=d)
    weights = inv_domain_counts[ids] / ids.bincount()[ids].float()
    weights = weights / weights.mean()
    dose = (square @ weights).median() * 0.08
    used = torch.zeros(len(shortlist), device=d, dtype=torch.bool)
    accumulated = torch.zeros(response.shape[0], device=d, dtype=torch.float32)
    for _ in range(guard.CUT):
        hot = accumulated.abs() / accumulated.abs().amax().clamp_min(1e-9)
        w = weights * (1 + profile[3] * hot.square())
        loss = (square @ w) + 2 * (candidates @ (w * accumulated)) + dose * local
        selected = loss.masked_fill(used, torch.inf).argmin().reshape(1)
        used.scatter_(0, selected, True)
        accumulated += candidates.index_select(0, selected)[0]
    return shortlist[used].sort().values.tolist()


def approx_scores(responses, refs, rows, mask, bounds):
    native_positions = [refs[row["id"]].shape[-2] for row in rows]
    effects = responses.reshape(-1, 3, responses.shape[-1])[:, :, mask].sum(-1).split(native_positions)
    output = {}
    for row, length, effect in zip(rows, native_positions, effects, strict=True):
        ref = refs[row["id"]][0]
        labels = torch.tensor(row["ids"][-length:], device=ref.device)
        target = ref.gather(1, labels[:, None]).flatten()
        rarity = 1 + ((guard.RARE_LOGP - target) / 4).clamp(0, 1)
        logits = ref.topk(2).values
        margin = logits[:, 0] - logits[:, 1]
        confidence = margin >= guard.MARGIN
        rare = target <= guard.RARE_LOGP
        delta = effect[:, 0] / rarity
        rare_change = delta[rare].clamp_min(0)
        output[row["id"]] = {"domain": row["domain"], "nll": float(delta.double().mean()), "kl": 0.,
                             "rare_worst_positive": rare_change.topk(min(4, rare_change.numel())).values.tolist(),
                             "confident_positions": int(confidence.sum()),
                             "confident_flip": int((confidence & (effect[:, 1] * (1 + margin) > margin)).sum())}
    result = study.summarize(output, bounds)
    guards = {}
    for domain in study.DOMAINS:
        points = [x for x in output.values() if x["domain"] == domain]
        worst = sorted((d for x in points for d in x["rare_worst_positive"]), reverse=True)[:4]
        flips = sum(x["confident_flip"] for x in points)
        count = sum(x["confident_positions"] for x in points)
        guards[domain] = {"rare_top4_mean": float(np.mean(worst)), "confident_top1_flip_rate": flips / max(count, 1)}
    passed = result["passed"] and all(x["rare_top4_mean"] <= guard.POINT_CAP and x["confident_top1_flip_rate"] <= guard.FLIP_CAP
                                     for x in guards.values())
    return result | {"passed": passed, "guards": guards, "estimated_full_kl": None}


def selection_priority(x):
    return (not x["passed"], max(g["rare_top4_mean"] for g in x["guards"].values()),
            max(g["confident_top1_flip_rate"] for g in x["guards"].values()),
            max(d["worst_nll"] for d in x["domains"].values()), max(d["mean_nll"] for d in x["domains"].values()))


def collect_boundary(model, rows, with_response):
    layer = model.model.layers[guard.LAYER]
    entrances = []

    def cache(_, args):
        entrances.append(args[0].detach())

    hook = layer.mlp.register_forward_pre_hook(cache)
    try:
        bundle = guard.collect(model, rows) if with_response else (study.capture(model, rows, ())[0],)
    finally:
        hook.remove()
    return bundle, dict(zip((r["id"] for r in rows), entrances, strict=True))


def replay(model, row, entrances):
    layer = model.model.layers[guard.LAYER]
    v = entrances[row["id"]]
    raw = v + layer.post_feedforward_layernorm(layer.mlp(v))
    final = model.model.norm(raw)
    begin = v.shape[1] // 2
    logits = model.lm_head(final[:, begin:]).float().log_softmax(-1)
    tokens = torch.tensor(row["ids"][begin + 1:], device=logits.device).view(1, -1, 1)
    return logits, tokens


def parity(model, rows, refs, entrances):
    if not all(torch.equal(replay(model, row, entrances)[0], refs[row["id"]]) for row in rows):
        raise ValueError("Final FFN cache did not exactly reconstruct every parent BF16 suffix logit row")
    return sum(refs[row["id"]].numel() for row in rows)


def measure(model, rows, refs, entrances, mask, bounds):
    with study.narrowed(model, {guard.LAYER: mask}), patch.object(
            study, "logits", lambda actual, row: replay(actual, row, entrances)):
        return guard.evaluate(model, rows, refs, bounds)


@torch.inference_mode()
def fit(plan, device):
    path = REPORT / "fit_selection.json"
    if path.exists():
        return study.read(path)
    model = study.native.load_checkpoint(study.PARENT, str(device))
    core, added = plan["core_fit"], plan["extra_c4_fit"]
    a, ax = collect_boundary(model, core, True)
    b, bx = collect_boundary(model, added, True)
    exact = parity(model, core + added, a[0] | b[0], ax | bx)
    print("Bitwise parent posterior boundary replay", exact, flush=True)
    combined = (a[0] | b[0], torch.cat((a[1], b[1])), torch.maximum(a[2], b[2]),
                a[3] + [i+len(core) for i in b[3]])
    cells, fits, masks = {}, {}, {}
    for name, rows, bundle, cache in (("core", core, a, ax), ("broad", core + added, combined, ax | bx)):
        refs, response, energy, docs = bundle
        proposals = {key: guards_search(response, energy, docs, rows, profile) for key, profile in FAMILY.items()}
        proposals["energy"] = energy.argsort(stable=True)[:guard.CUT].sort().values.tolist()
        approximated, native = {}, {}
        for label, mask in proposals.items():
            approximated[label] = approx_scores(response, refs, rows, mask, plan["bounds"])
            native[label] = measure(model, rows, refs, cache, mask, plan["bounds"])
            print("FIT native", name, label, native[label]["passed"], native[label]["domains"], native[label]["guards"], flush=True)
        for method, ranking in (("tangent", approximated), ("native", native)):
            winner = min(ranking, key=lambda k: (selection_priority(ranking[k]), k))
            cell = f"{name}_{method}"
            cells[cell] = {"proposal": winner, "mask": proposals[winner], "native_fit_passed": native[winner]["passed"]}
        masks[name] = proposals
        fits[name] = {"tangent": approximated, "native": native}
    chosen = cells[PRIMARY]
    record = {"sels": cells, "fits": fits, "proposal_masks": masks,
              "parent_exact_boundary_elements": exact, "physical_primary": PRIMARY,
              "masks": {str(i): chosen["mask"] if i == guard.LAYER else [] for i in range(32)},
              "protocol_sha256": sha256(REPORT / "protocol.json")}
    study.stable_save(path, record)
    print("Locked 2x2", {k: v["proposal"] for k, v in cells.items()}, flush=True)
    return record


@torch.inference_mode()
def confirm(plan, choice, audit, device):
    path = REPORT / "archive_check.json"
    if path.exists():
        return study.read(path)
    rows = plan["independent_train"]
    model = study.native.load_checkpoint(study.PARENT, str(device))
    (refs,), entrances = collect_boundary(model, rows, False)
    exact = parity(model, rows, refs, entrances)
    scores = {}
    found = {}
    for name, cell in choice["sels"].items():
        identity = tuple(cell["mask"])
        if identity not in found:
            found[identity] = measure(model, rows, refs, entrances, cell["mask"], plan["bounds"])
        scores[name] = found[identity]
        print("Fresh independent TRAIN diagnostic", name, scores[name]["passed"], scores[name]["domains"], scores[name]["guards"], flush=True)
    del model, entrances
    gc.collect()
    torch.cuda.empty_cache()
    packed = study.load_variable(OUT, str(device))
    if sum(p.numel() for p in packed.parameters()) != guard.TARGET or audit["parameters"] != guard.TARGET:
        raise ValueError("The admitted confirmation uses the actual frozen physical artifact")
    real = guard.evaluate(packed, rows, refs, plan["bounds"])
    if real != scores[PRIMARY]:
        raise ValueError("Same-shape native local replay and cold physical primary differed on independent TRAIN")
    record = {"cells": scores, "passed": real["passed"], "locked_admission_arm": PRIMARY, "actual_cold": real,
              "parent_boundary_equal_logprob_elements": exact, "cold_primary_matches_local": True,
              "fit_selection_sha256": sha256(REPORT / "fit_selection.json"), "physical_sha256": sha256(REPORT / "physical_audit.json")}
    study.stable_save(path, record)
    print("Frozen cold primary result", real["passed"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("freeze", "run"), default="run")
    parser.add_argument("--device", type=int, default=4)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    with study.lease(device):
        selection = fit(plan, device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(study, REPORT=REPORT, OUT=OUT, TARGET=guard.TARGET, CHANNELS=guard.CUT):
            physical = study.export(plan, selection)
        fit_pass = selection["sels"][PRIMARY]["native_fit_passed"]
        admit = fit_pass and confirm(plan, selection, physical, device)["passed"]
        state = "FIT rejected"
        if fit_pass:
            state = "eligible for original gates" if admit else "independent TRAIN rejected"
        study.stable_save(REPORT / "outcome.json", {"fit_pass": fit_pass, "archive_pass": admit, "status": state})


if __name__ == "__main__":
    main()

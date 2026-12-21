"""Distribute physical FFN cuts using exact whole-model native document responses."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import olmo32b_distributed_ffn_windows as data


trial, robust = data.trial, data.robust
base, shared, REPORT, OUT = data.base, data.shared, data.REPORT, data.OUT
ROLE = "rank128_distributed_ffn32_native"
DEPTHS = (3, 7, 15, 23, 31, 39, 47, 55)
PARTS = "gate_proj", "up_proj", "down_proj"
PACKET, GROUPS, SHORTLIST = 32, (4, 2), 2
FIT_MEAN, FIT_WORST, FIT_KL = 0.00025, 0.003, 0.00018
CHECK_MEAN, CHECK_WORST, CHECK_KL = 0.00020, 0.0025, 0.00015


def freeze(training, devices):
    sources = (Path(__file__), Path(data.__file__), Path(trial.__file__), Path(robust.__file__),
               REPORT / "training_windows.json", trial.PARENT / trial.MANIFEST,
               trial.PARENT / trial.first.INDEX, trial.rows.REPORT / "outcome.json", shared.REPORT / "protocol.json")
    rules = {"source_sha256": {str(p): shared.sha256(p) for p in sources}, "devices": list(map(str, devices)),
             "parent_parameters": trial.rows.TARGET, "candidate_depths_zero_based": list(DEPTHS),
             "fixed_channels_per_packet": PACKET, "candidate_group_sizes": list(GROUPS),
             "native_group_shortlist_per_size": SHORTLIST, "new_teacher_forwards": 0, "learned_parameters": 0,
             "logical_model_input_positions_per_partition": {s: sum(len(r["ids"])-1 for r in rs)
                                                             for s, rs in training.items()},
             "physical_mask": "On native parent FIT, use each token's scaled SwiGLU contribution relative to the "
                              "unpruned down output. For each layer use peak plus mean per document and the worst "
                              "document per domain. Median-balance the two domains and select 32 lowest channels "
                              "per layer. Entire normalized final layer and all retained FFN values are preserved.",
             "native_selection": "Measure every individual layer packet through the whole original native BF16 model. "
                                 "For each possible 2- or 4-layer combination, sum the singleton per-document NLL and "
                                 "KL vectors for an additive predictive screen. Rank estimated groups first by passing "
                                 "FIT, then PG mean plus one document SE, C4 counterpart, worst positive document, "
                                 "and KL. Replay the best two per size as jointly shortened native models. Choose the "
                                 "largest passing native group then the same statistical ranking. Seal one group "
                                 "before forwarding the disjoint CHECK books and C4 hosts.",
             "fit_bounds": {"mean_domain_nll": FIT_MEAN, "worst_document_nll": FIT_WORST, "mean_full_vocab_kl": FIT_KL},
             "check_bounds": {"mean_domain_nll": CHECK_MEAN, "worst_document_nll": CHECK_WORST,
                              "mean_full_vocab_kl": CHECK_KL},
             "release_gate": "Only a passed CHECK candidate opens original cold development, then original held and "
                             "utility through their existing gates."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != rules:
        raise ValueError("The original distributed-packet protocol changed")
    if not path.exists():
        shared.save(path, rules)
    return rules


def source_layer(model, depth):
    return model.model.layers[depth].mlp


def build_packet(model, depth, drop):
    layer = source_layer(model, depth)
    all_channels = torch.arange(layer.intermediate_size, device=drop.device)
    keep = all_channels[~torch.isin(all_channels, drop)]
    return {"gate_proj": layer.gate_proj.weight.detach()[keep].contiguous(),
            "up_proj": layer.up_proj.weight.detach()[keep].contiguous(),
            "down_proj": layer.down_proj.weight.detach()[:, keep].contiguous()}


@contextmanager
def install(model, packets, group):
    with ExitStack() as scope:
        for depth in group:
            mlp = source_layer(model, depth)
            live = {}
            for side, weight in packets[depth].items():
                layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=weight.dtype)
                layer.weight = nn.Parameter(weight, requires_grad=False)
                live[side] = layer.eval()
            scope.enter_context(patch.multiple(mlp, **live, intermediate_size=live["gate_proj"].out_features))
        yield


def ids_on_input(model, rows):
    device = model.get_input_embeddings().weight.device
    return [(row, torch.tensor([row["ids"]], dtype=torch.long, device=device)) for row in rows]


def logp(model, tokens):
    size = tokens.shape[-1] - 1
    logits = model(input_ids=tokens[:, :-1].contiguous(), use_cache=False).logits[:, size // 2:]
    return logits.float().log_softmax(-1), tokens[:, size // 2 + 1:].to(logits.device).unsqueeze(-1)


def observe_parent(model, samples, observe_activity):
    peaks = {depth: {} for depth in DEPTHS}
    values = {}
    current = {}
    norms = {depth: source_layer(model, depth).down_proj.weight.detach().float().square().sum(0)
             for depth in DEPTHS if observe_activity}

    def observe(depth, args, full):
        start = args[0].shape[1] // 2
        gated = args[0][0, start:].float()
        down = full[0, start:]
        relative = gated.square() * trial.archived.inverse_energy(down)[:, None]
        score = (relative.amax(0) + relative.mean(0)) * norms[depth]
        previous = peaks[depth].get(current["domain"])
        peaks[depth][current["domain"]] = score if previous is None else torch.maximum(previous, score)

    with ExitStack() as scope:
        if observe_activity:
            for depth in DEPTHS:
                module = source_layer(model, depth).down_proj
                hook = module.register_forward_hook(lambda _, args, output, d=depth: observe(d, args, output))
                scope.callback(hook.remove)
        for window, tokens in samples:
            current = window
            raw, target = logp(model, tokens)
            values[window["id"]] = (raw, raw.exp(), raw.gather(-1, target))
    return values, peaks


def choose_packets(model, peaks):
    masks, packets, details = {}, {}, {}
    for layer, domains in peaks.items():
        if set(domains) != set(robust.DOMAINS):
            raise ValueError("Each layer needs both frozen FIT domains")
        worst = torch.stack([value / value.median().clamp_min(1e-10) for value in domains.values()]).amax(0)
        drop = worst.argsort(stable=True)[:PACKET].sort().values
        masks[layer] = drop.tolist()
        packets[layer] = build_packet(model, layer, drop)
        details[layer] = {"protected_relative_energy_min": float(worst[drop].min()),
                          "protected_relative_energy_max": float(worst[drop].max()),
                          "source_intermediate_size": source_layer(model, layer).intermediate_size}
    return masks, packets, details


def measure(model, packets, group, samples, reference):
    output = {}
    with install(model, packets, group):
        for window, tokens in samples:
            name = window["id"]
            old, prop, gold = reference[name]
            new, target = logp(model, tokens)
            output[name] = {"domain": window["domain"], "tokens": target.numel(),
                            "nll_delta_nats": float((gold - new.gather(-1, target)).double().mean()),
                            "kl_nats": float((prop * (old - new)).sum(-1, dtype=torch.float64).mean())}
    return output


def results_by_group(scores, mean, worst, kl):
    return robust.summarize(scores, mean, worst, kl)


def priority(report):
    panels = report["domains"]
    return (not report["passed"], panels["pg19_train"]["nll_mean_plus_se_nats"],
            panels["c4_train"]["nll_mean_plus_se_nats"], max(v["worst_document_nll_delta_nats"] for v in panels.values()),
            sum(v["mean_kl_nats"] for v in panels.values()))


def group_name(depths):
    return "-".join(map(str, depths))


def shortlist(singleton):
    candidates = {}
    metrics = "nll_delta_nats", "kl_nats"
    for n in GROUPS:
        for group in combinations(DEPTHS, n):
            members = [singleton[d] for d in group]
            candidates[group] = {key: {"domain": row["domain"], "tokens": row["tokens"],
                                       **{field: sum(m[key][field] for m in members) for field in metrics}}
                                 for key, row in members[0].items()}
    risks = results_by_group(candidates, FIT_MEAN, FIT_WORST, FIT_KL)
    selected = [g for n in GROUPS for g in sorted((g for g in risks if len(g) == n),
                                                   key=lambda g: (priority(risks[g]), g))[:SHORTLIST]]
    return selected, {group_name(s): risks[s] for s in selected}


@torch.inference_mode()
def build(training, devices):
    print("Cold load accepted parent for distributed packets", flush=True)
    model = trial.rows.load_candidate(trial.PARENT, devices)
    with shared.olmo_layer_rope(model):
        fit = ids_on_input(model, training["fit"])
        reference, peaks = observe_parent(model, fit, True)
        masks, packets, local = choose_packets(model, peaks)
        singleton = {}
        for depth in DEPTHS:
            singleton[depth] = measure(model, packets, (depth,), fit, reference)
            print("Native singleton complete", depth, flush=True)
        singleton_summaries = results_by_group(singleton, FIT_MEAN, FIT_WORST, FIT_KL)
        groups, prediction = shortlist(singleton)
        joint = {}
        for group in groups:
            joint[group] = measure(model, packets, group, fit, reference)
            print("Native combined FIT complete", group, flush=True)
        native = results_by_group(joint, FIT_MEAN, FIT_WORST, FIT_KL)
        accepted = [g for g, report in native.items() if report["passed"]]
        winner = min(accepted, key=lambda g: (-len(g), priority(native[g]), g), default=None)
        frozen = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "depths": list(winner) if winner else None,
                  "packets": {str(d): v for d, v in masks.items()}, "local_geometry": {str(d): v for d, v in local.items()},
                  "singleton_native_fit": {str(d): v for d, v in singleton_summaries.items()},
                  "additive_predictions_on_shortlist": prediction,
                  "joint_native_fit": {group_name(g): value for g, value in native.items()}}
        path = REPORT / "fit_selection.json"
        if path.exists() and base.read(path) != frozen:
            raise ValueError("The first full native FIT selection no longer matches")
        if not path.exists():
            shared.save(path, frozen)
        print("Frozen native packet combination", winner, flush=True)
        if winner is None:
            shared.save(REPORT / "outcome.json", {"fit_selected": False, "archive_check_pass": False,
                                                  "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})
            return
        del reference, peaks
        check = ids_on_input(model, training["check"])
        baseline, _ = observe_parent(model, check, False)
        checked = measure(model, packets, winner, check, baseline)
        result = results_by_group({winner: checked}, CHECK_MEAN, CHECK_WORST, CHECK_KL)[winner]
    drop = {str(depth): masks[depth] for depth in winner}
    witness = {"predevelopment_archive_pass": result["passed"], "layers_and_drop": drop,
               "per_domain": result["domains"], "per_document": result["documents"],
               "whole_native_bf16_model_vs_parent": True, "fit_selection_sha256": shared.sha256(path)}
    shared.save(REPORT / "archive_check.json", witness)
    print("Disjoint combined native CHECK", result["passed"], result["domains"], flush=True)
    widths = [block.mlp.intermediate_size for block in model.model.layers]
    for depth in winner:
        widths[depth] -= PACKET
    changed = {f"model.layers.{depth}.mlp.{side}.weight": packets[depth][side].cpu().contiguous()
               for depth in winner for side in PARTS}
    del model, packets, baseline
    gc.collect()
    torch.cuda.empty_cache()
    saved = len(winner) * PACKET * 3 * 5120
    exporter = trial.prior.previous.exporter
    with patch.multiple(exporter, PARENT=trial.PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": trial.rows.TARGET - saved}, changed, widths)
    shared.save(REPORT / "construction.json", receipt | {"archive_check_sha256": shared.sha256(REPORT / "archive_check.json")})


def audit(receipt, check):
    candidate = OUT / ROLE
    old_manifest, new_manifest = (base.read(path / trial.MANIFEST) for path in (trial.PARENT, candidate))
    if old_manifest["files"].keys() != new_manifest["files"].keys() or (
            receipt["manifest_sha256"] != shared.sha256(candidate / trial.MANIFEST)):
        raise ValueError("Candidate manifest failed verification")
    changed = set(receipt["changed_tensors"])
    touched = set(receipt["rewritten_shards"]) | {"overlay.json", trial.first.INDEX}
    inherited = set(old_manifest["files"]) - touched
    if any(not (trial.PARENT / n).samefile(candidate / n) or old_manifest["files"][n] != new_manifest["files"][n]
           for n in inherited) or any(shared.sha256(candidate / n) != new_manifest["files"][n] for n in touched):
        raise ValueError("An unmodified shared asset changed")
    with ExitStack() as scope:
        old, new = (trial.verified_checkpoint(path, scope) for path in (trial.PARENT, candidate))
        if old.index != new.index or old.parameter_count() != trial.rows.TARGET or new.parameter_count() != trial.TARGET:
            raise ValueError("Unexpected physical counts")
        unrelated = {name for shard in receipt["rewritten_shards"] for name in old.shards[shard].keys()} - changed
        if any(not trial.exact(old.tensor(n), new.tensor(n)) for n in unrelated):
            raise ValueError("Unrelated shard tensor changed")
        for depth, removed in check["layers_and_drop"].items():
            stem = f"model.layers.{depth}.mlp."
            channels = torch.arange(old.tensor(stem + "gate_proj.weight").shape[0])
            kept = channels[~torch.isin(channels, torch.tensor(removed))]
            for side in PARTS:
                name = stem + side + ".weight"
                old_weight = old.tensor(name)
                expected = old_weight[:, kept] if side == "down_proj" else old_weight[kept]
                if not trial.exact(expected, new.tensor(name)):
                    raise ValueError(f"Retained original coordinate bits changed in {name}")
    shared.save(REPORT / "physical_audit.json", {"parameters": trial.TARGET, "removed_parameters": trial.SAVE,
                "raw_bf16_bytes_removed": trial.SAVE * 2, "immutable_files": len(inherited),
                "unrelated_bit_exact_shard_tensors": len(unrelated),
                "construction_sha256": shared.sha256(REPORT / "construction.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", n) for n in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lease = scope.enter_context(path.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        windows = data.freeze()["windows"]
        freeze(windows, devices)
        if not (REPORT / "construction.json").exists() and not (REPORT / "outcome.json").exists():
            build(windows, devices)
        if not (REPORT / "outcome.json").exists():
            check = base.read(REPORT / "archive_check.json")
            removed = sum(map(len, check["layers_and_drop"].values())) * 3 * 5120
            with patch.multiple(trial, REPORT=REPORT, OUT=OUT, ROLE=ROLE, SAVE=removed,
                                TARGET=trial.rows.TARGET - removed, audit=audit):
                trial.evaluate(devices)


if __name__ == "__main__":
    main()

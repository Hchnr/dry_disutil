"""Physically shorten dormant denominator-only K sketch directions under fixed energy bounds."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.query_compact import CompactProjection
import olmo32b_peak_gain_train_windows as data


gains, trial, base, shared = data.gains, data.trial, data.base, data.shared
PARENT, PARENT_REPORT = data.PARENT, gains.REPORT / gains.ROLE
REPORT = gains.REPORT.with_name("k_denominator_rank_bound")
OUT = gains.OUT.with_name(REPORT.name)
ROLE = "rank128_k_denominator_rank_bound"
MANIFEST = gains.MANIFEST
CAP_ABS, CAP_REL = 1e-7, 1e-4
ARCHIVE_DOC, ARCHIVE_MEAN, ARCHIVE_KL = 0.00025, 0.00002, 0.0000005
SCHEME = "bounded_key_denominator_rank"


class ArchiveRejected(Exception):
    """A frozen candidate failed its original local and end-to-end probability checks."""


def weight_name(depth):
    return f"model.layers.{depth}.self_attn.k_proj.weight"


def coordinates(plan, dropped):
    active = len(plan["keep"])
    excluded = set(dropped)
    return torch.tensor([*range(active), *(active + i for i in range(plan["rank"]) if i not in excluded)])


def partition():
    overlay = base.read(PARENT / "overlay.json")
    idx = base.read(PARENT / trial.first.INDEX)["weight_map"]
    plans = overlay["projections"]["k"]
    shards = defaultdict(list)
    for depth, plan in enumerate(plans):
        if plan is not None and plan["rank"]:
            if plan.get("diagonal"):
                raise ValueError("This cut applies only to denominator-only linear K sketch rows")
            shards[idx[weight_name(depth)]].append(depth)
    changed, detail = {}, {}
    for filename, layers in shards.items():
        with trial.rows.safe_open(PARENT / filename, framework="pt", device="cpu") as reader:
            for depth in layers:
                key = weight_name(depth)
                plan = plans[depth]
                source = reader.get_tensor(key)
                rank = plan["rank"]
                active = len(plan["keep"])
                if source.shape != (active + rank, 5120) or source.dtype != torch.bfloat16:
                    raise ValueError("Existing K numerator and denominator coordinates changed")
                sketch = source[active:]
                energy = sketch.double().square().sum(-1)
                priority = energy.argsort(stable=True)
                total = float(energy.sum())
                chosen = priority[energy[priority].cumsum(0) <= min(CAP_ABS, CAP_REL * total)].sort().values
                if not len(chosen):
                    continue
                drops = chosen.tolist()
                lost = float(energy[chosen].sum())
                detail[str(depth)] = {"drop_sketch_rows": drops, "old_rank": rank, "new_rank": rank - len(drops),
                                      "retained_active_rows": active, "discarded_squared_frobenius": lost,
                                      "prior_sketch_squared_frobenius": total,
                                      "removed_fraction": lost / total}
                changed[key] = source[coordinates(plan, drops)].contiguous()
    return overlay, changed, detail


def freeze(detail, devices):
    qualified = base.read(gains.REPORT / "outcome.json")
    if qualified != {"selected": gains.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True}:
        raise ValueError("A fully qualified exact-gain parent is required")
    previous = data.REPORT / "outcome.json"
    failed = base.read(previous)
    if not failed["finished"] or failed["archive_check_pass"]:
        raise ValueError("The failed FFN gain-exchange experiment must be closed")
    train_path = data.REPORT / "training_windows.json"
    books = trial.archived.archive.PG_ARCHIVE
    train = base.read(train_path)["windows"]["check"]
    samples = [r for domain in data.robust.DOMAINS for r in sorted((p for p in train if p["domain"] == domain),
               key=lambda p: hashlib.sha256(f"k-denominator-rank-bound/{p['id']}".encode()).digest())[:8]]
    long = [{"id": f"pg19-train-long/{r['id']}", "domain": "pg19_train", "ids": r["ids"][:1537],
             "source_sha256": r["source_sha256"]} for r in base.read(books)["training"]["books"]]
    if len(samples) != 16 or len(long) != 2 or any(len(r["ids"]) != 1537 for r in long):
        raise ValueError("Unexpected frozen TRAIN-only probe inventory")
    paths = (Path(__file__), Path(gains.__file__), Path(CompactProjection.forward.__code__.co_filename),
             PARENT / MANIFEST, PARENT / "overlay.json", PARENT / trial.first.INDEX, gains.REPORT / "outcome.json",
             previous, train_path, books, shared.REPORT / "protocol.json")
    count = sum(len(record["drop_sketch_rows"]) for record in detail.values())
    if not count:
        raise ValueError("The bounded rule did not remove a physical direction")
    parent = base.read(PARENT / MANIFEST)["physical_parameters"]
    plan = {"source_sha256": {str(p): shared.sha256(p) for p in paths}, "devices": list(map(str, devices)),
            "parent_parameters": parent, "physical_parameters": parent - 5120 * count, "rows_removed": count,
            "k_layers": detail, "fixed_absolute_per_layer_energy_cap": CAP_ABS,
            "fixed_fraction_of_prior_sketch_energy_cap": CAP_REL, "new_training_or_calibration_steps": 0,
            "archive_windows": samples + long,
            "definition": "Order the existing linear K denominator sketch rows by their squared weight norm within "
                          "each layer. Physically remove the longest prefix under both aggregate squared-Frobenius "
                          "caps. Preserve every active K coordinate, its gain, the logical head dimensions, energy "
                          "carrier location, all V/O and Q tensors, and all nonselected data. This is an actual "
                          "narrower original projection plus its usual RMS energy operation, with no pad rows.",
            "local_bound": "For an incoming real vector x, removed squared sketch magnitude is bounded by the "
                           "squared Frobenius norm of the removed matrix times ||x||². BF16 projection and carrier "
                           "effects are separately witnessed with the actual native operations.",
            "archive_gate": {"require_active_k_bits_exact": True, "mean_nll_delta_nats": ARCHIVE_MEAN,
                             "maximum_document_nll_delta_nats": ARCHIVE_DOC, "mean_full_vocab_kl": ARCHIVE_KL},
            "cold_gate": "Only after the native TRAIN archive check, run the original development, held and "
                         "original utility gates at the original thresholds."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("The predeclared denominator rank study changed")
    if not path.exists():
        shared.save(path, plan)
    return plan


def export(overlay, changed, plan):
    folder = OUT / ROLE
    if not folder.exists():
        stage = OUT / "staging"
        working = stage / ROLE
        exporter = gains.prior.previous.exporter
        if not working.exists():
            with patch.multiple(exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                exporter.export({"parameters": plan["physical_parameters"]}, changed, overlay["ffn_widths"])
        new_overlay = base.read(working / "overlay.json")
        for depth, record in plan["k_layers"].items():
            new_overlay["projections"]["k"][int(depth)]["rank"] = record["new_rank"]
        shared.save(working / "overlay.json", new_overlay)
        manifest = base.read(working / MANIFEST)
        manifest["files"]["overlay.json"] = shared.sha256(working / "overlay.json")
        shared.save(working / MANIFEST, manifest | {SCHEME: plan["k_layers"]})
        working.rename(folder)
    index = base.read(folder / trial.first.INDEX)["weight_map"]
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "manifest_sha256": shared.sha256(folder / MANIFEST), "changed_tensors": sorted(changed),
                "rewritten_shards": sorted({index[k] for k in changed})})


def physical_audit(plan, original_overlay):
    candidate = OUT / ROLE
    old_manifest, new_manifest = (base.read(p / MANIFEST) for p in (PARENT, candidate))
    receipt = base.read(REPORT / "construction.json")
    changed = set(receipt["changed_tensors"])
    touched = set(receipt["rewritten_shards"]) | {"overlay.json", trial.first.INDEX}
    immutable = set(old_manifest["files"]) - touched
    if (old_manifest["files"].keys() != new_manifest["files"].keys() or new_manifest.get(SCHEME) != plan["k_layers"] or
            receipt["manifest_sha256"] != shared.sha256(candidate / MANIFEST)):
        raise ValueError("Manifest and physical rank prescription do not agree")
    if any(not (PARENT / n).samefile(candidate / n) or old_manifest["files"][n] != new_manifest["files"][n] for n in immutable):
        raise ValueError("Unrelated checkpoint payload changed")
    if any(shared.sha256(candidate / n) != new_manifest["files"][n] for n in touched):
        raise ValueError("Rewritten checkpoint file invalid")
    after_overlay = base.read(candidate / "overlay.json")
    expected = base.read(PARENT / "overlay.json")
    for depth, record in plan["k_layers"].items():
        expected["projections"]["k"][int(depth)]["rank"] = record["new_rank"]
    if (after_overlay | {"sha256": expected["sha256"]}) != expected:
        raise ValueError("Unexpected non-rank overlay edit")
    with ExitStack() as scope:
        before, after = (trial.verified_checkpoint(p, scope) for p in (PARENT, candidate))
        if before.index != after.index or before.parameter_count() != plan["parent_parameters"] or (
                after.parameter_count() != plan["physical_parameters"]):
            raise ValueError("Incorrect narrower physical checkpoint count")
        adjacent = {k for shard in receipt["rewritten_shards"] for k in before.shards[shard].keys()} - changed
        if any(not trial.exact(before.tensor(k), after.tensor(k)) for k in adjacent):
            raise ValueError("A neighboring tensor was modified")
        for depth, record in plan["k_layers"].items():
            layer = int(depth)
            desired = before.tensor(weight_name(layer))[coordinates(original_overlay["projections"]["k"][layer],
                                                                     record["drop_sketch_rows"])]
            if not trial.exact(desired, after.tensor(weight_name(layer))):
                raise ValueError("Retained active or sketch weights differ from the original")
    shared.save(REPORT / "physical_audit.json", {"physical_parameters": plan["physical_parameters"],
                "removed_parameters": plan["parent_parameters"] - plan["physical_parameters"],
                "removed_k_denominator_matrix_rows": plan["rows_removed"], "active_k_weight_bits_exact": True,
                "other_rewritten_shard_tensors_bit_exact": len(adjacent), "immutable_files": len(immutable)})


def bit_changes(a, b):
    return int(a.contiguous().view(torch.int16).ne(b.contiguous().view(torch.int16)).sum())


def parent_projection(candidate, plan, source):
    original = CompactProjection(candidate.weight.shape[1], candidate.out_features, candidate.keep.tolist(),
                                 plan["old_rank"], device="meta", dtype=source.dtype, diagonal=False)
    original.weight = nn.Parameter(source.to(candidate.weight.device), requires_grad=False)
    original.keep = candidate.keep
    return original.eval()


def witness(model, plan):
    index = base.read(PARENT / trial.first.INDEX)["weight_map"]
    patched, stats, docs = {}, {}, {}
    with ExitStack() as scope:
        needed = {index[weight_name(int(k))] for k in plan["k_layers"]}
        files = {s: scope.enter_context(trial.rows.safe_open(PARENT / s, framework="pt", device="cpu")) for s in needed}
        for depth, record in plan["k_layers"].items():
            attention = model.model.layers[int(depth)].self_attn
            current = attention.k_proj
            name = weight_name(int(depth))
            previous = parent_projection(current, record, files[index[name]].get_tensor(name))
            patched[depth] = (attention, previous)
            stats[depth] = {"positions": 0, "active_bf16_values_changed": 0, "carrier_bf16_values_changed": 0,
                            "maximum_native_removed_sketch_energy": 0.0, "maximum_original_input_squared_norm": 0.0,
                            "maximum_relative_fp32_denominator_delta_before_sqrt": 0.0}

            def local(_module, args, old, d=depth, new=current, info=record):
                source = args[0]
                result = new(source)
                group = stats[d]
                group["positions"] += old.numel() // old.shape[-1]
                group["active_bf16_values_changed"] += bit_changes(old.index_select(-1, new.keep),
                                                                   result.index_select(-1, new.keep))
                carrier = new.energy_slot
                group["carrier_bf16_values_changed"] += bit_changes(old[..., carrier], result[..., carrier])
                exact_thin = F.linear(source, _module.weight)
                relative_index = torch.tensor(info["drop_sketch_rows"], device=source.device) + new.keep.numel()
                removed = exact_thin.index_select(-1, relative_index).float().square().sum(-1)
                group["maximum_native_removed_sketch_energy"] = max(group["maximum_native_removed_sketch_energy"],
                                                                    float(removed.max()))
                group["maximum_original_input_squared_norm"] = max(group["maximum_original_input_squared_norm"],
                                                                    float(source.float().square().sum(-1).max()))
                variance = old.float().square().mean(-1)
                second = result.float().square().mean(-1)
                scale = (variance - second).abs() / variance.clamp_min(1e-6)
                group["maximum_relative_fp32_denominator_delta_before_sqrt"] = max(
                    group["maximum_relative_fp32_denominator_delta_before_sqrt"], float(scale.max()))

            scope.callback(previous.register_forward_hook(local).remove)
        home = model.get_input_embeddings().weight.device
        for row in plan["archive_windows"]:
            ids = torch.tensor([row["ids"]], device=home)
            with ExitStack() as old_modules:
                for module, original in patched.values():
                    old_modules.enter_context(patch.object(module, "k_proj", original))
                old = model(input_ids=ids[:, :-1].contiguous(), use_cache=False).logits
            actual = model(input_ids=ids[:, :-1].contiguous(), use_cache=False).logits
            target = ids[:, 1:].unsqueeze(-1)
            previous = old.float().log_softmax(-1)
            new = actual.float().log_softmax(-1)
            docs[row["id"]] = {"domain": row["domain"], "tokens": target.numel(),
                               "changed_native_logit_values": bit_changes(old, actual), "native_logit_values": old.numel(),
                               "nll_delta_nats": float((previous.gather(-1, target) - new.gather(-1, target)).double().mean()),
                               "kl_nats": float((previous.exp() * (previous - new)).sum(-1, dtype=torch.float64).mean())}
    # The shorter forward preserves active K coordinates on the identical captured inputs.
    native_summary = data.robust.summarize({"candidate": docs}, ARCHIVE_MEAN, ARCHIVE_DOC, ARCHIVE_KL)["candidate"]
    passed = native_summary["passed"] and all(v["active_bf16_values_changed"] == 0 for v in stats.values())
    shared.save(REPORT / "native_exact_witness.json", {"passed_training_archive": passed, "local_k": stats,
                "per_domain": native_summary["domains"], "documents": docs,
                "physical_parameters_installed": sum(p.numel() for p in model.parameters())})
    print("Narrow K frozen native TRAIN gate", passed, native_summary["domains"], stats, flush=True)
    if not passed:
        raise ArchiveRejected("Original native TRAIN gate rejected the narrowed key sketch")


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
        overlay, changed, detail = partition()
        plan = freeze(detail, devices)
        print("Frozen narrower K-only rows", plan["rows_removed"], plan["physical_parameters"], detail, flush=True)
        if not (REPORT / "construction.json").exists():
            export(overlay, changed, plan)
        if not (REPORT / "physical_audit.json").exists():
            physical_audit(plan, overlay)
        witness_path = REPORT / "native_exact_witness.json"
        try:
            if witness_path.exists() and not base.read(witness_path)["passed_training_archive"]:
                raise ArchiveRejected("The previous frozen native TRAIN check was rejected")
            with patch.multiple(gains.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                                load_packed=gains.load_candidate, witness=witness):
                gains.packed.run(plan, devices)
        except ArchiveRejected:
            shared.save(REPORT / "outcome.json", {"archive_check_pass": False, "selected": None,
                                                  "independent_pass": False, "original_utility": None, "finished": True})


if __name__ == "__main__":
    main()

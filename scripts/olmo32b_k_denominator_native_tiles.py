"""Select a physical bank of K sketch ranks by native BF16 tile-shape checks."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from drydistill.query_compact import CompactProjection
import olmo32b_k_native_shape_windows as data


bounded, gains, trial = data.bounded, data.gains, data.trial
base, shared, REPORT, OUT, PARENT = data.base, data.shared, data.REPORT, data.OUT, data.PARENT
PARENT_REPORT = data.block45.REPORT / data.block45.ROLE
ROLE = "rank128_k_denominator_native_tiles"
MANIFEST = gains.MANIFEST
CAP_ABS, CAP_ACTIVE_FRACTION = 1e-4, 1e-6
MAX_NORMED_CHANGED_FRACTION, MAX_NORMED_DELTA = 5e-6, 0.0078125
MIN_NET_ROWS = 13
B1 = (256, 255, 1536, 1, 7, 59, 127, 129, 191, 223, 511, 1024)
B2 = (256, 127)
DESCRIPTOR = "native_tile_checked_key_denominator_rank"


def freeze(data_plan, devices):
    outcome = base.read(data.block45.REPORT / "outcome.json")
    if outcome != {"selected": data.block45.ROLE, "independent_pass": True,
                   "original_utility": "pass", "finished": True}:
        raise ValueError("Need the newest all-gates-qualified physical block45 checkpoint")
    refs = (Path(__file__), Path(data.__file__), Path(gains.__file__), Path(bounded.__file__),
            Path(CompactProjection.forward.__code__.co_filename), REPORT / "training_windows.json", PARENT / MANIFEST,
            PARENT / "overlay.json", PARENT / trial.first.INDEX, data.block45.REPORT / "outcome.json",
            data.block45.REPORT / "physical_audit.json", shared.REPORT / "protocol.json")
    lock = {"source_sha256": {str(p): shared.sha256(p) for p in refs}, "devices": list(map(str, devices)),
            "parent_parameters": base.read(PARENT / MANIFEST)["physical_parameters"],
            "minimum_physical_rows_saved": MIN_NET_ROWS, "max_removed_frobenius_squared_per_layer": CAP_ABS,
            "max_removed_squares_relative_to_active_weight_squares": CAP_ACTIVE_FRACTION,
            "native_b1_positions": list(B1), "native_b2_positions_per_sequence": list(B2),
            "per_shape_active_k_exact": True, "max_selected_normalized_k_changed_fraction": MAX_NORMED_CHANGED_FRACTION,
            "max_observed_normalized_k_abs_delta": MAX_NORMED_DELTA,
            "new_teacher_forwards": 0, "new_updates_or_gradient_steps": 0,
            "selection": "Rank the original denominator-only K rows by BF16 weight squared norm under two fixed "
                         "energy caps. For each proposed real width, compare a direct truncation and a diagonal "
                         "replacement costing one row; the diagonal is sqrt(sum of discarded coefficient squares), "
                         "rounded once to BF16. Probe the existing native modules at all frozen B1/B2 shapes with actual "
                         "TRAIN hidden inputs. Require exact active numerator bits plus very tight normalized K "
                         "agreement. Choose the largest net deletion per layer, then favor fewer normalized bit changes. "
                         "No padding, weight fit, or rank-dependent gate change. Keep already-qualified block 45 fixed.",
            "training_archive_gate": {"require_active_k_bits_exact": True, "maximum_document_nll_delta": bounded.ARCHIVE_DOC,
                                      "mean_nll_delta": bounded.ARCHIVE_MEAN, "mean_full_vocab_kl": bounded.ARCHIVE_KL},
            "archive_windows": data_plan["archive_windows"],
            "further_gates": "Seal one aggregate candidate before forwarding any of its independent TRAIN archive. If "
                             "it passes native probability gates, run all original development, held and utility gates."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != lock:
        raise ValueError("The native tile preflight protocol changed")
    if not path.exists():
        shared.save(path, lock)
    return lock


def native_inputs(model, sources):
    x = defaultdict(dict)
    name = ""

    def record(depth, args):
        x[depth][name] = args[0].detach().cpu().contiguous()

    home = model.get_input_embeddings().weight.device
    with ExitStack() as scope:
        for depth, block in enumerate(model.model.layers):
            scope.callback(block.self_attn.k_proj.register_forward_pre_hook(lambda _, a, d=depth: record(d, a)).remove)
        for name, batch in (("b1", [sources["b1_pg19"]]), ("b2", sources["b2_c4"])):
            ids = torch.tensor([r["ids"][:-1] for r in batch], device=home)
            model.model(input_ids=ids, use_cache=False)
    return x


def probes(source, device):
    heads = {k: v.to(device) for k, v in source.items()}
    for key, lengths in (("b1", B1), ("b2", B2)):
        for n in lengths:
            start = heads[key].shape[1] - n
            yield f"{key}/{n}", heads[key][:, start:].contiguous()


def shorten(projection, sorted_sketch_rows, count, diagonal):
    active, rank = projection.keep.numel(), projection.rank
    excluded = sorted_sketch_rows[:count + int(diagonal)]
    full = torch.arange(rank, device=projection.weight.device)
    remaining = full[~torch.isin(full, excluded)]
    sketch = projection.weight.detach()[active:]
    rows = [projection.weight.detach()[:active], sketch[remaining]]
    old_energy = sketch[excluded].double()
    grams = old_energy @ old_energy.T
    total = grams.diagonal().sum()
    error_squared = grams.square().sum()
    if diagonal:
        discarded_diagonal = old_energy.square().sum(0)
        lane = discarded_diagonal.sqrt().to(projection.weight.dtype)
        rows.append(lane[None])
        paid_diagonal = lane.double().square()
        error_squared = error_squared - 2 * (discarded_diagonal * paid_diagonal).sum() + paid_diagonal.square().sum()
    return torch.cat(rows).contiguous(), excluded.sort().values.tolist(), float(total), float(error_squared.clamp_min(0).sqrt())


def new_projection(source, weight, rank, diagonal):
    model = CompactProjection(weight.shape[1], source.out_features, source.keep.tolist(), rank, device="meta",
                              dtype=weight.dtype, diagonal=diagonal)
    model.weight = nn.Parameter(weight, requires_grad=False)
    model.keep = source.keep
    return model.eval()


def measure_local(proposed, norm, reference, probes_by_size):
    active, changes, count = 0, 0, 0
    maximum = 0.0
    per_shape = {}
    for size, x in probes_by_size:
        expected, full_norm = reference[size]
        actual = proposed(x)
        kept = actual.index_select(-1, proposed.keep)
        touched = bounded.bit_changes(expected, kept)
        if touched:
            return {"pass": False, "active_mismatch_shape": size, "active_bf16_values_changed": touched}
        scaled = norm(actual).index_select(-1, proposed.keep)
        edits = bounded.bit_changes(full_norm, scaled)
        err = float((scaled.float() - full_norm.float()).abs().max()) if edits else 0.0
        active += kept.numel()
        changes += edits
        count += scaled.numel()
        maximum = max(maximum, err)
        per_shape[size] = {"active_values": kept.numel(), "normalized_values_changed": edits,
                           "maximum_normalized_absolute_change": err}
    return {"pass": changes / count <= MAX_NORMED_CHANGED_FRACTION and maximum <= MAX_NORMED_DELTA,
            "active_bf16_values_checked": active, "active_bf16_values_changed": 0,
            "normalized_bf16_values_changed": changes, "normalized_bf16_values_compared": count,
            "maximum_normalized_absolute_change": maximum, "per_shape": per_shape}


def probe_layer(layer, inputs):
    k = layer.self_attn.k_proj
    if not k.rank or k.diagonal:
        return None, None, []
    norm = layer.self_attn.k_norm
    active = k.keep.numel()
    energy = k.weight.detach()[active:].double().square().sum(-1)
    cap = min(CAP_ABS, CAP_ACTIVE_FRACTION * float(k.weight.detach()[:active].float().square().sum()))
    priority = energy.argsort(stable=True)
    budget = int((energy[priority].cumsum(0) <= cap).sum())
    if not budget:
        return None, None, []
    observed = list(probes(inputs, k.weight.device))
    reference = {}
    for size, x in observed:
        projected = k(x)
        reference[size] = (projected.index_select(-1, k.keep), norm(projected).index_select(-1, k.keep))
    receipts = []
    for count in range(budget, 0, -1):
        acceptable = []
        for diagonal in (False, True):
            if count + int(diagonal) > budget:
                continue
            weight, drop, lost, gram_error = shorten(k, priority, count, diagonal)
            module = new_projection(k, weight, k.rank - count, diagonal)
            metric = measure_local(module, norm, reference, observed)
            stats = {"old_rank": k.rank, "new_rank": k.rank - count, "new_diagonal": diagonal,
                     "net_rows_removed": count, "source_active_rows": active, "drop_sketch_rows": drop,
                     "removed_frobenius_squared": lost, "operator_gram_error_frobenius": gram_error,
                     "linear_gemm_output_rows": weight.shape[0] - int(diagonal), "native": metric}
            receipts.append(stats)
            if metric["pass"]:
                acceptable.append((stats, weight))
        if acceptable:
            report, weight = min(acceptable, key=lambda pair: (pair[0]["native"]["normalized_bf16_values_changed"],
                                 pair[0]["native"]["maximum_normalized_absolute_change"], pair[0]["operator_gram_error_frobenius"],
                                 pair[0]["new_diagonal"]))
            return report, weight.cpu(), receipts
    return None, None, receipts


@torch.inference_mode()
def preflight(plan, sources, devices):
    print("Loading qualified physical block45 for native shape selection", flush=True)
    model = gains.load_candidate(PARENT, devices)
    with shared.olmo_layer_rope(model):
        inputs = native_inputs(model, sources)
    chosen, values, audit = {}, {}, {}
    for depth, layer in enumerate(model.model.layers):
        if depth == data.block45.DEPTH:
            continue
        result, weight, tested = probe_layer(layer, inputs[depth])
        del inputs[depth]
        if tested:
            audit[str(depth)] = tested
        if result is not None:
            chosen[str(depth)] = result
            values[bounded.weight_name(depth)] = weight
            print("Native-qualified K tile", depth, result["net_rows_removed"], result["new_diagonal"],
                  result["native"]["normalized_bf16_values_changed"], flush=True)
    del model, inputs
    gc.collect()
    torch.cuda.empty_cache()
    count = sum(v["net_rows_removed"] for v in chosen.values())
    record = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "rows_removed": count,
              "shape_pass": count >= MIN_NET_ROWS, "k_layers": chosen, "attempted_native_shapes": audit,
              "physical_parameters": plan["parent_parameters"] - 5120 * count}
    shared.save(REPORT / "preflight_selection.json", record)
    print("Frozen native denominator bank", count, record["physical_parameters"], flush=True)
    return record, values


def expected_weight(old, active, selected):
    drop = torch.tensor(selected["drop_sketch_rows"])
    sketch = old[active:]
    positions = torch.arange(sketch.shape[0])
    slices = [old[:active], sketch[~torch.isin(positions, drop)]]
    if selected["new_diagonal"]:
        slices.append(sketch[drop].double().square().sum(0).sqrt().to(torch.bfloat16)[None])
    return torch.cat(slices).contiguous()


def restore_frozen_weights(selection):
    idx = base.read(PARENT / trial.first.INDEX)["weight_map"]
    result = {}
    with ExitStack() as scope:
        needed = {idx[bounded.weight_name(int(d))] for d in selection["k_layers"]}
        files = {n: scope.enter_context(trial.rows.safe_open(PARENT / n, framework="pt", device="cpu")) for n in needed}
        for depth, record in selection["k_layers"].items():
            key = bounded.weight_name(int(depth))
            result[key] = expected_weight(files[idx[key]].get_tensor(key), record["source_active_rows"], record)
    return result


def export(selection, values):
    folder = OUT / ROLE
    if not folder.exists():
        stage = OUT / "staging"
        target = stage / ROLE
        exporter = gains.prior.previous.exporter
        widths = base.read(PARENT / "overlay.json")["ffn_widths"]
        if not target.exists():
            with patch.multiple(exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                exporter.export({"parameters": selection["physical_parameters"]}, values, widths)
        overlay = base.read(target / "overlay.json")
        for depth, information in selection["k_layers"].items():
            overlay["projections"]["k"][int(depth)].update(rank=information["new_rank"], diagonal=information["new_diagonal"])
        shared.save(target / "overlay.json", overlay)
        manifest = base.read(target / MANIFEST)
        manifest["files"]["overlay.json"] = shared.sha256(target / "overlay.json")
        compact = {d: {k: v for k, v in r.items() if k != "native"} for d, r in selection["k_layers"].items()}
        shared.save(target / MANIFEST, manifest | {DESCRIPTOR: compact})
        target.rename(folder)
    names = sorted(values)
    idx = base.read(folder / trial.first.INDEX)["weight_map"]
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "manifest_sha256": shared.sha256(folder / MANIFEST),
                "preflight_sha256": shared.sha256(REPORT / "preflight_selection.json"),
                "changed_tensors": names, "rewritten_shards": sorted({idx[n] for n in names})})


def audit(selection):
    receipt = base.read(REPORT / "construction.json")
    package = OUT / ROLE
    old, new = (base.read(folder / MANIFEST) for folder in (PARENT, package))
    if (old["files"].keys() != new["files"].keys() or shared.sha256(package / MANIFEST) != receipt["manifest_sha256"] or
            shared.sha256(REPORT / "preflight_selection.json") != receipt["preflight_sha256"]):
        raise ValueError("The prepared checkpoint does not match its frozen width selection")
    replaced = set(receipt["rewritten_shards"]) | {"overlay.json", trial.first.INDEX}
    inherited = set(old["files"]) - replaced
    if any(not (PARENT / n).samefile(package / n) or old["files"][n] != new["files"][n] for n in inherited):
        raise ValueError("A nonselected asset or gain normalization table changed")
    if any(shared.sha256(package / n) != new["files"][n] for n in replaced):
        raise ValueError("A rewritten packed shard failed its checksum")
    expected = base.read(PARENT / "overlay.json")
    for depth, info in selection["k_layers"].items():
        expected["projections"]["k"][int(depth)].update(rank=info["new_rank"], diagonal=info["new_diagonal"])
    actual = base.read(package / "overlay.json")
    if (actual | {"sha256": expected["sha256"]}) != expected:
        raise ValueError("Projection ABI changed outside the explicitly selected ranks")
    with ExitStack() as scope:
        parent, current = (trial.verified_checkpoint(p, scope) for p in (PARENT, package))
        if parent.index != current.index or current.parameter_count() != selection["physical_parameters"] or (
                parent.parameter_count() - current.parameter_count() != selection["rows_removed"] * 5120):
            raise ValueError("Native width reduction not present in physical tensors")
        others = {name for s in receipt["rewritten_shards"] for name in parent.shards[s].keys()} - set(receipt["changed_tensors"])
        if any(not trial.exact(parent.tensor(k), current.tensor(k)) for k in others):
            raise ValueError("A preserved model tensor changed")
        for depth, selected in selection["k_layers"].items():
            key = bounded.weight_name(int(depth))
            reference = expected_weight(parent.tensor(key), selected["source_active_rows"], selected)
            if not trial.exact(reference, current.tensor(key)):
                raise ValueError("A surviving BF16 row or prescribed diagonal value differs")
    shared.save(REPORT / "physical_audit.json", {"physical_parameters": selection["physical_parameters"],
                "net_removed_parameters": selection["rows_removed"] * 5120, "net_width_rows_removed": selection["rows_removed"],
                "reconstructed_diagonal_rows": sum(r["new_diagonal"] for r in selection["k_layers"].values()),
                "unchanged_nonselected_shard_tensors_bit_exact": len(others), "immutable_files": len(inherited)})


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
        data_plan = data.freeze()
        plan = freeze(data_plan, devices)
        lock = REPORT / "preflight_selection.json"
        if lock.exists():
            selection, weights = base.read(lock), None
        else:
            selection, weights = preflight(plan, data_plan["shape_probe_sources"], devices)
        if selection["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("Native tile preflight no longer matches the source lock")
        if not selection["shape_pass"]:
            shared.save(REPORT / "outcome.json", {"physical_minimum_reached": False, "archive_check_pass": False,
                                                  "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})
            return
        if not (REPORT / "construction.json").exists():
            export(selection, weights if weights is not None else restore_frozen_weights(selection))
        if not (REPORT / "physical_audit.json").exists():
            audit(selection)
        completion = plan | {"k_layers": selection["k_layers"], "physical_parameters": selection["physical_parameters"]}
        witness_path = REPORT / "native_exact_witness.json"
        try:
            if witness_path.exists() and not base.read(witness_path)["passed_training_archive"]:
                raise bounded.ArchiveRejected("The earlier narrower native archive check rejected this candidate")
            with patch.multiple(bounded, PARENT=PARENT, REPORT=REPORT, OUT=OUT, ROLE=ROLE), patch.multiple(
                    gains.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                    load_packed=gains.load_candidate, witness=bounded.witness):
                gains.packed.run(completion, devices)
        except bounded.ArchiveRejected:
            shared.save(REPORT / "outcome.json", {"archive_check_pass": False, "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})


if __name__ == "__main__":
    main()

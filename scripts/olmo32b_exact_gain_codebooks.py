"""Store exact tied BF16 scalar gains and recover the original native operands on load."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import olmo32b_exact_shared_output_rows as rows


base, shared, first, prior = rows.base, rows.shared, rows.first, rows.prior
packed = rows.anchor.packed
PARENT, PARENT_REPORT = rows.OUT / rows.ROLE, rows.REPORT / rows.ROLE
REPORT = rows.REPORT.with_name("exact_gain_codebooks")
OUT = rows.OUT.with_name(REPORT.name)
ROLE = "rank128_exact_gain_codebooks"
MAP, DESCRIPTOR = "scalar_gain_refs.bits", "exact_bf16_gain_codebooks"
AUXILIARY = {"model.embed_tokens.gain", "lm_head.anchor_gains", "lm_head.bias"}
MANIFEST = rows.MANIFEST


def grouping(folder):
    shards = defaultdict(list)
    for name, shard in base.read(folder / first.INDEX)["weight_map"].items():
        if name.endswith("norm.weight") or name in AUXILIARY:
            shards[shard].append(name)
    return shards


def codebook(weight):
    raw = weight.detach().contiguous().view(torch.int16).numpy().view(np.uint16)
    values, refs = np.unique(raw, return_inverse=True)
    codes = torch.from_numpy(values.view(np.int16).copy()).view(torch.bfloat16)
    width = max(1, (len(values) - 1).bit_length())
    bit_rows = ((refs.astype(np.uint16)[:, None] >> np.arange(width, dtype=np.uint16)) & 1).astype(np.uint8)
    data = np.packbits(bit_rows.flatten(), bitorder="little").tobytes()
    return codes, data, width


def addresses(data, entry):
    left, size = entry["offset"], entry["bytes"]
    width, count = entry["bits_per_index"], entry["original_values"]
    if size != (width * count + 7) // 8 or len(data[left:left + size]) != size or not 1 <= width <= 16:
        raise ValueError("Invalid gain address bitmap length")
    unsigned = np.frombuffer(data[left:left + size], dtype=np.uint8)
    bits = np.unpackbits(unsigned, bitorder="little", count=width * count).reshape(count, width)
    dense = bits.astype(np.int64) @ (1 << np.arange(width, dtype=np.int64))
    if dense.max() >= entry["codebook_values"] or dense.min() < 0:
        raise ValueError("Gain address outside its exact codebook")
    return torch.from_numpy(dense)


def inventory():
    values, bitmaps, layout = {}, {}, {}
    skipped = []
    for shard, names in sorted(grouping(PARENT).items()):
        with rows.safe_open(PARENT / shard, framework="pt", device="cpu") as f:
            for name in names:
                original = f.get_tensor(name)
                if original.dtype != torch.bfloat16 or original.ndim != 1 or not original.isfinite().all():
                    raise ValueError(f"Expected an ordinary BF16 scalar vector for {name}")
                table, bits, width = codebook(original)
                raw_bytes_saved = (original.numel() - table.numel()) * 2
                if raw_bytes_saved <= len(bits):
                    skipped.append({"name": name, "original_values": original.numel(), "distinct_values": table.numel(),
                                    "map_bytes": len(bits), "net_tensor_bytes": raw_bytes_saved - len(bits)})
                    continue
                values[name], bitmaps[name] = table, bits
                layout[name] = {"original_values": original.numel(), "codebook_values": table.numel(),
                                "bits_per_index": width, "bytes": len(bits)}
    data = bytearray()
    for name in sorted(values):
        layout[name]["offset"] = len(data)
        data.extend(bitmaps[name])
    return values, bytes(data), {"map": MAP, "encoding": "per-vector fixed-width little-endian bit indices",
                                  "vectors": layout}, sorted(skipped, key=lambda item: item["name"])


def saved_values(layout):
    return sum(e["original_values"] - e["codebook_values"] for e in layout["vectors"].values())


def freeze(layout, skipped, devices):
    qualifying = PARENT_REPORT.parent / "outcome.json"
    if base.read(qualifying) != {"selected": rows.ROLE, "independent_pass": True,
                                 "original_utility": "pass", "finished": True}:
        raise ValueError("Expected the last fully qualified exact physical parent")
    paths = (Path(__file__), Path(rows.__file__), Path(packed.__file__), Path(packed.NATIVE_WIDTH_LOADER.__file__),
             PARENT / MANIFEST, PARENT / first.INDEX, qualifying,
             rows.REPORT / "protocol.json", rows.REPORT / "physical_audit.json", shared.REPORT / "protocol.json")
    plan = {"source_sha256": {str(p): shared.sha256(p) for p in paths}, "devices": list(map(str, devices)),
            "physical_parent_parameters": rows.TARGET, "physical_parameters": rows.TARGET - saved_values(layout),
            "physically_tied_gain_values": saved_values(layout), "layout": layout, "skipped_nonbeneficial_vectors": skipped,
            "new_corpus_scans": 0, "new_training_or_calibration_forwards": 0,
            "native_archive_parity_only": base.read(rows.REPORT / "protocol.json")["native_archive_parity_only"],
            "rule": "Tie equal BF16 bit patterns inside each one-dimensional residual norm, active packed Q/K norm, "
                    "input ancestor gain or output anchor/bias vector if the local dictionary plus its bit map reduces "
                    "tensor payload bytes. Keep all unfactored tensors and the prior positive-zero map, projection "
                    "shapes, RMS denominator math, logical tokenizer IDs and output GEMM order unchanged. Decode each "
                    "gain into its original contiguous BF16 buffer on native load.",
            "gate": "Audit each original vector bit and each neighboring tensor bit. Test runtime operand parity "
                    "against direct parent vectors on the frozen archive, then run original cold development, held "
                    "language and original utility through the original gates."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("The lossless exact codebook protocol changed")
    if not path.exists():
        shared.save(path, plan)
    return plan


def build(plan, values, data):
    path = OUT / ROLE
    if not path.exists():
        stage = OUT / "staging"
        inner = stage / ROLE
        widths = base.read(PARENT / "overlay.json")["ffn_widths"]
        exporter = prior.previous.exporter
        if not inner.exists():
            with patch.multiple(exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                exporter.export({"parameters": plan["physical_parameters"]}, values, widths)
        (inner / MAP).write_bytes(data)
        manifest = base.read(inner / MANIFEST)
        manifest["files"][MAP] = shared.sha256(inner / MAP)
        shared.save(inner / MANIFEST, manifest | {DESCRIPTOR: plan["layout"]})
        inner.rename(path)
    weight_map = base.read(path / first.INDEX)["weight_map"]
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "manifest_sha256": shared.sha256(path / MANIFEST), "changed_tensors": sorted(values),
                "rewritten_shards": sorted({weight_map[name] for name in values})})


def category(name):
    if ".self_attn." in name:
        return "active_qk_norm"
    if name in AUXILIARY:
        return "embedding_and_readout"
    return "residual_rms_norm"


def audit(plan):
    candidate = OUT / ROLE
    original, tied = (base.read(folder / MANIFEST) for folder in (PARENT, candidate))
    receipt = base.read(REPORT / "construction.json")
    layout = tied.get(DESCRIPTOR)
    if (layout != plan["layout"] or tied["files"].keys() != original["files"].keys() | {MAP} or
            receipt["manifest_sha256"] != shared.sha256(candidate / MANIFEST)):
        raise ValueError("Published codebook bundle does not match the sealed source")
    involved = set(receipt["rewritten_shards"]) | {"overlay.json", first.INDEX, MAP}
    immutable = set(original["files"]) - involved
    if any(not (PARENT / f).samefile(candidate / f) or original["files"][f] != tied["files"][f] for f in immutable):
        raise ValueError("Unrelated checkpoint file changed")
    if any(shared.sha256(candidate / f) != tied["files"][f] for f in involved):
        raise ValueError("A rewritten shard or exact map failed checksum")
    address_data = (candidate / MAP).read_bytes()
    stats = defaultdict(lambda: defaultdict(int))
    with ExitStack() as scope:
        before, after = (rows.verified_checkpoint(folder, scope) for folder in (PARENT, candidate))
        if before.index != after.index or before.parameter_count() != rows.TARGET or (
                after.parameter_count() != plan["physical_parameters"]):
            raise ValueError("Physical schema or count changed unexpectedly")
        changed = set(receipt["changed_tensors"])
        neighbors = {key for f in receipt["rewritten_shards"] for key in before.shards[f].keys()} - changed
        if any(not rows.exact(before.tensor(k), after.tensor(k)) for k in neighbors):
            raise ValueError("A neighboring value in a rewritten BF16 shard changed")
        for name, entry in layout["vectors"].items():
            original_weight, codebook_weight = before.tensor(name), after.tensor(name)
            full = codebook_weight.index_select(0, addresses(address_data, entry))
            if not rows.exact(original_weight, full) or codebook_weight.numel() != entry["codebook_values"]:
                raise ValueError(f"The exact gain source changed in {name}")
            group = stats[category(name)]
            group["vectors"] += 1
            group["original_values"] += original_weight.numel()
            group["stored_codebook_values"] += codebook_weight.numel()
            group["map_bytes"] += entry["bytes"]
    bytes_by_bundle = {name: sum(f.stat().st_size for f in p.iterdir() if f.is_file())
                       for name, p in (("parent", PARENT), ("candidate", candidate))}
    shared.save(REPORT / "physical_audit.json", {"physical_parameters": plan["physical_parameters"],
                "actual_bf16_parameters_removed": saved_values(layout), "actual_bf16_tensor_bytes_removed": 2 * saved_values(layout),
                "map_bytes": len(address_data), "whole_bundle_bytes": bytes_by_bundle,
                "whole_bundle_bytes_saved": bytes_by_bundle["parent"] - bytes_by_bundle["candidate"],
                "groups": stats, "bit_exact_other_tensors_in_rewritten_shards": len(neighbors),
                "immutable_files": len(immutable), "construction_sha256": shared.sha256(REPORT / "construction.json")})


def object_and_attr(model, name):
    path, attr = name.rsplit(".", 1)
    return model.get_submodule(path), attr


def load_candidate(folder, devices):
    manifest = base.read(folder / MANIFEST)
    layout = manifest.get(DESCRIPTOR, {})
    if layout.get("map") != MAP or shared.sha256(folder / MAP) != manifest["files"][MAP]:
        raise ValueError("The tied scalar map does not match the package")
    entries = layout["vectors"]
    data = (folder / MAP).read_bytes()
    native = packed.NATIVE_WIDTH_LOADER
    original_install = native.install_compact_projections
    original_assign = native.set_module_tensor_to_device
    original_norm = packed.PackedGainRMSNorm
    projectors, materialized = {}, set()

    def placeholder(module, name):
        size = entries[name]["codebook_values"]
        module.weight = nn.Parameter(torch.empty(size, dtype=torch.bfloat16, device="meta"), requires_grad=False)

    def install(model, plans):
        original_install(model, plans)
        for name in entries:
            if ".self_attn." in name:
                layer_id, side = name.split(".")[2], name.split(".")[4][0]
                attention = model.model.layers[int(layer_id)].self_attn
                projectors[id(getattr(attention, f"{side}_proj"))] = name
            elif name.endswith("norm.weight"):
                module, _ = object_and_attr(model, name)
                placeholder(module, name)

    def compact_qk(projection, epsilon):
        norm = original_norm(projection, epsilon)
        if name := projectors.get(id(projection)):
            placeholder(norm, name)
        return norm

    def assign(model, name, device, **kwargs):
        original_assign(model, name, device, **kwargs)
        if name not in entries:
            return
        module, attr = object_and_attr(model, name)
        codebook_values = module._parameters.pop(attr)
        dense = codebook_values.detach().index_select(0, addresses(data, entries[name]).to(device))
        module.register_parameter(f"{attr}_exact_codebook", codebook_values)
        module.register_buffer(attr, dense.contiguous(), persistent=False)
        materialized.add(name)

    with patch.multiple(native, install_compact_projections=install, set_module_tensor_to_device=assign), patch.object(
            packed, "PackedGainRMSNorm", side_effect=compact_qk), patch.object(rows, "TARGET", manifest["physical_parameters"]):
        model = rows.load_candidate(folder, devices)
    if materialized != entries.keys() or sum(p.numel() for p in model.parameters()) != manifest["physical_parameters"]:
        raise ValueError("Native exact gain installation changed the published parameter count")
    return model


def witness(model, plan):
    entries = plan["layout"]["vectors"]
    index = base.read(PARENT / first.INDEX)["weight_map"]
    result = {}
    witnesses = []
    with ExitStack() as scope:
        shards = {s: scope.enter_context(rows.safe_open(PARENT / s, framework="pt", device="cpu"))
                  for s in {index[k] for k in entries}}
        for name in entries:
            module, attr = object_and_attr(model, name)
            operand = getattr(module, attr)
            source = shards[index[name]].get_tensor(name).to(operand.device)
            if not rows.exact(operand, source):
                raise ValueError(f"Runtime BF16 original operand does not match for {name}")
            witnesses.append((module, attr, source))
        for name, tokens in plan["native_archive_parity_only"].items():
            ids = torch.tensor(tokens, device=model.get_input_embeddings().weight.device)
            output = model(input_ids=ids, use_cache=False).logits
            with ExitStack() as original:
                for module, attr, source in witnesses:
                    original.enter_context(patch.object(module, attr, source))
                parent = model(input_ids=ids, use_cache=False).logits
            if not rows.exact(parent, output):
                raise ValueError(f"Native full-logical logit bits changed at {name}")
            result[name] = {"positions": ids.numel(), "identical_logit_values": output.numel()}
    shared.save(REPORT / "native_exact_witness.json", {"original_bf16_operands_equal": len(witnesses),
                "native_archive_contexts": result, "parameters_installed": sum(p.numel() for p in model.parameters())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "run"))
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", n) for n in args.devices]
    torch.set_num_threads(4)
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    values, data, layout, skipped = inventory()
    plan = freeze(layout, skipped, devices)
    print("Exact gain tied physical values", plan["physically_tied_gain_values"], "map bytes", len(data), flush=True)
    with ExitStack() as scope:
        leases = [OUT / "run.lock"]
        if args.stage == "run":
            leases += [base.ROOT.parent / f"cuda{d.index}.lease" for d in devices]
        for file in leases:
            handle = scope.enter_context(file.open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (REPORT / "construction.json").exists():
            build(plan, values, data)
        if not (REPORT / "physical_audit.json").exists():
            audit(plan)
        if args.stage == "run":
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            with patch.multiple(packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                                load_packed=load_candidate, witness=witness):
                packed.run(plan, devices)


if __name__ == "__main__":
    main()

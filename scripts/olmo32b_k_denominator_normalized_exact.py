"""Freeze a K rank bank with exact local normalized BF16 values on expanded TRAIN."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import olmo32b_k_denominator_native_tiles as tiles


bounded, data, gains, trial = tiles.bounded, tiles.data, tiles.gains, tiles.trial
base, shared, PARENT, PARENT_REPORT = tiles.base, tiles.shared, tiles.PARENT, tiles.PARENT_REPORT
REPORT = tiles.REPORT.with_name("k_denominator_normalized_exact")
OUT = tiles.OUT.with_name(REPORT.name)
ROLE = "rank128_k_denominator_normalized_exact"
SALT = "olmo32b-k-native-expanded-exact-v1"
SHORT = (59, 129, 191, 223, 255, 256, 256, 256)


def key(text):
    return hashlib.sha256(f"{SALT}/{text}".encode()).hexdigest()


def prospective(previous):
    source = data.data.REPORT / "training_windows.json"
    old_k = (bounded.REPORT, data.previous.REPORT, data.block45.REPORT, tiles.REPORT)
    reserved = [r for d in old_k for r in base.read(d / "protocol.json")["archive_windows"]]
    prior_shapes = base.read(tiles.REPORT / "training_windows.json")["shape_probe_sources"]
    reserved += [prior_shapes["b1_pg19"], *prior_shapes["b2_c4"]]
    hosts = {r["host"] for r in reserved if "host" in r}
    hashes = {r["source_sha256"] for r in reserved}
    original = base.read(source)["windows"]
    pool = sorted((r for p in original.values() for r in p if r["domain"] == "c4_train" and r["host"] not in hosts
                   and r["source_sha256"] not in hashes), key=lambda r: key(r["id"]))
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    with patch.multiple(data.data.robust.data, SALT=SALT, PG_FIT=0, PG_CHECK=16):
        pg, digest, count = data.data.robust.data.pg_documents(tokenizer)
    before = {r["source_sha256"] for p in original.values() for r in p if r["domain"] == "pg19_train"}
    books = [r for r in pg["check"] if r["source_sha256"] not in hashes | before]
    if len(pool) < len(SHORT) or len(books) < len(SHORT) + 2:
        raise ValueError("Not enough independent TRAIN hosts and official books for exact confirmation")
    tests = [r | {"ids": r["ids"][:len_ + 1]} for part in (books, pool) for r, len_ in zip(part, SHORT)]
    long = []
    for row in books[len(SHORT):]:
        raw = data.data.robust.data.download(row["source"])
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError("Unexpected official PG19 TRAIN text bytes")
        text = raw.decode("utf-8-sig")
        offset = min(row["character_offset"], len(text) // 2)
        n = (1279, 1535)[len(long)]
        ids = tokenizer.encode(text[offset:offset + 16384], add_special_tokens=False).ids[:n + 1]
        if len(ids) == n + 1:
            long.append(row | {"ids": ids, "character_offset": offset})
        if len(long) == 2:
            break
    if len(long) != 2:
        raise ValueError("Insufficient natural long-context TRAIN excerpts")
    return tests + long, digest, count, source, old_k


def freeze(devices):
    prev = base.read(tiles.REPORT / "protocol.json")
    outcome = base.read(tiles.REPORT / "outcome.json")
    live = base.read(tiles.REPORT / "native_exact_witness.json")
    if outcome["archive_check_pass"] or live["passed_training_archive"] or not outcome["finished"] or any(
            x["active_bf16_values_changed"] for x in live["local_k"].values()):
        raise ValueError("The aggregate near-exact trial must fail only after the active K numerator check")
    files = (Path(__file__), Path(tiles.__file__), Path(data.__file__), Path(gains.__file__), Path(bounded.__file__),
             PARENT / tiles.MANIFEST, PARENT / "overlay.json", tiles.REPORT / "outcome.json",
             tiles.REPORT / "protocol.json", tiles.REPORT / "native_exact_witness.json", tiles.REPORT / "training_windows.json",
             shared.REPORT / "protocol.json")
    rule = {"source_sha256": {str(n): shared.sha256(n) for n in files}, "devices": list(map(str, devices)),
            "parent_parameters": prev["parent_parameters"], "minimum_physical_rows_saved": tiles.MIN_NET_ROWS,
            "minimum_training_only_normalized_bit_parity": 1.0, "old_probe_shape_count": len(tiles.B1) + len(tiles.B2),
            "closed_whole_model_train_window_count": len(prev["archive_windows"]), "new_gradient_steps": 0,
            "selection": "On each layer continue from the same weight-only row caps and direct/diagonal candidates, but "
                         "require exact active K values and exact normalized K values on both the original local shape "
                         "probes and every real input from the now closed TRAIN archive. Select the largest physical "
                         "width savings at each layer under this exact condition. Seal the bank before forwarding "
                         "the separately frozen new TRAIN verification books and hosts. No previous development "
                         "target or score is used to revise weights or choose shapes.",
            "archive_gate": prev["training_archive_gate"], "full_original_gate_preserved": True}
    p = REPORT / "protocol.json"
    if p.exists():
        old = base.read(p)
        if any(old[k] != v for k, v in rule.items()):
            raise ValueError("The independently frozen exact selection method changed")
        return old
    rows, digest, count, src, paths = prospective(prev)
    rule |= {"archive_windows": rows, "official_pg19_train_list_sha256": digest, "official_pg19_train_list_size": count,
             "disjointness_source_sha256": {str(x): shared.sha256(x) for x in (src, *(d / "protocol.json" for d in paths))}}
    shared.save(p, rule)
    return rule


def more_inputs(model, rows):
    by_layer = defaultdict(dict)
    name = ""
    home = model.get_input_embeddings().weight.device

    def collect(depth, args):
        by_layer[depth][name] = args[0].detach().cpu().contiguous()

    with ExitStack() as scope:
        for depth, own in enumerate(model.model.layers):
            scope.callback(own.self_attn.k_proj.register_forward_pre_hook(lambda _, a, d=depth: collect(d, a)).remove)
        for idx, row in enumerate(rows):
            name = f"closed_train/{idx:02d}"
            ids = torch.tensor([row["ids"][:-1]], device=home)
            model.model(input_ids=ids, use_cache=False)
    return by_layer


def expanded(source, device):
    yield from original_probes(source[0], device)
    for name, hidden in source[1].items():
        yield name, hidden.to(device)


original_probes = tiles.probes


def exact_local(proposed, norm, reference, inputs):
    values = 0
    shapes = {}
    for name, x in inputs:
        old_active, old_scaled = reference[name]
        new = proposed(x)
        actual = new.index_select(-1, proposed.keep)
        if count := bounded.bit_changes(old_active, actual):
            return {"pass": False, "active_mismatch_shape": name, "active_bf16_values_changed": count}
        normalized = norm(new).index_select(-1, proposed.keep)
        if count := bounded.bit_changes(old_scaled, normalized):
            return {"pass": False, "first_normalized_mismatch_shape": name, "normalized_bf16_values_changed": count}
        values += actual.numel()
        shapes[name] = actual.numel()
    return {"pass": True, "active_bf16_values_checked": values, "active_bf16_values_changed": 0,
            "normalized_bf16_values_changed": 0, "normalized_bf16_values_compared": values,
            "maximum_normalized_absolute_change": 0.0, "exact_values_per_shape": shapes}


@torch.inference_mode()
def screen(plan, devices):
    parent = gains.load_candidate(PARENT, devices)
    old = base.read(tiles.REPORT / "protocol.json")
    sources = base.read(tiles.REPORT / "training_windows.json")["shape_probe_sources"]
    with shared.olmo_layer_rope(parent):
        local = tiles.native_inputs(parent, sources)
        extra = more_inputs(parent, old["archive_windows"])
    selected, tensors, checks = {}, {}, {}
    with patch.multiple(tiles, probes=expanded, measure_local=exact_local):
        for depth, block in enumerate(parent.model.layers):
            if depth == data.block45.DEPTH:
                continue
            result, weight, by_shape = tiles.probe_layer(block, (local.pop(depth), extra.pop(depth)))
            if by_shape:
                checks[str(depth)] = by_shape
            if result is not None:
                selected[str(depth)] = result
                tensors[bounded.weight_name(depth)] = weight
                print("Exact normalized K on both prior TRAIN cohorts", depth, result["net_rows_removed"],
                      result["new_diagonal"], flush=True)
    del parent, local, extra
    gc.collect()
    torch.cuda.empty_cache()
    count = sum(x["net_rows_removed"] for x in selected.values())
    result = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "rows_removed": count,
              "shape_pass": count >= tiles.MIN_NET_ROWS, "k_layers": selected, "attempted_native_shapes": checks,
              "physical_parameters": plan["parent_parameters"] - count * 5120}
    shared.save(REPORT / "preflight_selection.json", result)
    print("Frozen expanded exact K bank", count, result["physical_parameters"], flush=True)
    return result, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    opts = parser.parse_args()
    hardware = [torch.device("cuda", n) for n in opts.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(hardware[0])
    with ExitStack() as scope:
        for name in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{x.index}.lease" for x in hardware)):
            lock = scope.enter_context(name.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(hardware)
        sealed = REPORT / "preflight_selection.json"
        if sealed.exists():
            selection, values = base.read(sealed), None
        else:
            selection, values = screen(plan, hardware)
        if selection["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("Expanded exact K bank does not match its frozen selection")
        if not selection["shape_pass"]:
            shared.save(REPORT / "outcome.json", {"physical_minimum_reached": False, "archive_check_pass": False,
                                                  "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})
            return
        selected = plan | {"k_layers": selection["k_layers"], "physical_parameters": selection["physical_parameters"]}
        with patch.multiple(tiles, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
            if not (REPORT / "construction.json").exists():
                tiles.export(selection, values if values is not None else tiles.restore_frozen_weights(selection))
            if not (REPORT / "physical_audit.json").exists():
                tiles.audit(selection)
        witness = REPORT / "native_exact_witness.json"
        try:
            if witness.exists() and not base.read(witness)["passed_training_archive"]:
                raise bounded.ArchiveRejected("The previous exact-selection native archive gate failed")
            with patch.multiple(bounded, PARENT=PARENT, REPORT=REPORT, OUT=OUT, ROLE=ROLE), patch.multiple(
                    gains.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                    load_packed=gains.load_candidate, witness=bounded.witness):
                gains.packed.run(selected, hardware)
        except bounded.ArchiveRejected:
            shared.save(REPORT / "outcome.json", {"archive_check_pass": False, "selected": None,
                                                  "independent_pass": False, "original_utility": None, "finished": True})


if __name__ == "__main__":
    main()

"""Choose real K sketch ranks by exact native FP32 RMS denominator parity."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from tokenizers import Tokenizer

import olmo32b_k_denominator_normalized_exact as normalized


tiles, bounded, data, gains, trial = normalized.tiles, normalized.bounded, normalized.data, normalized.gains, normalized.trial
base, shared, PARENT, PARENT_REPORT = normalized.base, normalized.shared, normalized.PARENT, normalized.PARENT_REPORT
REPORT = normalized.REPORT.with_name("k_denominator_variance_exact")
OUT = normalized.OUT.with_name(REPORT.name)
ROLE = "rank128_k_denominator_variance_exact"
SALT = "olmo32b-key-denominator-exact-fp32-archive-v1"
LENGTHS = (63, 127, 129, 193, 223, 255, 256, 256)


def prospective(old_rows):
    latest = data.data.REPORT / "training_windows.json"
    prior = (bounded.REPORT, data.previous.REPORT, data.block45.REPORT, tiles.REPORT, normalized.REPORT)
    reserved = [r for d in prior for r in base.read(d / "protocol.json")["archive_windows"]]
    fixture = base.read(tiles.REPORT / "training_windows.json")["shape_probe_sources"]
    reserved += [fixture["b1_pg19"], *fixture["b2_c4"]]
    reserved += [r for ws in base.read(latest)["windows"].values() for r in ws]
    hashes = {r["source_sha256"] for r in reserved}
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    training = data.data
    with patch.multiple(training, SALT=SALT, C4_PER_PART=8):
        _, web, c4_origin = training.c4_windows(tokenizer, reserved)
    with patch.multiple(training.robust.data, SALT=SALT, PG_FIT=0, PG_CHECK=16):
        books, book_sha, book_size = training.robust.data.pg_documents(tokenizer)
    books = [r for r in books["check"] if r["source_sha256"] not in hashes]
    if len(books) < 10 or len(web) != 8 or len(old_rows) != 40:
        raise ValueError("Insufficient untouched official TRAIN documents for exact FP32 confirmation")
    short = [r | {"ids": r["ids"][:n + 1]} for part in (books, web) for r, n in zip(part, LENGTHS)]
    long = []
    for row in books[8:]:
        raw = training.robust.data.download(row["source"])
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError("A frozen source PG19 TRAIN book changed")
        text = raw.decode("utf-8-sig")
        left = min(row["character_offset"], len(text) // 3)
        n = (1023, 1535)[len(long)]
        ids = tokenizer.encode(text[left:left + 16384], add_special_tokens=False).ids[:n + 1]
        if len(ids) == n + 1:
            long.append(row | {"ids": ids, "character_offset": left})
        if len(long) == 2:
            break
    if len(long) != 2:
        raise ValueError("Missing long independent PG19 TRAIN windows")
    files = (latest, training.c4.SOURCE, *c4_origin, *(p / "protocol.json" for p in prior))
    return short + long, book_sha, book_size, {str(f): shared.sha256(f) for f in files}


def freeze(devices):
    loose = base.read(tiles.REPORT / "protocol.json")
    strict = base.read(normalized.REPORT / "protocol.json")
    terminal = base.read(normalized.REPORT / "outcome.json")
    observed = base.read(normalized.REPORT / "native_exact_witness.json")
    if terminal["archive_check_pass"] or not terminal["finished"] or any(
            v["active_bf16_values_changed"] for v in observed["local_k"].values()):
        raise ValueError("Expected a closed expanded normalized-only experiment with exact active K on TRAIN")
    prior = loose["archive_windows"] + strict["archive_windows"]
    files = (Path(__file__), Path(normalized.__file__), Path(tiles.__file__), Path(bounded.__file__), Path(gains.__file__),
             PARENT / tiles.MANIFEST, PARENT / "overlay.json", shared.REPORT / "protocol.json", tiles.REPORT / "protocol.json",
             tiles.REPORT / "training_windows.json", normalized.REPORT / "protocol.json", normalized.REPORT / "outcome.json",
             normalized.REPORT / "native_exact_witness.json")
    invariant = {"source_sha256": {str(p): shared.sha256(p) for p in files}, "devices": list(map(str, devices)),
                 "parent_parameters": loose["parent_parameters"], "minimum_physical_rows_saved": tiles.MIN_NET_ROWS,
                 "new_gradient_steps": 0, "frozen_closed_train_windows_for_selection": len(prior),
                 "rule": "Use the same fixed direct/diagonal weight-side candidates and native B1/B2 shape inputs. "
                         "Also probe every hidden input from both previously closed TRAIN trials. On identical real BF16 "
                         "inputs require exact active K output bits and exact FP32 variance-plus-epsilon operand bits "
                         "before rsqrt. Freeze largest physically narrowed eligible bank with at least 13 net rows; "
                         "deploy once for a fresh aggregate with both exact local checks and the unchanged native full-model "
                         "archive limits before the original cold development and official held/utility gates.",
                 "archive_gate": loose["training_archive_gate"]}
    p = REPORT / "protocol.json"
    if p.exists():
        old = base.read(p)
        if any(old[k] != v for k, v in invariant.items()):
            raise ValueError("The original FP32 variance input screen changed")
        return old, prior
    independent, list_sha, list_size, records = prospective(prior)
    invariant |= {"archive_windows": independent, "pg19_train_catalog_sha256": list_sha,
                  "pg19_train_catalog_count": list_size, "identity_sources_sha256": records}
    shared.save(p, invariant)
    return invariant, prior


def variance(projected, epsilon):
    return projected.to(torch.float32).pow(2).mean(-1, keepdim=True) + epsilon


class VarianceInputs(nn.Module):
    """Expose active proof words, placing exact FP32 denom into every active lane."""

    def __init__(self, original):
        super().__init__()
        self.epsilon = original.variance_epsilon

    def forward(self, projected):
        return variance(projected, self.epsilon).expand_as(projected)


def exact_operands(proposed, metric, reference, inputs):
    shapes, active_total, variance_total = {}, 0, 0
    for name, hidden in inputs:
        active_old, den_old = reference[name]
        new = proposed(hidden)
        active = new.index_select(-1, proposed.keep)
        if diff := bounded.bit_changes(active_old, active):
            return {"pass": False, "active_mismatch_shape": name, "active_bf16_values_changed": diff}
        den = variance(new, metric.epsilon)
        if not torch.equal(den_old[..., :1], den):
            return {"pass": False, "denominator_mismatch_shape": name,
                    "fp32_variance_plus_epsilon_changed": int(den_old[..., :1].ne(den).sum())}
        active_total += active.numel()
        variance_total += den.numel()
        shapes[name] = den.numel()
    return {"pass": True, "active_bf16_values_checked": active_total, "active_bf16_values_changed": 0,
            "normalized_bf16_values_changed": 0, "normalized_bf16_values_compared": active_total,
            "maximum_normalized_absolute_change": 0.0, "fp32_variance_plus_epsilon_checked": variance_total,
            "fp32_variance_plus_epsilon_changed": 0, "fp32_equal_per_shape": shapes}


@torch.inference_mode()
def screen(plan, closed, devices):
    print("Cold block45 parent for exact FP32 denominator preflight", flush=True)
    model = gains.load_candidate(PARENT, devices)
    sources = base.read(tiles.REPORT / "training_windows.json")["shape_probe_sources"]
    with shared.olmo_layer_rope(model):
        shape = tiles.native_inputs(model, sources)
        independent = normalized.more_inputs(model, closed)
    choices, values, attempts = {}, {}, {}
    with patch.multiple(tiles, probes=normalized.expanded, measure_local=exact_operands):
        for depth, layer in enumerate(model.model.layers):
            if depth == data.block45.DEPTH:
                continue
            with patch.object(layer.self_attn, "k_norm", VarianceInputs(layer.self_attn.k_norm)):
                info, w, reports = tiles.probe_layer(layer, (shape.pop(depth), independent.pop(depth)))
            if reports:
                attempts[str(depth)] = reports
            if info is not None:
                choices[str(depth)] = info
                values[bounded.weight_name(depth)] = w
                print("Exact FP32 variance plus epsilon", depth, info["net_rows_removed"], info["new_diagonal"], flush=True)
    del model, independent, shape
    gc.collect()
    torch.cuda.empty_cache()
    count = sum(item["net_rows_removed"] for item in choices.values())
    decision = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "rows_removed": count,
                "shape_pass": count >= tiles.MIN_NET_ROWS, "k_layers": choices, "attempted_native_shapes": attempts,
                "physical_parameters": plan["parent_parameters"] - count * 5120}
    shared.save(REPORT / "preflight_selection.json", decision)
    print("Frozen exact FP32 variance bank", count, decision["physical_parameters"], flush=True)
    return decision, values


def exact_witness(model, plan):
    changes = {d: 0 for d in plan["k_layers"]}
    native = bounded.parent_projection

    def watch(candidate, selected, source):
        old = native(candidate, selected, source)
        depth = next(d for d in plan["k_layers"] if model.model.layers[int(d)].self_attn.k_proj is candidate)
        epsilon = model.model.layers[int(depth)].self_attn.k_norm.variance_epsilon

        def count(_, args, result):
            a = variance(result, epsilon)
            b = variance(candidate(args[0]), epsilon)
            changes[depth] += int(a.ne(b).sum())

        old.register_forward_hook(count)
        return old

    try:
        with patch.object(bounded, "parent_projection", watch):
            bounded.witness(model, plan)
    except bounded.ArchiveRejected:
        path = REPORT / "native_exact_witness.json"
        shared.save(path, base.read(path) | {"fp32_variance_plus_epsilon_changes": changes})
        raise
    path = REPORT / "native_exact_witness.json"
    result = base.read(path)
    passed = result["passed_training_archive"] and not any(changes.values())
    shared.save(path, result | {"passed_training_archive": passed, "fp32_variance_plus_epsilon_changes": changes})
    if not passed:
        raise bounded.ArchiveRejected("Fresh native TRAIN FP32 variance parity was not exact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", v) for v in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for name in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lease = scope.enter_context(name.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, closed = freeze(devices)
        selection = REPORT / "preflight_selection.json"
        chosen, values = (base.read(selection), None) if selection.exists() else screen(plan, closed, devices)
        if chosen["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("Frozen variance-exact bank no longer agrees with the source lock")
        if not chosen["shape_pass"]:
            shared.save(REPORT / "outcome.json", {"physical_minimum_reached": False, "archive_check_pass": False,
                                                  "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})
            return
        with patch.multiple(tiles, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
            if not (REPORT / "construction.json").exists():
                tiles.export(chosen, values if values is not None else tiles.restore_frozen_weights(chosen))
            if not (REPORT / "physical_audit.json").exists():
                tiles.audit(chosen)
        complete = plan | {"k_layers": chosen["k_layers"], "physical_parameters": chosen["physical_parameters"]}
        result = REPORT / "native_exact_witness.json"
        try:
            if result.exists() and not base.read(result)["passed_training_archive"]:
                raise bounded.ArchiveRejected("The exact variance TRAIN gate was already rejected")
            with patch.multiple(bounded, PARENT=PARENT, REPORT=REPORT, OUT=OUT, ROLE=ROLE), patch.multiple(
                    gains.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                    load_packed=gains.load_candidate, witness=exact_witness):
                gains.packed.run(complete, devices)
        except bounded.ArchiveRejected:
            shared.save(REPORT / "outcome.json", {"archive_check_pass": False, "selected": None,
                                                  "independent_pass": False, "original_utility": None, "finished": True})


if __name__ == "__main__":
    main()

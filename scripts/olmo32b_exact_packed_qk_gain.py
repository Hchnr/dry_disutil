"""Store only the live OLMo 32B Q/K gains while preserving native RMSNorm arithmetic."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

import olmo32b_k_orphan_energy as source
import olmo32b_rank128_c4_low_data as accepted
from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint

base, shared, first, anchors = source.base, source.shared, source.first, source.anchors
prior = source.prior
PARENT = accepted.OUT / accepted.ROLE
PARENT_REPORT = accepted.REPORT / accepted.ROLE
REPORT = accepted.REPORT.with_name("exact_packed_qk_gain")
OUT = accepted.OUT.with_name(REPORT.name)
ROLE = "rank128_4096_exact_packed_qk_gain"
MANIFEST = source.MANIFEST
SIDES = ("q", "k")
SAVE = 128236
PARENT_PARAMS = 30792573184
TARGET = PARENT_PARAMS - SAVE
NORMAL_LOADER = anchors.load
NATIVE_WIDTH_LOADER = first.work.loader


class PackedGainRMSNorm(nn.Module):
    """Keep active BF16 gains and materialize the original temporary affine vector."""

    def __init__(self, projection, epsilon):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(projection.keep.numel(), device="meta", dtype=torch.bfloat16))
        self.out_features = projection.out_features
        self.variance_epsilon = epsilon
        self.register_buffer("keep", projection.keep, persistent=False)

    def dense_weight(self):
        return self.weight.new_zeros(self.out_features).index_copy_(0, self.keep.to(self.weight.device), self.weight)

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.dense_weight() * hidden_states).to(input_dtype)


def attrs(layer, side):
    attention = layer.self_attn
    return getattr(attention, f"{side}_proj"), getattr(attention, f"{side}_norm")


def load_packed(folder, devices):
    """Strictly open the independent compact bundle and share the projection mask buffer."""
    folder = Path(folder)
    manifest = base.read(folder / MANIFEST)
    if manifest.get("exact_packed_qk_gain") != {"fill": "+0_BF16", "sides": list(SIDES), "mask": "qk_projection_keep"}:
        raise ValueError("Missing exact compact Q/K gain representation")
    install_original = NATIVE_WIDTH_LOADER.install_compact_projections

    def install(model, plans):
        install_original(model, plans)
        for layer in model.model.layers:
            for side in SIDES:
                projection, norm = attrs(layer, side)
                setattr(layer.self_attn, f"{side}_norm", PackedGainRMSNorm(projection, norm.variance_epsilon))

    def validate(model, names):
        if set(names) != set(SIDES):
            raise ValueError("Both compact Q/K sides must be present")
        for layer in model.model.layers:
            for side in SIDES:
                projection, norm = attrs(layer, side)
                if (norm.out_features != projection.out_features or not norm.keep.equal(projection.keep)
                        or norm.weight.numel() != norm.keep.numel() or not norm.weight.isfinite().all()):
                    raise ValueError("Stored gain bytes do not match the original compact projection mask")

    with patch.multiple(NATIVE_WIDTH_LOADER, install_compact_projections=install, validate_compact_gains=validate):
        model = NORMAL_LOADER(folder, devices)
    for layer in model.model.layers:
        for side in SIDES:
            projection, norm = attrs(layer, side)
            norm.keep = projection.keep
            if norm.keep.device != norm.weight.device:
                raise ValueError("The shared projection mask is not on the owning device")
    return model


def layout(projections):
    for side, total in (("q", 5120), ("k", 1024)):
        for i, record in enumerate(projections[side]):
            yield f"model.layers.{i}.self_attn.{side}_norm.weight", total, record["keep"]


def freeze(devices):
    checkpoint = base.read(PARENT / MANIFEST)
    qual = base.read(accepted.REPORT / "outcome.json")
    if (checkpoint["physical_parameters"] != PARENT_PARAMS or qual !=
            {"selected": accepted.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True}):
        raise ValueError("The smallest independently qualified rank128 baseline changed")
    overlay = base.read(PARENT / "overlay.json")
    count = sum(total - len(keep) for _, total, keep in layout(overlay["projections"]))
    if count != SAVE:
        raise ValueError("Exact mask saving changed")
    reference = source.REPORT / "protocol.json"
    original_tokens = base.read(reference)["archive"]
    windows = {domain: [r["ids"] for r in seq] for domain, seq in original_tokens.items()}
    sources = [Path(__file__), Path(source.__file__), Path(anchors.__file__), Path(NATIVE_WIDTH_LOADER.__file__),
               accepted.REPORT / "outcome.json", accepted.REPORT / "physical_axis_audit.json",
               PARENT_REPORT / "original_utility/quality_gate_decisions.json", reference,
               PARENT / MANIFEST, PARENT / first.INDEX, PARENT / "overlay.json", PARENT / "tokenizer.json",
               shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json"]
    plan = {
        "devices": list(map(str, devices)), "source_sha256": {str(p): shared.sha256(p) for p in sources},
        "inherited_qualified_parent": str(PARENT), "physical_parent_parameters": PARENT_PARAMS,
        "physical_parameters": TARGET, "physically_removed_bf16_gain_values": SAVE,
        "trainable_weight_bytes_removed": 2 * SAVE, "new_calibration_forwards": 0,
        "new_corpus_scans": 0, "native_archive_parity_only": windows,
        "mask_rule": "Use existing physical projection keep indices. Remove all discarded q_norm/k_norm "
                     "BF16 gains exactly equal to +0 binary16. Preserve all other tensors and mathematical operations. "
                     "Expanded weights are temporary, historical projection keep storage is reused and no new "
                     "position metadata or persistent full tensor is introduced.",
        "gate": "Require exact dense reconstruction for every gain and exact native Q/K outputs, final states "
                "and full logits on fixed train archive witnesses, then original three development language panels, "
                "three independent language panels if admitted, and original 60 Wiki plus 5,934 utility.",
    }
    path = REPORT / "protocol.json"
    if path.exists():
        if base.read(path) != plan:
            raise ValueError("The exact representation lock changed")
    else:
        shared.save(path, plan)
    return plan


def changes():
    overlay = base.read(PARENT / "overlay.json")
    index = base.read(PARENT / first.INDEX)["weight_map"]
    replacements = {}
    with ExitStack() as scope:
        files = {shard: scope.enter_context(safe_open(PARENT / shard, framework="pt", device="cpu"))
                 for shard in sorted({index[k] for k, _, _ in layout(overlay["projections"])})}
        for key, full, keep in layout(overlay["projections"]):
            original = files[index[key]].get_tensor(key)
            if original.shape != (full,) or original.dtype != torch.bfloat16:
                raise ValueError("Unexpected native normalization weight")
            packed = original[keep].contiguous()
            restored = torch.zeros_like(original)
            restored[keep] = packed
            if not exact(original, restored):
                raise ValueError("The original discarded gain is not a BF16 positive zero")
            replacements[key] = packed
    return overlay, index, replacements


def build():
    exporter = prior.previous.exporter
    original, index, changed = changes()
    stage = OUT / ".packed_stage"
    final = OUT / ROLE
    if not final.exists():
        dest = stage / ROLE
        if not dest.exists():
            with patch.multiple(exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                exporter.export({"parameters": TARGET}, changed, original["ffn_widths"])
        manifest = base.read(dest / MANIFEST)
        shared.save(dest / MANIFEST, manifest | {"exact_packed_qk_gain":
                    {"fill": "+0_BF16", "sides": list(SIDES), "mask": "qk_projection_keep"}})
        dest.rename(final)
    for key, value in changed.items():
        with safe_open(final / index[key], framework="pt", device="cpu") as shard:
            if not exact(value, shard.get_tensor(key)):
                raise ValueError("Stored packed gain is not the retained BF16 source")
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "manifest_sha256": shared.sha256(final / MANIFEST),
        "changed_tensors": sorted(changed), "rewritten_shards": sorted({index[k] for k in changed}),
    })


def audit():
    folder = OUT / ROLE
    receipt = base.read(REPORT / "construction.json")
    original, index, data = changes()
    if (base.read(folder / "overlay.json")["projections"] != original["projections"] or
            receipt["manifest_sha256"] != shared.sha256(folder / MANIFEST)):
        raise ValueError("Projected positions changed")
    with ExitStack() as scope, patch.object(prior.previous, "PARENT", PARENT):
        parent = verified_checkpoint(PARENT, scope)
        compact = verified_checkpoint(folder, scope)
        n = compact.parameter_count()
        if parent.parameter_count() != PARENT_PARAMS or n != TARGET:
            raise ValueError("The fixed compact parameter budget failed")
        unchanged, tensors = remaining_tensors(folder, parent, compact, receipt)
        if any(not exact(w, compact.tensor(k)) for k, w in data.items()):
            raise ValueError("Packed weights differ from exact source active gains")
        for name in ("tokenizer.json", first.LAYOUT, index["lm_head.weight"]):
            if not (folder / name).samefile(PARENT / name):
                raise ValueError("The rank128 output head or vocabulary changed")
    shared.save(REPORT / "physical_audit.json", {
        "construction_sha256": shared.sha256(REPORT / "construction.json"), "parent_parameters": PARENT_PARAMS,
        "physical_parameters": n, "dense_gain_tensors_exactly_reconstructed": len(data),
        "actual_bf16_parameters_saved": SAVE, "bf16_tensor_bytes_saved": 2 * SAVE,
        "unchanged_hardlinked_files": unchanged, "unchanged_tensors_in_rewritten_files": tensors,
    })


@contextmanager
def dense_gains_for_witness(model):
    with ExitStack() as scope:
        for layer in model.model.layers:
            for side in SIDES:
                _, packed = attrs(layer, side)
                dense = Olmo3RMSNorm(0, eps=packed.variance_epsilon)
                dense.weight = nn.Parameter(packed.dense_weight(), requires_grad=False)
                scope.enter_context(patch.object(layer.self_attn, f"{side}_norm", dense.eval()))
        yield


def witness(model, plan):
    device = model.get_input_embeddings().weight.device
    norms = {}
    for layer_id, layer in enumerate(model.model.layers):
        for side in SIDES:
            head, candidate = attrs(layer, side)
            old = Olmo3RMSNorm(0, eps=candidate.variance_epsilon)
            old.weight = nn.Parameter(candidate.dense_weight(), requires_grad=False)
            ids = torch.arange(3 * candidate.out_features, device=candidate.weight.device, dtype=torch.float32)
            probe = ((ids % 17 - 8) / 8).reshape(3, candidate.out_features).bfloat16()
            if not exact(old(probe), candidate(probe)) or candidate.keep.data_ptr() != head.keep.data_ptr():
                raise ValueError("Packed gains changed stock RMSNorm outputs or duplicated index storage")
            norms[f"{layer_id}_{side}"] = probe.numel()
    windows = {}
    for name, rows in plan["native_archive_parity_only"].items():
        tokens = torch.tensor(rows, device=device)
        packed = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        with dense_gains_for_witness(model):
            dense = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        a, b = model.lm_head(dense), model.lm_head(packed)
        if not (exact(dense, packed) and exact(a, b)):
            raise ValueError("The exact representation changed native BF16 hidden states or vocabulary logits")
        windows[name] = {"input_positions": tokens.numel(), "identical_state_values": dense.numel(),
                         "identical_full_vocabulary_logits": a.numel()}
        del packed, dense, a, b
    shared.save(REPORT / "native_exact_witness.json", {
        "all_norm_probe_values_identical": sum(norms.values()), "module_counts": len(norms), "windows": windows,
        "shared_projection_keep": True, "calibration_used": False,
    })


def paired(scoring, held):
    paths = {"development": {task: Path("development") / f"{task}.jsonl" for task in shared.TASKS},
             "independent": {task: Path("holdout") / f"{task}.jsonl" for task in held if task in scoring["holdout_settings"]}}
    paths["development"]["fresh_c4"] = Path("fresh_c4.jsonl")
    result = {phase: {task: shared.compare(PARENT_REPORT / file, REPORT / ROLE / file)
                      for task, file in files.items()} for phase, files in paths.items()}
    shared.save(REPORT / "paired_language.json", result)


@torch.inference_mode()
def run(plan, devices):
    if (REPORT / "outcome.json").exists() and base.read(REPORT / "outcome.json").get("finished"):
        return
    if not (REPORT / "construction.json").exists():
        build()
    record = base.read(REPORT / "construction.json")
    if (record["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
            record["manifest_sha256"] != shared.sha256(OUT / ROLE / MANIFEST)):
        raise ValueError("The physical archive no longer matches the lock")
    package, report = OUT / ROLE, REPORT / ROLE
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    model = load_packed(package, devices)
    with shared.olmo_layer_rope(model):
        if not (REPORT / "native_exact_witness.json").exists():
            witness(model, plan)
        if not (report / "admission.json").exists():
            with patch.object(prior.evaluator, "REPORT", REPORT):
                prior.evaluator.native_development(model, ROLE, tokenizer, scoring)
        admitted = base.read(report / "admission.json")["admitted"]
        held = {}
        if admitted:
            if not (report / "holdout.json").exists():
                with patch.object(shared, "REPORT", REPORT):
                    shared.save(report / "holdout.json", shared.evaluate(model, tokenizer, scoring, ROLE, "holdout"))
            held = base.read(report / "holdout.json")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    paired(scoring, held)
    independent = len(held) == 3 and all(v["passes_2pct"] for v in held.values())
    quality = None
    if independent:
        with patch.object(anchors, "load", load_packed), patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([ROLE], devices)
        quality = base.read(report / "original_utility/quality_gate_decisions.json")[ROLE]["qualification"]
    shared.save(REPORT / "outcome.json", {"selected": ROLE if admitted else None, "independent_pass": independent,
                                        "original_utility": quality, "finished": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    stage = cli.parse_args().stage
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    plan = freeze(devices)
    print("Frozen exact Q/K gains", shared.sha256(REPORT / "protocol.json"), flush=True)
    if stage == "audit":
        torch.set_num_threads(4)
        audit()
    elif stage == "run":
        with ExitStack() as scope:
            for path in [REPORT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)]:
                lock = scope.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)

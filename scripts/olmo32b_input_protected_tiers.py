"""Thin the lowest-disturbance folded inputs while retaining exact protected coefficients."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F

import olmo32b_input_frequency_rank359 as earlier
from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint

packed, archived = earlier.packed, earlier.archived
base, shared, first, anchors, prior = earlier.base, earlier.shared, earlier.first, earlier.anchors, earlier.prior
PARENT, PARENT_REPORT = earlier.PARENT, earlier.PARENT_REPORT
REPORT = packed.REPORT.with_name("input_protected_tiers")
OUT = packed.OUT.with_name(REPORT.name)
ROLE = "rank128_packed_input_protected_tiers"
PARENT_STATIC = first.work.OUT / "context_metric_refit" / "static_refit" / "embedding_common.safetensors"
MANIFEST, BASIS, COEF = earlier.MANIFEST, earlier.BASIS, earlier.COEF
EDGE, TAIL, RANK, ANCHORS = earlier.EDGE, earlier.TAIL, earlier.OLD_RANK, earlier.ANCHORS
DROP, THIN = 32, 12288
FULL = TAIL - THIN
COLUMNS = RANK + ANCHORS
SAVE = DROP * THIN
TARGET = packed.TARGET - SAVE
OLD_MULTI = first.multi.MultiInput


class TieredInput(OLD_MULTI):
    """Present the original GEMM shape while storing only the retained coefficients."""

    def __init__(self, exact_weight, basis, coefficients, layout, parents, gain, extra, routing):
        super().__init__(exact_weight, basis, coefficients, layout, parents, gain, extra)
        self.register_buffer("tier_routing", routing, persistent=False)

    def forward(self, input_ids):
        rows = self.logical_rows[input_ids.flatten()]
        edge = len(self.weight)
        values = F.embedding(rows.clamp_max(edge - 1), self.weight)
        positions = (rows >= edge).nonzero().flatten()
        tail = rows[positions] - edge
        routing = self.tier_routing[tail]
        full = self.coefficients[:FULL * COLUMNS].view(FULL, COLUMNS)
        thin = self.coefficients[FULL * COLUMNS:].view(THIN, COLUMNS - DROP)
        coefficients = full[routing.clamp_max(FULL - 1)]
        thinner = (routing >= FULL).nonzero().flatten()
        coefficients[:, :DROP].index_fill_(0, thinner, 0)
        coefficients[:, DROP:].index_copy_(0, thinner, thin[routing[thinner] - FULL])
        residual = F.linear(coefficients[:, :-ANCHORS], self.basis.T).float()
        first = F.embedding(self.parents[tail], self.weight).float() * self.gain[tail, None].float()
        rest = (F.embedding(self.extra[tail], self.weight).float() * coefficients[:, -ANCHORS:, None].float()).sum(1)
        values.index_copy_(0, positions, (residual + first + rest).to(values.dtype))
        return values.view(*input_ids.shape, self.weight.shape[-1])


def load_tiers(folder, devices):
    folder = Path(folder)
    manifest = base.read(folder / MANIFEST)
    tiers = manifest["input_row_tiers"]
    thin = tiers["thin_rows"]
    if (tiers["drop_prefix_axes"] != DROP or len(thin) != THIN or thin != sorted(set(thin))
            or not 0 <= thin[0] <= thin[-1] < TAIL):
        raise ValueError("Invalid physical folded-input tier map")
    indices = torch.tensor(thin, device=devices[0], dtype=torch.long)
    mask = torch.ones(TAIL, dtype=torch.bool, device=devices[0])
    mask[indices] = False
    routing = torch.empty(TAIL, dtype=torch.long, device=devices[0])
    routing[mask] = torch.arange(FULL, device=devices[0])
    routing[indices] = torch.arange(FULL, TAIL, device=devices[0])

    def tiered(*args):
        model = TieredInput(*args, routing)
        if tuple(model.coefficients.shape) != (TAIL * COLUMNS - SAVE,):
            raise ValueError("Invalid physical tier coefficient array")
        return model

    with patch.object(first.multi, "MultiInput", side_effect=tiered):
        return packed.load_packed(folder, devices)


def freeze(devices):
    parent_lock = packed.REPORT / "outcome.json"
    if (base.read(parent_lock) != {"selected": packed.ROLE, "independent_pass": True,
                                  "original_utility": "pass", "finished": True}
            or not (PARENT / "embedding_common.safetensors").samefile(PARENT_STATIC)):
        raise ValueError("Expected the qualified parent and its original ordered static input basis")
    original = base.read(archived.REPORT / "protocol.json")["output_fit"]
    c4_train = archived.SOURCE
    refs = [Path(__file__), Path(packed.__file__), Path(earlier.__file__), Path(first.work.__file__),
            Path(first.multi.__file__), parent_lock, archived.REPORT / "protocol.json", c4_train,
            packed.PARENT / MANIFEST, PARENT / MANIFEST, PARENT / "embedding_indices.safetensors",
            packed.PARENT / "overlay.json", shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json"]
    prefixes = {"original": [row["ids"] for b in original.values() for row in b],
                "prior_c4_train_registry": [row["ids"] for row in base.read(c4_train)]}
    lengths = {k: sum(map(len, rows)) for k, rows in prefixes.items()}
    if lengths != {"original": 8192, "prior_c4_train_registry": 14144}:
        raise ValueError("Expected only established archive inputs, excluding gold labels")
    plan = {
        "sources_sha256": {str(p): shared.sha256(p) for p in refs}, "parent": str(PARENT),
        "devices": list(map(str, devices)), "physical_parameters": TARGET, "physical_parameter_savings": SAVE,
        "normal_input_rank": RANK, "thin_row_rank": RANK - DROP, "thin_count": THIN, "full_count": FULL,
        "new_calibration_forwards": 0, "new_corpus_scans": 0, "prior_train_positions_counted_cpu_only": lengths,
        "selection": "Keep the parent's static basis exactly as ordered. Fit surviving coordinates against the "
                     "existing folded residual. Exclude any tail row appearing as an input in the frozen train ID archives. "
                     "Rank the others by realized post-BF16 first-layer metric perturbation divided by their original "
                     "post-BF16 embedding energy in the same metric, ties by original row offset. Select the lowest "
                     "12,288 rows. Freeze 32 absent leading basis directions from existing ascending static spectrum "
                     "ordering; do not use any development token or result. Every unselected coefficient array and all "
                     "four reference coefficients remain BF16-bit identical.",
        "qualification": "Cold strictly native load and staged original developer, independent and final downstream "
                         "quality gates. Prior rank359 global failure motivates per-row exact retention. No new axis "
                         "dose is derived from that held-out outcome.",
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The protected input tier experiment changed")
    else:
        shared.save(lock, plan)
    return [row for group in prefixes.values() for row in group]


def observed_tails(windows, layout, device):
    training = torch.tensor([i for row in windows for i in row], dtype=torch.long)
    return (torch.bincount(training, minlength=len(layout))[layout.long().argsort()[EDGE:]]).to(device)


def projected_candidates(device, archives):
    b, coef, layout = earlier.read_embeds(PARENT, device)
    if b.shape != (RANK, earlier.WIDTH) or coef.shape != (TAIL, COLUMNS):
        raise ValueError("The parent no longer carries the expected input basis")
    ix = load_file(PARENT / "embedding_indices.safetensors", device=str(device))
    freq = observed_tails(archives, layout, device)
    cfg, overlay = [base.read(packed.PARENT / n) for n in ("config.json", "overlay.json")]
    with first.work.loader.TensorShards(packed.PARENT, first.work.loader.source_index(packed.PARENT)) as src:
        M, _, _, _ = first.work.first_metric(src, cfg, overlay["projections"], device)
    L = torch.linalg.cholesky(M)
    w = b.float() @ L
    sub = w[DROP:]
    small = torch.linalg.cholesky(sub @ sub.T)
    new = torch.cholesky_solve((coef[:, :-ANCHORS].float() @ (w @ sub.T)).T, small).T.bfloat16()
    zeros_expanded = F.pad(new, (DROP, 0))
    with safe_open(PARENT / "embedding_common.safetensors", framework="pt", device="cpu") as f:
        base_weight = f.get_tensor("model.embed_tokens.weight").to(device)
        gain = f.get_tensor("model.embed_tokens.gain").to(device)
    err, norm = [], []
    for i in range(0, TAIL, 256):
        s = slice(i, min(i + 256, TAIL))
        first_anchor = base_weight[ix["parents"][s].long()].float() * gain[s, None].float()
        extra = base_weight[ix["extra"][s].long()].float()
        rest = (extra * coef[s, -ANCHORS:, None].float()).sum(1)
        old = (F.linear(coef[s, :-ANCHORS], b.T).float() + first_anchor + rest).bfloat16().float()
        candidate = (F.linear(zeros_expanded[s], b.T).float() + first_anchor + rest).bfloat16().float()
        err.append(((candidate - old) @ L).square().sum(1))
        norm.append((old @ L).square().sum(1))
    error = torch.cat(err)
    energy = torch.cat(norm)
    risk = (error / energy.clamp_min(1e-16)).masked_fill(freq > 0, torch.inf)
    thin = risk.argsort(stable=True)[:THIN].sort().values
    if not risk[thin].isfinite().all():
        raise ValueError("Not enough archive-unobserved rows for the fixed thin tier")
    mask = torch.ones(TAIL, dtype=torch.bool, device=device)
    mask[thin] = False
    stored = torch.cat((coef[mask].flatten(), torch.cat((new[thin], coef[thin, -ANCHORS:]), dim=1).flatten()))
    return stored.cpu().contiguous(), thin.cpu().tolist(), {
        "observed_archive_folded_positions_protected": int(freq.sum()),
        "observed_distinct_folded_ids_protected": int((freq > 0).sum()),
        "thin_max_relative_squared_metric_perturbation": float(risk[thin].max()),
        "thin_median_relative_squared_metric_perturbation": float(risk[thin].median()),
        "metric_perturbation_total_over_full_tail_energy": float(error[thin].sum() / energy.sum()),
    }


def build(archives, device):
    coefficients, thin, detail = projected_candidates(device, archives)
    overlay = base.read(PARENT / "overlay.json")
    stage = OUT / ".tier_stage"
    path = OUT / ROLE
    if not path.exists():
        temporary = stage / ROLE
        if not temporary.exists():
            with patch.multiple(prior.previous.exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                prior.previous.exporter.export({"parameters": TARGET}, {COEF: coefficients}, overlay["ffn_widths"])
        manifest = base.read(temporary / MANIFEST)
        shared.save(temporary / MANIFEST, manifest | {"input_row_tiers": {"drop_prefix_axes": DROP, "thin_rows": thin}})
        temporary.rename(path)
    weight_map = base.read(path / first.INDEX)["weight_map"]
    with safe_open(path / weight_map[COEF], framework="pt", device="cpu") as f:
        if not exact(coefficients, f.get_tensor(COEF)):
            raise ValueError("Saved physical candidate changed its BF16 coefficients")
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "manifest_sha256": shared.sha256(path / MANIFEST),
        "changed_tensors": [COEF], "rewritten_shards": [weight_map[COEF]], "diagnostics": detail,
    })
    print("Sealed protected input tiers", TARGET, detail, flush=True)


def audit():
    receipt = base.read(REPORT / "construction.json")
    path = OUT / ROLE
    manifest = base.read(path / MANIFEST)
    thin = torch.tensor(manifest["input_row_tiers"]["thin_rows"])
    mask = torch.ones(TAIL, dtype=torch.bool)
    mask[thin] = False
    with ExitStack() as scope, patch.object(prior.previous, "PARENT", PARENT):
        original = verified_checkpoint(PARENT, scope)
        candidate = verified_checkpoint(path, scope)
        count = candidate.parameter_count()
        old = original.tensor(COEF)
        new = candidate.tensor(COEF)
        if (count != TARGET or original.parameter_count() - count != SAVE or
                not exact(old[mask], new[:FULL * COLUMNS].view(FULL, COLUMNS)) or
                not exact(old[thin, -ANCHORS:], new[FULL * COLUMNS:].view(THIN, COLUMNS - DROP)[:, -ANCHORS:])):
            raise ValueError("A protected row, input anchor or physical parameter count changed")
        unchanged, other = remaining_tensors(path, original, candidate, receipt)
        for file in (first.LAYOUT, "tokenizer.json", "embedding_indices.safetensors",
                     original.index["lm_head.weight"], original.index[BASIS]):
            if not (path / file).samefile(PARENT / file):
                raise ValueError("Unexpected physical output, input basis, or vocabulary change")
    shared.save(REPORT / "physical_audit.json", {
        "construction_sha256": shared.sha256(REPORT / "construction.json"), "parameters": count,
        "saved_params": SAVE, "bit_exact_full_input_coefficient_rows": FULL, "thin_rows": THIN,
        "immutable_linked_files": unchanged, "other_tensors_in_rewritten_shards_exact": other,
    })


@torch.inference_mode()
def run(archives, devices):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    if not (REPORT / "construction.json").exists():
        build(archives, devices[0])
    receipt = base.read(REPORT / "construction.json")
    path, report = OUT / ROLE, REPORT / ROLE
    if (receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
            receipt["manifest_sha256"] != shared.sha256(path / MANIFEST)):
        raise ValueError("Frozen candidate source or package changed")
    if not (REPORT / "physical_audit.json").exists():
        audit()
    model = load_tiers(path, devices)
    scoring = base.read(shared.REPORT / "protocol.json")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    with shared.olmo_layer_rope(model):
        if not (report / "admission.json").exists():
            with patch.object(prior.evaluator, "REPORT", REPORT):
                prior.evaluator.native_development(model, ROLE, tokenizer, scoring)
        selected = base.read(report / "admission.json")["admitted"]
        held = {}
        if selected:
            if not (report / "holdout.json").exists():
                with patch.object(shared, "REPORT", REPORT):
                    shared.save(report / "holdout.json", shared.evaluate(model, tokenizer, scoring, ROLE, "holdout"))
            held = base.read(report / "holdout.json")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(earlier, REPORT=REPORT, ROLE=ROLE):
        earlier.language_pairs(scoring, held)
    passed = len(held) == 3 and all(v["passes_2pct"] for v in held.values())
    general = None
    if passed:
        with patch.object(anchors, "load", load_tiers), patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([ROLE], devices)
        general = base.read(report / "original_utility/quality_gate_decisions.json")[ROLE]["qualification"]
    shared.save(outcome, {"selected": ROLE if selected else None, "independent_pass": passed,
                          "original_utility": general, "finished": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    stage = cli.parse_args().stage
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    archives = freeze(devices)
    print("Frozen protected input tiers", shared.sha256(REPORT / "protocol.json"), flush=True)
    if stage == "run":
        with ExitStack() as scope:
            for d in devices:
                lease = scope.enter_context((base.ROOT.parent / f"cuda{d.index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(archives, devices)

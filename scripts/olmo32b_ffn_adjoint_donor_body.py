"""Physically shrink the 32B SwiGLU body using downstream-weighted donor folding."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from drydistill.query_compact import CompactProjection
import olmo32b_ffn_global_token_adjoint as native_gradient
import olmo32b_ffn_signed_teacher_residual as body
import olmo32b_rank192_archived_fit as released


base, shared, first, anchors, prior = released.base, released.shared, released.first, released.anchors, released.prior
REPORT = released.REPORT.with_name("ffn_adjoint_donor_body_1344")
OUT = released.OUT.with_name(REPORT.name)
PARENT = released.OUT / released.ROLES[1]
PARENT_REPORT = released.REPORT / released.ROLES[1]
ROLES = ("adjoint_donor_fold", "matched_adjoint_cut")
WIDTH, PACKET, MAX_PER_LAYER = prior.WIDTH, 16, 48
DEPTH_PACKETS = (8, 10, 11, 11, 12, 12, 12, 8)
REMOVED = PACKET * sum(DEPTH_PACKETS)
TARGET = released.TARGET - REMOVED * 3 * WIDTH
CONTEXT, TARGET_TOKENS, STRIDE = 640, 384, 4
DONORS, CANDIDATES, SEED = 768, 192, 371603
RIDGE, MAX_ALPHA, MAX_COLUMN_CHANGE = .02, 2.0, .125


def windows(domains):
    samples = []
    for domain, entries in domains.items():
        for document, entry in enumerate(entries):
            prefix = entry["ids"][:CONTEXT + 1]
            if len(prefix) != CONTEXT + 1:
                raise ValueError("A frozen training excerpt is shorter than the fixed replay span")
            samples.append({"domain": domain, "document": document, "ids": prefix})
    if len(samples) != 4 or {s["domain"] for s in samples} != {"pg19", "wiki"}:
        raise ValueError("Expected the original four documents and both original domains")
    return samples


def freeze(devices):
    earlier = released.REPORT / "protocol.json"
    chosen = released.REPORT / "outcome.json"
    approval = base.read(chosen)
    if (approval.get("selected"), approval.get("independent_pass"), approval.get("original_utility")) != (
            released.ROLES[1], True, "pass"):
        raise ValueError("The fixed 32B body experiment requires the previously qualified rank192 parent")
    original = base.read(earlier)
    rank = base.read(prior.REPORT / "protocol.json")
    archived = base.read(prior.previous.prior.rank.REPORT / "protocol.json")
    if original["output_fit"] != rank["output_fit"] or original["output_fit"] != archived["fit"]:
        raise ValueError("The archived OLMo32B FIT corpora disagree")
    refs = (Path(__file__), Path(released.__file__), Path(native_gradient.__file__), Path(body.__file__),
            Path(native_gradient.projection.__file__), Path(body.exporter.__file__), Path(first.__file__),
            earlier, chosen, prior.REPORT / "protocol.json", prior.previous.prior.rank.REPORT / "protocol.json",
            PARENT / prior.MANIFEST, PARENT / first.INDEX, PARENT / first.LAYOUT, PARENT / "overlay.json", PARENT / "tokenizer.json",
            PARENT_REPORT / "admission.json", PARENT_REPORT / "holdout.json", PARENT_REPORT / "original_utility/quality_gate_decisions.json",
            shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
            PARENT_REPORT / "fresh_c4.jsonl", *(PARENT_REPORT / "development" / f"{task}.jsonl" for task in shared.TASKS))
    plan = {
        "devices": list(map(str, devices)), "parent": str(PARENT), "roles_in_admission_order": list(ROLES),
        "physical_parameters": TARGET, "body_ffn_channels_removed": REMOVED, "packet_channels": PACKET,
        "net_packets_by_eight_layer_depth_group": list(DEPTH_PACKETS), "max_delete_per_layer": MAX_PER_LAYER,
        "fit": windows(original["output_fit"]), "check": windows(archived["check"]), "fit_context": CONTEXT,
        "fit_loss_targets_per_document": TARGET_TOKENS, "observed_positions_stride": STRIDE,
        "new_train_text_scans": 0, "new_model_calibration_examples": 0,
        "frozen_donor_pool": DONORS, "candidate_pool": CANDIDATES, "donor_seed": SEED,
        "donor_relative_ridge": RIDGE, "donor_scalar_cap": MAX_ALPHA, "donor_column_update_relative_cap": MAX_COLUMN_CHANGE,
        "fit_method": "Replay the first 641 archived tokens per frozen FIT document. Use the final 384 next-token "
                      "loss terms in a single exact native-matched backward per document. Measure actual FFN "
                      "down-input activations and down-output adjoints at every fourth position, including "
                      "prefix positions, without using any development targets or moving model weights. "
                      "Use the squared per-position NLL-adjoint response to rank candidate live channels "
                      "by equal-domain mean plus worst-domain risk. Donor support is disjoint from deletion.",
        "allocation": "On the 192 lowest original absolute-risk candidates per layer, compare 768 fixed "
                      "retained donor activations. Fit scalar substitution with per-token weight "
                      "(down_j^T NLL-adjoint)^2. For each FIT window, fit donor scalars from the other "
                      "windows and measure held-out weighted squared error. Use equal-domain mean/worst of "
                      "half cut risk and half weighted donor fit risk. Optimize nested 16-channel packets "
                      "by frozen depth-group budget, max 48 channels per layer. Both native arms use the "
                      "identical allocated masks and physical FFN widths.",
        "compensation": "The direct arm only drops complete BF16 SwiGLU coordinates. The folded arm uses "
                        "the same support and adjusts only selected surviving down-projection columns "
                        "by the removed columns times full-FIT scalars. Clip each scalar and each cumulative "
                        "donor update relative to the original native column norm; round the resulting "
                        "cap-bounded update once to BF16. No new tensors, optimizer steps or output rank change.",
        "gate": "Training CHECK is diagnostic only, using an independent already locked training window list. "
                "Run both native original development gates. Prefer an eligible folded candidate, then an "
                "eligible direct candidate. Only the preselected candidate reaches original independent "
                "language and original full 5,934-item utility, in that order, under the exact prior gates.",
        "source_sha256": {str(p): shared.sha256(p) for p in refs},
    }
    if (TARGET != base.read(PARENT / prior.MANIFEST)["physical_parameters"] - 20_643_840
            or REMOVED != 1344
            or base.read(PARENT_REPORT / "original_utility/quality_gate_decisions.json")[released.ROLES[1]]["qualification"] != "pass"):
        raise ValueError("The strong physical body budget or qualified parent changed")
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The frozen body sensitivity experiment changed")
    else:
        shared.save(lock, plan)
    return plan


def measure(model, documents):
    traces = [[] for _ in model.model.layers]
    proof = []
    device = model.get_input_embeddings().weight.device
    model.requires_grad_(False)
    for document in documents:
        ids = torch.tensor([document["ids"]], dtype=torch.long, device=device)
        with torch.no_grad():
            native, _ = native_gradient.logits(model, ids, False)
        pending = {}
        recorded = set()

        def watch(index, layer, stack):
            def capture(_module, args, output):
                activation = args[0][0, ::STRIDE].detach().contiguous().cpu()
                if not output.requires_grad:
                    raise ValueError("The actual SwiGLU projection lost the native token-loss adjoint")
                pending[index] = activation

                @torch.no_grad()
                def backward(gradient):
                    grad = gradient[0, ::STRIDE].detach().contiguous().cpu()
                    if len(grad) != len(pending[index]) or not grad.isfinite().all():
                        raise ValueError("Invalid sampled native FFN output adjoint")
                    traces[index].append((pending.pop(index), grad))
                    recorded.add(index)

                output.register_hook(backward)

            stack.callback(layer.mlp.down_proj.register_forward_hook(capture).remove)
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj):
                if isinstance(proj, CompactProjection):
                    stack.enter_context(patch.object(proj, "forward", lambda h, proj=proj:
                                                     native_gradient.projection.differentiable_projection(proj, h)))

        with ExitStack() as hooks, torch.enable_grad():
            for index, layer in enumerate(model.model.layers):
                watch(index, layer, hooks)
            tracked, inputs = native_gradient.logits(model, ids, True)
            if not tracked.detach().view(torch.int16).equal(native.view(torch.int16)):
                raise ValueError("The tracked forward changed original native BF16 logits")
            targets = ids[0, -TARGET_TOKENS:]
            loss = F.cross_entropy(tracked[0, -TARGET_TOKENS:].float(), targets)
            input_gradient = torch.autograd.grad(loss, inputs)[0]
            if pending or len(recorded) != len(model.model.layers) or not input_gradient.isfinite().all():
                raise ValueError("Missing a native exact downstream FFN adjoint")
            proof.append({"domain": document["domain"], "document": document["document"], "loss": float(loss.detach()),
                          "input_tokens": len(document["ids"]) - 1, "nll_targets": TARGET_TOKENS,
                          "sampled_native_ffn_positions": len(range(0, CONTEXT, STRIDE)),
                          "bitwise_equal_native_logits": tracked.numel()})
            del native, tracked, inputs, loss, input_gradient
        print("Exact native downstream adjoints", proof[-1], flush=True)
    return traces, proof


def reduce_documents(values, domains):
    equally = torch.stack([values[indices].mean(0) for indices in domains])
    return .5 * (equally.mean(0) + equally.amax(0))


def stable_fit(numerator, denominator):
    normal = denominator + RIDGE * denominator.mean(dim=-1, keepdim=True)
    return (numerator / normal.clamp_min(1e-28)).clamp(-MAX_ALPHA, MAX_ALPHA)


def score_layer(mlp, documents, domains, index):
    width = mlp.intermediate_size
    device = mlp.down_proj.weight.device
    weight = mlp.down_proj.weight.detach().float()
    torch_generator = torch.Generator().manual_seed(SEED + index)
    donor_ids = torch.randperm(width, generator=torch_generator)[:DONORS].sort().values.to(device)
    base = []
    for h, g in documents:
        activation, adjoint = h.to(device).float(), g.to(device).float()
        base.append(((adjoint @ weight) * activation).square().mean(0))
    direct = torch.stack(base)
    overall = reduce_documents(direct, domains)
    overall[donor_ids] = torch.inf
    candidates = overall.argsort(stable=True)[:CANDIDATES]
    down = weight[:, candidates].contiguous()
    moments = []
    for h, g in documents:
        act, adjoint = h.to(device).float(), g.to(device).float()
        cut = act[:, candidates]
        donor = act[:, donor_ids]
        risk = (adjoint @ down).square()
        num = (risk * cut).T @ donor
        den = risk.T @ donor.square()
        moments.append((num / len(act), den / len(act)))
    nums, dens = (torch.stack(items) for items in zip(*moments, strict=True))
    numerator, denominator = nums.sum(0), dens.sum(0)
    slopes = stable_fit(numerator[None] - nums, denominator[None] - dens)
    cut_risk = direct[:, candidates]
    residual = (cut_risk[..., None] - 2 * slopes * nums + slopes.square() * dens).clamp_min(0)
    best = reduce_documents(residual, domains).argmin(1)
    idx = torch.arange(len(candidates), device=device)
    paired_risk = residual[:, idx, best]
    joint = reduce_documents(.5 * (cut_risk + paired_risk), domains)
    selection = joint.argsort(stable=True)[:MAX_PER_LAYER]
    full = stable_fit(numerator, denominator)[idx, best]
    return {
        "cut": candidates[selection].cpu(), "donor": donor_ids[best[selection]].cpu(), "alpha": full[selection].cpu(),
        "objective": joint[selection].cpu(), "cut_risk": cut_risk[:, selection].cpu(),
        "cross_doc_compensation_risk": paired_risk[:, selection].cpu(),
    }


def allocate_layers(choices):
    selected = {}
    for group, budget in enumerate(DEPTH_PACKETS):
        table = {0: (0., ())}
        for i in range(8 * group, 8 * (group + 1)):
            scores = choices[i]["objective"].double()
            prices = [0.] + scores.cumsum(0)[PACKET-1::PACKET].tolist()
            after = {}
            for before, (cost, allocations) in table.items():
                for count, incremental in enumerate(prices):
                    combined = before + count
                    if combined <= budget and (combined not in after or cost+incremental < after[combined][0]):
                        after[combined] = cost+incremental, (*allocations, count)
            table = after
        for index, count in enumerate(table[budget][1], start=group*8):
            if count:
                selected[index] = {k: (v[..., :count*PACKET] if v.ndim == 2 else v[:count*PACKET])
                                   for k, v in choices[index].items()}
    if sum(len(item["cut"]) for item in selected.values()) != REMOVED:
        raise ValueError("Depth-constrained channel allocation has the wrong physical width")
    return selected


def replacements(model, selection, folded):
    changed, widths, details = {}, [], {}
    for index, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        if index not in selection:
            widths.append(mlp.intermediate_size)
            continue
        entry = selection[index]
        weight = mlp.down_proj.weight.detach()
        device = weight.device
        removed, donors, alpha = (entry[k].to(device) for k in ("cut", "donor", "alpha"))
        keep = torch.ones(mlp.intermediate_size, dtype=torch.bool, device=device)
        keep[removed] = False
        retained = keep.nonzero().flatten()
        down = weight.index_select(1, retained)
        if folded:
            touched, where = donors.unique(sorted=True, return_inverse=True)
            delta = weight.new_zeros((WIDTH, len(touched)), dtype=torch.float32)
            delta.index_add_(1, where, weight[:, removed].float() * alpha)
            original = weight[:, touched].float()
            scale = (MAX_COLUMN_CHANGE * original.norm(dim=0) / delta.norm(dim=0).clamp_min(1e-18)).clamp_max(1)
            marginal = (original + delta * scale).bfloat16()
            destinations = torch.searchsorted(retained, touched)
            if not retained[destinations].equal(touched):
                raise ValueError("A compensated donor does not survive the physical slice")
            down[:, destinations] = marginal
            actual_shift = (marginal.float() - original).norm(dim=0) / original.norm(dim=0).clamp_min(1e-18)
            details[str(index)] = {"donor_count": len(touched), "clamped_columns": int((scale<1).sum()),
                                   "max_actual_bf16_relative_column_shift": float(actual_shift.max())}
        prefix = f"model.layers.{index}.mlp"
        changed[f"{prefix}.gate_proj.weight"] = mlp.gate_proj.weight.detach()[retained].cpu().contiguous()
        changed[f"{prefix}.up_proj.weight"] = mlp.up_proj.weight.detach()[retained].cpu().contiguous()
        changed[f"{prefix}.down_proj.weight"] = down.cpu().contiguous()
        widths.append(len(retained))
    if sum(x.mlp.intermediate_size - y for x, y in zip(model.model.layers, widths, strict=True)) != REMOVED:
        raise ValueError("The actual native cut payload does not meet the exact body budget")
    return changed, widths, details


def build(model, plan):
    started = perf_counter()
    traces, witness = measure(model, plan["fit"])
    indices = [[i for i, row in enumerate(plan["fit"]) if row["domain"] == domain] for domain in ("pg19", "wiki")]
    fits = []
    for index, (layer, trace) in enumerate(zip(model.model.layers, traces, strict=True)):
        fits.append(score_layer(layer.mlp, trace, indices, index))
        if (index+1) % 8 == 0:
            print("Cross-validated adjoint-weighted donor choices", index+1, flush=True)
    del traces
    selection = allocate_layers(fits)
    picked = REPORT / "frozen_physical_selection.json"
    shared.save(picked, {"layers": {str(i): {k: v.tolist() for k, v in record.items()} for i, record in selection.items()},
                         "original_parent": str(PARENT), "fit_backward_witness": witness,
                         "fit_selection_seconds": perf_counter()-started,
                         "removed_channels": REMOVED, "gates_sha256": shared.sha256(REPORT / "protocol.json")})
    receipts = {}
    for role in ROLES:
        weights, widths, detail = replacements(model, selection, role == ROLES[0])
        with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={r: TARGET for r in ROLES}):
            receipt = prior.previous.export_or_check(PARENT, role, weights, widths)
        receipts[role] = receipt | {"widths": widths, "native_donor_changes": detail}
        del weights
        print("Physically stored", role, TARGET, len(receipt["rewritten_shards"]), flush=True)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "frozen_selection_sha256": shared.sha256(picked), "roles": receipts,
        "physical_swiglu_channels_removed": REMOVED,
        "training_native_forward_input_tokens": sum(q["input_tokens"] for q in witness),
        "fit_true_nll_targets": sum(q["nll_targets"] for q in witness),
        "fit_sampled_positions": sum(q["sampled_native_ffn_positions"] for q in witness),
        "new_corpus_inputs": 0, "fit_and_export_seconds": perf_counter()-started,
    })


def native_check(model, documents):
    device = model.get_input_embeddings().weight.device
    proof = []
    for row in documents:
        ids = torch.tensor([row["ids"]], dtype=torch.long, device=device)
        logits, _ = native_gradient.logits(model, ids, False)
        y = ids[0, -TARGET_TOKENS:]
        proof.append({"domain": row["domain"], "document": row["document"],
                      "nll": float(F.cross_entropy(logits[0, -TARGET_TOKENS:].float(), y)),
                      "targets": TARGET_TOKENS})
    return proof


def compare_development():
    comparisons = {}
    for task in (*shared.TASKS, "fresh_c4"):
        p = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        comparisons[task] = {role: shared.compare(PARENT_REPORT / p, REPORT / role / p) for role in ROLES}
        comparisons[task]["folded_vs_same_mask_cut"] = shared.compare(REPORT / ROLES[1] / p, REPORT / ROLES[0] / p)
    shared.save(REPORT / "paired_body_development.json", comparisons)


def run(plan, devices):
    output = REPORT / "outcome.json"
    if output.exists() and base.read(output)["finished"]:
        return
    model = anchors.load(PARENT, devices)
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    held = {}
    with shared.olmo_layer_rope(model):
        build_path = REPORT / "construction.json"
        if not build_path.exists():
            build(model, plan)
        build_receipt = base.read(build_path)
        if (build_receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or build_receipt["frozen_selection_sha256"] != shared.sha256(REPORT / "frozen_physical_selection.json")
                or any(build_receipt["roles"][r]["manifest_sha256"] != shared.sha256(OUT / r / prior.MANIFEST) for r in ROLES)):
            raise ValueError("A native body or its sole frozen selection changed")
        with torch.inference_mode(), patch.object(body, "OUT", OUT), patch.object(prior.evaluator, "REPORT", REPORT):
            check_path = REPORT / "training_check_native.json"
            if not check_path.exists():
                train_diagnostic = {"parent": native_check(model, plan["check"])}
                for role in ROLES:
                    with body.physical_variant(model, role, build_receipt["roles"][role], plan):
                        train_diagnostic[role] = native_check(model, plan["check"])
                shared.save(check_path, train_diagnostic)
            for role in ROLES:
                if not (REPORT / role / "admission.json").exists():
                    with body.physical_variant(model, role, build_receipt["roles"][role], plan):
                        prior.evaluator.native_development(model, role, tokenizer, scoring)
            chosen = next((r for r in ROLES if base.read(REPORT / r / "admission.json")["admitted"]), None)
            choice = {"role": chosen, "admission_order": list(ROLES),
                      "receipt_hashes": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
            path = REPORT / "selection.json"
            if path.exists() and base.read(path) != choice:
                raise ValueError("Frozen physical body selection changed")
            if not path.exists():
                shared.save(path, choice)
            if chosen:
                path = REPORT / chosen / "holdout.json"
                if not path.exists():
                    with body.physical_variant(model, chosen, build_receipt["roles"][chosen], plan), patch.object(shared, "REPORT", REPORT):
                        shared.save(path, shared.evaluate(model, tokenizer, scoring, chosen, "holdout"))
                held = base.read(path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    compare_development()
    independent = len(held) == 3 and all(r["passes_2pct"] for r in held.values())
    utility = None
    if independent:
        with patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([chosen], devices)
        utility = base.read(REPORT / chosen / "original_utility/quality_gate_decisions.json")[chosen]["qualification"]
    shared.save(output, {"selected": chosen, "independent_pass": independent, "original_utility": utility, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    plan = freeze(devices)
    if args.stage == "run":
        with ExitStack() as scope:
            for gpu in (5, 6):
                lease = scope.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)

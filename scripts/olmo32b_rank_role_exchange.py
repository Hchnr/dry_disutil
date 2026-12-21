"""Measure an exact parameter exchange between output rank and restored FFN channels."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

import olmo32b_rank1024_ffn_reinvestment as prior


base, shared, first, anchors = prior.base, prior.shared, prior.first, prior.anchors
body, evaluator, exporter = prior.body, prior.accepted, prior.exporter
REPORT = prior.REPORT.with_name("rank528_rank768_role_exchange")
OUT = prior.OUT.with_name(REPORT.name)
PARENT = prior.OUT / prior.ROLES[1]
PARENT_REPORT = prior.REPORT / prior.ROLES[1]
ROLES = ("rank528", "rank528_restore208", "rank768")
WIDTH, TAIL, PACKET, GROUPS, PACKETS = 5120, 8192, 16, 8, 13
RANKS = dict(zip(ROLES, (528, 528, 768), strict=True))
PARAMETERS = {role: prior.TARGET - (1024 - rank) * (WIDTH + TAIL)
              + (PACKETS * PACKET * 3 * WIDTH if role == ROLES[1] else 0)
              for role, rank in RANKS.items()}
MANIFEST = first.accepted.MANIFEST


def freeze(devices):
    qualified = base.read(prior.REPORT / "outcome.json")
    manifest = base.read(PARENT / MANIFEST)
    if (qualified["selected"] != prior.ROLES[1] or not qualified["independent_pass"]
            or qualified["original_utility"] != "pass" or manifest["physical_parameters"] != prior.TARGET
            or PARAMETERS[ROLES[1]] != PARAMETERS[ROLES[2]]):
        raise ValueError("Expected the qualified rank-1024 package and an exact cross-role budget")
    old = base.read(prior.rank.REPORT / "protocol.json")
    body_domains = {d: [{"ids": w["ids"]} for w in base.read(prior.REPORT / "protocol.json")["fit"]
                        if w["domain"] == d] for d in old["fit"]}
    body_check = {d: [{"ids": w["ids"]} for w in base.read(prior.REPORT / "protocol.json")["check"]
                       if w["domain"] == d] for d in old["check"]}
    paths = (Path(__file__), Path(prior.__file__), Path(prior.rank.__file__), Path(body.__file__),
             Path(exporter.__file__), Path(evaluator.__file__), Path(first.__file__), Path(anchors.__file__),
             prior.REPORT / "protocol.json", prior.REPORT / "outcome.json", prior.rank.REPORT / "protocol.json",
             PARENT / MANIFEST, PARENT / first.INDEX, PARENT / "overlay.json", PARENT / "tokenizer.json",
             body.SOURCE / "source.json", body.SOURCE / first.INDEX, shared.REPORT / "protocol.json",
             first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
             PARENT_REPORT / "original_utility/quality_gate_decisions.json",
             PARENT_REPORT / "fresh_c4.jsonl", *(PARENT_REPORT / "development" / f"{name}.jsonl" for name in shared.TASKS))
    plan = {"devices": list(map(str, devices)), "roles_in_admission_order": list(ROLES), "physical_parameters": PARAMETERS,
            "output_ranks": RANKS, "output_fit": old["fit"], "body_fit": body_domains, "body_check": body_check,
            "body_packet": PACKET, "body_packets": PACKETS, "teacher_output_tail": old["tail"],
            "output_rule": "Keep the last 528 or 768 ordered BF16 basis rows from the same qualified rank-1024 head. "
                           "Refit coefficients against exact teacher residuals in the current parent hidden covariance. "
                           "Use the historical probability-mass bias. Preserve all exact rows, ancestors and anchor gains.",
            "body_rule": "For each layer, use the signed differential of post-RMS residual loss to rank missing exact "
                         "teacher axes; shortlist 16 using worst-document residual-relative cost. Evaluate the whole "
                         "proposed expansion with the actual BF16 projection widths at the same observed inputs. Give "
                         "each eight-layer group one packet, then allocate five additional packets by the same cost, "
                         "with at most two packets per group and one per layer.",
            "admission": "All three actual packages use the original generation and development gates. Score the "
                         "cheapest eligible arm on independent text, preferring the restored arm at the matched budget. "
                         "Only the first eligible arm can access independent text, then full archived utility.",
            "source_sha256": {str(p): shared.sha256(p) for p in paths}}
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The frozen rank exchange changed")
    else:
        shared.save(lock, plan)
    return plan


def teacher_output(device):
    index = base.read(body.SOURCE / first.INDEX)["weight_map"]
    key = "lm_head.weight"
    with safe_open(body.SOURCE / index[key], framework="pt", device="cpu") as shard:
        return shard.get_tensor(key).to(device)


def export_or_check(source, role, changed, widths):
    path = OUT/role
    if not path.exists():
        with patch.multiple(exporter, PARENT=source, OUT=OUT, ROLE=role):
            return exporter.export({"parameters": PARAMETERS[role]}, changed, widths)
    # A recovered run may already have written one or two complete packages.
    manifest = base.read(path/MANIFEST)
    index = base.read(path/first.INDEX)["weight_map"]
    if manifest["physical_parameters"] != PARAMETERS[role]:
        raise ValueError("Existing physical package has a different parameter budget")
    for key, expect in changed.items():
        with safe_open(path/index[key], framework="pt", device="cpu") as shard:
            if not shard.get_tensor(key).view(torch.int16).equal(expect.view(torch.int16)):
                raise ValueError("Existing physical package differs from the frozen construction")
    return {"manifest_sha256": shared.sha256(path/MANIFEST), "changed_tensors": sorted(changed),
            "rewritten_shards": sorted({index[k] for k in changed})}


def heads(model, plan):
    parent = model.lm_head
    device = parent.weight.device
    tail = torch.tensor(plan["teacher_output_tail"], device=device)
    if parent.basis.shape != (1024, WIDTH) or not parent.logical_rows.argsort()[-TAIL:].equal(tail):
        raise ValueError("The accepted ordered BF16 head changed")
    states, _ = first.capture(model, plan["output_fit"])
    dense = teacher_output(device)
    truth = dense[tail]
    _, z = first.posterior(states, dense)
    del dense
    scale = torch.linalg.cholesky(anchors.metric(states))
    anchor = (parent.weight[parent.ancestors].float() * parent.anchor_gains.float().unsqueeze(-1)).sum(1)
    residual = (truth.float() - anchor) @ scale
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    receipts = {}
    for role in (ROLES[0], ROLES[2]):
        basis = parent.basis[-RANKS[role]:].detach().contiguous()
        coeff, error = prior.rank.fit_coefficients(residual, scale, basis)
        values, _ = evaluator.calibrated(parent, basis, coeff, states, z, truth)
        if (any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in values.values()) or
            sum(t.numel() for t in values.values()) - sum(p.numel() for p in parent.parameters())
                != PARAMETERS[role] - prior.TARGET):
            raise ValueError("Wrong physical rank or invalid BF16 factors")
        cpu_values = {name: value.cpu().contiguous() for name, value in values.items()}
        receipt = export_or_check(PARENT, role, cpu_values, widths)
        receipts[role] = receipt | {"retained_rank": RANKS[role], "whitened_residual_fraction": error}
    return receipts, {domain: len(values) for domain, values in states.items()}


def expanded_forward(layer, x, weights):
    device = x.device
    gate, up, down = (w.to(device) for w in weights)
    outputs = F.linear(layer.mlp.act_fn(F.linear(x, gate)) * F.linear(x, up), down)
    return body.normal(outputs, layer.post_feedforward_layernorm.weight.float(),
                       layer.post_feedforward_layernorm.variance_epsilon)


def packet_candidates(model, fit):
    traces, observed = body.capture(model, fit, range(64))
    results = []
    with ExitStack() as files:
        dense_rows = body.DenseRows(files)
        for i, layer in enumerate(model.model.layers):
            dense = dense_rows.layer(i)
            retained, missing = body.native_coordinates(layer.mlp, dense)
            if len(missing) < PACKET:
                continue
            trace = traces[i]
            split = body.segments(trace)
            _, y, missed, teacher, _, missed_down, gain, eps = body.vectors(trace, dense, missing, layer)
            before, target = body.normal(y, gain, eps), body.normal(teacher, gain, eps)
            base_error = body.reductions((before - target).square().mean(1), split).clamp_min(1e-12)
            diagonal, signed = body.directional(missed, y, missed_down, gain, eps, before-target)
            change = body.reductions(diagonal + signed, split) / base_error[:, None]
            nominated = missing[change.amax(0).argsort(stable=True)[:PACKET].cpu()].sort().values
            keep = torch.cat((retained, nominated)).sort().values
            expanded = (dense[0][keep].contiguous(), dense[1][keep].contiguous(), dense[2][:, keep].contiguous())
            x = torch.cat([d[0] for d in trace]).to(y.device)
            after = expanded_forward(layer, x, expanded)
            after_error = body.reductions((after-target).square().mean(1), split)
            relative = after_error/base_error - 1
            cost = float(relative.mean() + relative.max())
            results.append({"layer": i, "ids": nominated.tolist(), "fit_relative_residual_change": relative.tolist(),
                            "score": cost})
            if (i+1) % 8 == 0:
                print("Signed exact body candidates through", i+1, flush=True)
    return results, observed


def allocate(candidates):
    groups = {i: sorted((p for p in candidates if p["layer"] // 8 == i), key=lambda p: (p["score"], p["layer"]))
              for i in range(GROUPS)}
    if any(len(options) < 2 for options in groups.values()):
        raise ValueError("Every depth group must admit two finite-dose candidates")
    allocated = [options[0] for options in groups.values()]
    remaining = sorted((options[1] for options in groups.values()), key=lambda p: (p["score"], p["layer"]))
    allocated.extend(remaining[:PACKETS-GROUPS])
    return sorted(allocated, key=lambda p: p["layer"])


def restore(model, plan):
    candidates, observed = packet_candidates(model, plan["body_fit"])
    selected = allocate(candidates)
    changed, widths = {}, [layer.mlp.intermediate_size for layer in model.model.layers]
    with ExitStack() as scope:
        dense = body.DenseRows(scope)
        for packet in selected:
            i = packet["layer"]
            weights = dense.layer(i)
            keep, omitted = body.native_coordinates(model.model.layers[i].mlp, weights)
            inserted = torch.tensor(packet["ids"])
            if not torch.isin(inserted, omitted).all():
                raise ValueError("A restore must occupy missing teacher coordinates")
            order = torch.cat((keep, inserted)).sort().values
            widths[i] = len(order)
            for name, values in zip(body.PROJECTIONS, (weights[0][order], weights[1][order], weights[2][:,order]), strict=True):
                changed[f"model.layers.{i}.mlp.{name}_proj.weight"] = values.contiguous()
    if len(changed) != 3 * PACKETS:
        raise ValueError("The exact restored count changed")
    receipt = export_or_check(OUT/ROLES[0], ROLES[1], changed, widths)
    shared.save(REPORT / "restoration_selection.json", {"fixed_windows": observed, "candidate_layers": candidates,
                                                       "selected_layers": selected})
    return receipt | {"restoration": selected, "widths": widths}


@torch.inference_mode()
def build(plan, model):
    start = perf_counter()
    exports, inputs = heads(model, plan)
    exports[ROLES[1]] = restore(model, plan)
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT/"protocol.json"),
                                               "roles": exports, "output_fit_positions": inputs,
                                               "seconds": perf_counter()-start})


@contextmanager
def installed(model, role, receipt):
    old = model.lm_head
    model.set_output_embeddings(prior.rank.witnesses.stored_head(OUT/role, old.weight.device))
    try:
        with ExitStack() as scope:
            if role == ROLES[1]:
                scope.enter_context(patch.object(body, "OUT", OUT))
                scope.enter_context(body.physical_variant(model, role, receipt, {"parameters": PARAMETERS[role]}))
            if sum(p.numel() for p in model.parameters()) != PARAMETERS[role]:
                raise ValueError("The physically saved parameters failed to install")
            yield
    finally:
        model.set_output_embeddings(old)


@torch.inference_mode()
def run(plan, devices):
    construction = REPORT / "construction.json"
    done = REPORT / "outcome.json"
    if done.exists() and base.read(done)["finished"]:
        return
    scoring = base.read(shared.REPORT / "protocol.json")
    tokenizer = Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    model = anchors.load(PARENT, devices)
    held = {}
    with shared.olmo_layer_rope(model):
        if not construction.exists():
            build(plan, model)
        receipts = base.read(construction)
        if receipts["protocol_sha256"] != shared.sha256(REPORT/"protocol.json") or any(
            receipts["roles"][role]["manifest_sha256"] != shared.sha256(OUT/role/MANIFEST) for role in ROLES
        ):
            raise ValueError("Physical package or frozen protocol changed")
        for role in ROLES:
            if not (REPORT/role/"admission.json").exists():
                with installed(model, role, receipts["roles"][role]), patch.object(evaluator, "REPORT", REPORT):
                    evaluator.native_development(model, role, tokenizer, scoring)
        qualified = next((role for role in ROLES if base.read(REPORT/role/"admission.json")["admitted"]), None)
        selection = REPORT / "selection.json"
        if selection.exists() and base.read(selection)["role"] != qualified:
            raise ValueError("The selected model cannot change after independent access")
        shared.save(selection, {"role": qualified, "admission_order": list(ROLES),
                                 "receipt_hashes": {r: shared.sha256(REPORT/r/"admission.json") for r in ROLES}})
        if qualified:
            where = REPORT/qualified/"holdout.json"
            if not where.exists():
                with installed(model, qualified, receipts["roles"][qualified]), patch.object(shared, "REPORT", REPORT):
                    held = shared.evaluate(model, tokenizer, scoring, qualified, "holdout")
                shared.save(where, held)
            held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    comparisons = {}
    for task in (*shared.TASKS,"fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        comparisons[task] = {r: shared.compare(PARENT_REPORT/rel, REPORT/r/rel) for r in ROLES}
        comparisons[task]["restored_vs_same_count"] = shared.compare(REPORT/ROLES[2]/rel, REPORT/ROLES[1]/rel)
    shared.save(REPORT/"paired_development.json", comparisons)
    passed = len(held) == 3 and all(x["passes_2pct"] for x in held.values())
    utility = None
    if passed:
        with patch.multiple(evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            evaluator.prior.reference.utility([qualified],devices)
        utility = base.read(REPORT/qualified/"original_utility/quality_gate_decisions.json")[qualified]["qualification"]
    shared.save(REPORT/"outcome.json", {"selected": qualified, "independent_pass": passed,
                                       "original_utility": utility, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=(5,6), type=int)
    args = parser.parse_args()
    if set(args.devices) != {5,6}:
        parser.error("Use the allocated GPU 5/6 pair")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for gpu in sorted(args.devices):
            handle = stack.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = [torch.device(f"cuda:{i}") for i in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices), devices)

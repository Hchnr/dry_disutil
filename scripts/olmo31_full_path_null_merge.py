"""Preserve all original successful FFN inputs while transplanting verified decisions."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_full_outcome_transfer as full
from scripts import olmo31_reachable_fork_merge as prior

io, trial, native = prior.io, prior.trial, prior.native
REPORT = prior.REPORT.parent / "full_path_null_merge"
WORK = prior.WORK.parent / "olmo31_full_path_null_merge"
LOCK = REPORT / "protocol.json"
MATRIX = "model.layers.31.mlp.down_proj.weight"
LIMIT, MARGIN, SEED = 0.004, 0.25, 202612211147


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    data = prior.freeze()
    witness = prior.WORK / "native_branches.json"
    earlier_eval = prior.REPORT / "independent_protocol.json"
    original = prior.read_pinned(Path(data["originals"]["guard"]), full.LOCK)
    rows = {
        d: [r for r in queue if original[d][r["id"]]["pass"]]
        for d, queue in data["guard"].items()
    }
    evidence = trial.read(witness)
    io.verify(prior.LOCK, evidence["protocol_sha256"])
    positive = [
        {"id": v["own_raw"]["id"], "domain": v["domain"], "index": v["index"],
         "chosen": v["alternative"], "rival": v["recipient"], "prefix": v["prefix"]}
        for v in evidence["verified"]
    ]
    if len(positive) != 3 or set(v["domain"] for v in positive) != set(prior.ROLES):
        raise ValueError("Verified one-action causal data unavailable")
    counts = {
        d: sum(len(r["input_ids"]) + len(original[d][r["id"]]["tokens"]) for r in queue)
        for d, queue in rows.items()
    }
    if sum(counts.values()) != 7211:
        raise ValueError("Frozen original native guard histories changed")
    pins = (
        Path(__file__), prior.LOCK, full.LOCK, witness, earlier_eval,
        prior.REPORT / "scout.json", prior.REPORT / "free_path_audit.json",
        Path(data["originals"]["guard"]), Path(data["originals"]["fixed_masked"]),
        Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
    )
    plan = data | {
        "pins": {str(p): io.sha(p) for p in pins}, "matrix": MATRIX, "verified": positive,
        "protected_input_positions": counts, "seed": SEED, "blind": str(earlier_eval),
        "geometry": (
            "Use all original correct ten author prompt and emitted-history inputs to existing layer 31 "
            "FFN down projection. Thin FP32 QR of transposed guard matrix; source input rows projected "
            "onto the orthogonal complement. Minimum-norm rank<=3 writeback targets separate last-block "
            "down residuals derived from receiver same-cache source states. Relative motion cap 0.4%."
        ),
        "target": (
            "Differentiate source chosen-vs-native-greedy raw score gap with respect to existing FFN down "
            "output in the exact last block. Use fixed analytic gradient direction and deterministic scalar "
            "bracketing/bisection to target +0.25 raw logit over all competitors through final RMS/head. "
            "No raw sequences from independent evaluation and no intervention at inference."
        ),
        "control": (
            "Fixed-seed row permutation of minimal displacement; preserves the identical continuous input "
            "nullspace, with the same actual BF16 squared displacement within 0.5%."
        ),
        "admission": (
            "Still require both domains to show an actual positive source decision margin in the native "
            "same cache, >=2 verified natural author recoveries, and all ten formerly correct author guards. "
            "Then evaluate candidate, matched control, fixed anchor and complete three teachers on the "
            "previously frozen but never opened independent panel without modifying its thresholds."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


class LayerRecorder(Decoder):
    def __init__(self, model, device, context, keep_history):
        last = model.model.layers[-1].mlp
        self.payload = {}
        self.source_at = {}
        self.witness = {}
        self.history = None
        if keep_history:
            self.history = torch.empty(
                (native.BATCH, context, last.down_proj.in_features), device=device, dtype=model.dtype
            )

        def mlp_input(_module, args):
            self.payload["residual"] = args[0]

        def down_output(_module, args, output):
            self.payload["activation"] = args[0]
            self.payload["down"] = output

        proxies = (
            last.register_forward_pre_hook(mlp_input),
            last.down_proj.register_forward_hook(down_output),
        )
        try:
            super().__init__(model, batch=native.BATCH, context=context)
        except BaseException:
            for proxy in proxies:
                proxy.remove()
            raise
        self.proxies = proxies

    def close(self):
        for hook in self.proxies:
            hook.remove()

    def _step(self):
        logits = self.forward(self.token, self.slots, self.position)
        data = self.payload
        return logits.argmax(-1), logits, data["activation"], data["residual"], data["down"]

    def prefill(self, seq, slots):
        z = super().prefill(seq, slots)
        if self.history is not None:
            for j, (slot, ids) in enumerate(zip(slots, seq, strict=True)):
                self.history[slot, : len(ids)] = self.payload["activation"][j, : len(ids)]
        for j, (slot, ids) in enumerate(zip(slots, seq, strict=True)):
            if self.source_at.get(slot) == len(ids) - 1:
                self.save(slot, z[j], *(self.payload[name][j, len(ids) - 1] for name in ("activation", "residual", "down")))
        return z

    def save(self, slot, logits, activation, residual, down):
        self.witness[slot] = {
            "logits": logits.clone(), "activation": activation.clone(),
            "residual": residual.clone(), "down": down.clone(),
        }

    def step(self, ids, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(ids, dtype=torch.long))
        self.graph.replay()
        actions, logits, inputs, residual, outputs = self.output
        if self.history is not None:
            where = torch.where(self.position > 0, self.position, self.context - 1).long()
            self.history[self.slots.long(), where] = inputs[:, 0]
        for slot, pos in self.source_at.items():
            if lengths[slot] == pos:
                self.save(slot, logits[slot], inputs[slot, 0], residual[slot, 0], outputs[slot, 0])
        return actions.tolist()


@torch.inference_mode()
def record(model, tok, plan, queue, domain, expected, source=None, history=False):
    cap = native.CAPS[domain]
    context = ((max(len(row["input_ids"]) for row in queue) + cap + 127) // 128) * 128
    captured, traces = {}, {}
    history_rows = []
    with decoder_layer_rope():
        d = LayerRecorder(model, next(model.parameters()).device, context, history)
        try:
            for at in range(0, len(queue), native.BATCH):
                block = queue[at : at + native.BATCH]
                slots = {row["id"]: j for j, row in enumerate(block)}
                d.source_at = {
                    j: len(row["input_ids"]) + source[row["id"]]["index"] - 1
                    for j, row in enumerate(block) if source and row["id"] in source
                }
                d.witness.clear()
                witness = native.external.WitnessTokenizer(tok)
                batch = [(row, row["input_ids"], cap) for row in block]
                for row, _, count, finish in d.generate(batch, plan["stops"], witness, lambda *_: False):
                    key, ids = row["id"], list(witness.ids)
                    if not prior.equal_path({"tokens": ids, "finish": finish}, expected[key]) or len(ids) != count:
                        raise ValueError(f"Original native trajectory failed exact replay: {key}")
                    slot = slots[key]
                    if slot in d.source_at:
                        captured[key] = d.witness[slot]
                    if history and expected[key]["pass"]:
                        n = len(row["input_ids"]) + count
                        history_rows.append(d.history[slot, :n].clone())
                    traces[key] = count
        finally:
            d.close()
    return captured, history_rows, traces


@torch.inference_mode()
def native_actions(model, plan, domain, queue, verified):
    cap = native.CAPS[domain]
    need = {r["id"]: r for r in verified if r["domain"] == domain}
    context = ((max(len(row["input_ids"]) for row in queue) + cap + 127) // 128) * 128
    out = {}
    with decoder_layer_rope():
        d = LayerRecorder(model, next(model.parameters()).device, context, False)
        try:
            for at in range(0, len(queue), native.BATCH):
                block = queue[at:at + native.BATCH]
                slots = {q["id"]: j for j, q in enumerate(block)}
                d.witness.clear()
                d.source_at = {
                    i: len(q["input_ids"]) + need[q["id"]]["index"] - 1
                    for i, q in enumerate(block) if q["id"] in need
                }
                if not d.source_at:
                    continue
                prompts = [q["input_ids"] for q in block]
                z = d.prefill(prompts, list(range(len(block))))
                ids = z.argmax(-1).tolist() + [0] * (native.BATCH - len(block))
                stops = plan["stops"]
                pos = [len(q) for q in prompts] + [0] * (native.BATCH - len(block))
                for i in range(max(need[q["id"]]["index"] for q in block if q["id"] in need)):
                    for q in block:
                        s = slots[q["id"]]
                        r = need.get(q["id"])
                        if r and i < len(r["prefix"]):
                            ids[s] = r["prefix"][i]
                        if ids[s] in stops:
                            pos[s], ids[s] = 0, 0
                    ids = d.step(ids, pos)
                    pos = [p + 1 if p else 0 for p in pos]
                for key, r in need.items():
                    if key in slots:
                        z = d.witness[slots[key]]["logits"].float()
                        chosen = r["chosen"]
                        top = int(z.argmax())
                        rival = float(torch.cat((z[:chosen], z[chosen + 1 :])).max())
                        out[key] = {
                            "domain": domain, "target": chosen, "top": top, "margin": float(z[chosen]) - rival,
                            "same_expected_action": chosen == top,
                        }
        finally:
            d.close()
    return out


def target_residual(model, record, source):
    residual, base = record["residual"].clone(), record["down"].clone()
    chosen, rival = source["chosen"], source["rival"]
    ff_norm = model.model.layers[-1].post_feedforward_layernorm
    final_norm = model.model.norm

    def logits(output):
        # Match the original last-layer decode shape, including the head GEMM.
        values = output.bfloat16().view(1, 1, -1).expand(native.BATCH, 1, -1).contiguous()
        inputs = residual.view(1, 1, -1).expand(native.BATCH, 1, -1)
        return model.lm_head(final_norm((inputs + ff_norm(values))[:, 0]))[0].float()

    output = base.float().requires_grad_(True)
    z = logits(output)
    if not torch.equal(z.detach().bfloat16(), record["logits"]):
        raise ValueError(f"Last-layer replay differs from original native state: {source['id']}")
    tangent = torch.autograd.grad(z[chosen] - z[rival], output)[0]
    direction = tangent / tangent.norm()

    @torch.no_grad()
    def margin(distance):
        z = logits(base.float() + direction * distance)
        return float(z[chosen] - torch.cat((z[:chosen], z[chosen + 1 :])).max())

    initial = float((z[chosen] - z[rival]).detach())
    hi = max((MARGIN - initial) / float(tangent.norm()), 1e-5)
    limit = float(base.float().norm()) * 0.4
    while hi <= limit and margin(hi) < MARGIN:
        hi *= 2.0
    if hi > limit:
        return None, {"blocked": "terminal normalized logit margin infeasible along gradient", "id": source["id"]}
    lo = 0.0
    for _ in range(16):
        mid = (lo + hi) * 0.5
        if margin(mid) >= MARGIN:
            hi = mid
        else:
            lo = mid
    return direction.detach() * hi, {
        "id": source["id"], "native_initial_margin": initial, "target_margin": margin(hi),
        "native_down_l2": float(base.float().norm()), "target_down_l2": hi,
    }


@torch.no_grad()
def solve(model, guard, natural, targets, plan):
    w = model.get_parameter(MATRIX)
    x = torch.stack([natural[r["id"]]["activation"] for r in plan["verified"]]).float()
    out = torch.stack(targets).float()
    q, r = torch.linalg.qr(guard.T.contiguous(), mode="reduced")
    projected = x - (x @ q) @ q.T
    gram = (projected @ projected.T).double()
    g = torch.linalg.eigvalsh(gram)
    stats = {
        "activation_width": w.shape[1], "guard_rows": len(guard), "orthogonal_complement_lower_bound": w.shape[1] - len(guard),
        "qr_diagonal_absolute_min": float(r.diag().abs().min()), "source_projected_gram_eigenvalues": g.tolist(),
        "source_activation_retained_l2_fraction": (projected.norm(dim=-1) / x.norm(dim=-1)).tolist(),
    }
    del q, r
    if g[0] < g[-1] * 1e-7:
        return None, stats | {"blocked": "source actions collapse after projecting out all guard activations"}
    delta = out.T @ torch.linalg.solve(gram, projected.double()).float()
    weight_l2 = float(w.float().norm())
    cap = min(1.0, LIMIT * weight_l2 / float(delta.norm()))
    sampled_loss = guard @ delta.T
    stats.update({
        "continuous_guard_drift_rms": float(sampled_loss.square().mean().sqrt()),
        "continuous_guard_drift_max": float(sampled_loss.abs().max()),
        "max_source_residual_error": float((x @ delta.T - out).abs().max()),
        "unrounded_candidate_scale": cap, "continuous_relative_l2": cap * float(delta.norm()) / weight_l2,
    })
    del sampled_loss
    folded = (w.float() + delta * cap).bfloat16()
    change = folded.float() - w.float()
    desired = float(change.square().sum(dtype=torch.float64))
    if desired == 0:
        return None, stats | {"blocked": "the exact projected change vanishes in BF16"}
    generator = torch.Generator(device=w.device).manual_seed(SEED)
    perm = torch.randperm(delta.shape[0], device=w.device, generator=generator)
    direction = delta[perm]
    amount, control, match = trial.long.selection.matched(
        w, direction * (desired**0.5 / float(direction.norm())), desired
    )
    if abs(amount / desired - 1.0) > 0.005:
        return None, stats | {"blocked": "same-nullspace BF16 control failed exact-dose tolerance"}
    # Real arithmetic effects of the actual stored BF16 matrices at original inputs.
    for role, y in (("candidate", folded), ("shuffled", control)):
        perturbation = y.float() - w.float()
        guard_rms = (guard @ perturbation.T).square().mean(dim=-1).sqrt()
        stats[role] = {
            "guard_projected_down_rms_median": float(guard_rms.median()),
            "guard_projected_down_rms_p95": float(torch.quantile(guard_rms, 0.95)),
            "guard_projected_down_rms_max": float(guard_rms.max()),
            "physical_source_down_error_l2": ((x @ perturbation.T) - out).norm(dim=-1).tolist(),
        }
    stats["dose"] = {"candidate": desired, "shuffled": amount, "match": match}
    return {"candidate": folded.cpu(), "shuffled": control.cpu()}, stats


def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, tok = native.load_model(plan["anchor"], device)
    model.requires_grad_(False)
    original = prior.read_pinned(Path(plan["originals"]["guard"]), full.LOCK)
    from scripts import olmo31_outcome_window_writeback as old
    construction = prior.read_pinned(Path(plan["originals"]["fixed_masked"]), old.LOCK)
    sources = {q["id"]: q for q in plan["verified"]}
    natural, all_guard, costs = {}, [], {}
    for d in prior.ROLES:
        picked, _, lengths = record(model, tok, plan, plan["construction"][d], d, construction[d], source=sources)
        natural.update(picked)
        _, activations, guards = record(model, tok, plan, plan["guard"][d], d, original[d], history=True)
        all_guard.extend(activations)
        costs[d] = {"source_positions_generated": sum(lengths.values()), "guard_positions_generated": sum(guards.values())}
        print("native protection and source capture", d, costs[d], flush=True)
    guard = torch.cat(all_guard).float()
    del all_guard
    if len(guard) != sum(plan["protected_input_positions"].values()) or set(natural) != set(sources):
        raise ValueError("Incomplete native full-history projection")
    targets, evidence = [], []
    for source in plan["verified"]:
        target, note = target_residual(model, natural[source["id"]], source)
        evidence.append(note)
        if target is None:
            io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), "targets": evidence, "costs": costs})
            return
        targets.append(target)
    print("verified local final-layer residuals", evidence, flush=True)
    edits, stats = solve(model, guard, natural, targets, plan)
    io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), "targets": evidence, "costs": costs, **stats})
    print("full trajectory span solved", stats, flush=True)
    del guard, natural, targets
    gc.collect()
    torch.cuda.empty_cache()
    if edits is None:
        return
    for role, tensor in edits.items():
        observation, generated, protected_rows = {}, {}, {}
        with torch.inference_mode():
            model.get_parameter(MATRIX).copy_(tensor.to(device))
            for d in prior.ROLES:
                observation.update(native_actions(model, plan, d, plan["construction"][d], plan["verified"]))
                generated[d] = full.captured_run(model, tok, plan, plan["construction"][d], d)
                protected_rows[d] = full.captured_run(model, tok, plan, plan["guard"][d], d)
        losses = [
            k for d, rows in protected_rows.items() for k, q in rows.items()
            if original[d][k]["pass"] and not q["pass"]
        ]
        distinct = {
            v["domain"] for v in observation.values() if v["same_expected_action"] and v["margin"] > 0.0
        }
        winners = [
            k for d, rows in generated.items() for k, q in rows.items()
            if k in sources and q["pass"] and q["actual_stop"] in plan["stops"]
        ]
        same_ids = {
            d: sum(original[d][k]["pass"] and prior.equal_path(original[d][k], q) for k, q in rows.items())
            for d, rows in protected_rows.items()
        }
        raw = WORK / f"{role}_author_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "construction": generated, "guard": protected_rows})
        result = {
            "protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw),
            "qualified": not losses and distinct == set(prior.ROLES) and len(winners) >= 2,
            "guard_losses": losses, "exact_natural_guard_trajectories": same_ids,
            "native_source_actions": observation, "recovered_verified": winners,
            "construction": {d: sum(q["pass"] for q in rows.values()) for d, rows in generated.items()},
            "construction_eos_pass": {
                d: sum(q["pass"] and q["actual_stop"] in plan["stops"] for q in rows.values())
                for d, rows in generated.items()
            },
        }
        io.write_json(REPORT / f"{role}_author.json", result)
        print(role, result, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
        for role, tensor in edits.items():
            trial.physical_copy(role, plan["anchor"], {MATRIX: tensor}, {MATRIX: stats["dose"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    protocol = freeze()
    print("frozen full path null-space", io.sha(LOCK), protocol["protected_input_positions"], flush=True)
    if args.action == "run":
        run(protocol, args.device)

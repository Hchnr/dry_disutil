"""Fold tested donor program actions into the recipient's final FFN."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import projected_grams
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.rms_pair_rows import shared_rows
from scripts import audit_olmo31_final_ffn_ray as ray
from scripts import audit_olmo31_natural_role_sources as proofs
from scripts import olmo31_causal_ffn_pair_guard as geometry
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

full, prior, old = geometry.full, geometry.prior, proofs.old
REPORT = proofs.REPORT / "weight_transfer"
WORK = proofs.panel.WORK / "weight_transfer"
LOCK, BUILD = REPORT / "protocol.json", REPORT / "construction.json"


def freeze():
    restoration = full.freeze()
    proof_plan = proofs.freeze()
    src = proofs.REPORT / "result.json"
    receipt = old.READ(src)
    verify(proofs.LOCK, receipt["protocol_sha256"])
    if LOCK.exists():
        p = old.READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    fits = {}
    for name, q in receipt["by_prompt"].items():
        doses = [int(k) for k, v in q["same_history_code_action"].items() if v]
        if doses:
            fits[name] = (q["pivot"], min(doses))
    if len({qid.split("/")[0] for qid in fits}) < 3:
        raise ValueError("Insufficient distinct causal donor functions")
    pins = (Path(__file__), proofs.LOCK, proofs.panel.LOCK, src, full.LOCK,
            *(proofs.REPORT / f"{r}.json" for r in old.ROLES))
    p = {"pins": {str(x): sha(x) for x in pins}, "source": proof_plan["sources"]["anchor"],
         "parameters": proof_plan["parameters"], "causal_prefixes": fits, "guards": restoration["guards"],
         "widths": [512, 768], "advantage": [.25, .125], "scales": [1., .875, 1.0625],
         "frozen_caps": {"frobenius": .004, "guard_rms": .001, "early_top1_changes": 1},
         "scope": "Execution-verified shortest Code3.1 paths only. Both original differing actions and necessary "
                  "followups enter the final FFN fit; already preferred actions are added to early protection. "
                  "Retain the previous broad and domain-specific development guards and no confirmation inputs."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, p)
    return p


def positions(plan, net):
    rows = old.READ(proofs.panel.CASES)
    outputs = proofs.load_natural()
    groups = defaultdict(list)
    for q in rows:
        if q["id"] in plan["causal_prefixes"]:
            groups[(len(q["input_ids"]) + 63) // 64].append(q)
    max_prompt = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
    context = (max_prompt + proofs.freeze()["limits"][old.GROUP] + 127) // 128 * 128
    state, fit, protect = {}, [], []
    last = net.model.layers[-1]
    with ExitStack() as hooks:
        hooks.enter_context(decoder_layer_rope())
        hooks.enter_context(last.mlp.register_forward_pre_hook(ray.capture_arguments(state, "skip")))
        hooks.enter_context(last.mlp.down_proj.register_forward_pre_hook(ray.capture_arguments(state, "features")))
        hooks.enter_context(last.mlp.down_proj.register_forward_hook(ray.capture_output(state)))
        dec = FixedShapeDecoder(net, batch=8, context=context, max_prompt=max_prompt, physical_batch=8)
        graph = state.copy()
        for batch in groups.values():
            prompts = [q["input_ids"] for q in batch]
            paths = [outputs["code31"][q["id"]]["tokens"] for q in batch]
            turns = [plan["causal_prefixes"][q["id"]] for q in batch]
            size = len(batch)
            maximum = max(i+n for i, n in turns)
            pad = [0] * (8-size)
            pos = [len(q) - 1 for q in prompts]
            logits = dec.prefill(prompts, list(range(size)))
            live = state.copy()
            for t in range(maximum):
                for i, (q, (pivot, n)) in enumerate(zip(batch, turns, strict=True)):
                    if t < pivot or t >= pivot+n:
                        continue
                    token = paths[i][t]
                    scores = logits[i].float()
                    original = int(scores.argmax())
                    if t == pivot and original != outputs["anchor"][q["id"]]["tokens"][t]:
                        raise ValueError("Recipient did not reproduce the first causal action")
                    row = {k: live[k][i, pos[i]].clone() for k in ("features", "skip", "raw")}
                    row |= {"id": q["id"], "group": old.GROUP, "step": t, "original": row["raw"]}
                    if original == token:
                        top = scores.topk(2).values
                        protect.append(row | {"next": token, "gap": float(top[0] - top[1])})
                    else:
                        fit.append(row | {"recipient_action": original, "donor_action": token,
                                          "margin": float(scores[token] - scores[original])})
                if t + 1 < maximum:
                    active = [t+1 < f+n for f, n in turns]
                    inputs = [p[t] if on else 0 for p, on in zip(paths, active, strict=True)]
                    offset = [len(p)+t if on else 0 for p, on in zip(prompts, active, strict=True)]
                    dec.step(inputs + pad, offset + pad)
                    live, logits, pos = graph, dec.decode_logits, [0] * size
        del dec
    if len({r["id"] for r in fit}) != len(plan["causal_prefixes"]):
        raise ValueError("A confirmed source did not provide a natural disagreement")
    return fit, protect


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, old.READ(BUILD)["protocol_sha256"])
        return
    spec = plan["source"]
    folder = Path(spec["path"])
    caps = plan["frozen_caps"]
    with ExitStack() as stack:
        bank = Checkpoint(stack, spec)
        base = bank.tensor(prior.KEY).to(device)
        net = old.OLD.BASE.common.load_model(folder, device)
        fit, same = positions(plan, net)
        parent = full.freeze()
        early = full.capture(net, parent, full.panels(parent))
        broad = prior.old_guard.linear.activations(net, plan["guards"])[31][1].flatten(0, 1)
        old_y = F.linear(broad, base).float()
        guard = early["fit"] + same
        captured = geometry.capture_pairs(net, base, guard, 2)
        old_margins = prior.preflight(net, base, fit, broad, old_y)["pair_margin"]
        features = torch.cat((torch.stack([q["features"] for q in fit]), captured["features"], captured["features"]))
        x, projected, norms = projected_grams(features, broad, 1e-5)
        g = captured["margin"].T.flatten()
        floors = g.clamp(max=.125) - g
        head = net.lm_head.weight
        pairs = torch.stack([head[q["donor_action"]].float() - head[q["recipient_action"]].float() for q in fit])
        raw = torch.stack([r["raw"] for r in fit])
        norm = base.double().norm().item()
        attempts, selected = [], None
        for width, margin in product(plan["widths"], plan["advantage"]):
            last = net.model.layers[-1].post_feedforward_layernorm
            axes = shared_rows(raw, last.weight, net.model.norm.weight, pairs, width)
            fit_grad, m0, early_grad = geometry.measurements(net, fit, captured, axes, old_margins)
            bound = torch.cat((margin-m0, floors))
            edit, active = margin_floor_update(x, projected, norms, torch.cat((fit_grad, *early_grad)), bound, 1e-4)
            for s in plan["scales"]:
                weight = base.clone()
                weight[axes] = (base[axes].float() + s*edit).to(base.dtype)
                energy = prior.dose(base, weight)
                dose = energy**.5/norm
                native = prior.preflight(net, weight, fit, broad, old_y)
                kept = full.score_states(net, weight, guard)
                attempt = {"width": width, "margin": margin, "multiplier": s, "active_constraints": active,
                           "relative_frobenius": dose, "native": native, "early": kept}
                attempts.append(attempt)
                print(width, margin, s, dose, native["top1"], len(fit), native["guard_relative_rms"],
                      kept["unchanged"], kept["total"], flush=True)
                if (native["top1"] == len(fit) and dose <= caps["frobenius"]
                        and native["guard_relative_rms"] <= caps["guard_rms"]
                        and kept["total"] - kept["unchanged"] <= caps["early_top1_changes"]):
                    selected = (weight, axes, edit, energy, attempt)
                    break
            if selected is not None:
                break
        entities, best = None, None
        if selected is not None:
            positive, axes, edit, energy, best = selected
            negative = base.clone()
            negative[axes], reverse = prior.reverse_match(base[axes], edit, energy, best["multiplier"])
            if abs(prior.dose(base, negative) / energy - 1.) > .0025:
                raise ValueError("Reverse update changed the matched physical dose")
            entities = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for role, w, s in (("writeback", positive, best["multiplier"]), ("reverse", negative, -reverse)):
                    entities[role] = {
                        "model": prior.replay.old.linear.controls.writer.write_model(
                            bank, {prior.KEY: w.cpu().contiguous()}, folder, role, plan["parameters"]),
                        "dose_square": prior.dose(base, w), "signed_scale": s,
                        "preflight": prior.preflight(net, w, fit, broad, old_y),
                        "monitor": full.score_states(net, w, early["monitor"]),
                    }
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "attempts": attempts, "selected": best,
                       "checkpoints": entities, "targets": [{k: q[k] for k in ("id", "step", "margin", "donor_action",
                                                                               "recipient_action")} for q in fit],
                       "replayed_followup_guards": len(same)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        else:
            with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                construct(p, device)

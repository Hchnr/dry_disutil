"""Test whether the final OLMo FFN can reach donor readout directions at fixed RMS."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.rms_residual_ray import last_branch_pair, max_ray_blend
from scripts import audit_olmo31_winning_prefix_geometry as geometry
from scripts import audit_olmo31_winning_prefix_splice as replay
from scripts.ifeval_run import sha, verify, write_json

REPORT = replay.REPORT / "final_ffn_ray"
WORK = replay.WORK / "final_ffn_ray"


def source_vectors():
    out = {}
    for role in replay.DONORS:
        proof = geometry.REPORT / f"{role}.json"
        stored = geometry.WORK / f"{role}.pt"
        receipt = replay.old.READ(proof)
        verify(replay.LOCK, receipt["splice_protocol_sha256"])
        verify(stored, receipt["sha256"])
        for entry in torch.load(stored, map_location="cpu", weights_only=True):
            if not entry["top1_reproduced"]:
                raise ValueError("The source vector has no verified donor action")
            k = (entry["group"], entry["case"])
            if k in out:
                raise ValueError("Multiple source directions for a single frozen case")
            out[k] = entry
    return out


def capture_arguments(cache, name):
    def store(_, args):
        cache[name] = args[0]
    return store


def capture_output(cache):
    def store(_, args, output):
        cache["raw"] = output
    return store


def measure(layer, norm, head, entries, states, context_rows, donor_vectors, scores, width):
    donor_properties, trials = [], []
    for i, q in enumerate(entries):
        if q is None:
            continue
        origin = donor_vectors[q["case"]["id"]]
        donor = origin["h"].to(device=scores.device, dtype=torch.float64)
        n = context_rows[i]
        skip = states["skip"][i, n]
        before = states["raw"][i, n]
        goal = donor / norm.weight.to(torch.float64)
        scale, vector = max_ray_blend(skip, before, layer.post_feedforward_layernorm.weight, goal,
                                      layer.post_feedforward_layernorm.variance_epsilon)
        a, b = q["native_first"], q["donor_suffix"][0]
        pair = last_branch_pair(skip, before, layer.post_feedforward_layernorm.weight, norm.weight,
                                head.weight[b].float() - head.weight[a].float(),
                                layer.post_feedforward_layernorm.variance_epsilon, .25)
        actual = before.float()
        trial = vector.to(before.dtype)
        steering = before if pair is None else pair.to(before.dtype)
        receiver_final = norm(skip + layer.post_feedforward_layernorm(before))
        new_state = norm(skip + layer.post_feedforward_layernorm(trial))
        pair_state = norm(skip + layer.post_feedforward_layernorm(steering))
        donor_properties.append((i, q, scale, donor, receiver_final, new_state, states["features"][i, n],
                                 before, trial, steering, pair_state, pair is not None))
        trials.append(new_state)
        if not torch.isfinite(vector).all() or not torch.isfinite(actual).all():
            raise ValueError("Nonquantizable final FFN branch")
    if not trials:
        return [], []
    receiver_batch = F.pad(torch.stack([q[4] for q in donor_properties]), (0, 0, 0, width - len(trials)))
    trial_batch = F.pad(torch.stack(trials), (0, 0, 0, width - len(trials)))
    pair_batch = F.pad(torch.stack([q[10] for q in donor_properties]), (0, 0, 0, width - len(trials)))
    end = head(trial_batch)
    start = head(receiver_batch)
    steer = head(pair_batch)
    rows, vectors = [], []
    for j, (i, q, scale, donor, natural, changed, z, before, after, steering, pair_state, feasible) in enumerate(donor_properties):
        a, b = q["native_first"], q["donor_suffix"][0]
        native_action = int(scores[i].argmax())
        native_margin = float(scores[i, b].float() - scores[i, a].float())
        recon_margin = float(start[j, b].float() - start[j, a].float())
        baseline_top1 = native_action == a and int(start[j].argmax()) == a
        eligible = baseline_top1 and abs(native_margin - recon_margin) <= .125
        before_norm, after_norm = (v.double().norm() for v in (before, after))
        delta = (after.float() - before.float()).norm()
        cosine = lambda u, v: float(F.cosine_similarity(u.double(), v.double(), dim=0))
        row = {"id": q["case"]["id"], "pivot": q["pivot"], "donor": q["donor"], "stage": q["stage"],
               "reachable_fraction": scale, "hits_source_action": int(end[j].argmax()) == b,
               "source_action": b, "recipient_action": a, "new_action": int(end[j].argmax()),
               "cosine_origin": cosine(natural, donor), "cosine_after": cosine(changed, donor),
               "native_margin": native_margin, "reconstructed_margin": recon_margin,
               "same_native_logits": bool(torch.equal(start[j], scores[i])), "eligible": eligible,
               "original_top1_stable": baseline_top1,
               "counterfactual_margin": float(end[j, b].float() - end[j, a].float()),
               "proposal_to_original_raw_relative_l2": float(delta / before_norm.clamp_min(1e-12)),
               "change_of_raw_rms_relative": float(after_norm / before_norm.clamp_min(1e-12) - 1.),
               "pair_feasible": feasible, "pair_margin": float(steer[j, b].float() - steer[j, a].float()),
               "pair_source_action": int(steer[j].argmax()) == b, "pair_cosine_to_source": cosine(pair_state, donor),
               "pair_relative_raw_motion": float((steering.float() - before.float()).norm() / before_norm.clamp_min(1e-12))}
        rows.append(row)
        vectors.append({"id": row["id"], "features": z.cpu(), "original": before.cpu(), "proposal": after.cpu(),
                        "pair_proposal": steering.cpu(), "donor_action": b, "recipient_action": a,
                        "skip": states["skip"][i, context_rows[i]].cpu(), "eligible": eligible})
    return rows, vectors


@torch.inference_mode()
def audit(plan, device):
    donors = source_vectors()
    spec = plan["sources"][replay.RECIPIENT]
    root = Path(spec["path"])
    for shard, digest in spec["shards"].items():
        verify(root / shard, digest)
    model = replay.old.BASE.common.load_model(root, device)
    layer = model.model.layers[-1]
    norm = model.model.norm
    if float(norm.weight.abs().min()) <= 1e-7 or float(layer.post_feedforward_layernorm.weight.abs().min()) <= 1e-7:
        raise ValueError("Actual normalization gain is too small for this diagnostic")
    hooks = {}
    all_rows, all_vectors = {}, {}
    originals = replay.old.READ(replay.old.CASES)
    items = replay.old.READ(replay.ROWS)
    with ExitStack() as handles:
        handles.enter_context(layer.mlp.register_forward_pre_hook(capture_arguments(hooks, "skip")))
        handles.enter_context(layer.mlp.down_proj.register_forward_pre_hook(capture_arguments(hooks, "features")))
        handles.enter_context(layer.mlp.down_proj.register_forward_hook(capture_output(hooks)))
        handles.enter_context(decoder_layer_rope())
        for group, rows in items.items():
            physical = plan["batch"]
            longest = (max(len(r["input_ids"]) for r in originals[group]) + 63) // 64 * 64
            context = (longest + plan["limits"][group] + 127) // 128 * 128
            decoder = FixedShapeDecoder(model, batch=physical, context=context, physical_batch=physical,
                                        max_prompt=longest)
            graph_state = hooks.copy()
            grouped = defaultdict(list)
            for q in rows:
                grouped[(len(q["case"]["input_ids"]) + 63) // 64].append(q)
            by_id = {q["case"]["id"]: donors[group, q["case"]["id"]] for q in rows}
            all_rows[group], all_vectors[group] = [], []
            for same_width in grouped.values():
                for first in range(0, len(same_width), physical):
                    q = same_width[first:first + physical]
                    ids = [r["case"]["input_ids"] for r in q]
                    lengths = [len(x) for x in ids]
                    trace = decoder.prefill(ids, list(range(len(q))))
                    state = hooks.copy()
                    context_rows = [m - 1 for m in lengths]
                    for t in range(max(r["pivot"] for r in q) + 1):
                        now = [r if t == r["pivot"] else None for r in q]
                        result, x = measure(layer, norm, model.lm_head, now, state, context_rows,
                                            by_id, trace, physical)
                        all_rows[group].extend(result)
                        all_vectors[group].extend(x)
                        active = [t < r["pivot"] for r in q]
                        if not any(active):
                            break
                        padding = [0] * (physical - len(q))
                        tokens = [r["common"][t] if valid else 0 for r, valid in zip(q, active, strict=True)]
                        cursor = [n + t if valid else 0 for n, valid in zip(lengths, active, strict=True)]
                        decoder.step(tokens + padding, cursor + padding)
                        state, trace = graph_state, decoder.decode_logits
                        context_rows = [0] * len(q)
            del decoder
            usable = [r for r in all_rows[group] if r["eligible"]]
            print(group, len(usable), "ray", sum(r["hits_source_action"] for r in usable),
                  "pair", sum(r["pair_source_action"] for r in usable), flush=True)
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    artifact = WORK / "targets.pt"
    temp = artifact.with_suffix(".pending")
    torch.save(all_vectors, temp)
    temp.replace(artifact)
    pins = (Path(__file__), Path("src/drydistill/rms_residual_ray.py"), replay.LOCK,
            *(geometry.REPORT / f"{r}.json" for r in replay.DONORS))
    write_json(REPORT / "result.json", {
        "pins": {str(path): sha(path) for path in pins}, "metrics": all_rows,
        "target_records_sha256": sha(artifact),
        "scope": "The original Math3.1 residual entering the last FFN and its RMS branch scale are fixed. "
                 "Solve for the minimum raw branch change whose final direction matches the observed donor."
                 " If unreachable, continue along the convex combination of recipient and donor directions "
                 "to the last reachable point. A separate minimum-edit proposal targets a 0.25 logit pairwise "
                 "advantage with the same raw RMS. Recast BF16 and apply both actual norms and the original head.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    cli = parser.parse_args()
    with (replay.old.linear.WORK.parent / f"cuda{cli.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{cli.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        audit(replay.freeze(), device)

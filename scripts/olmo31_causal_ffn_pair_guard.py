"""Use early winner-rival constraints to leave unrelated FFN responses free."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.ffn_pair_guard import local_pair_gradient, projected_grams, projected_pair_update
from scripts import olmo31_causal_ffn_pair_writeback as prior
from scripts import olmo31_causal_ffn_prefix_guard as full
from scripts import olmo31_prefix_guard_confirmation as confirm
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = full.REPORT / "pair_guard"
WORK = full.WORK / "pair_guard"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
READ = full.READ


def freeze():
    origin = full.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    base = READ(full.BUILD)
    verify(full.LOCK, base["protocol_sha256"])
    if base["checkpoints"] is not None:
        raise ValueError("Full-branch protection already met the fixed displacement budget")
    confirm.freeze()
    keys = (Path(__file__), Path("src/drydistill/ffn_pair_guard.py"), full.LOCK, full.BUILD, confirm.LOCK)
    plan = origin | {
        "pins": {str(path): sha(path) for path in keys},
        "rivals": [2, 1, 4], "margin_targets": [.25, .125], "scales": [.75, .875, 1., 1.125, 1.25],
        "scope": "Use the upstream frozen developmental positions, preflight and doses. At each early native "
                 "position retain the winner's signed gap to its closest competitors. Fit each of the nine "
                 "source actions as a separate desired positive gap. Differentiate through both RMS norms and "
                 "solve the joint product Gram system within the original 512 output rows. The 1536 broad "
                 "guard positions are treated as before. The first configuration passing all prior thresholds "
                 "is eligible for confirmation; no confirmation prompts or results are read by construction.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("Predeclared pair constraints", sha(LOCK), flush=True)
    return plan


def capture_pairs(net, base, examples, rivals):
    layer = net.model.layers[-1]
    result = {}
    for start in range(0, len(examples), 8):
        rows = examples[start:start + 8]
        m = len(rows)
        features, skip = (torch.stack([r[k] for r in rows]) for k in ("features", "skip"))
        raw = F.linear(F.pad(features, (0, 0, 0, 8 - m)), base)
        residual = F.pad(skip, (0, 0, 0, 8 - m)) + layer.post_feedforward_layernorm(raw)
        logits = net.lm_head(net.model.norm(residual))[:m].float()
        winner = torch.tensor([r["next"] for r in rows], device=base.device)
        if (logits.argmax(-1) != winner).any():
            raise ValueError("Guard competitors require native winner replay")
        pos = torch.arange(m, device=base.device)
        winner_logits = logits[pos, winner].clone()
        logits[pos, winner] = -torch.inf
        best = logits.topk(rivals, dim=-1)
        weights = net.lm_head.weight
        differences = weights[winner].float()[:, None] - weights[best.indices].float()
        result.setdefault("readout", []).append(differences)
        result.setdefault("margin", []).append(winner_logits[:, None] - best.values)
        result.setdefault("features", []).append(features)
        result.setdefault("skip", []).append(skip)
        result.setdefault("raw", []).append(raw[:m])
    return {key: torch.cat(parts) for key, parts in result.items()}


def measurements(net, inputs, atoms, axes, margins):
    last = net.model.layers[-1].post_feedforward_layernorm
    final = net.model.norm
    def build(raw, skip, readout):
        return local_pair_gradient(raw, skip, last.weight, final.weight, readout,
                                   last.variance_epsilon, final.variance_epsilon)[:, axes]
    pair = torch.stack([net.lm_head.weight[x["donor_action"]].float()
                        - net.lm_head.weight[x["recipient_action"]].float() for x in inputs])
    grad = build(torch.stack([x["original"] for x in inputs]), torch.stack([x["skip"] for x in inputs]), pair)
    native = torch.tensor(margins, device=axes.device)
    guarded = [build(atoms["raw"], atoms["skip"], atoms["readout"][:, i]) for i in range(atoms["readout"].shape[1])]
    return grad, native, guarded


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    spec = plan["recipient"]
    root = Path(spec["path"])
    with ExitStack() as stack:
        loaded = Checkpoint(stack, spec)
        base = loaded.tensor(prior.KEY).to(device)
        net = full.OLD.BASE.common.load_model(root, device)
        situations = full.capture(net, plan, full.panels(plan))
        train = full.targets(plan, device)
        broad = prior.old_guard.linear.activations(net, plan["guards"])[31][1].flatten(0, 1)
        broad_out = F.linear(broad, base).float()
        axes = torch.tensor(plan["rows"], device=device)
        baseline = prior.preflight(net, base, train, broad, broad_out)
        guards = capture_pairs(net, base, situations["fit"], max(plan["rivals"]))
        fit_gradient, base_margin, other_gradients = measurements(net, train, guards, axes, baseline["pair_margin"])
        features = torch.cat((torch.stack([row["features"] for row in train]), guards["features"]))
        x, proj, norms = projected_grams(features, broad, plan["guard_ridge_relative"])
        n = len(guards["features"])
        selected = None
        tests = []
        matrix_norm = base.double().norm().item()
        for k in plan["rivals"]:
            x_k = torch.cat((x, *(x[len(train):] for _ in range(k - 1))))
            proj_k = torch.cat((proj, *(proj[len(train):] for _ in range(k - 1))))
            norms_k = torch.cat((norms, *(norms[len(train):] for _ in range(k - 1))))
            direction = torch.cat((fit_gradient, *other_gradients[:k]))
            for margin in plan["margin_targets"]:
                y = torch.cat((margin - base_margin, base_margin.new_zeros(n * k)))
                patch_rows = projected_pair_update(x_k, proj_k, norms_k, direction, y, plan["fit_ridge_relative"])
                for scale in plan["scales"]:
                    weight = base.clone()
                    weight[axes] = (base[axes].float() + scale * patch_rows).to(base.dtype)
                    energy = prior.dose(base, weight)
                    displacement = energy ** .5 / matrix_norm
                    action = prior.preflight(net, weight, train, broad, broad_out)
                    decisions = full.score_states(net, weight, situations["fit"])
                    tests.append({"rivals": k, "desired_margin": margin, "scale": scale,
                                  "relative_frobenius": displacement, "preflight": action, "early": decisions})
                    print("pair", k, margin, scale, displacement, action["top1"], action["guard_relative_rms"],
                          decisions["unchanged"], decisions["total"], flush=True)
                    if (action["top1"] >= 8 and action["guard_relative_rms"] <= .001 and displacement <= .004
                            and decisions["total"] - decisions["unchanged"] <= 1):
                        selected = (weight, patch_rows, energy, scale, tests[-1])
                        break
                if selected is not None:
                    break
            if selected is not None:
                break
        models, choice = None, None
        if selected is not None:
            positive, update_rows, energy, scale, choice = selected
            opposite_rows, reverse_scale = prior.reverse_match(base[axes], update_rows, energy, scale)
            opposite = base.clone()
            opposite[axes] = opposite_rows
            if abs(prior.dose(base, opposite) / energy - 1.) > .0025:
                raise ValueError("Actual negative-direction dose is unmatched")
            models = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for role, weight, signed in (("writeback", positive, scale), ("reverse", opposite, -reverse_scale)):
                    models[role] = {
                        "model": prior.replay.old.linear.controls.writer.write_model(
                            loaded, {prior.KEY: weight.cpu().contiguous()}, root, role, plan["parameters"]),
                        "preflight": prior.preflight(net, weight, train, broad, broad_out),
                        "physical_displacement_square": prior.dose(base, weight),
                        "native_decisions": {r: full.score_states(net, weight, rows) for r, rows in situations.items()},
                        "scale": signed,
                    }
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "attempts": tests, "selected": choice,
                       "fit_actions": len(train), "guard_positions": len(broad), "checkpoints": models})


def prospective(plan, action, device):
    fixed = confirm.freeze()
    if action != "confirm" and action != "confirm-report":
        raise ValueError("Unknown confirmation action")
    # Preserve the sealed questions and independently pinned model baselines.
    # Store this candidate in a distinct report location and use exactly the same scorer and release.
    report = confirm.REPORT
    model = confirm.model_spec

    def spec(origin, role):
        if role == "writeback":
            required = READ(BUILD)
            verify(LOCK, required["protocol_sha256"])
            return required["checkpoints"][role]["model"]
        return model(origin, role)

    proof = REPORT / "confirmation.json"
    stamp = {"protocol_sha256": sha(LOCK), "confirmation_sha256": sha(confirm.LOCK), "construction_sha256": sha(BUILD)}
    if proof.exists() and READ(proof) != stamp:
        raise ValueError("Confirmation binding changed")
    write_json(proof, stamp)
    with patch.object(confirm, "model_spec", spec):
        if action == "confirm":
            confirm.run(fixed, "writeback", device)
        else:
            confirm.report(fixed)
            summary = report / "evaluation.json"
            write_json(REPORT / "confirmation_summary.json", {"result": str(summary), "sha256": sha(summary)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+",
                     choices=("freeze", "construct", "anchor", "writeback", "reverse", "report", "confirm",
                              "confirm-report"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "confirm-report":
            prospective(p, action, None)
        elif action == "report":
            with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                prior.report(p)
        else:
            with (full.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if action == "construct":
                    construct(p, device)
                elif action == "confirm":
                    prospective(p, action, device)
                else:
                    with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                        prior.run_model(p, action, device)

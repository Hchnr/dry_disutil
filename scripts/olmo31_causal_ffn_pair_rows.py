"""Concentrate causal FFN action edits on sensitive output rows before BF16 casting."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.rms_pair_rows import last_pair_on_rows, shared_rows
from scripts import olmo31_causal_ffn_pair_native_cells as previous
from scripts import olmo31_causal_ffn_pair_writeback as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = prior.REPORT / "output_rows"
WORK = prior.WORK / "output_rows"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"


def freeze():
    plan = prior.freeze()
    if LOCK.exists():
        record = prior.READ(LOCK)
        for path, digest in record["pins"].items():
            verify(Path(path), digest)
        return record
    last = prior.READ(previous.BUILD)
    verify(previous.LOCK, last["protocol_sha256"])
    if last["checkpoints"] is not None:
        raise ValueError("Prior BF16 remedy was already accepted")
    sources = (Path(__file__), Path("src/drydistill/rms_pair_rows.py"), prior.LOCK, previous.BUILD)
    record = plan | {"pins": {str(p): sha(p) for p in sources}, "widths": [256, 512, 1024],
                     "scope": "Keep all nine causal targets, 1536 guard positions, held fold, BF16 guard limit, "
                              "and native parameter count unchanged. For each frozen width choose shared raw "
                              "output axes by normalized tangent readout sensitivity across the causal states. "
                              "Solve the same fixed-radius 0.25 pair edit within those axes. Only their down "
                              "projection rows can change. Select the first candidate under the old preflight "
                              "limits; the reverse control keeps the same rows and physical Frobenius dose."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, record)
    return record


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, prior.READ(BUILD)["protocol_sha256"])
        return
    p = prior.ray.WORK / "targets.pt"
    data = torch.load(p, weights_only=True)
    index = {(g, row["id"]): row for g, samples in data.items() for row in samples}
    training = [index[tuple(pair)] for pair in plan["target_rows"]]
    root = Path(plan["recipient"]["path"])
    with ExitStack() as stack:
        parts = Checkpoint(stack, plan["recipient"])
        model = prior.replay.old.BASE.common.load_model(root, device)
        block = model.model.layers[-1]
        post, final = block.post_feedforward_layernorm, model.model.norm
        raw, skip, inputs = [torch.stack([row[k] for row in training]).to(device)
                             for k in ("original", "skip", "features")]
        pair = torch.stack([model.lm_head.weight[row["donor_action"]].float()
                            - model.lm_head.weight[row["recipient_action"]].float() for row in training])
        guard = prior.old_guard.linear.activations(model, plan["guards"])[31][1].flatten(0, 1)
        base = parts.tensor(prior.KEY).to(device)
        old_guard = F.linear(guard, base).float()
        baseline_norm = base.double().square().sum().sqrt().item()
        attempts = []
        selected = None
        for width in plan["widths"]:
            axes = shared_rows(raw, post.weight, final.weight, pair, width)
            targets = [last_pair_on_rows(s, w, post.weight, final.weight, v, post.variance_epsilon, .25, axes)
                       for s, w, v in zip(skip, raw, pair, strict=True)]
            if any(t is None for t in targets):
                attempts.append({"width": width, "feasible_targets": sum(t is not None for t in targets)})
                continue
            desire = torch.stack(targets).float() - raw.float()
            delta = prior.fit_update(inputs, desire, guard, plan["guard_ridge_relative"], plan["fit_ridge_relative"])
            for scale in plan["scales"]:
                weight = base.clone()
                weight[axes] = (base[axes].float() + scale * delta[axes]).to(base.dtype)
                energy = prior.dose(base, weight)
                relative = energy**.5 / baseline_norm
                audit = prior.preflight(model, weight, training, guard, old_guard)
                item = {"width": width, "scale": scale, "relative_frobenius": relative, **audit}
                attempts.append(item)
                print(item, flush=True)
                if audit["top1"] >= .8 * len(training) and audit["guard_relative_rms"] <= .001 and relative <= .004:
                    selected = axes, delta, weight, energy, item
                    break
            if selected is not None:
                break
        models, selection = None, None
        if selected is not None:
            axes, delta, weight, energy, selection = selected
            negative = torch.zeros_like(delta)
            negative[axes] = delta[axes]
            opposite, scale = prior.reverse_match(base, negative, energy, selection["scale"])
            unchanged = torch.ones(len(base), dtype=torch.bool, device=device)
            unchanged[axes] = False
            opposite[unchanged] = base[unchanged]
            dose_reverse = prior.dose(base, opposite)
            if abs(dose_reverse - energy) > .0025 * energy:
                raise ValueError("Independent BF16 dose failed on the fixed axes")
            selection |= {"rows": axes.tolist(), "reverse_magnitude": scale}
            models = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for role, value in zip(prior.ROLES, (weight, opposite), strict=True):
                    if not torch.equal(base[unchanged].view(torch.int16), value[unchanged].view(torch.int16)):
                        raise ValueError("Untouched output rows were modified")
                    model_spec = prior.replay.old.linear.controls.writer.write_model(
                        parts, {prior.KEY: value.cpu().contiguous()}, root, role, plan["parameters"])
                    models[role] = {"model": model_spec, "preflight": prior.preflight(model, value, training, guard,
                                                                                   old_guard),
                                    "physical_displacement_square": prior.dose(base, value)}
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "fit_actions": len(training), "guard_positions": len(guard),
                       "scales": attempts, "selected": selection, "checkpoints": models})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct", "anchor", "report", *prior.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    opts = cli.parse_args()
    frozen = freeze()
    for action in opts.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "report":
            with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                prior.report(frozen)
        else:
            with (prior.replay.old.linear.WORK.parent / f"cuda{opts.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{opts.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if action == "construct":
                    construct(frozen, device)
                else:
                    with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                        prior.run_model(frozen, action, device)

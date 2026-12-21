"""Refit a fixed 32B value rank from the admitted parent's full predictive Fisher."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as prior
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

base, ranks, release = prior.base, prior.ranks, prior.release
REPORT = base.REPORT / "predictive_fisher_basis_120"
OUT = base.OUT / "predictive_fisher_basis_120"
ROLES = {"equal_trace_fisher_blend": 0.5, "predictive_fisher": 1.0}
DRAWS, SEED = 2, 193187


def freeze(devices):
    parent = base.REPORT / "protocol.json"
    reference = ranks.report_path(120)
    frozen = release.read(reference / "construction.json")["roles"]["postnorm_allocated"]
    old = release.read(reference / "result.json")["roles"]["postnorm_allocated"]["development"]
    control = {name: str(reference / "postnorm_allocated" / "development" / f"{name}.jsonl") for name in old}
    if any(base.sha256(Path(path)) != old[name]["scores_sha256"] for name, path in control.items()):
        raise ValueError("The reference 4.338% scores changed")
    sources = (Path(__file__), Path(prior.__file__), Path(ranks.__file__), Path(base.__file__), parent,
               reference / "construction.json", reference / "result.json", release.DEFAULT_PACKAGE / "standalone.json")
    plan = {"fixed_source_sha256": {str(p): base.sha256(p) for p in sources}, "devices": list(map(str, devices)),
            "split": 32, "roles": ROLES, "control_scores": control, "control_weights_sha256": frozen["sha256"],
            "widths": frozen["widths"], "parameters": frozen["student_parameters"],
            "seed": SEED, "sketches_per_input": DRAWS,
            "method": "On the same four 512-token training windows, reproduce the post-RMS attended "
                      "activation covariances. At each actual parent output position draw a class from the "
                      "full softmax and an independent sign. Backpropagate the signed categorical score "
                      "(gathered logit minus full-probability-weighted mean logit, with probabilities frozen). "
                      "Use two full sketches per forward. Project the O-output adjoint through its actual "
                      "five O shards and undo the input RMS scalar before forming a moment. Fit fixed-width "
                      "new bases using pure Fisher, or an equal trace mixture with the original local metric. "
                      "No true next-token labels, full teacher forward, or optimizer step is used.",
            "gate": "Actual V/O export must keep every group's physical width. Both fixed 2K teacher-paired "
                    "PPL upper bounds <=+2% open the original two 2K and one 8K independent holdout."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    file = REPORT / "protocol.json"
    if file.exists() and release.read(file) != plan:
        raise ValueError("The frozen Fisher basis comparison changed")
    if not file.exists():
        base.save(file, plan)
    return release.read(parent), plan


def predictive_score(logits, probability, generator):
    """A single independent score sketch of the full softmax predictive Fisher."""
    labels = torch.multinomial(probability, 1, generator=generator)
    signs = torch.randint(0, 2, (logits.shape[0],), device=logits.device, generator=generator) * 2 - 1
    residual = logits.gather(-1, labels).flatten() - (logits * probability).sum(-1)
    return (signs * residual).mean()


def collect(model, reference, device):
    layers = reference["local_zero_based_layers"]
    shape = (base.VALUE_HEADS, base.HEAD_DIM, base.HEAD_DIM)
    covariance = {i: torch.zeros(shape, dtype=torch.float64) for i in layers}
    fisher = {i: torch.zeros(shape, dtype=torch.float64) for i in layers}
    seen_forward, seen_sketch = set(), set()
    total_heads = base.VALUE_HEADS * base.QUERIES_PER_VALUE
    generator = torch.Generator(device=device).manual_seed(SEED)

    def attach(i, module, args, out):
        with torch.no_grad():
            eps = model.model.layers[i].post_attention_layernorm.variance_epsilon
            radius = (out.detach().float().square().mean(-1, keepdim=True) + eps).rsqrt()
            local = base.covariances(args[0].detach().float() * radius, total_heads)
            covariance[i].add_(local.view(base.VALUE_HEADS, base.QUERIES_PER_VALUE, *shape[1:]).mean(dim=1))
            seen_forward.add(i)

        @torch.no_grad()
        def capture(grad):
            use = grad.float() / radius
            derivative = use @ module.weight.float()
            local = base.covariances(derivative, total_heads)
            fisher[i].add_(local.view(base.VALUE_HEADS, base.QUERIES_PER_VALUE, *shape[1:]).sum(dim=1))
            seen_sketch.add(i)

        out.register_hook(capture)

    with torch.enable_grad(), ExitStack() as scopes:
        for i in layers:
            o = model.model.layers[i].self_attn.o_proj
            scopes.callback(o.register_forward_hook(partial(attach, i)).remove)
        for j, window in enumerate(reference["calibration"]["frozen_input_tokens"]):
            seen_forward.clear()
            ids = torch.tensor([window], device=device)
            x = model.get_input_embeddings()(ids).detach().requires_grad_()
            logits = model(inputs_embeds=x, use_cache=False).logits[0].float()
            probability = logits.detach().softmax(-1)
            if seen_forward != set(layers):
                raise ValueError("Incomplete attended activation census")
            for draw in range(DRAWS):
                seen_sketch.clear()
                backward = predictive_score(logits, probability, generator)
                torch.autograd.grad(backward, x, retain_graph=draw + 1 < DRAWS)
                if seen_sketch != set(layers):
                    raise ValueError("Incomplete full-output predictive sketch")
            print("Real predictive Fisher sketches", j + 1, DRAWS, flush=True)
            del logits, probability, x, backward
    return covariance, fisher


def factor_bases(model, covariance, fisher, width_by_layer):
    bases = {role: {} for role in ROLES}
    diagnostic = {role: {} for role in ROLES}
    for i, widths in width_by_layer.items():
        layer, _, output = ranks.original_vo(model, i)
        weights = layer.post_attention_layernorm.weight.double()[None, None, :, None]
        weighted = output * weights
        local = (weighted.mT @ weighted).sum(dim=1)
        empirical = fisher[i].to(output.device)
        observed = covariance[i].to(output.device)[None]
        local_trace = local.diagonal(dim1=-2, dim2=-1).sum(-1)
        empirical_trace = empirical.diagonal(dim1=-2, dim2=-1).sum(-1)
        if not torch.isfinite(empirical).all() or not (empirical_trace > 0).all():
            raise ValueError("The full-output sketches have a missing or invalid value direction")
        empirical = empirical * (local_trace / empirical_trace)[:, None, None]
        old_e, old_d, _ = ranks.basis_and_risk(observed, local)
        for role, strength in ROLES.items():
            encode, decode, _ = ranks.basis_and_risk(observed, torch.lerp(local, empirical, strength))
            bases[role][i] = encode, decode
            moved = []
            for head, width in enumerate(widths):
                if width < base.HEAD_DIM:
                    old = old_e[head, :width].mT @ old_d[head, :, :width].mT
                    new = encode[head, :width].mT @ decode[head, :, :width].mT
                    moved.append(float((new - old).norm() / old.norm()))
            diagnostic[role][i] = moved
    return bases, diagnostic


def run(devices):
    ref, plan = freeze(devices)
    widths = {int(i): rows for i, rows in plan["widths"].items()}
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"]).requires_grad_(False)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    with torch.no_grad(), prior.olmo_layer_rope(model):
        start = monotonic()
        covariance, sketch = collect(model, ref, devices[0])
        bases, diag = factor_bases(model, covariance, sketch, widths)
        stats = OUT / "projected_moments.safetensors"
        save_file({f"attended.{i}": cov for i, cov in covariance.items()} |
                  {f"fisher.{i}": cov for i, cov in sketch.items()}, stats)
        with patch.object(prior, "OUT", OUT):
            receipts = {role: prior.export(model, plan, bases[role], widths, role) for role in ROLES}
        base.save(REPORT / "construction.json", {"roles": receipts, "relative_operators": diag,
                                                "seconds": monotonic() - start, "covariances_sha256": base.sha256(stats)})
        result = {}
        for role, receipt in receipts.items():
            with torch.inference_mode(), ranks.installed(model, receipt), patch.object(base, "REPORT", REPORT):
                development = base.evaluate(model, tokenizer, ref, role, "development")
                admitted = all(item["passes_2pct"] for item in development.values())
                hold = base.evaluate(model, tokenizer, ref, role, "holdout") if admitted else None
            comparison = {name: prior.compare(Path(plan["control_scores"][name]), REPORT / role / "development" /
                                              f"{name}.jsonl") for name in development}
            result[role] = {"development": development, "holdout": hold, "versus_same_parameters": comparison,
                            "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            base.save(REPORT / "result.json", {"roles": result, "protocol_sha256": base.sha256(REPORT / "protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for i in sorted(args.devices):
            file = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])

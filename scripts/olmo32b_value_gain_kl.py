"""Choose one folded GQA correction using the parent's full next-token distribution."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_fisher_basis as fisher
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

base, ranks, release = fisher.base, fisher.ranks, fisher.release
REPORT = base.REPORT / "folded_parent_kl_gain_120"
OUT = base.OUT / "folded_parent_kl_gain_120"
ROLE = "predictive_kl_folded_gain"
GRID = (0.0, 0.25, 0.5, 1.0)
RADIUS, SEED = 0.03125, 550139


def freeze(devices):
    parent = base.REPORT / "protocol.json"
    control = ranks.report_path(120)
    historical = release.read(control / "construction.json")["roles"]["postnorm_allocated"]
    scores = release.read(control / "result.json")["roles"]["postnorm_allocated"]["development"]
    measurements = {task: str(control / "postnorm_allocated" / "development" / f"{task}.jsonl") for task in scores}
    if any(base.sha256(Path(path)) != scores[task]["scores_sha256"] for task, path in measurements.items()):
        raise ValueError("Changed archived same-width scores")
    plan = {"sources": {str(p): base.sha256(p) for p in (parent, Path(__file__), Path(fisher.__file__),
                  Path(ranks.__file__), control / "construction.json", control / "result.json",
                  release.DEFAULT_PACKAGE / "standalone.json")}, "devices": list(map(str, devices)), "split": 32,
            "control": historical, "development_reference": measurements, "maximum_relative_gain": RADIUS,
            "fixed_dose_grid": list(GRID), "seed": SEED,
            "construction": "Keep the exact compact V, Q, K, FFN, tokenizer, and every head width. Cache the full "
                            "4.045%-parent soft distribution on the four frozen windows, without the complete "
                            "original teacher or any true next-token labels. At the exact 4.338% child score "
                            "the KL gradient against a multiplicative gain for the retained O columns of each "
                            "compressed shared group. Compute its diagonal curvature from two independent "
                            "predictive score probes of the child per window. Use one closed-form damped step "
                            "with the mean of these doc gradients and the median positive curvature as ridge. "
                            "Apply bounded relative gains only to compressed groups.",
            "selection": "In the physical BF16 folded weights, score actual mean doc KL plus one quarter of the "
                         "worst fit document at 0, 1/4, 1/2 and 1 dose. Choose once on construction only. "
                         "Read no development score to choose dose. If zero wins, stop. Otherwise re-read charged "
                         "weights from disk and apply the same original +2% development and holdout gates."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("The frozen label-free folding protocol changed")
    if not lock.exists():
        base.save(lock, plan)
    return release.read(parent), plan


def parent_targets(model, inputs):
    result = []
    for ids in inputs:
        logits = model(ids, use_cache=False).logits[0].float()
        result.append(logits.log_softmax(-1).cpu())
    return result


def kl_rows(logits, target):
    log_self = logits.log_softmax(-1)
    return ((target - log_self) * target.exp()).sum(dim=-1)


def modules(model, widths):
    return {i: model.model.layers[i].self_attn.o_proj for i, row in widths.items() if min(row) < base.HEAD_DIM}


def gradient(model, output, inputs, parent):
    def pre(index, _module, args):
        scale = (1.0 + gates[index]).repeat_interleave(base.QUERIES_PER_VALUE * base.HEAD_DIM)
        return ((args[0].float() * scale).to(args[0].dtype),)

    device = inputs[0].device
    generator = torch.Generator(device=device).manual_seed(SEED)
    gates = {i: torch.zeros(base.VALUE_HEADS, device=proj.weight.device, requires_grad=True)
             for i, proj in output.items()}
    gradient_list, curvature_list, originals = [], [], []
    with torch.enable_grad(), ExitStack() as hooks:
        for i, proj in output.items():
            hooks.callback(proj.register_forward_pre_hook(partial(pre, i)).remove)
        for ids, response in zip(inputs, parent, strict=True):
            logits = model(ids, use_cache=False).logits[0].float()
            loss = kl_rows(logits, response.to(device)).mean()
            originals.append(float(loss.detach()))
            true_grad = torch.autograd.grad(loss, tuple(gates.values()), retain_graph=True)
            gradient_list.append(torch.stack([item.cpu() for item in true_grad]))
            p = logits.detach().softmax(-1)
            squares = []
            for draw in range(fisher.DRAWS):
                probe = fisher.predictive_score(logits, p, generator)
                sample = torch.autograd.grad(probe, tuple(gates.values()), retain_graph=draw + 1 < fisher.DRAWS)
                squares.append(torch.stack([item.square().cpu() for item in sample]) * logits.shape[0])
            curvature_list.append(torch.stack(squares).mean(0))
            del logits, p, loss, probe
    return torch.stack(gradient_list).mean(0), torch.stack(curvature_list).mean(0), originals


def scaled(widths, originals, direction, dose):
    weights = {}
    for k, (i, old) in enumerate(originals.items()):
        columns = torch.tensor(widths[i]) * base.QUERIES_PER_VALUE
        scale = torch.repeat_interleave(1.0 + dose * direction[k], columns)
        weights[i] = (old.float() * scale).bfloat16().contiguous()
    return weights


def copy(output, weights):
    for i, module in output.items():
        module.weight.copy_(weights[i])


def fit_loss(model, inputs, targets):
    losses = []
    for sequence, parent in zip(inputs, targets, strict=True):
        student = model(sequence, use_cache=False).logits[0].float()
        losses.append(float(kl_rows(student, parent.to(student.device)).mean()))
    return losses


@torch.inference_mode(False)
def run(devices):
    ref, plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"]).requires_grad_(False)
    source = plan["control"]
    widths = {int(i): row for i, row in source["widths"].items()}
    original_receipt = {**source, "widths": widths}
    inputs = [torch.tensor([row], device=devices[0]) for row in ref["calibration"]["frozen_input_tokens"]]
    with torch.no_grad(), fisher.prior.olmo_layer_rope(model):
        started = monotonic()
        targets = parent_targets(model, inputs)
        with ranks.installed(model, original_receipt):
            model.requires_grad_(False)
            output = modules(model, widths)
            keep = torch.tensor([[w < base.HEAD_DIM for w in widths[i]] for i in output])
            grad, curvature, replay = gradient(model, output, inputs, targets)
            positive = curvature[keep & (curvature > 0)]
            if not positive.numel() or not torch.isfinite(grad).all() or not torch.isfinite(curvature).all():
                raise ValueError("Invalid predictive KL step")
            ridge = float(positive.median())
            direction = (-grad / (curvature + ridge)).clamp(-RADIUS, RADIUS).masked_fill(~keep, 0.0)
            originals = {i: part.weight.detach().cpu() for i, part in output.items()}
            fit = {}
            for dose in GRID:
                copy(output, scaled(widths, originals, direction, dose))
                docs = fit_loss(model, inputs, targets)
                fit[dose] = {"per_doc_kl": docs, "score": sum(docs) / len(docs) + 0.25 * max(docs)}
                print("Actual BF16 folded predictive KL", dose, fit[dose], flush=True)
            selected = min(GRID, key=lambda dose: fit[dose]["score"])
            payload = {"fit": fit, "selected_dose": selected, "initial_gradient_forward_kl": replay,
                       "curvature_ridge": ridge, "bounds": RADIUS, "effective_gains": (1 + direction * selected).tolist(),
                       "layers_recorded": list(output), "seconds": monotonic() - started}
            base.save(REPORT / "construction.json", payload)
            if selected == 0.0:
                return
            new = scaled(widths, originals, direction, selected)
            disk = OUT / "o_only.safetensors"
            save_file({str(i): tensor for i, tensor in new.items()}, disk, metadata={"format": "pt"})
            with safe_open(disk, framework="pt", device="cpu") as file:
                if any(not file.get_tensor(str(i)).view(torch.int16).equal(w.view(torch.int16)) for i, w in new.items()):
                    raise ValueError("The chosen BF16 predictive repair changed after serialization")
            copy(output, {int(i): t for i, t in load_file(disk).items()})
            if sum(t.numel() for t in model.parameters()) != source["student_parameters"]:
                raise ValueError("Folding gains changed the model's physical width")
            payload.update(overlay_path=str(disk), overlay_sha256=base.sha256(disk),
                           changed_tensors=sum(not new[i].equal(originals[i]) for i in new),
                           changed_values=sum(int((new[i].view(torch.uint16) != originals[i].view(torch.uint16)).sum())
                                              for i in new))
            base.save(REPORT / "construction.json", payload)
            with torch.inference_mode(), patch.object(base, "REPORT", REPORT):
                development = base.evaluate(model, tokenizer, ref, ROLE, "development")
                admitted = all(row["passes_2pct"] for row in development.values())
                hold = base.evaluate(model, tokenizer, ref, ROLE, "holdout") if admitted else None
            comparison = {name: fisher.prior.compare(Path(plan["development_reference"][name]),
                          REPORT / ROLE / "development" / f"{name}.jsonl") for name in development}
            base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"),
                                              "development": development, "holdout": hold,
                                              "physical_parameters": source["student_parameters"],
                                              "equal_budget_comparison": comparison})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, default=(0, 2))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for i in sorted(args.devices):
            lock = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])

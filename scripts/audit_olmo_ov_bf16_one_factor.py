"""Check rounding-aware BF16 edits with one original OLMo attention factor held fixed."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights
from scripts import olmo_ov_product_transport as previous
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.olmo_swiglu_function_arithmetic import interpolate


REPORT = REPORTS / "olmo_ov_bf16_one_factor"
PLAN = REPORT / "plan.json"
PILOT = tuple((16, head) for head in (0, 11, 19, 31))
TEST = tuple((layer, head) for layer in (18, 22, 26, 30) for head in (1, 9, 17, 25))
FROZEN = ("V", "O")
MAX_CONDITION, REQUIRED_REDUCTION = 1e6, .20


def read(path):
    return json.loads(Path(path).read_bytes())


def check():
    lock = read(PLAN)
    for path, digest in lock["sources"].items():
        verify(Path(path), digest)
    return lock


def freeze():
    if PLAN.exists():
        return check()
    files = [Path(__file__), Path(previous.__file__), previous.PLAN, previous.REPORT / "fit.json",
             previous.REPORT / "restore.json", previous.REPORT / "uniform.json",
             previous.REPORT / "precision_audit.json", Path("scripts/olmo_swiglu_function_arithmetic.py"),
             Path("src/drydistill/fusion_export.py"), previous.BASE / "source.json",
             *(previous.evaluation.receipt(role) for role in ("code31", "math31", "donor_only"))]
    plan = {"sources": {str(p): sha(p) for p in files}, "pilot_layer_head": list(map(list, PILOT)),
            "heldout_layer_head": list(map(list, TEST)), "alpha": previous.ALPHA,
            "selection": "Using only four previously audited heads, reject either fixed factor if any Gram condition number is over 1e6. Among eligible choices minimize summed exact FP64 irreducible least-squares squared error. Tie prefers fixed V.",
            "condition_limit": MAX_CONDITION,
            "algorithm": "Keep the original Code BF16 factor. Solve the other in FP64 by the 128x128 Gram. Initialize with nearest BF16. In order of descending Gram diagonal, and then the reverse order, update each active coordinate of all output rows to its nearest BF16 coordinate conditional minimizer, accepting decreases only. Use the unchanged target from the prior OV transport.",
            "comparison": "Read original stored BF16 OV refactor and original matched-dose raw arithmetic. Also build an independent raw Math-base additive control with total realized BF16 V+O squared dose matched per head to the new one-factor edit; record unrounded fixed-alpha direct and refactor/least-squares errors separately.",
            "gate": "Across the 16 untouched heads, summed actual BF16 one-factor product error has to be at least 20 percent below both the prior actual matched-control error and the new actual total-dose matched additive error. No further candidates if failed.",
            "required_reduction": REQUIRED_REDUCTION, "text_tokens": 0, "model_forwards": 0, "backwards": 0}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, plan)
    print("frozen", sha(PLAN), flush=True)
    return plan


def load_head(files, names, layer, head):
    part = slice(head * previous.WIDTH, (head + 1) * previous.WIDTH)
    v, o = (f"model.layers.{layer}.self_attn.{name}_proj.weight" for name in ("v", "o"))
    return (files[names[v]].get_slice(v)[part, :], files[names[o]].get_slice(o)[:, part])


def target_parts(vo):
    (vc, oc), (vm, om), (vb, ob) = vo
    alpha = previous.ALPHA
    return (oc.double(), alpha * om.double(), -alpha * ob.double()), (vc.double(), vm.double(), vb.double())


def loss(parts, candidate):
    outputs, values = parts
    v, o = candidate
    return float(previous.product_norm((*outputs, -o.double()), (*values, v.double())))


def fit_one_factor(vo, parts, fixed):
    vc, oc = [x.double() for x in vo[0]]
    left, right = parts
    if fixed == "V":
        variable, basis = oc, vc
    else:
        variable, basis = vc.mT, oc.mT
        left, right = tuple(x.mT for x in right), tuple(x.mT for x in left)
    gram = basis @ basis.mT
    spectrum = torch.linalg.eigvalsh(gram)
    if spectrum[0] <= 0:
        raise ValueError("Singular fixed BF16 factor")
    gram_condition = float(spectrum[-1] / spectrum[0])
    moment = sum(l @ (r @ basis.mT) for l, r in zip(left[1:], right[1:], strict=True))
    continuous = variable + torch.linalg.solve(gram, moment.mT).mT
    return continuous, gram, gram_condition


def physical_pair(active, anchor, fixed):
    vc, oc = anchor
    return (vc, active) if fixed == "V" else (active.mT, oc)


def coordinate_round(continuous, gram):
    initial = continuous.to(torch.bfloat16)
    current = initial.double()
    gradient = (current - continuous) @ gram
    accepted = []
    order = gram.diagonal().argsort(descending=True, stable=True).tolist()
    for sweep in (order, order[::-1]):
        changes = 0
        for col in sweep:
            optimum = current[:, col] - gradient[:, col] / gram[col, col]
            delta = optimum.to(torch.bfloat16).double() - current[:, col]
            gain = delta * (2 * gradient[:, col] + delta * gram[col, col])
            delta = torch.where(gain < 0, delta, 0.)
            current[:, col].add_(delta)
            gradient.add_(delta[:, None] * gram[col])
            changes += int(torch.count_nonzero(delta))
        accepted.append(changes)
    return initial, current.to(torch.bfloat16), accepted


def energy(anchor, candidate):
    return sum(float((a.double() - b.double()).square().sum()) for a, b in zip(anchor, candidate, strict=True))


def physical_comparison(vo, target_dose, index):
    anchor = vo[0]
    joined = torch.cat([x.flatten().float() for x in anchor])
    delta = torch.cat([(m.float() - b.float()).flatten() for m, b in zip(vo[1], vo[2], strict=True)])
    written, dose, scale, boundary = interpolate(joined, delta, target_dose, index)
    return tuple(a.reshape_as(b) for a, b in zip(written.split([x.numel() for x in anchor]), anchor, strict=True)), {
        "energy": dose, "scale": scale, "boundary_coordinates": boundary}


@torch.inference_mode()
def run():
    plan = check()
    if (REPORT / "results.json").is_file():
        raise FileExistsError("The single locked CPU diagnosis already ran")
    start = monotonic()
    past = read(previous.REPORT / "fit.json")
    old_layers = {r["layer"]: r for r in past["layers"]}
    folders = [previous.evaluation.folder("code31"), previous.evaluation.folder("math31"), previous.BASE]
    models = list(map(Weights, folders))
    with ExitStack() as context:
        readers = [{name: context.enter_context(safe_open(w.path / name, framework="pt", device="cpu"))
                    for name in w.source["weights"]} for w in models]
        prior = {role: context.enter_context(safe_open(previous.CACHE / role / "model.safetensors", framework="pt", device="cpu"))
                 for role in ("restore", "uniform")}

        def teacher(p):
            return [load_head(files, w.mapping, *p) for w, files in zip(models, readers, strict=True)]

        pilot = []
        for layer, head in plan["pilot_layer_head"]:
            vo = teacher((layer, head))
            parts = target_parts(vo)
            options = {}
            for fixed in FROZEN:
                estimate, _, cond = fit_one_factor(vo, parts, fixed)
                options[fixed] = {"fp64_floor": loss(parts, physical_pair(estimate, vo[0], fixed)), "gram_condition": cond}
            pilot.append({"layer": layer, "head": head, "fixed_options": options})
        permitted = [fixed for fixed in FROZEN if all(r["fixed_options"][fixed]["gram_condition"] <= MAX_CONDITION for r in pilot)]
        chosen = min(permitted, key=lambda f: sum(r["fixed_options"][f]["fp64_floor"] for r in pilot))
        choice = {"plan_sha256": sha(PLAN), "frozen_factor": chosen, "pilot_only": pilot}
        marker = REPORT / "selection.json"
        if marker.exists() and read(marker) != choice:
            raise ValueError("The pilot decision changed after it was recorded")
        write_json(marker, choice)
        print("frozen original weight", chosen, sha(marker), flush=True)

        observations = []
        for layer, head in plan["heldout_layer_head"]:
            coordinates = (layer, head)
            vo = teacher(coordinates)
            parts = target_parts(vo)
            alpha = previous.ALPHA
            raw = tuple(c.float() + alpha * (m.float() - b.float()) for c, m, b in zip(*vo, strict=True))
            phased = {role: load_head({0: fp}, dict.fromkeys(fp.keys(), 0), *coordinates) for role, fp in prior.items()}
            estimate, gram, cond = fit_one_factor(vo, parts, chosen)
            if cond > MAX_CONDITION:
                raise ValueError(f"Ill-conditioned lock-fixed factor on a heldout head: {coordinates}")
            nearest, rounded, sweeps = coordinate_round(estimate, gram)
            actual = physical_pair(rounded, vo[0], chosen)
            matched, dose = physical_comparison(vo, energy(vo[0], actual), 32 * layer + head)
            values, outputs, _ = previous.project([tuple(x.float() for x in row) for row in vo], alpha)
            losses = {"two_factor_refactor_fp32": loss(parts, (values, outputs)),
                      "direct_fixed_alpha_fp32": loss(parts, raw),
                      "direct_fixed_alpha_bf16": loss(parts, tuple(x.bfloat16() for x in raw)),
                      "previous_refactor_actual_bf16": loss(parts, phased["restore"]),
                      "previous_direct_actual_bf16": loss(parts, phased["uniform"]),
                      "one_factor_fp64_floor": loss(parts, physical_pair(estimate, vo[0], chosen)),
                      "one_factor_fp32": loss(parts, physical_pair(estimate.float(), vo[0], chosen)),
                      "one_factor_nearest_bf16": loss(parts, physical_pair(nearest, vo[0], chosen)),
                      "one_factor_coordinate_bf16": loss(parts, actual),
                      "new_total_dose_matched_direct_bf16": loss(parts, matched)}
            for role, key in (("restore", "previous_refactor_actual_bf16"), ("uniform", "previous_direct_actual_bf16")):
                old_value = old_layers[layer]["bf16_product_error"][role][head]
                if abs(losses[key] - old_value) > 3e-10:
                    raise ValueError(f"Originally archived physical OV slice fails to reproduce: {coordinates}, {role}")
            if losses["one_factor_coordinate_bf16"] > losses["one_factor_nearest_bf16"] + 1e-11:
                raise ValueError("Nearest-BF16 initializer had lower true Gram error than coordinate result")
            error = rounded.double() - estimate
            quant = float(((error @ gram) * error).sum())
            if abs(losses["one_factor_coordinate_bf16"] - losses["one_factor_fp64_floor"] - quant) > 2e-10:
                raise ValueError("Full product error disagrees with the fixed-factor Gram decomposition")
            observations.append({"layer": layer, "head": head, "errors": losses, "sweeps_changed_coordinates": sweeps,
                                 "coordinate_error_from_gram": quant, "gram_condition": cond,
                                 "doses": {"new_rounded": energy(vo[0], actual), "new_matched_direct": dose,
                                           "previous_direct": energy(vo[0], phased["uniform"])}})
            print("heldout", layer, head, losses["one_factor_coordinate_bf16"], losses["previous_direct_actual_bf16"], flush=True)
    totals = {k: sum(row["errors"][k] for row in observations) for k in observations[0]["errors"]}
    compared = ("previous_direct_actual_bf16", "new_total_dose_matched_direct_bf16")
    result = {"plan_sha256": sha(PLAN), "selection_sha256": sha(marker), "frozen_factor": chosen,
              "heads": observations, "summed_squared_errors": totals, "comparators": {
                  k: {"observed_reduction_fraction": 1 - totals["one_factor_coordinate_bf16"] / totals[k],
                      "irreducible_floor_ratio": totals["one_factor_fp64_floor"] / totals[k]} for k in compared},
              "local_admitted": all(totals["one_factor_coordinate_bf16"] <= (1 - REQUIRED_REDUCTION) * totals[k] for k in compared),
              "elapsed_seconds": monotonic() - start, "model_forwards": 0, "backwards": 0}
    write_json(REPORT / "results.json", result)
    print("complete", chosen, totals, result["local_admitted"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run()

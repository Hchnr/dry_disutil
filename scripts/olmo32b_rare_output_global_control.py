"""Equal-budget global-basis control for the frozen OLMo 32B grouped output experiment."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_grouped as grouped
import torch
from safetensors import safe_open
from safetensors.torch import load_file

anchors, witnesses, first = grouped.anchors, grouped.witnesses, grouped.first
base, shared = first.base, first.shared
REPORT = anchors.REPORT / "equal_budget_global_basis"
OUT = anchors.OUT / "equal_budget_global_basis"
SPECTRAL = grouped.ROLES[0]
ROLE = "global_rank1732"
RANK = 1732
TAIL, WIDTH = 8192, 5120
SPECTRAL_FACTOR_PARAMETERS = 16 * 256 * (512 + WIDTH)
GLOBAL_FACTOR_PARAMETERS = RANK * (TAIL + WIDTH)
DIFFERENCE = SPECTRAL_FACTOR_PARAMETERS - GLOBAL_FACTOR_PARAMETERS


def freeze(devices):
    path = REPORT / "protocol.json"
    if path.exists():
        plan = base.read(path)
        if plan["devices"] != [str(d) for d in devices]:
            raise ValueError("Use the frozen native device pair")
        for filename, expected in plan["source_sha256"].items():
            if shared.sha256(Path(filename)) != expected:
                raise ValueError(f"Changed frozen file {filename}")
        return plan
    group, parent = grouped.freeze()
    body_manifest = first.PARENT / first.accepted.MANIFEST
    group_manifest = grouped.OUT / SPECTRAL / first.accepted.MANIFEST
    original = shared.REPORT / "protocol.json"
    fresh = first.accepted.GLOBAL / "protocol.json"
    fresh_teacher = first.accepted.GLOBAL / "teacher/fresh_c4.jsonl"
    gp = grouped.REPORT / "construction.json"
    control_role = grouped.REPORT / SPECTRAL
    if (len(group["tail"]), group["groups"], group["rank_per_group"], DIFFERENCE) != (TAIL, 16, 256, 12288):
        raise ValueError("The comparator no longer matches the locked factor capacity")
    if (base.read(group_manifest)["physical_parameters"] != group["parameters"]
            or base.read(gp)["protocol_sha256"] != shared.sha256(grouped.REPORT / "protocol.json")):
        raise ValueError("Missing grouped physical counterpart")
    source = base.read(first.accepted.GLOBAL / "protocol.json")
    if len(source["fresh"]["records"]) != 96:
        raise ValueError("Expected the previously frozen globally de-duplicated 96 documents")
    original_plan = base.read(original)
    role_refs = {name: str(control_role / "development" / f"{name}.jsonl") for name in shared.TASKS}
    teacher_refs = {name: str(shared.DEV / "teacher" / f"{name}.jsonl") for name in shared.TASKS}
    refs = (
        Path(__file__), Path(anchors.__file__), Path(grouped.__file__), Path(witnesses.__file__),
        Path(first.__file__), Path(first.accepted.__file__), Path(shared.__file__),
        grouped.REPORT / "protocol.json", gp, control_role / "admission.json", control_role / "fresh_c4.jsonl",
        *(Path(p) for p in role_refs.values()), *(Path(p) for p in teacher_refs.values()),
        body_manifest, witnesses.PARENT / first.accepted.MANIFEST, group_manifest, original, fresh, fresh_teacher,
        first.PARENT / first.INDEX, first.PARENT / "tokenizer.json",
    )
    if any(shared.sha256(Path(name)) != original_plan["development_source_sha256"][task]
           for task, name in teacher_refs.items()):
        raise ValueError("Changed full-teacher development reference")
    plan = {
        "source_sha256": {str(f): shared.sha256(f) for f in refs},
        "rank": RANK, "devices": [str(d) for d in devices], "tail": group["tail"],
        "fit": group["fit"], "check": group["check"], "fit_data_tokens": 8192,
        "new_calibration_tokens": 0, "calibration_hidden_rows": 8188,
        "parameters": group["parameters"] - DIFFERENCE,
        "grouped_parameters": group["parameters"], "starting_full_output_parameters": parent["physical_parameters"],
        "global_factor_parameters": GLOBAL_FACTOR_PARAMETERS, "grouped_factor_parameters": SPECTRAL_FACTOR_PARAMETERS,
        "physical_match_gap_parameters": DIFFERENCE,
        "development_control": role_refs,
        "fresh_control": str(control_role / "fresh_c4.jsonl"),
        "fit_geometry": "Keep all 8192 logical tail IDs, four previously transferred exact BF16 anchor rows "
                        "and per-row gains, all exact output rows, input and the entire native body. Use the "
                        "same two-domain centered covariance with one quarter of the mean diagonal as ridge. "
                        "Use an unweighted full symmetric eigendecomposition in the whitened residual space, "
                        "retain 1732 largest directions, BF16-round the global basis, and refit least-squares "
                        "coefficients against that rounded basis. Use the same two-domain probability-mass "
                        "bias calibration. No appended filler or local factors.",
        "fallback": "If GPU symmetric eigendecomposition fails before any materialization, CPU symmetric "
                    "subset eigh extracts the same 1732 largest directions; disclose routine.",
        "gates": group["gate"],
        "qualification_scope": "Compare paired with the already selected spectral-partition arm on the same "
                               "50 PG-19/128 C4 development and 96 globally de-duplicated C4 documents. "
                               "Original holdouts require native logits IDs/parity and all three fixed 2% upper bounds.",
    }
    shared.save(path, plan)
    return plan


def verify_matching_anchors(baseline, tail):
    local = grouped.OUT / SPECTRAL
    descriptor = base.read(local / first.accepted.MANIFEST)
    names = (base.read(local / first.INDEX)["weight_map"]["lm_head.weight"], first.LAYOUT)
    for name in names:
        if shared.sha256(local / name) != descriptor["files"][name]:
            raise ValueError("The exact local comparator files changed")
    logical_vocab = baseline.logical_rows.numel()
    stored = load_file(local / names[1], device=str(tail.device))["output_logical_rows"].long()
    layout = stored[:logical_vocab]
    kept = baseline.weight.shape[0]
    order = layout[tail] - kept
    if (not order.sort().values.equal(torch.arange(TAIL, device=tail.device))
            or not layout.argsort()[:kept].equal(baseline.logical_rows.argsort()[:kept])
            or not stored[logical_vocab:].reshape(TAIL,4)[order].equal(baseline.ancestors)):
        raise ValueError("Shared and local heads must use identical four exact references per logical token")
    with safe_open(local / names[0], framework="pt", device=str(tail.device)) as head:
        group_weights = head.get_tensor("lm_head.weight")
        group_gains = head.get_tensor("lm_head.anchor_gains").reshape(TAIL,4)[order]
        if not group_weights.view(torch.int16).equal(baseline.weight.view(torch.int16)):
            raise ValueError("The exact output table differs")
        if not group_gains.view(torch.int16).equal(baseline.anchor_gains.view(torch.int16)):
            raise ValueError("The canonical BF16 anchor gains differ")
    return {"matched_logical_rare_ids": len(order), "exact_rows_bitwise": True,
            "four_exact_anchors_every_row": True, "BF16_gain_bitwise": True}


@torch.inference_mode()
def global_factors(whitened, covariance_factor):
    start = monotonic()
    uncentered_second_moment = whitened.T @ whitened
    uncentered_second_moment = (uncentered_second_moment + uncentered_second_moment.T) * .5
    backend = "torch CUDA symmetric eigh, FP32"
    try:
        values, vectors = torch.linalg.eigh(uncentered_second_moment)
        keep = vectors[:, -RANK:].contiguous()
        total = values.sum()
        tail_ideal = (values[:-RANK].clamp_min(0).sum()/total).item()
    except RuntimeError:
        from scipy.linalg import eigh

        matrix = uncentered_second_moment.cpu().numpy()
        values_cpu, vectors_cpu = eigh(matrix, subset_by_index=(WIDTH-RANK, WIDTH-1), driver="evr")
        keep = torch.from_numpy(vectors_cpu.copy()).to(whitened.device)
        retained = float(values_cpu.sum())
        tail_ideal = max(0.0, 1-retained/float(uncentered_second_moment.diagonal().sum()))
        backend = "SciPy CPU exact largest symmetric subset eigh (evr), FP32"
    basis = torch.linalg.solve_triangular(covariance_factor.T, keep, upper=True).T.bfloat16().contiguous()
    projected = basis.float() @ covariance_factor
    chol = torch.linalg.cholesky(projected @ projected.T)
    coef = torch.cholesky_solve((whitened @ projected.T).T, chol).T.bfloat16().contiguous()
    error = float((whitened - coef.float() @ projected).square().sum())
    total_energy = float(whitened.square().sum())
    return basis, coef, {"backend": backend, "whitened_total_energy": total_energy,
                         "residual_whitened_squared_error": error, "unexplained_fraction": error/total_energy,
                         "exact_unrounded_eigenvalue_unexplained_fraction": tail_ideal,
                         "solver_seconds": monotonic()-start}


@torch.inference_mode()
def build(plan, model, device):
    original = base.read(first.PARENT / first.accepted.MANIFEST)
    prior = witnesses.stored_head(witnesses.PARENT, device)
    tail = torch.tensor(plan["tail"], device=device)
    if prior.weight.shape[1] != WIDTH or not prior.logical_rows.argsort()[-TAIL:].equal(tail):
        raise ValueError("The stored rare 8192-ID canonical physical dictionary changed")
    matches = verify_matching_anchors(prior, tail)
    states, _ = first.capture(model, plan["fit"])
    if sum(len(x) for x in states.values()) != plan["calibration_hidden_rows"]:
        raise ValueError("Wrong number of inherited calibration states")
    _, normalizers = first.posterior(states, model.lm_head.weight)
    parent = model.lm_head.weight[tail]
    anchors_raw = (prior.weight[prior.ancestors].float() * prior.anchor_gains.float()[..., None]).sum(1)
    factor = torch.linalg.cholesky(anchors.metric(states))
    residual = (parent.float() - anchors_raw) @ factor
    basis, coef, evidence = global_factors(residual, factor)
    del anchors_raw, residual, factor
    tensors = {"lm_head.weight":prior.weight.detach(), "lm_head.basis":basis, "lm_head.coefficients":coef,
               "lm_head.anchor_gains":prior.anchor_gains.detach(), "lm_head.bias":torch.zeros_like(prior.bias)}
    head = anchors.AnchoredReadout(tensors, prior.logical_rows, prior.ancestors)
    moments = anchors.moments(states, normalizers, parent, head)
    bias = first.correction(moments)[first.ROLES[1]]
    tensors["lm_head.bias"] = bias
    parameter_count = sum(w.numel() for w in tensors.values()) + original["physical_parameters"] - model.lm_head.weight.numel()
    if (parameter_count != plan["parameters"] or sum(w.numel() for w in (basis,coef)) != GLOBAL_FACTOR_PARAMETERS
            or not all(w.dtype == torch.bfloat16 and w.isfinite().all() for w in tensors.values())):
        raise ValueError("The determinant and all compact BF16 factors must match the frozen model")
    indices = torch.cat((prior.logical_rows, prior.ancestors.flatten())).int()
    with patch.object(first, "OUT", OUT):
        files = first.export(ROLE, original, tensors, indices, parameter_count)
    checkpoint = OUT / ROLE
    group = grouped.OUT / SPECTRAL
    tensor_bytes = sum(f.stat().st_size for f in checkpoint.glob("*.safetensors"))
    group_bytes = sum(f.stat().st_size for f in group.glob("*.safetensors"))
    total = sum(f.stat().st_size for f in checkpoint.iterdir() if f.is_file())
    group_total = sum(f.stat().st_size for f in group.iterdir() if f.is_file())
    info = {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "path": str(checkpoint), "physical_parameters": parameter_count,
        "global_factor_shapes": [list(basis.shape),list(coef.shape)],
        "files": files, "matching_anchors": matches, "weighted_fit": evidence,
        "grouped_weighted_fit":base.read(grouped.REPORT / "construction.json")["roles"][SPECTRAL]["unexplained_fraction"],
        "fit_bias_mass_summary": first.mass_summary(moments,{"probability_mass_bias":bias}),
        "physical_directory_bytes": total, "grouped_directory_bytes": group_total,
        "global_safetensors_bytes": tensor_bytes, "grouped_safetensors_bytes": group_bytes,
    }
    shared.save(REPORT / "construction.json", info)
    print("Saved native global rank 1732", info, flush=True)


def paired_results(plan):
    result = REPORT / ROLE
    dev = base.read(result / "admission.json")
    pair = {}
    for name, ref in plan["development_control"].items():
        pair[name] = shared.compare(Path(ref), result / "development" / f"{name}.jsonl")
    pair["globally_deduplicated_C4"] = shared.compare(Path(plan["fresh_control"]), result / "fresh_c4.jsonl")
    held = result / "holdout.json"
    summary = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
               "construction_sha256": shared.sha256(REPORT / "construction.json"),
               "paired_global_vs_grouped_spectral": pair,"equal_gate_vs_teacher":dev,
               "admitted_original_holdouts":dev["admitted"],
               "original_holdouts":base.read(held) if held.exists() else None}
    if dev["admitted"] != held.exists():
        raise ValueError("Holdouts only run upon the full frozen gate")
    shared.save(REPORT / "paired_results.json", summary)
    print("Direct same-text global vs grouped pair", summary, flush=True)


@torch.inference_mode()
def run(plan,devices):
    with patch.object(first.multi,"ROLE","static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    physical = REPORT / "construction.json"
    with shared.olmo_layer_rope(model):
        if not physical.exists():
            build(plan,model,devices[0])
        receipt = base.read(physical)
        if (receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or receipt["files"]["manifest_sha256"] != shared.sha256(OUT / ROLE / first.accepted.MANIFEST)):
            raise ValueError("The exported physical package changed")
        gc.collect()
        torch.cuda.empty_cache()
        head = witnesses.stored_head(OUT / ROLE, devices[0])
        model.set_output_embeddings(head)
        if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("Installed distinct native parameters differ from the actual BF16 shard")
        (REPORT / ROLE).mkdir(exist_ok=True)
        with patch.object(first,"REPORT",REPORT):
            first.score(model,ROLE,plan)
    paired_results(plan)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"),default="run",nargs="?")
    parser.add_argument("--devices",type=int,nargs=2,default=(1,3))
    args=parser.parse_args()
    if len(set(args.devices))!=2:
        parser.error("Two different CUDA devices are required")
    REPORT.mkdir(parents=True,exist_ok=True)
    devices=tuple(torch.device(f"cuda:{i}") for i in args.devices)
    with ExitStack() as locks:
        report_lock=locks.enter_context((REPORT/"run.lock").open("a"))
        fcntl.flock(report_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=freeze(devices)
        if args.stage=="run":
            for i in sorted(args.devices):
                lease=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            print("Locked same-budget global basis",shared.sha256(REPORT/"protocol.json"),flush=True)
            run(plan,devices)


if __name__=="__main__":
    main()

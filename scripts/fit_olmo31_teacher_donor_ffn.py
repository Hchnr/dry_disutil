"""Construct last-FFN writeback from verified native teacher program actions."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import local_pair_gradient
from drydistill.rms_pair_rows import shared_rows
from scripts import olmo3_rope_rms_preserving_fusion as writer
from scripts import olmo31_donor_ffn_native as native
from scripts import olmo31_verified_program_branch as model_source
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = Path("reports/delta_geometry/olmo31_teacher_donor_ffn")
WORK = Path("/tmp/dry_disutil_20261218/olmo31_teacher_donor_ffn")
LOCK, CAPTURE = REPORT / "method.json", REPORT / "math_capture"
DONORS = Path("reports/delta_geometry/olmo31_teacher_donor_development/protocol.json")
TEACHER_SHARDS = Path("reports/delta_geometry/tf_opd_code31_reference/tf_opd.json")
KEY = "model.layers.31.mlp.down_proj.weight"
GROUPS = ("math_canonical", "math_reordered")
ARMS = ("teacher_prior", "neutral_prior")
READ = model_source.READ


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    math = READ(CAPTURE / "protocol.json")
    donor = READ(DONORS)
    source = math["source"]
    known = READ(TEACHER_SHARDS)["sources"]
    teachers = {arm: donor["physical_teacher_controls"][arm] | {"shards": known[role]}
                for arm, role in (("teacher", "code"), ("control", "math31"))}
    files = (Path(__file__), Path(native.__file__), CAPTURE / "protocol.json", DONORS, TEACHER_SHARDS,
             Path("src/drydistill/ffn_pair_guard.py"), Path("src/drydistill/ffn_margin_floor.py"),
             Path("src/drydistill/rms_pair_rows.py"), Path(writer.__file__))
    specification = {
        "pins": {str(file): sha(file) for file in files}, "parent": source, "teacher": teachers,
        "stops": math["stops"], "batch": math["batch"], "matrix": KEY, "output_rows": 768,
        "pca_rank": 256, "pca_oversample": 32, "pca_seed": 81235, "iterations": 18,
        "active_code": 64, "active_math": 96, "target_margin": .0625, "rounding_margin": .015625,
        "ridge": 2e-6, "max_matrix_displacement": .0075, "max_prior_displacement": .0015,
        "source_accepts_lower_bound": 2, "minimum_verified_edits": 2,
        "scope": "Keep the output head unchanged. Fit verified Code3.1-generated token actions in the last "
                 "FFN, conditioning on native SwiGLU inputs and both final RMS norms. Both arms remove the "
                 "leading old arithmetic activation directions and share all action and preservation floors. "
                 "The teacher-prior arm retains the physical donor-minus-recipient matrix increment restricted "
                 "to the witnessed code feature span before fitting the residual. Fit excludes all independent "
                 "code and arithmetic episodes. Free generation and physical BF16 checks determine admission.",
    }
    with (WORK / "method.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != specification:
            raise ValueError("The declared FFN construction has changed")
        if not LOCK.exists():
            write_json(LOCK, specification)
    return specification


def math_bank(plan, device):
    parts = {key: [] for key in (*native.FEATURES, "desired", "native", "edited", "prefill", "mass")}
    evidence = {}
    for group in GROUPS:
        path = CAPTURE / f"{group}_capture.json"
        receipt = READ(path)
        verify(CAPTURE / "protocol.json", receipt["protocol_sha256"])
        verify(receipt["bundle"], receipt["bundle_sha256"])
        spans = receipt["spans"]
        if not all(x["strict"] and x["finish"] == "eos" for x in spans):
            raise ValueError("A non-strict arithmetic trajectory was supplied as a hard guard")
        with safe_open(receipt["bundle"], framework="pt", device="cpu") as data:
            for key in native.FEATURES:
                parts[key].append(data.get_tensor(key).to(device))
            winner = data.get_tensor("winner").to(device=device, dtype=torch.long)
        length = len(winner)
        if length != sum(x["states"] for x in spans) or plan["batch"] != 8:
            raise ValueError("Arithmetic guard tape size or geometry differs from the locked records")
        parts["desired"].append(winner)
        parts["native"].append(winner)
        parts["edited"].append(torch.zeros(length, device=device, dtype=torch.bool))
        prefill = torch.zeros(length, device=device, dtype=torch.bool)
        prefill[[x["offset"] for x in spans]] = True
        parts["prefill"].append(prefill)
        parts["mass"].append(torch.cat([torch.full((s["states"],), 1. / s["states"], device=device) for s in spans]))
        evidence[str(path)] = sha(path)
    return {key: torch.cat(values) for key, values in parts.items()}, evidence


def arithmetic_basis(z, mass, plan):
    normalized = F.normalize(z.float(), dim=1)
    normalized *= (mass / mass.sum()).sqrt()[:, None]
    width = plan["pca_rank"] + plan["pca_oversample"]
    rng = torch.Generator(device=z.device).manual_seed(plan["pca_seed"])
    sample = torch.randn(z.shape[1], width, device=z.device, generator=rng)
    for _ in range(2):
        sample, _ = torch.linalg.qr(normalized.T @ (normalized @ sample), mode="reduced")
    coordinates = normalized @ sample
    values, axes = torch.linalg.eigh(coordinates.T @ coordinates)
    rank = plan["pca_rank"]
    basis = sample @ axes[:, -rank:]
    return basis, float(values[-rank:].sum() / normalized.square().sum())


def checkpoint_tensor(spec):
    root = Path(spec["path"])
    inventory = READ(root / "model.safetensors.index.json")["weight_map"]
    shard = inventory[KEY]
    verify(root / shard, spec["shards"][shard])
    with safe_open(root / shard, framework="pt", device="cpu") as file:
        weight = file.get_tensor(KEY)
    if weight.dtype != torch.bfloat16:
        raise ValueError("Teacher prior is not based on native BF16 checkpoint values")
    return weight


def teacher_prior(plan, old, rows, z, basis):
    donor = checkpoint_tensor(plan["teacher"]["teacher"])
    math = checkpoint_tensor(plan["teacher"]["control"])
    if not old.cpu().equal(math) or donor.shape != old.shape:
        raise ValueError("Teacher matrix coordinates and recipient backbone are not aligned")
    unit = F.normalize(z.float(), dim=1)
    projected = unit - (unit @ basis) @ basis.T
    u, s, _ = torch.linalg.svd(projected.T.contiguous(), full_matrices=False)
    code_basis = u[:, s > s[0] * 1e-5]
    change = donor.to(old.device)[rows].float() - old[rows].float()
    seed = (change @ code_basis) @ code_basis.T
    largest = float(old.float().norm()) * plan["max_prior_displacement"]
    scale = min(1., largest / float(seed.norm().clamp_min(1e-12)))
    return seed * scale, {"code_span_rank": code_basis.shape[1], "renormalization": scale,
                         "retained_code_feature_fraction": float(projected.norm(dim=1).median())}


def measure_constraints(model, bank, keys, rows):
    indices = torch.tensor([i for i, _ in keys], device=model.device)
    rivals = torch.tensor([r for _, r in keys], device=model.device)
    desired = bank["desired"][indices]
    pairs = model.lm_head.weight[desired].float() - model.lm_head.weight[rivals].float()
    local = model.model.layers[-1].post_feedforward_layernorm
    final = model.model.norm
    gradient = local_pair_gradient(bank["u"][indices], bank["skip"][indices], local.weight, final.weight,
                                   pairs, local.variance_epsilon, final.variance_epsilon)
    return gradient.index_select(1, rows), indices


def update_bounds(plan, bank, model, active, violation, native_result, floor, cut, rows, moved, seed):
    keys = []
    for start, end, cap in ((0, cut, plan["active_code"]), (cut, len(floor), plan["active_math"])):
        pos = torch.where(violation[start:end])[0] + start
        ranked = (native_result["gap"][pos] - floor[pos]).argsort(stable=True)
        chosen = pos[ranked[:cap]].tolist()
        keys.extend((i, int(native_result["rival"][i])) for i in chosen)
    gradient, index = measure_constraints(model, bank, keys, rows)
    inputs = bank["z"][index].float()
    local_shift = ((inputs @ (moved - seed).T) * gradient.float()).sum(1)
    target = local_shift + floor[index] - native_result["gap"][index] + plan["rounding_margin"]
    for key, value, direction in zip(keys, target.tolist(), gradient, strict=True):
        bound = max(value, active.get(key, (-float("inf"), None))[0])
        active[key] = (bound, direction)


def solve(plan, active, z, basis):
    indices = torch.tensor([i for i, _ in active], device=z.device)
    x = z[indices].double()
    norms = x.norm(dim=1)
    x = x / norms[:, None]
    axes = basis.double()
    restricted = x - (x @ axes) @ axes.T
    direction = torch.stack([v[1] for v in active.values()])
    floor = torch.tensor([v[0] for v in active.values()], device=z.device)
    return margin_floor_update(x, restricted, norms, direction, floor, plan["ridge"])


@torch.inference_mode()
def optimize(model, plan, code, math, args):
    bank = {key: torch.cat((code[key], math[key])) for key in code}
    cut = len(code["z"])
    edited = code["edited"]
    if int(edited.sum()) < plan["minimum_verified_edits"]:
        raise ValueError("Too few distinct verified donor actions for a static fit")
    old = model.model.layers[-1].mlp.down_proj.weight.detach().clone()
    if old.shape != (4096, 11008):
        raise ValueError("Unexpected OLMo final SwiGLU matrix geometry")
    zero = native.native_competition(model, old, old, bank, check_zero=True)
    if not zero["head_identical"].all() or not zero["winner"].equal(bank["native"]):
        raise ValueError("The original captured raw FFN outputs did not reproduce the exact winner and head input")
    layer = model.model.layers[-1]
    rivals = zero["rival"][:cut][edited]
    reference = model.lm_head.weight[code["desired"][edited]] - model.lm_head.weight[rivals]
    rows = shared_rows(code["u"][edited], layer.post_feedforward_layernorm.weight,
                       model.model.norm.weight, reference, plan["output_rows"])
    axes, energy = arithmetic_basis(math["z"], math["mass"], plan)
    seed, seed_details = torch.zeros_like(old[rows], dtype=torch.float32), None
    if args == ARMS[0]:
        seed, seed_details = teacher_prior(plan, old, rows, code["z"][edited], axes)
    delta = seed.clone()
    floor = torch.zeros(len(bank["z"]), device=model.device)
    floor[:cut][edited] = plan["target_margin"]
    active, trials, physical = {}, [], None
    row_norm = float(old.float().norm())
    active_count = 0
    for iteration in range(plan["iterations"] + 1):
        candidate = old.clone()
        candidate[rows] = (old[rows].float() + delta).bfloat16()
        now = native.native_competition(model, old, candidate, bank)
        changed = now["winner"] != bank["desired"]
        unmet = changed | (now["gap"] < floor)
        ratio = float((candidate[rows].float() - old[rows].float()).norm()) / row_norm
        entry = {"iteration": iteration, "body_unmet": int(unmet[:cut][edited].sum()),
                 "protected_code_changed": int(changed[:cut][~edited].sum()), "math_changed": int(changed[cut:].sum()),
                 "matrix_relative_displacement": ratio, "constraints": len(active), "nonzero_duals": active_count}
        print(entry, flush=True)
        trials.append(entry)
        if not unmet.any():
            if ratio <= plan["max_matrix_displacement"]:
                physical = candidate
            break
        if iteration < plan["iterations"]:
            update_bounds(plan, bank, model, active, unmet, now, floor, cut, rows, delta, seed)
            correction, active_count = solve(plan, active, bank["z"], axes)
            delta = seed + correction
    summary = {"trials": trials, "code_actions": int(edited.sum()), "protected_code": int((~edited).sum()),
               "protected_math": len(math["z"]), "math_energy_removed": energy, "teacher_prior": seed_details,
               "registered_output_rows": rows.tolist(), "native_zero_head_equal": len(bank["z"]),
               "b8_down_zero_equal": int(zero["raw_identical"].sum()), "b8_down_zero_total": len(bank["z"])}
    return physical, summary


def export(plan, role, require_source):
    build = READ(REPORT / f"{role}.json")
    verify(LOCK, build["method_sha256"])
    if not build["static_candidate"]:
        raise ValueError("No BF16 candidate met donor and guard competition floors")
    if require_source:
        source = READ(REPORT / f"{role}_source.json")
        if source.get("construction_sha256") != sha(REPORT / f"{role}.json") or not source.get("admitted"):
            raise ValueError("Unforced donor development score did not qualify")
    verify(build["weight"], build["weight_sha256"])
    with ExitStack() as handles:
        base = Checkpoint(handles, plan["parent"])
        bundle = handles.enter_context(safe_open(build["weight"], framework="pt", device="cpu"))
        handles.enter_context(patch.object(writer, "WORK", WORK))
        spec = writer.write_model(base, {KEY: bundle.get_tensor(KEY)}, Path(plan["parent"]["path"]),
                                  role, plan["parent"]["parameters"])
    record = {"method_sha256": sha(LOCK), "construction_sha256": sha(REPORT / f"{role}.json"),
              "models": {role: spec}}
    suffix = "checkpoints" if require_source else "development_checkpoints"
    path = REPORT / f"{role}_{suffix}.json"
    if path.exists() and READ(path) != record:
        raise ValueError("Rebuilt physical identity differs")
    write_json(path, record)
    print(path, sha(path), flush=True)


@torch.inference_mode()
def run(plan, role, device, prepared):
    entry = READ(prepared)
    for pathname, digest in entry["pins"].items():
        verify(pathname, digest)
    if entry["recipient"] != plan["parent"]:
        raise ValueError("Teacher-native code evidence used another recipient checkpoint")
    output = REPORT / f"{role}.json"
    if output.exists():
        saved = READ(output)
        verify(LOCK, saved["method_sha256"])
        verify(prepared, saved["private_source_sha256"])
        return
    math, pins = math_bank(plan, device)
    model, _ = model_source.load(plan, device)
    code_parts, code_spans = [], []
    for group in entry["groups"]:
        data, spans = native.capture_code(model, group["shape"], plan["batch"], plan["stops"], group["examples"])
        code_parts.append(data)
        code_spans.extend(spans)
    code = {key: torch.cat([part[key] for part in code_parts]) for key in code_parts[0]}
    candidate, summary = optimize(model, plan, code, math, role)
    record = {"method_sha256": sha(LOCK), "private_source_sha256": sha(prepared), "capture_pins": pins,
              "role": role, "static_candidate": candidate is not None, "code_records": len(code_spans), **summary}
    if candidate is not None:
        path = WORK / f"{role}.safetensors"
        save_file({KEY: candidate.cpu().contiguous()}, str(path), metadata={"method_sha256": sha(LOCK)})
        record |= {"weight": str(path), "weight_sha256": sha(path)}
    write_json(output, record)


@torch.inference_mode()
def preflight(plan, device):
    math, pins = math_bank(plan, device)
    model, _ = model_source.load(plan, device)
    last = model.model.layers[-1]
    weight = last.mlp.down_proj.weight
    zero = native.native_competition(model, weight, weight, math, check_zero=True)
    if not zero["head_identical"].all() or not zero["winner"].equal(math["native"]):
        raise ValueError("AA reconstruction of the frozen arithmetic archive did not match")
    basis, covered = arithmetic_basis(math["z"], math["mass"], plan)
    donor = checkpoint_tensor(plan["teacher"]["teacher"])
    math_teacher = checkpoint_tensor(plan["teacher"]["control"])
    metric = {"method_sha256": sha(LOCK), "capture_pins": pins, "math_states": len(math["z"]),
              "down_equal": int(zero["raw_identical"].sum()), "head_equal": int(zero["head_identical"].sum()),
              "winner_equal": int((zero["winner"] == math["native"]).sum()), "basis_rank": basis.shape[1],
              "basis_arithmetic_energy": covered, "donor_matrix_shape": list(donor.shape),
              "unchanged_recipient_math_teacher_matrix": math_teacher.equal(weight.cpu()),
              "teacher_difference_ratio": float((donor.float() - math_teacher.float()).norm() / math_teacher.float().norm())}
    write_json(REPORT / "native_preflight.json", metric)
    print(metric, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "preflight", "fit", "materialize", "publish"))
    parser.add_argument("--role", choices=ARMS, default=ARMS[0])
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--prepared", type=Path, default=WORK / "donor_fit_cases.json")
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage in ("materialize", "publish"):
        export(plan, args.role, require_source=args.stage == "publish")
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        with (WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.stage == "preflight":
                preflight(plan, device)
            else:
                run(plan, args.role, device, args.prepared)


if __name__ == "__main__":
    main()

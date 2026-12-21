"""Same-parameter final-attention O repair on the original closed-code development trajectories."""

import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_qk_stagewise_sdpa as evaluator
from scripts import eval_olmo3_qk_restore_holdout as loaders
from scripts.ifeval_run import sha, verify, write_json


core, panel = evaluator.core, evaluator.core.panel
SOURCE = Path("reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget")
REPORT = SOURCE / "o31_closed_code_repair"
WORK = panel.WORK / "physical_compression_transfer_gain_weighted" / REPORT.name
LOCK = REPORT / "protocol.json"
ARCHIVE = core.REPORT / "dense_parent_scores.json"
BASELINE = "gain_weighted_20480"
ROLES = ("repair", "anti_dose", BASELINE, "dense_teacher")
ARM_GPU = {"repair": 4, "anti_dose": 7, BASELINE: 7, "dense_teacher": 4}
LAYER = 31
TENSOR = f"model.layers.{LAYER}.self_attn.o_proj.weight"
RANK = 12
ROWS = 24
MATH_TAIL_LIMIT = 384
RIDGE = 0.05
RELATIVE_WEIGHT_CAP = 0.025
SEED = 202612208128
DRAWS = 20_000


def order(k, s):
    return hashlib.sha256(f"gain_weighted/O31/{SEED}/{k}/{s}".encode()).digest()


def freeze():
    if LOCK.exists():
        data = panel.read(LOCK)
        for f, d in data["pins"].items():
            verify(Path(f), d)
        return data
    source = panel.read(SOURCE / "protocol.json")
    student_receipt = SOURCE / f"{BASELINE}.json"
    student = panel.read(student_receipt)
    verify(SOURCE / "protocol.json", student["protocol_sha256"])
    if any(student[k] != 0 for k in ("text_tokens", "model_forwards", "gradient_updates", "archived_calibration_tokens")):
        raise ValueError("The starting student must be the registered weight-only package")
    teacher = source["dense"]
    teacher_path = Path(teacher["path"])
    student_path = Path(student["path"])
    cfg = panel.read(student_path / "config.json")
    if cfg["layer_types"][LAYER] != "full_attention" or cfg["num_hidden_layers"] != 32:
        raise ValueError("The only chosen module must be the final global attention output")
    verify(teacher_path / "tokenizer.json", sha(student_path / "tokenizer.json"))
    primary = panel.read(panel.LOCK)
    old_code = panel.read(core.closed.LOCK)
    cases = {"math": primary["rows"]["math"], "code": old_code["rows"]}
    caps = {"math": primary["caps"]["math"], "code": old_code["cap"]}
    if caps != {"math": 2048, "code": 1536} or any(len(c) != 16 for c in cases.values()):
        raise ValueError("Only the unmodified original 16+16 exposed development fixture is allowed")
    proof = panel.read(ARCHIVE)
    histories, archives = [], {}
    for domain, picked in (("code", (6, 3)), ("math", (4, 4))):
        p = core.WORK / f"dense_parent_{domain}.json"
        verify(p, proof["domains"][domain]["sha256"])
        archived = panel.read(p)
        if archived["protocol_sha256"] != proof["protocol_sha256"]:
            raise ValueError("Wrong archived development scoring manifest")
        by_id = {r["id"]: r for r in cases[domain]}
        if {r["id"] for r in archived["rows"]} != set(by_id):
            raise ValueError("Source teacher archive is not the original exposed panel")
        passed = sorted((r for r in archived["rows"] if r["strict"] and r["finish"] == "eos"),
                        key=lambda r: order(domain, r["id"]))
        if len(passed) < sum(picked):
            raise ValueError("Not enough old strictly valid trajectories")
        for i, row in enumerate(passed[:sum(picked)]):
            prefix = by_id[row["id"]]["input_ids"]
            body = row["tokens"] if domain == "code" else row["tokens"][:MATH_TAIL_LIMIT]
            inputs = prefix + body
            positions = sorted(set(np.linspace(len(prefix) - 1, len(inputs) - 1, ROWS, dtype=int).tolist()))
            histories.append({"id": row["id"], "domain": domain, "part": "fit" if i < picked[0] else "check",
                              "prompt_tokens": len(prefix), "input_ids": inputs, "positions": positions})
        archives[domain] = {"path": str(p), "sha256": sha(p)}
    models = {BASELINE: student, "dense_teacher": teacher | {
        "files": teacher["shards"] | {n: sha(teacher_path / n) for n in ("config.json", "tokenizer.json")},
        "parameters": primary["params"],
    }}
    sources = (Path(__file__), Path(evaluator.__file__), Path(loaders.original_loader.native.__file__),
               SOURCE / "protocol.json", student_receipt, ARCHIVE, panel.LOCK, core.closed.LOCK,
               core.LOCK, Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/olmo_vocab_tail.py"),
               Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/code_test.py"),
               *(Path(a["path"]) for a in archives.values()))
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = {
        "pins": {str(p): sha(p) for p in sources}, "cases": cases, "caps": caps,
        "batch": primary["batch"], "stops": primary["stops"], "models": models, "archives": archives,
        "histories": histories, "arm_gpu": ARM_GPU, "layer_zero_index": LAYER, "changed_tensor": TENSOR,
        "fit": "Final global attention O at shared stored teacher tokens. Predict dense O output minus student O output "
               "on the actual compact student O inputs. Project away four archived early-math input spans; "
               "document-relative output RMS weights, exact dual ridge and rank-12 target SVD. "
               "Limit ideal weight displacement to 2.5% of O Frobenius norm before BF16 materialization.",
        "anti_dose": "Opposite fitted direction rolled to its nearest matched realized BF16 squared displacement; "
                     "calculate scale using only original and rounded O weights. Same matrix and protected span.",
        "diagnosis": "Six fit and three old teacher-correct code check trajectories; four early math guard and four "
                     "unfitted early-math checks, all source-correct. Select fixed salted IDs and 24 evenly spaced row positions. "
                     "Run all physical endpoints regardless of local measured outcome; no tuning against check or generation.",
        "inference": "Original exposed 16+16 under canonical stock BF16 SDPA, cached, common left padded batch and native split RoPE. "
                     "Same true stops and exact math or executable code, two-domain macro and paired bootstrap. "
                     "The old fit/check/evaluation questions are exposed diagnostics; no latest 64/36 inputs or scores.",
        "draws": DRAWS, "seed": SEED,
    }
    write_json(LOCK, plan)
    return plan


def verify_model(spec):
    p = Path(spec["path"])
    for f, digest in spec["files"].items():
        verify(p / f, digest)
    return p


@torch.inference_mode()
def capture(model, records):
    layer = model.model.layers[LAYER].self_attn.o_proj
    records_out = {}
    with olmo_layer_rope(model):
        for row in records:
            pos = torch.tensor(row["positions"], dtype=torch.long, device=model.device)

            def keep(_, args, out):
                records_out[row["id"]] = (args[0][0, pos].detach().cpu(), out[0, pos].detach().cpu())

            handle = layer.register_forward_hook(keep)
            try:
                ids = torch.tensor(row["input_ids"], device=model.device)[None]
                model.model(input_ids=ids, use_cache=False)
            finally:
                handle.remove()
    if records_out.keys() != {q["id"] for q in records}:
        raise ValueError("Native projected outputs were not captured")
    return records_out


def fit_weight(w, student, teacher, histories, device):
    def selected(domain, part):
        return [row["id"] for row in histories if row["domain"] == domain and row["part"] == part]

    guard = torch.cat([student[i][0] for i in selected("math", "fit")]).to(device).float()
    basis = torch.linalg.qr(guard.T, mode="reduced").Q
    x, goal = [], []
    for i in selected("code", "fit"):
        a, y = (v.to(device).float() for v in student[i])
        expected = teacher[i][1].to(device).float()
        inv = expected.square().mean().clamp_min(1e-8).rsqrt()
        x.append(a * inv)
        goal.append((expected - y) * inv)
    x = torch.cat(x)
    x = x - ((x @ basis) @ basis.T)
    target = torch.cat(goal)
    right = torch.linalg.svd(target, full_matrices=False).Vh[:RANK]
    kernel = x @ x.T
    reg = RIDGE * float(kernel.diag().mean())
    kernel.diagonal().add_(reg)
    dual = torch.linalg.solve(kernel, target @ right.T)
    update = ((right.T @ dual.T) @ x).contiguous()
    scale = min(1.0, RELATIVE_WEIGHT_CAP * float(w.norm()) / float(update.norm()))
    delta = update * scale
    if not torch.isfinite(delta).all() or not delta.abs().max().item() > 0:
        raise ValueError("Closed-form solve produced no physically useful update")
    return delta, {"ideal_rel_frobenius": float(delta.norm() / w.norm()), "scale": scale,
                   "ridge": reg, "fit_rows": len(x), "protected_rows": len(guard),
                   "ideal_guard_max_abs_output": float((guard @ delta.T).abs().max())}


def shaped_weights(w, delta):
    def rounded(scale):
        value = (w + scale * delta).bfloat16()
        energy = float((value.float() - w).square().sum(dtype=torch.float64))
        return value, energy

    repair, target = rounded(1.0)
    if target <= 0:
        raise ValueError("Forward direction did not survive BF16")
    lo, hi = -2.0, 0.0
    if rounded(lo)[1] < target:
        raise ValueError("Cannot match negative control dose within the preregistered scale range")
    for _ in range(18):
        m = (lo + hi) * 0.5
        if rounded(m)[1] > target:
            lo = m
        else:
            hi = m
    anti, energy, multiplier = min(((v, e, s) for s in (lo, hi) for v, e in [rounded(s)]),
                                   key=lambda r: abs(r[1] - target))
    if abs(energy / target - 1) > 0.005:
        raise ValueError("Physical BF16 anti-dose differs by more than 0.5 percent")
    return {"repair": repair, "anti_dose": anti}, {
        "repair": {"bf16_delta_squared": target, "multiplier": 1.0},
        "anti_dose": {"bf16_delta_squared": energy, "multiplier": multiplier},
        "relative_energy_mismatch": energy / target - 1,
    }


def local_checks(weights, original, student, teacher, records, device):
    metrics = {}
    for row in records:
        i = row["id"]
        x, baseline = (v.to(device) for v in student[i])
        base_out = F.linear(x, original).float()
        native_error = float((baseline.float() - base_out).square().sum() / base_out.square().sum())
        entry = {}
        target = teacher[i][1].to(device).float() if row["domain"] == "code" else None
        start = None if target is None else float((base_out - target).square().sum() / target.square().sum())
        for role, weight in weights.items():
            native = F.linear(x, weight).float()
            change = float((native - base_out).square().sum() / base_out.square().sum())
            loss = None if target is None else float((native - target).square().sum() / target.square().sum())
            entry[role] = {"relative_squared_output_change": change, "teacher_relative_squared_error": loss}
        metrics[i] = {"domain": row["domain"], "part": row["part"], "source_rows": len(x),
                      "baseline_teacher_relative_squared_error": start, "same_weight_native_shape_drift": native_error,
                      "arms": entry}
    return metrics


def slices(path):
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
    target = header[TENSOR]
    if target["dtype"] != "BF16" or target["shape"] != [4096, 4096]:
        raise ValueError("Wrong checked physical Safetensors tensor shape")
    return tuple(8 + length + int(k) for k in target["data_offsets"])


def range_hash(path, start, end):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        src.seek(start)
        while start < end:
            chunk = src.read(min(16 * 1024 * 1024, end - start))
            if not chunk:
                raise ValueError("Missing copied safetensors data")
            digest.update(chunk)
            start += len(chunk)
    return digest.hexdigest()


def export(plan, role, ws, frozen_unchanged):
    student = plan["models"][BASELINE]
    src = Path(student["path"])
    staging, place = WORK / f"{role}.pending", WORK / role
    if staging.exists() or place.exists():
        raise FileExistsError(f"Refusing to overwrite physical {role}")
    staging.mkdir()
    name = "model.safetensors"
    for f in student["files"]:
        a, b = src / f, staging / f
        if f == name:
            subprocess.run(["cp", "--reflink=auto", "--", str(a), str(b)], check=True)
        else:
            shutil.copyfile(a, b)
    target = staging / name
    start, end = slices(target)
    payload = ws.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    if end - start != len(payload):
        raise ValueError("A changed physical O can only replace its existing byte slice")
    with target.open("r+b") as dest:
        dest.seek(start)
        dest.write(payload)
        dest.flush()
        os.fsync(dest.fileno())
    if (range_hash(target, 0, start), range_hash(target, end, target.stat().st_size)) != frozen_unchanged:
        raise ValueError("Some shipped byte outside the intended O tensor changed")
    with safe_open(target, framework="pt", device="cpu") as handle:
        if not torch.equal(handle.get_tensor(TENSOR), ws.cpu()):
            raise ValueError("Exact O tensor values did not survive physically")
    files = {n: sha(staging / n) for n in student["files"]}
    if any(files[n] != student["files"][n] for n in files if n != name):
        raise ValueError("A configuration or auxiliary vocabulary tensor changed")
    staging.rename(place)
    write_json(REPORT / f"{role}.json", {"protocol_sha256": sha(LOCK), "role": role, "path": str(place), "files": files,
                                        "parameters": student["parameters"], "changed_tensor": TENSOR,
                                        "unchanged_prefix_and_suffix_sha256": list(frozen_unchanged)})
    print("exported", role, files[name], flush=True)


@torch.inference_mode()
def build(plan, device):
    started = monotonic()
    student = core.load_paired_parent_vocab(verify_model(plan["models"][BASELINE]), device)
    teacher_spec = plan["models"]["dense_teacher"]
    teacher, _ = loaders.original_loader.native.load_model(teacher_spec, device)
    if student.dtype != torch.bfloat16 or teacher.dtype != torch.bfloat16:
        raise ValueError("Fitting requires the actual BF16 checkpoints")
    w = student.model.layers[LAYER].self_attn.o_proj.weight.detach().float()
    histories = plan["histories"]
    actual = capture(student, histories)
    expect = capture(teacher, [q for q in histories if q["domain"] == "code"])
    delta, fit = fit_weight(w, actual, expect, histories, device)
    weights, dose = shaped_weights(w, delta)
    evidence = local_checks(weights, w.bfloat16(), actual, expect, histories, device)
    del teacher, student, delta, w
    gc.collect()
    torch.cuda.empty_cache()
    charge = {f"{d}/{p}": sum(len(q["input_ids"]) for q in histories if q["domain"] == d and q["part"] == p)
              for d in ("code", "math") for p in ("fit", "check")}
    spec = plan["models"][BASELINE]
    physical = Path(spec["path"]) / "model.safetensors"
    start, end = slices(physical)
    untouched = (range_hash(physical, 0, start), range_hash(physical, end, physical.stat().st_size))
    write_json(REPORT / "local_fit.json", {"protocol_sha256": sha(LOCK), "closed_form": fit, "dose": dose,
                                          "archived_tokens_by_domain_part": charge,
                                          "student_forwards": len(histories),
                                          "teacher_forwards": len(expect), "gradient_steps": 0,
                                          "local": evidence})
    print("fit", fit, "dose", dose, "seconds", round(monotonic() - started, 1), flush=True)
    for role, weight in weights.items():
        export(plan, role, weight, untouched)


def evaluate(plan, role, device):
    student = plan["models"].get(role)
    if student is None:
        student = panel.read(REPORT / f"{role}.json")
        verify(LOCK, student["protocol_sha256"])
    loader = core.load_paired_parent_vocab

    def load(path, device):
        if role == "dense_teacher":
            return loaders.original_loader.native.load_model(student, device)[0]
        return loader(path, device)

    with patch.multiple(evaluator, WORK=WORK, REPORT=REPORT, LOCK=LOCK), patch.object(core, "load_paired_parent_vocab", load):
        evaluator.evaluate(plan | {"models": {role: student}}, role, device)


def summarize(plan):
    rows, receipts = {}, {}
    for role in ROLES:
        receipt = panel.read(REPORT / f"{role}_scores.json")
        verify(LOCK, receipt["protocol_sha256"])
        receipts[role] = receipt
        rows[role] = {}
        for d in ("code", "math"):
            path = WORK / f"{role}_{d}.json"
            verify(path, receipt["domains"][d]["sha256"])
            raw = panel.read(path)
            verify(LOCK, raw["protocol_sha256"])
            out = {q["id"]:q for q in raw["rows"]}
            if set(out) != {q["id"] for q in plan["cases"][d]} or len(out) != 16 or len(raw["rows"]) != 16:
                raise ValueError("Incomplete exact development inputs")
            rows[role][d] = out
    rng = np.random.default_rng(plan["seed"])
    paired, per_role, centers, distributions = {}, {}, {}, {}
    for d in ("code","math"):
        cases = [q["id"] for q in plan["cases"][d]]
        bootstrap = rng.integers(0, len(cases), size=(DRAWS, len(cases)))
        per_role[d], paired[d] = {}, {}
        for r in ROLES:
            o = rows[r][d]
            per_role[d][r] = {"strict": sum(q["strict"] for q in o.values()), "correct": sum(q["correct"] for q in o.values()),
                              "eos": sum(q["finish"] == "eos" for q in o.values()), "n":len(o)}
        for r, other in (("repair", BASELINE), ("repair", "anti_dose"), ("anti_dose", BASELINE), ("repair", "dense_teacher")):
            diff = np.array([int(rows[r][d][k]["strict"]) - int(rows[other][d][k]["strict"]) for k in cases])
            key = f"{r}_minus_{other}"
            centers.setdefault(key, []).append(diff.mean())
            distributions.setdefault(key, []).append(diff[bootstrap].mean(axis=1))
            paired[d][key] = loaders.interval(diff, bootstrap) | {
                "wins": [k for k,v in zip(cases,diff) if v>0], "losses":[k for k,v in zip(cases,diff) if v<0]}
    macro = {key: {"delta_pp": 100 * np.mean(vals),
                   "paired_95ci_pp": (100 * np.quantile(np.mean(distributions[key], axis=0), [.025, .975])).tolist()}
             for key, vals in centers.items()}
    output = REPORT / "paired.json"
    write_json(output, {"protocol_sha256": sha(LOCK), "canonical_receipts": receipts, "per_role": per_role,
                        "paired_strict": paired, "strict_macro": macro})
    print(output, sha(output), per_role, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "build", *ROLES, "summarize"))
    opts = cli.parse_args()
    plan = freeze()
    print("frozen", sha(LOCK), flush=True)
    if opts.operation == "summarize":
        summarize(plan)
    elif opts.operation != "freeze":
        gpu = 4 if opts.operation == "build" else ARM_GPU[opts.operation]
        with (panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if opts.operation == "build":
                build(plan, device)
            else:
                evaluate(plan, opts.operation, device)

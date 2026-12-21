"""Reallocate fixed-scalar donor dose across existing BF16 SwiGLU channels."""

import argparse
import fcntl
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from scripts import eval_olmo31_fixed_late_merge as fixed
from scripts import eval_olmo31_transfer_budget as external
from scripts.ifeval_run import sha, verify, write_json

REPORT = fixed.REPORT / "channel_dose_reallocation"
WORK = fixed.ART / "channel_dose_reallocation"
DESIGN, REGISTRY = REPORT / "design.json", REPORT / "evaluation.json"
STUDENT, REVERSE = "response_rank", "opposite_rank"
ROLES = (STUDENT, REVERSE)
REFERENCE = "fixed_masked"
TEACHERS = ("code31", "math31")
READ = external.read
TENSOR = "model.safetensors"
QUADRATURE = 20
DEVIATION = 0.32
LIMIT = 1.25
DOSE_TOLERANCE = 5e-4


@contextmanager
def lease(device):
    path = Path("/tmp/dry_disutil_20261218") / f"cuda{device}.lease"
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield torch.device(f"cuda:{device}")


def freeze():
    baseline = fixed.REPORT / f"{REFERENCE}.json"
    stock = READ(baseline)
    verify(fixed.DESIGN, stock["design_sha256"])
    source = READ(fixed.DESIGN)
    for key, mark in source["metadata_sha256"].items():
        verify(Path(key), mark)
    if source["layers_one_based"] != list(range(17, 33)) or source["scalar"] != .75:
        raise ValueError("Late-layer support or fixed coefficient changed")
    names = (Path(__file__), fixed.DESIGN, baseline, Path(fixed.__file__))
    record = {
        "pins": {str(p): sha(p) for p in names},
        "baseline": stock,
        "teachers": source["teachers"],
        "excluded_columns": source["suppressed_columns_for_masked_control"],
        "layers": list(range(16, 32)),
        "parameter_count": source["parameters"],
        "quadrature_points": QUADRATURE,
        "base_scale": source["scalar"],
        "initial_rank_scale_delta_max": DEVIATION,
        "maximum_scale": LIMIT,
        "per_layer_relative_dose_tolerance": DOSE_TOLERANCE,
        "construction_tokens": 0, "teacher_forwards": 0, "backwards": 0,
        "rule": "Approximate each teacher's channel output energy under a common isotropic "
                "Gaussian layer input. Integrate the exact bivariate Gaussian SwiGLU moment "
                "by fixed Gauss-Hermite quadrature. Include squared down columns after multiplying "
                "the common Code post-FFN gain. Rank channels by Math-to-Code functional energy ratio. "
                "Shift interpolation up on Math-favoring channels, down on Code-favoring channels. "
                "The opposite rank arm uses the inverted ordering. Choose only one common scalar "
                "per layer and arm to match the original saved BF16 displacement from Code. "
                "Keep all previous 128-column exclusions, Q/K gains, projection geometry "
                "and the original entire unmodified output head.",
    }
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    if DESIGN.exists():
        if READ(DESIGN) != record:
            raise ValueError("Construction changed after freeze")
    else:
        write_json(DESIGN, record)
    return record


def swiglu_energy(gate, up, down, shared_post_gain, z, probability):
    """Moment of silu(g)u for jointly normal g and u."""
    var_g = gate.square().sum(1).clamp_min(1e-20)
    var_u = up.square().sum(1)
    rho_u = (gate * up).sum(1) / var_g.sqrt()
    var_residual = (var_u - rho_u.square()).clamp_min(0)
    gate_nodes = var_g.sqrt()[:, None] * z
    relu_sq = torch.nn.functional.silu(gate_nodes).square()
    expected = (relu_sq * (var_residual[:, None] + rho_u[:, None].square() * z.square())) @ probability
    norm = (down * shared_post_gain[:, None]).square().sum(0)
    return (expected * norm).clamp_min(1e-20)


def scored_channel_weights(teachers, layer, device):
    lead = f"model.layers.{layer}"
    norm = teachers["code31"].tensor(lead + ".post_feedforward_layernorm.weight", device).float()
    x, w = np.polynomial.hermite.hermgauss(QUADRATURE)
    z = torch.as_tensor(np.sqrt(2) * x, dtype=torch.float32, device=device)
    probability = torch.as_tensor(w / np.sqrt(np.pi), dtype=torch.float32, device=device)
    energy, matrices = {}, {}
    for role, source in teachers.items():
        gate, up, down = (
            source.tensor(lead + f".mlp.{side}_proj.weight", device).float() for side in ("gate", "up", "down")
        )
        energy[role] = swiglu_energy(gate, up, down, norm, z, probability)
        matrices[role] = down
    score = (energy["math31"] / energy["code31"]).log()
    return score, matrices["code31"], matrices["math31"]


def rank_weights(score, eligible):
    scores = score[eligible]
    n = len(scores)
    order = scores.argsort(stable=True)
    # Give exact ties identical sensitivity. Stable order only chooses their contiguous range.
    sorted_scores = scores[order]
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    mid = counts.cumsum(0) - (counts + 1) * .5
    gridded = mid.repeat_interleave(counts, output_size=n) * (2 / (n - 1)) - 1
    ranked = torch.zeros_like(scores).scatter_(0, order, gridded)
    values = torch.zeros_like(score)
    values[eligible] = ranked
    return values


def match_physical_dose(anchor, delta, per_channel, target):
    """Find one multiplier in the monotone, BF16-stepped dose curve."""
    lo, hi = 0., 2.
    candidate, trace = None, None
    for _ in range(19):
        s = (lo + hi) / 2
        coefficient = (per_channel * s).clamp_max(LIMIT)
        trial = (anchor + delta * coefficient).bfloat16()
        new_delta = trial.float() - anchor
        current = float(new_delta.square().sum(dtype=torch.float64))
        deviation = abs(current / target - 1)
        if trace is None or deviation < trace["relative_error"]:
            trace = {"multiplier": s, "squared_displacement": current, "relative_error": deviation}
            candidate = trial
        if current < target:
            lo = s
        else:
            hi = s
        if deviation < DOSE_TOLERANCE / 20:
            break
    if trace["relative_error"] > DOSE_TOLERANCE:
        raise ValueError(f"Exact BF16 alpha cannot attain registered layer dose: {trace}")
    return candidate, trace


@torch.inference_mode()
def build(index):
    plan = freeze()
    with lease(index) as device:
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        receivers = {k: READ(REPORT / f"{k}.json") for k in ROLES if (REPORT / f"{k}.json").exists()}
        if len(receivers) == len(ROLES):
            for spec in receivers.values():
                verify(DESIGN, spec["design_sha256"])
                verify(Path(spec["path"]) / TENSOR, spec["weights_sha256"])
            return
        frozen = Path(plan["baseline"]["path"])
        wanted = [(Path(t["path"]) / k, h) for t in plan["teachers"].values() for k, h in t["shards"].items()]
        wanted.append((frozen / TENSOR, plan["baseline"]["weights_sha256"]))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda item: verify(*item), wanted))
        teachers = {name: Weights(spec["path"]) for name, spec in plan["teachers"].items()}
        state = load_file(frozen / TENSOR)
        outputs = {r: {} for r in ROLES}
        per_layer = {r: [] for r in ROLES}
        for layer in plan["layers"]:
            key = f"model.layers.{layer}.mlp.down_proj.weight"
            score, anchor, math = scored_channel_weights(teachers, layer, device)
            protected = plan["excluded_columns"][layer]
            eligible = torch.ones_like(score, dtype=torch.bool)
            eligible[protected] = False
            ranked = rank_weights(score, eligible)
            target_delta = state[key].to(device).float() - anchor
            truth = float(target_delta.square().sum(dtype=torch.float64))
            recorded = next(x["actual_squared_dose"] for x in plan["baseline"]["layers"] if x["layer"] == layer + 1)
            if abs(truth / recorded - 1) > 1e-8:
                raise ValueError(f"Prior native donor dose mismatch at {layer}")
            delta = math - anchor
            delta[:, protected] = 0
            for direction, role in zip((1, -1), ROLES, strict=True):
                raw_scale = plan["base_scale"] + direction * DEVIATION * ranked
                result, trace = match_physical_dose(anchor, delta, raw_scale, truth)
                if not torch.equal(result[:, protected], anchor[:, protected].bfloat16()):
                    raise ValueError(f"Code protected coordinates changed at {layer}")
                live = result.float() - anchor
                distance = result.float() - state[key].to(device).float()
                actual = live.square().sum(0)
                energy_median = score[eligible].median()
                trace |= {"layer": layer, "target_squared_displacement": truth,
                          "squared_from_baseline": float(distance.square().sum(dtype=torch.float64)),
                          "changed_from_baseline": int(distance.count_nonzero()),
                          "upper_half_dose_fraction": float(actual[score > energy_median].sum() / actual.sum()),
                          "math_code_log_energy_quantiles": torch.quantile(score, score.new_tensor([.1, .5, .9])).tolist()}
                per_layer[role].append(trace)
                outputs[role][key] = result.cpu()
            print("native donor dose reallocated", layer + 1, flush=True)
        for role in ROLES:
            if role in receivers:
                continue
            target = WORK / role
            if target.exists():
                raise FileExistsError(f"Missing registration for {target}")
            live = state | outputs[role]
            count = sum(x.numel() for x in live.values())
            if count != plan["parameter_count"] or len(live) != 355 or any(x.dtype != torch.bfloat16 for x in live.values()):
                raise ValueError("The student must retain the full original BF16 parameter inventory")
            with TemporaryDirectory(dir=WORK, prefix=".checkpoint-") as part:
                staged = Path(part) / role
                staged.mkdir()
                for file in frozen.iterdir():
                    if file.is_file() and file.name != TENSOR:
                        shutil.copyfile(file, staged / file.name)
                save_file(live, staged / TENSOR, metadata={"format": "pt"})
                with safe_open(staged / TENSOR, framework="pt", device="cpu") as saved:
                    if set(saved.keys()) != set(live) or any(not saved.get_tensor(k).equal(x) for k, x in live.items()):
                        raise ValueError("Exported BF16 state differs from verified physical tensors")
                digest = sha(staged / TENSOR)
                staged.rename(target)
            spec = {"path": str(target), "weights_sha256": digest, "parameters": count,
                    "design_sha256": sha(DESIGN), "layers": per_layer[role],
                    "config_sha256": sha(target / "config.json"), "tokenizer_sha256": sha(target / "tokenizer.json"),
                    "full_output_head_protected": True, "native_tensor_count": len(live)}
            write_json(REPORT / f"{role}.json", spec)
            print(role, digest, flush=True)


def register():
    design = freeze()
    old = external.freeze()
    archive = READ(external.REPORT / "scores.json")
    verify(external.LOCK, archive["protocol_sha256"])
    files = [Path(__file__), DESIGN, external.LOCK, external.REPORT / "scores.json"]
    models = {}
    for r in ROLES:
        proof = REPORT / f"{r}.json"
        candidate = READ(proof)
        files.append(proof)
        verify(DESIGN, candidate["design_sha256"])
        folder = Path(candidate["path"])
        for f, key in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
            verify(folder / f, candidate[key])
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if candidate["parameters"] != design["parameter_count"] or any(
            tok.encode(x["prompt"], add_special_tokens=False).ids != x["input_ids"]
            for v in old["dataset"].values() for x in v
        ):
            raise ValueError("Exact parameter cap or input tokens changed")
        models[r] = {"path": str(folder), "shards": {TENSOR: candidate["weights_sha256"]}, "receipt": str(proof)}
    # Pin the protocol and reference receipts, not their aggregate metric values in construction.
    baseline_roles = (REFERENCE, *TEACHERS, "ties", "teacher_skew")
    refs = {r: {d: str(external.WORK / f"{r}_{d}.json") for d in old["dataset"]} for r in baseline_roles}
    for r, domains in refs.items():
        for d, name in domains.items():
            verify(Path(name), archive["native_raw_sha256"][r][d])
            files.append(Path(name))
    configuration = {"pins": {str(f): sha(f) for f in files}, "models": models, "references": refs,
                     "scope": "Original rational MATH and curated APPS, no change to prompts, tokenizer, "
                              "caps, qualitative verification or score. Compare both pre-frozen new artifacts "
                              "with original late fusion, complete teachers, TIES and reciprocal-skew."}
    if REGISTRY.exists():
        if READ(REGISTRY) != configuration:
            raise ValueError("Comparison inputs changed after physical enrollment")
    else:
        write_json(REGISTRY, configuration)
    return configuration, old | {"models": old["models"] | models}


def generate(role, gpu):
    _, runtime = register()
    with lease(gpu):
        torch.cuda.set_device(gpu)
        torch.set_num_threads(4)
        with patch.multiple(external, LOCK=REGISTRY, WORK=WORK, freeze=lambda: runtime):
            external.run(role, gpu)


def summarize():
    preregistered, runtime = register()
    data, pins = {}, {}
    for d, cases in runtime["dataset"].items():
        rows = {r: external.evidence(runtime, r, d) for r in preregistered["references"]}
        with patch.multiple(external, LOCK=REGISTRY, WORK=WORK):
            for r in ROLES:
                rows[r] = external.evidence(runtime, r, d)
                path = WORK / f"{r}_{d}.json"
                pins[str(path)] = sha(path)
        data[d] = rows
    rng = np.random.default_rng(runtime["bootstrap"]["seed"])
    summaries = {}
    for subset in ("all", "new_code"):
        counts, points, draws = {}, {}, {}
        for domain, cases in runtime["dataset"].items():
            ids = [q["id"] for q in cases if subset == "all" or domain == "math" or q["cohort"] == "new"]
            sample = rng.integers(len(ids), size=(runtime["bootstrap"]["rounds"], len(ids)))
            y = {r: np.asarray([row[i]["correct"] and (domain == "code" or row[i]["finish"] == "eos") for i in ids])
                 for r, row in data[domain].items()}
            counts[domain] = {r: int(v.sum()) for r, v in y.items()}
            points[domain] = {r: 100 * v.mean() for r, v in y.items()}
            draws[domain] = {r: 100 * v[sample].mean(1) for r, v in y.items()}
        point = {r: (points["math"][r] + points["code"][r]) / 2 for r in points["math"]}
        boot = {r: (draws["math"][r] + draws["code"][r]) / 2 for r in draws["math"]}
        point["best_teacher"] = max(point[t] for t in TEACHERS)
        boot["best_teacher"] = np.maximum.reduce([boot[t] for t in TEACHERS])
        pairs = [(a, b) for a in ROLES for b in (REFERENCE, "ties", "teacher_skew", "best_teacher")]
        pairs.append((STUDENT, REVERSE))
        intervals = {f"{a}_vs_{b}": {"pp": point[a] - point[b],
                                        "ci95_pp": np.quantile(boot[a] - boot[b], (.025, .975)).tolist()}
                     for a, b in pairs}
        summaries[subset] = {"counts": counts, "equal_mean_pp": point, "paired": intervals}
    result = {"evaluation_sha256": sha(REGISTRY), "raw_pins": pins, "summaries": summaries}
    write_json(REPORT / "comparison.json", result)
    print(summaries, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "register", "run", "report"))
    parser.add_argument("--gpu", default=6, type=int)
    parser.add_argument("--role", default=STUDENT, choices=ROLES)
    opts = parser.parse_args()
    if opts.stage == "freeze":
        freeze()
        print(DESIGN, sha(DESIGN), flush=True)
    elif opts.stage == "build":
        build(opts.gpu)
    elif opts.stage == "register":
        register()
        print(REGISTRY, sha(REGISTRY), flush=True)
    elif opts.stage == "run":
        generate(opts.role, opts.gpu)
    else:
        summarize()

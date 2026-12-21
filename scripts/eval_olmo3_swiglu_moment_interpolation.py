"""Score one frozen zero-input SwiGLU construction on two existing native panels."""

import argparse
import fcntl
import gc
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_compiled_framing_holdout as compiled
from scripts import eval_olmo3_think_complementarity as prior
from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts import olmo3_swiglu_moment_interpolation as build
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = build.REPORT, build.WORK
LOCK = REPORT / "evaluation_protocol.json"
PANELS = {"reserved": (reserved.LOCK, reserved.PRIVATE, "sealed_cases_sha256"),
          "compiled": (compiled.LOCK, compiled.CASES, "private_case_sha256")}
DOMAINS = ("math", "code")
ROLES = ("moments", "mixed")
N_BOOT = 20_000
SEED = 17249


def freeze():
    if LOCK.exists():
        p = prior.read(LOCK)
        for file, digest in p["pins"].items():
            verify(Path(file), digest)
        return p
    construction = build.freeze()
    registration = reserved.REPORT / "candidate_registration.json"
    old_model = prior.read(registration)["model"]
    if {k: old_model[k] for k in ("path", "shards")} != construction["sources"]["mixed"]:
        raise ValueError("The archived interpolation is not the physical construction baseline")
    pins = [Path(__file__), build.LOCK, Path(prior.__file__), Path(reserved.__file__),
            Path(compiled.__file__), registration, Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py")]
    plan = {}
    for panel, (lock, path, key) in PANELS.items():
        cfg = prior.read(lock)
        verify(path, cfg[key])
        pins.append(lock)
        spec = {k: cfg[k] for k in ("batch", "stops", "caps", "params", "sizes")}
        plan[panel] = spec | {"sealed_sha256": cfg[key], "original_protocol_sha256": sha(lock)}
    baseline_roles = {}
    for role in ("admitted_candidate", "anchor", "think", "math31", "code31"):
        baseline_roles[role] = {}
        for d in DOMAINS:
            receipt = reserved.REPORT / f"{role}_{d}_completion.json"
            data = prior.read(receipt)
            verify(reserved.LOCK, data["protocol_sha256"])
            baseline_roles[role][d] = str(receipt)
            pins.append(receipt)
    p = {"pins": {str(f): sha(f) for f in pins}, "panels": plan, "archived_baselines": baseline_roles,
         "bootstrap_draws": N_BOOT, "bootstrap_seed": SEED,
         "scope": "One changed model frozen before scoring. Compare to the exact physical alias-corrected "
                  "75% Think model. The two panels are old project-held protocols and neither enters "
                  "construction. Use the original strict correct-and-natural-EOS metrics and report raw "
                  "correctness and EOS separately. Strict composite weighs domains equally. Never select "
                  "layers or mixture weights with these outcomes."}
    write_json(LOCK, p)
    return p


def run(p, role, domain, gpu):
    torch.cuda.set_device(gpu)
    lease_path = WORK.parent.parent / f"cuda{gpu}.lease"
    recipe = build.freeze()
    if role == "moments":
        receipt = prior.read(build.OUT)
        verify(build.LOCK, receipt["protocol_sha256"])
        model_spec = receipt["model"]
    else:
        model_spec = recipe["sources"]["mixed"]
    root = Path(model_spec["path"])
    panels = PANELS if role == "moments" else ("compiled",)
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        for f, digest in model_spec["shards"].items():
            verify(root / f, digest)
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        model = prior.common.load_model(root, f"cuda:{gpu}")
        if sum(t.numel() for t in model.parameters()) != recipe["parameters"]:
            raise ValueError("Unexpected physical checkpoint size")
        for panel in panels:
            receipt_path = REPORT / f"{panel}_{role}_{domain}_completion.json"
            if receipt_path.exists():
                receipt = prior.read(receipt_path)
                verify(LOCK, receipt["protocol_sha256"])
                verify(Path(receipt["raw_path"]), receipt["raw_sha256"])
                continue
            spec = p["panels"][panel]
            case_file = PANELS[panel][1]
            verify(case_file, spec["sealed_sha256"])
            rows = prior.read(case_file)[domain]
            for item in rows:
                if reserved.OUT_OF_SCOPE.search(item["question"]):
                    raise ValueError(f"Out of scope prompt in {panel}/{domain}")
                if tok.encode(item["prompt"], add_special_tokens=False).ids != item["input_ids"]:
                    raise ValueError("The evaluated inputs differ from the locked tokenization")
            print("start native", panel, role, domain, len(rows), flush=True)
            result = prior.generate(model, tok, spec | {"rows": {domain: rows}}, role, domain, "shared")
            if len(result) != len(rows) or {r["id"] for r in result} != {r["id"] for r in rows}:
                raise ValueError("Native generation did not cover the complete case inventory")
            path = WORK / f"{panel}_{role}_{domain}_sealed.json"
            reserved.write_private(path, {"protocol_sha256": sha(LOCK), "rows": result})
            receipt = {"protocol_sha256": sha(LOCK), "raw_path": str(path), "raw_sha256": sha(path),
                       "model_shards": model_spec["shards"], "n": len(result)}
            write_json(receipt_path, receipt)
            print("complete native", panel, role, domain, len(result), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def sealed(p, panel, role, domain):
    if panel == "reserved" and role != "moments":
        receipt = prior.read(Path(p["archived_baselines"][role][domain]))
        path = Path(receipt["sealed_path"])
        verify(path, receipt["sealed_output_sha256"])
    else:
        receipt = prior.read(REPORT / f"{panel}_{role}_{domain}_completion.json")
        verify(LOCK, receipt["protocol_sha256"])
        path = Path(receipt["raw_path"])
        verify(path, receipt["raw_sha256"])
    return {row["id"]: row for row in prior.read(path)["rows"]}


def interval(draws):
    return [float(x * 100) for x in np.quantile(draws, (.025, .975))]


def summarize(p):
    rng = np.random.default_rng(p["bootstrap_seed"])
    output = {"protocol_sha256": sha(LOCK), "panels": {}}
    for name, spec in p["panels"].items():
        baseline = "admitted_candidate" if name == "reserved" else "mixed"
        alternatives = (baseline, "anchor", "think", "math31", "code31") if name == "reserved" else (baseline,)
        counts, arrays, draws, deltas = {}, {}, {}, {}
        for part in DOMAINS:
            models = {role: sealed(p, name, role, part) for role in ("moments", *alternatives)}
            ids = sorted(models["moments"])
            if len(ids) != spec["sizes"][part] or any(set(ids) != set(m) for m in models.values()):
                raise ValueError("Mismatched paired native generation records")
            draws[part] = rng.integers(len(ids), size=(p["bootstrap_draws"], len(ids)))
            counts[part], arrays[part] = {}, {}
            for role, by_id in models.items():
                rows = [by_id[k] for k in ids]
                strict = np.array([r["strict"] for r in rows], dtype=float)
                arrays[part][role] = strict
                counts[part][role] = {"n": len(rows), "strict": int(strict.sum()),
                                      "raw": sum(r["correct"] for r in rows),
                                      "eos": sum(r["finish"] == "eos" for r in rows),
                                      "median_tokens": float(np.median([len(r["tokens"]) for r in rows]))}
            cand, control = (arrays[part][r] for r in ("moments", baseline))
            diff = cand - control
            deltas[part] = {"pp": float(diff.mean() * 100), "95_ci_pp": interval(diff[draws[part]].mean(1)),
                            "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
                            "identical_complete_trajectories": sum(
                                models["moments"][i]["tokens"] == models[baseline][i]["tokens"]
                                and models["moments"][i]["finish"] == models[baseline][i]["finish"] for i in ids)}
        point = {role: (arrays["math"][role].mean() + arrays["code"][role].mean()) / 2
                 for role in ("moments", *alternatives)}
        samples = {role: sum(arrays[d][role][draws[d]].mean(1) for d in DOMAINS) / 2 for role in point}
        o = {"scores": counts, "baseline_role": baseline, "paired_by_domain": deltas,
             "macro_pct": {role: float(score * 100) for role, score in point.items()},
             "vs_interpolation": {"pp": float((point["moments"] - point[baseline]) * 100),
                                  "95_ci_pp": interval(samples["moments"] - samples[baseline])}}
        if name == "reserved":
            teachers = ("think", "math31", "code31")
            o["vs_best_complete_teacher"] = {
                "pp": float((point["moments"] - max(point[t] for t in teachers)) * 100),
                "95_ci_pp": interval(samples["moments"] - np.maximum.reduce([samples[t] for t in teachers]))}
        output["panels"][name] = o
    write_json(REPORT / "paired_results.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    sub.add_parser("summarize")
    run_command = sub.add_parser("run")
    run_command.add_argument("role", choices=ROLES)
    run_command.add_argument("domain", choices=DOMAINS)
    run_command.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "run":
        run(plan, args.role, args.domain, args.gpu)
    elif args.action == "summarize":
        summarize(plan)

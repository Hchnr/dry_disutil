"""Cold-score the two fixed Q/K rotations and pair them with their archived parent."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_think_complementarity as prior
from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts import olmo3_head_orthogonal_qk_fusion as head
from scripts import olmo3_rope_rms_preserving_fusion as build
from scripts.ifeval_run import sha, verify, write_json

LOCK = build.REPORT / "archived_evaluation_protocol.json"
BUILDS = {role: module for module in (build, head) for role in module.ROLES}
DOMAINS = ("math", "code")
REFERENCES = ("admitted_candidate", "anchor", "think", "math31", "code31")


def freeze():
    recipe = build.freeze()
    head.freeze()
    if LOCK.exists():
        p = prior.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    base_protocol = prior.read(reserved.LOCK)
    verify(reserved.PRIVATE, base_protocol["sealed_cases_sha256"])
    registration = reserved.REPORT / "candidate_registration.json"
    archive = prior.read(registration)["model"]
    if {k: archive[k] for k in ("path", "shards")} != recipe["sources"]["mixed"]:
        raise ValueError("The archived comparison does not use the frozen physical interpolation")
    sources = {r: {d: str(reserved.REPORT / f"{r}_{d}_completion.json") for d in DOMAINS} for r in REFERENCES}
    pins = [Path(__file__), build.LOCK, head.LOCK, reserved.LOCK, registration, Path(prior.__file__),
            Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
            *(Path(path) for by_domain in sources.values() for path in by_domain.values())]
    p = {"pins": {str(f): sha(f) for f in pins}, "archived_models": sources,
         "holdout": {k: base_protocol[k] for k in ("sealed_cases_sha256", "sizes", "stops", "caps", "batch", "params")},
         "bootstrap_seed": 19285, "bootstrap_draws": 20_000,
         "scope": "Keep this as a historical replication panel. Both pure-weight rotations are fixed by "
                  "the frozen angle rule; exact previous plain-interpolation and teacher results are "
                  "archived. The separate shared fresh panel supplies the prospective cross-task check."}
    write_json(LOCK, p)
    return p


def records(role):
    module = BUILDS[role]
    path = module.REPORT / "construction.json"
    build_record = prior.read(path)
    verify(module.LOCK, build_record["protocol_sha256"])
    spec = build_record["artifacts"][role]
    receipt = module.REPORT / f"{role}_model_receipt.json"
    data = {"construction_sha256": sha(path), "recipe_sha256": sha(module.LOCK),
            "model": {k: spec[k] for k in ("path", "shards")}, "parameters": spec["parameters"]}
    if receipt.exists():
        old = prior.read(receipt)
        if any(old[key] != data[key] for key in ("construction_sha256", "model", "parameters")):
            raise ValueError("The existing model receipt refers to a different construction")
    else:
        write_json(receipt, data)
    return data


@torch.inference_mode()
def run(p, role, domain, gpu):
    torch.cuda.set_device(gpu)
    info = records(role)
    spec = info["model"]
    root = Path(spec["path"])
    verify(reserved.PRIVATE, p["holdout"]["sealed_cases_sha256"])
    rows = prior.read(reserved.PRIVATE)[domain]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    for item in rows:
        if reserved.OUT_OF_SCOPE.search(item["question"]):
            raise ValueError(f"Out of scope archived question in {domain}")
        if tok.encode(item["prompt"], add_special_tokens=False).ids != item["input_ids"]:
            raise ValueError("Input tokenization does not match the frozen panel")
    path = build.WORK / f"archived_{role}_{domain}.json"
    public_path = build.REPORT / f"archived_{role}_{domain}_completion.json"
    if public_path.exists():
        public = prior.read(public_path)
        verify(LOCK, public["protocol_sha256"])
        verify(BUILDS[role].REPORT / "construction.json", public["construction_sha256"])
        verify(path, public["sealed_output_sha256"])
        return

    lease_path = build.WORK.parent.parent / f"cuda{gpu}.lease"
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        for part, digest in spec["shards"].items():
            verify(root / part, digest)
        model = prior.common.load_model(root, f"cuda:{gpu}")
        if sum(t.numel() for t in model.parameters()) != p["holdout"]["params"]:
            raise ValueError("Wrong physical size")
        print("archived native generation", role, domain, len(rows), flush=True)
        result = prior.generate(model, tok, p["holdout"] | {"rows": {domain: rows}}, role, domain, "shared")
        if len(result) != len(rows) or {r["id"] for r in result} != {r["id"] for r in rows}:
            raise ValueError("Incomplete native generation coverage")
        reserved.write_private(path, {"protocol_sha256": sha(LOCK), "rows": result})
        write_json(public_path, {"protocol_sha256": sha(LOCK), "construction_sha256": info["construction_sha256"],
                                 "sealed_path": str(path), "sealed_output_sha256": sha(path), "n": len(rows)})
        print("archived native generation complete", role, domain, len(result), flush=True)


def sealed(p, role, domain):
    public = Path(p["archived_models"][role][domain]) if role in REFERENCES else (
        build.REPORT / f"archived_{role}_{domain}_completion.json"
    )
    receipt = prior.read(public)
    verify(reserved.LOCK if role in REFERENCES else LOCK, receipt["protocol_sha256"])
    path = Path(receipt["sealed_path"])
    verify(path, receipt["sealed_output_sha256"])
    return {r["id"]: r for r in prior.read(path)["rows"]}


def summarize(p, group):
    rng = np.random.default_rng(p["bootstrap_seed"])
    data, summary, bootstrap = {}, {}, {}
    candidates = build.ROLES if group == "plane" else head.ROLES
    roles = (*candidates, *REFERENCES)
    for d in DOMAINS:
        raw = {role: sealed(p, role, d) for role in roles}
        ids = sorted(raw["admitted_candidate"])
        n = p["holdout"]["sizes"][d]
        if len(ids) != n or any(set(r) != set(ids) for r in raw.values()):
            raise ValueError("Cannot pair different prompt populations")
        draw = rng.integers(n, size=(p["bootstrap_draws"], n))
        data[d], summary[d], bootstrap[d] = {}, {}, {}
        for role, outputs in raw.items():
            ordered = [outputs[i] for i in ids]
            data[d][role] = np.array([r["strict"] for r in ordered], dtype=float)
            bootstrap[d][role] = data[d][role][draw].mean(1)
            summary[d][role] = {"n": n, "strict": int(data[d][role].sum()),
                                "raw": sum(r["correct"] for r in ordered),
                                "eos": sum(r["finish"] == "eos" for r in ordered),
                                "median_tokens": float(np.median([len(r["tokens"]) for r in ordered])),
                                "identical_to_plain": sum(
                                    r["tokens"] == raw["admitted_candidate"][i]["tokens"]
                                    and r["finish"] == raw["admitted_candidate"][i]["finish"]
                                    for i, r in zip(ids, ordered, strict=True))}
    macro = {r: sum(data[d][r].mean() for d in DOMAINS) / len(DOMAINS) for r in roles}
    macro_draws = {r: sum(bootstrap[d][r] for d in DOMAINS) / len(DOMAINS) for r in roles}
    teachers = ("think", "math31", "code31")
    macro["best_complete_teacher"] = max(macro[r] for r in teachers)
    macro_draws["best_complete_teacher"] = np.maximum.reduce([macro_draws[r] for r in teachers])

    def interval(x):
        return [float(i) for i in np.quantile(x * 100, (.025, .975))]

    contrasts = []
    for left in candidates:
        for right in ("admitted_candidate", candidates[-1], "best_complete_teacher"):
            if left == right:
                continue
            event = {"left": left, "right": right, "macro_pp": float((macro[left] - macro[right]) * 100),
                     "macro_ci95_pp": interval(macro_draws[left] - macro_draws[right])}
            if right in roles:
                for d in DOMAINS:
                    delta = data[d][left] - data[d][right]
                    event[d] = {"pp": float(delta.mean() * 100), "wins": int((delta == 1).sum()),
                                "losses": int((delta == -1).sum()),
                                "ci95_pp": interval(bootstrap[d][left] - bootstrap[d][right])}
            contrasts.append(event)
    result = {"protocol_sha256": sha(LOCK), "domain_scores": summary,
              "macro_pct": {k: float(v * 100) for k, v in macro.items()}, "contrasts": contrasts}
    write_json(build.REPORT / f"archived_{group}_paired_results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    sub.add_parser("register")
    summary_command = sub.add_parser("summarize")
    summary_command.add_argument("--group", choices=("plane", "head"), default="head")
    runner = sub.add_parser("run")
    runner.add_argument("role", choices=tuple(BUILDS))
    runner.add_argument("domain", choices=DOMAINS)
    runner.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "run":
        run(plan, args.role, args.domain, args.gpu)
    elif args.action == "register":
        for role in BUILDS:
            records(role)
    elif args.action == "summarize":
        summarize(plan, args.group)

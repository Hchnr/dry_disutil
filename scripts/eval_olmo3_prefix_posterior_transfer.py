"""Cold-run the two matched readout artifacts on the archived 80-case native panel."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import fit_olmo3_prefix_posterior_readout as fit
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

LOCK = exp.REPORT / "archived_evaluation_protocol.json"
HISTORICAL = ("admitted_candidate", "anchor", "think", "math31", "code31")
DOMAINS = ("code", "math")


def freeze():
    p = exp.freeze()
    if LOCK.exists():
        plan = exp.prior.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    registry = exp.reserved.REPORT / "candidate_registration.json"
    info = exp.prior.read(registry)["model"]
    if {k: info[k] for k in ("path", "shards")} != p["sources"]["mixed"]:
        raise ValueError("The historical rollout is not the registered physical base")
    archive = exp.prior.read(exp.reserved.LOCK)
    verify(exp.reserved.PRIVATE, archive["sealed_cases_sha256"])
    baseline = {r: {d: str(exp.reserved.REPORT / f"{r}_{d}_completion.json") for d in DOMAINS} for r in HISTORICAL}
    sources = [Path(__file__), exp.LOCK, fit.LOCK, fit.OUT, exp.reserved.LOCK, registry,
               Path(exp.prior.__file__), *(Path(f) for docs in baseline.values() for f in docs.values())]
    expected = {slot: archive[slot] for slot in ("batch", "params", "sizes", "caps", "stops", "sealed_cases_sha256")}
    plan = {"pins": {str(f): sha(f) for f in sources}, "source_panel": expected, "baseline": baseline,
            "bootstrap_draws": 20000, "bootstrap_seed": 40371,
            "scope": "Both fixed physical heads and the exact archived physical interpolation and full "
                     "teachers on the same old 48/32 prompts. All outputs are cold greedy BF16 "
                     "and scored with actual EOS. No outcome on this panel selects a fit variant."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan, role, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    receipt = exp.prior.read(fit.OUT)
    verify(fit.LOCK, receipt["fit_protocol_sha256"])
    spec = receipt["artifacts"][role]
    checkpoint = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(checkpoint / name, digest)
    source = plan["source_panel"]
    verify(exp.reserved.PRIVATE, source["sealed_cases_sha256"])
    cases = exp.prior.read(exp.reserved.PRIVATE)
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    for d in DOMAINS:
        for q in cases[d]:
            if exp.reserved.OUT_OF_SCOPE.search(q["question"]):
                raise ValueError("Out of scope archive case")
            if tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
                raise ValueError("The fitted head checkpoint changed input tokenization")
    with (exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        model = exp.prior.common.load_model(checkpoint, device)
        if sum(x.numel() for x in model.parameters()) != source["params"]:
            raise ValueError("Fitted checkpoint size changed")
        for d in DOMAINS:
            public = exp.REPORT / f"archived_{role}_{d}_completion.json"
            raw = exp.WORK / f"archived_{role}_{d}.json"
            if public.exists():
                old = exp.prior.read(public)
                verify(LOCK, old["protocol_sha256"])
                verify(raw, old["sealed_output_sha256"])
                continue
            print("archived native", role, d, len(cases[d]), flush=True)
            rows = exp.prior.generate(model, tok, source | {"rows": cases}, role, d, "shared")
            if len(rows) != len(cases[d]) or {x["id"] for x in rows} != {q["id"] for q in cases[d]}:
                raise ValueError("Native comparison case coverage changed")
            exp.reserved.write_private(raw, {"protocol_sha256": sha(LOCK), "role": role, "domain": d, "rows": rows})
            write_json(public, {"protocol_sha256": sha(LOCK), "sealed_path": str(raw),
                                "sealed_output_sha256": sha(raw), "n": len(rows)})
            print("complete native", role, d, flush=True)


def read_case_digests(plan, role, domain):
    if role in HISTORICAL:
        receipt = exp.prior.read(Path(plan["baseline"][role][domain]))
        verify(exp.reserved.LOCK, receipt["protocol_sha256"])
    else:
        receipt = exp.prior.read(exp.REPORT / f"archived_{role}_{domain}_completion.json")
        verify(LOCK, receipt["protocol_sha256"])
    path = Path(receipt["sealed_path"])
    verify(path, receipt["sealed_output_sha256"])
    return {r["id"]: r for r in exp.prior.read(path)["rows"]}


def statistics(plan, all_roles, read, sizes):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    outcomes, draws, point, by_domain = {}, {}, {}, {}
    for d in DOMAINS:
        rows = {role: read(role, d) for role in all_roles}
        ids = sorted(rows["admitted_candidate"])
        n = sizes[d]
        if len(ids) != n or any(set(row) != set(ids) for row in rows.values()):
            raise ValueError("Paired generation is missing a case or includes different prompts")
        by_domain[d], outcomes[d] = {}, {}
        indices = rng.integers(0, n, size=(plan["bootstrap_draws"], n))
        for role, instances in rows.items():
            selected = [instances[k] for k in ids]
            strict = np.array([r["strict"] for r in selected], dtype=float)
            outcomes[d][role] = strict
            draws[role] = draws.get(role, 0.) + strict[indices].mean(1) / 2
            point[role] = point.get(role, 0.) + strict.mean() / 2
            by_domain[d][role] = {"strict": int(strict.sum()), "n": n, "raw": sum(r["correct"] for r in selected),
                                  "eos": sum(r["finish"] == "eos" for r in selected),
                                  "identical_trace_to_base": sum(
                                      r["tokens"] == rows["admitted_candidate"][k]["tokens"]
                                      and r["finish"] == rows["admitted_candidate"][k]["finish"]
                                      for k, r in zip(ids, selected, strict=True))}
    pairs = {}
    direct = [("posterior", "static"), ("posterior", "admitted_candidate"), ("static", "admitted_candidate")]
    for left, right in direct:
        contrast = {"macro_pp": (point[left] - point[right]) * 100,
                    "ci95_pp": (np.quantile(draws[left] - draws[right], (.025, .975)) * 100).tolist()}
        for d in DOMAINS:
            relative = outcomes[d][left] - outcomes[d][right]
            contrast[d] = {"wins": int((relative > 0).sum()), "losses": int((relative < 0).sum()),
                           "point_pp": 100 * relative.mean()}
        pairs[f"{left}_vs_{right}"] = contrast
    for label, names in {"best_complete_teacher": ("think", "math31", "code31"),
                         "best_actual_endpoint": ("anchor", "think")}.items():
        if not all(role in point for role in names):
            continue
        best = max(names, key=point.get)
        reference = np.maximum.reduce([draws[r] for r in names])
        for arm in exp.FITTED:
            pairs[f"{arm}_vs_{label}"] = {"macro_pp": (point[arm] - point[best]) * 100,
                                         "ref_role": best,
                                         "ci95_pp": (np.quantile(draws[arm] - reference,
                                                                 (.025, .975)) * 100).tolist()}
    return {"domain_scores": by_domain, "macro_pct": {r: v * 100 for r, v in point.items()}, "paired": pairs}


def summarize(plan):
    combined = statistics(plan, (*HISTORICAL, *exp.FITTED), lambda role, d: read_case_digests(plan, role, d),
                          plan["source_panel"]["sizes"])
    write_json(exp.REPORT / "archived_paired_results.json", {"protocol_sha256": sha(LOCK)} | combined)
    print(combined, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    sub.add_parser("summarize")
    runner = sub.add_parser("run")
    runner.add_argument("role", choices=exp.FITTED)
    runner.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "run":
        run(plan, args.role, args.gpu)
    elif args.action == "summarize":
        summarize(plan)

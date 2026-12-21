"""Map an ensemble into the native readout with one probability-weighted linear solve."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill import independent
from scripts import eval_pythia_context_readout as previous
from scripts import probe_pythia_output_transfer as statistics
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = previous.REPORT / "fisher_transfer"
LOCK = REPORT / "protocol.json"
WORK = previous.WORK / "fisher_transfer"
FIT = {"pg19": Path("data/pg19/wiki_pg19_validation.jsonl"),
       "c4": Path("data/compression_cross_domain/wiki_c4_validation.jsonl")}
PRIMARY = "fisher"
CONTROL = "mse"


def documents(path, tokenizer, tag, excluded):
    rows = []
    for row in map(json.loads, path.read_text().splitlines()):
        if row["id"] in excluded:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:256]
        if len(ids) == 256:
            rows.append({"id": row["id"], "ids": ids})
    return sorted(rows, key=lambda row: sha256(f"{tag}/{row['id']}".encode()).digest())


def freeze():
    if LOCK.exists():
        p = read_json(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    first = previous.freeze()
    context = previous.context.freeze()
    teachers = first["teachers"]
    tokenizer_path = Path("data/models") / teachers[0] / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    fit = {domain: documents(path, tokenizer, f"dry/fisher/fit/{domain}", set())[:8]
           for domain, path in FIT.items()}
    audits = {"pg19": FIT["pg19"], "c4": previous.context.CORPORA["c4"]}
    tests = {}
    for domain, path in audits.items():
        blocked = {r["id"] for r in (fit[domain] + first["tests"][domain] + context["evaluation"][domain])}
        tests[domain] = documents(path, tokenizer, f"dry/fisher/test/{domain}", blocked)[:24]
        if len(fit[domain]) != 8 or len(tests[domain]) != 24:
            raise ValueError(f"Insufficient preassigned {domain} documents")
    fit_tokens = [case["ids"] for rows in fit.values() for case in rows]
    fit_ngrams = {tuple(tokens[i:i+32]) for tokens in fit_tokens for i in range(len(tokens)-31)}
    if any(tuple(row["ids"][i:i+32]) in fit_ngrams for rows in tests.values() for row in rows
           for i in range(len(row["ids"])-31)):
        raise ValueError("Exact 32-token fit/evaluation overlap")
    sources = (Path(__file__), previous.LOCK, Path(previous.__file__), tokenizer_path, *set((*FIT.values(), *audits.values())))
    p = {"sources": {str(f): sha(f) for f in sorted(sources)}, "teachers": teachers, "fit": fit, "tests": tests,
         "physical_parameters": previous.PARAMETERS, "input_rank": 48, "output_rows": 4096, "cg_limit": 32,
         "gradient_residual_limit": 0.025, "relative_damping": 0.1, "quadratic_budget": 0.03,
         "scope": "Use 16 real unsupervised 256-token documents. At each position calculate the teachers' 50/50 "
                  "probability mixture. Fix a whitened rank-48 anchor readout subspace and 4096 vocabulary rows "
                  "with the greatest total probability mismatch. Take one damped Newton step for the exact "
                  "categorical distribution's empirical Fisher in that subspace. The covariance term includes "
                  "the probability of every unchanged vocabulary row, which has a zero logit update. "
                  "Use the same feature subspace, output rows and actual rounded FP32 weight dose for a "
                  "logit MSE control. No backbone gradient, no iterative model updates, no fitted samples from "
                  "the evaluation documents. Precommit to one projection, no tuning on held-out scores.",
         "acceptance": "Both natural domains must beat both individual teachers and matched MSE by paired "
                       "95% PPL intervals entirely below zero. Separately score the two-forward reference mixture."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def fit_states(net, cases):
    states, log_prob = [], []
    for row in cases:
        inputs = torch.tensor([row["ids"]])
        state = net.gpt_neox(input_ids=inputs, use_cache=False).last_hidden_state[0]
        states.append(state)
        log_prob.append(torch.log_softmax(net.embed_out(state), dim=-1))
    return torch.cat(states), torch.cat(log_prob)


def quadratic_solve(x, q, p, damping, max_steps):
    n = len(x)
    gradient = ((p - q).T @ x) / n
    matrix_diag = ((q * (1 - q)).T @ x.square()) / n
    ridge = damping * matrix_diag.mean(1, keepdim=True).clamp_min(1e-8)
    inverse_diag = (matrix_diag + ridge).reciprocal()

    def covariance(values):
        update = x @ values.T
        mean = (q * update).sum(1, keepdim=True)
        return (q * (update - mean)).T @ x / n

    def curvature(values):
        return covariance(values) + ridge * values

    estimate = torch.zeros_like(gradient)
    r = gradient.clone()
    z = inverse_diag * r
    direction = z.clone()
    rz = (r * z).sum()
    baseline = gradient.norm()
    for i in range(max_steps):
        cd = curvature(direction)
        step = rz / (direction * cd).sum()
        estimate.add_(step * direction)
        r.sub_(step * cd)
        z = inverse_diag * r
        next_rz = (r * z).sum()
        direction = z + (next_rz / rz) * direction
        rz = next_rz
        if float(r.norm() / baseline) < 0.002:
            break
    error = float((curvature(estimate) - gradient).norm() / baseline)
    cost = float((estimate * covariance(estimate)).sum() / 2)
    return estimate, error, cost, i + 1


@torch.inference_mode()
def fit(p, a, b):
    docs = [row for group in p["fit"].values() for row in group]
    hidden, anchor = fit_states(a, docs)
    _, donor = fit_states(b, docs)
    mixture = previous.mixture(anchor, donor)
    del donor
    indices = (mixture.exp() - anchor.exp()).abs().sum(0).topk(p["output_rows"]).indices.sort().values
    values, vectors = torch.linalg.eigh((hidden.double().T @ hidden.double()) / len(hidden))
    keep = p["input_rank"]
    basis = (vectors[:, -keep:] / values[-keep:].clamp_min(1e-10).sqrt()).float()
    x = hidden @ basis
    q, target = anchor[:, indices].exp().contiguous(), mixture[:, indices].exp().contiguous()
    y = mixture - anchor
    y = y[:, indices] - y.mean(1, keepdim=True)
    del anchor, mixture
    coefficients, error, cost, steps = quadratic_solve(x, q, target, p["relative_damping"], p["cg_limit"])
    if error > p["gradient_residual_limit"] or not 0 < cost:
        raise ValueError(f"Fisher system was not solved to the predeclared tolerance: {error}, {cost}")
    scale = min(1.0, (p["quadratic_budget"] / cost) ** 0.5)
    coefficients *= scale
    control = y.T.contiguous() @ x / len(x)
    w = a.embed_out.weight.detach()
    selected, primary_audit = previous.fix_update(w[indices], coefficients @ basis.T)
    matched, control_audit = previous.fix_update(w[indices], control @ basis.T, primary_audit["physical_dose"])
    return {PRIMARY: selected, CONTROL: matched}, indices, {
        "linear_system_relative_residual": error, "cg_iterations": steps, "empirical_quadratic_kl": cost * scale**2,
        "step_scale": scale, "observed_fit_positions_per_model": len(x),
        "dose": {PRIMARY: primary_audit, CONTROL: control_audit}}


@torch.inference_mode()
def run():
    p = freeze()
    if (REPORT / "scores.json").exists():
        verify(LOCK, read_json(REPORT / "scores.json")["protocol_sha256"])
        return
    for name in p["teachers"]:
        verify(Path("data/models") / name / "pytorch_model.bin", independent.FINAL_SHA256[name])
    a, b = [independent.load_model(Path("data/models") / name) for name in p["teachers"]]
    changes, indices, audit = fit(p, a, b)
    hash_by_role = {}
    for role, close in changes.items():
        a.embed_out.weight.index_copy_(0, indices, close)
        path = WORK / role
        a.save_pretrained(path, safe_serialization=True)
        hash_by_role[role] = sha(path / "model.safetensors")
    write_json(REPORT / "construction.json", {"protocol_sha256": sha(LOCK), "models": hash_by_role,
                                              "updated_token_ids": indices.tolist(), "audit": audit})
    print("Fisher and dose-matched MSE checkpoints sealed", audit, flush=True)
    a = independent.load_model(Path("data/models") / p["teachers"][0])
    states = {"anchor": previous.score(p, a), "donor": previous.score(p, b), "ensemble": previous.score(p, a, b)}
    original = a.embed_out.weight
    mask = torch.ones(len(original), dtype=torch.bool)
    mask[indices] = False
    for role in changes:
        path = WORK / role
        verify(path / "model.safetensors", hash_by_role[role])
        net = independent.load_model(path)
        if (sum(x.numel() for x in net.parameters()) != p["physical_parameters"]
                or not torch.equal(net.embed_out.weight[indices], changes[role])
                or not torch.equal(net.embed_out.weight[mask], original[mask])):
            raise ValueError(f"Physical re-read violated the frozen support for {role}")
        states[role] = previous.score(p, net)
        del net
    raw = REPORT / "per_document.json"
    write_json(raw, states)
    groups = {d: {r: statistics.paired(states[PRIMARY][d], states[r][d]) for r in states if r != PRIMARY}
              for d in p["tests"]}
    passed = all(x[r]["paired_95_percent"][1] < 0 for x in groups.values() for r in ("anchor", "donor", CONTROL))
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw),
                                        "comparisons": groups, "qualified": passed})
    print(groups, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    if parser.parse_args().stage == "freeze":
        freeze()
        print(sha(LOCK), flush=True)
    else:
        run()

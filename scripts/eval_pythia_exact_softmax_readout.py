"""Distill a low-rank readout with the exact categorical objective on a frozen body."""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill import independent
from scripts import eval_pythia_fisher_readout as fisher
from scripts import recover_pythia_fisher_convergence as recovery
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = recovery.REPORT / "exact_softmax"
LOCK = REPORT / "protocol.json"
WORK = fisher.WORK / "exact_softmax"
WIKI = Path("data/eval/wiki_test.jsonl")


def frozen():
    if LOCK.exists():
        p = read_json(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    base = read_json(recovery.LOCK)
    initial = fisher.previous.freeze()
    bounded = recovery.REPORT / "bounded_rows" / "protocol.json"
    origin = read_json(bounded)
    source = recovery.REPORT / "construction.json"
    tokenizer_file = Path("data/models") / base["teachers"][0] / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_file))
    wiki = fisher.documents(WIKI, tok, "dry/exact-softmax/wiki", set())[:24]
    seen = {r["id"] for docs in (base, initial, origin) for r in docs["tests"].get("c4", [])}
    seen.update(r["id"] for r in fisher.previous.context.freeze()["evaluation"]["c4"])
    c4_path = fisher.previous.context.CORPORA["c4"]
    c4 = fisher.documents(c4_path, tok, "dry/exact-softmax/c4", seen)[:24]
    if len(wiki) != 24 or len(c4) != 24:
        raise ValueError("The fresh wiki and web cohorts must each contain 24 complete documents")
    overlap = {tuple(r["ids"][i:i+32]) for docs in base["fit"].values() for r in docs for i in range(225)}
    if any(tuple(r["ids"][i:i+32]) in overlap for r in wiki + c4 for i in range(225)):
        raise ValueError("Exact 32-token cross-split fit overlap")
    paths = (Path(__file__), Path(fisher.__file__), recovery.LOCK, source, bounded,
             fisher.previous.LOCK, tokenizer_file, WIKI, c4_path)
    p = {"sources": {str(path): sha(path) for path in paths}, "teachers": base["teachers"],
         "fit": base["fit"], "tests": {"wiki": wiki, "c4": c4}, "input_rank": base["input_rank"],
         "physical_parameters": base["physical_parameters"], "regularization": 0.25, "max_importance_floor": 3e-5,
         "max_iterations": 30, "scope": "Fit an additive readout projection on the frozen Fisher support and "
         "feature basis. The objective is exact categorical teacher-mixture KL up to constants, with unchanged "
         "vocabulary mass included and a per-row quadratic penalty. Solve only the classifier coefficients, using "
         "the analytical gradient and a likelihood line search. No backbone updates or new positions. "
         "The dose-matched control uses the same support/feature basis and a logit MSE solve. Re-read native "
         "checkpoints, compare against both source teachers and the control on fresh wiki and C4. "
         "Require paired PPL intervals entirely below zero for all three comparisons in each domain."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def minimize(p, x, logq, target):
    unchanged = torch.log1p(-logq.exp().sum(1).clamp(max=1 - 1e-7))
    penalty = p["regularization"] * logq.exp().mean(0).clamp_min(p["max_importance_floor"])
    edit = torch.zeros((logq.shape[1], x.shape[1]), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([edit], lr=1.0, max_iter=p["max_iterations"], line_search_fn="strong_wolfe",
                                 history_size=10, tolerance_grad=1e-7)
    trace = []

    @torch.no_grad()
    def evaluate():
        delta = x @ edit.T
        moved = logq + delta
        partition = torch.logaddexp(moved.logsumexp(1), unchanged)
        model_prob = (moved - partition[:, None]).exp()
        loss = (partition - (target * delta).sum(1)).mean()
        loss += 0.5 * (penalty[:, None] * edit.square()).sum()
        edit.grad = (model_prob - target).T @ x / len(x) + penalty[:, None] * edit
        trace.append(float(loss))
        return loss

    optimizer.step(evaluate)
    done = float(evaluate())
    if not done < trace[0]:
        raise ValueError("The exact calibrated KL objective did not decrease")
    return edit.detach(), {"objective_initial": trace[0], "objective_final": done, "evaluations": len(trace),
                           "gradient_norm": float(edit.grad.norm())}


def run():
    p = frozen()
    result = REPORT / "scores.json"
    if result.exists():
        verify(LOCK, read_json(result)["protocol_sha256"])
        return
    for name in p["teachers"]:
        verify(Path("data/models") / name / "pytorch_model.bin", independent.FINAL_SHA256[name])
    a, b = [independent.load_model(Path("data/models") / name) for name in p["teachers"]]
    docs = [r for rows in p["fit"].values() for r in rows]
    hidden, logq = fisher.fit_states(a, docs)
    _, other = fisher.fit_states(b, docs)
    logp = fisher.previous.mixture(logq, other)
    del other
    source = read_json(recovery.REPORT / "construction.json")
    indices = torch.tensor(source["updated_token_ids"])
    h = hidden.double()
    values, vectors = torch.linalg.eigh(h.T @ h / len(h))
    dimension = p["input_rank"]
    space = (vectors[:, -dimension:] / values[-dimension:].sqrt()).float()
    x = hidden @ space
    target = logp[:, indices].exp()
    difference = logp - logq
    mse = (difference[:, indices] - difference.mean(1, keepdim=True)).T @ x / len(x)
    coefficients, trace = minimize(p, x, logq[:, indices].contiguous(), target)
    del logq, logp, difference, target
    root_weight = a.embed_out.weight.detach().clone()
    new, audit_new = fisher.previous.fix_update(root_weight[indices], coefficients @ space.T)
    old, audit_old = fisher.previous.fix_update(root_weight[indices], mse @ space.T, audit_new["physical_dose"])
    audit = {"exact": audit_new, "mse": audit_old}
    desired = {"exact": new, "mse": old}
    with torch.no_grad():
        for key, item in audit.items():
            a.embed_out.weight.index_copy_(0, indices, desired[key])
            path = WORK / key
            a.save_pretrained(path, safe_serialization=True)
            item["weights_sha256"] = sha(path / "model.safetensors")
        a.embed_out.weight.copy_(root_weight)
    write_json(REPORT / "construction.json", {"protocol_sha256": sha(LOCK), "audit": audit,
                                              "observed_fit_positions_per_teacher": len(x), "optimizer": trace})
    print("Exact objective and same-dose MSE models sealed", trace, audit, flush=True)
    data = {"anchor": fisher.previous.score(p, a), "donor": fisher.previous.score(p, b),
            "ensemble": fisher.previous.score(p, a, b)}
    keep = torch.ones(len(root_weight), dtype=torch.bool)
    keep[indices] = False
    for key, item in audit.items():
        path = WORK / key
        verify(path / "model.safetensors", item["weights_sha256"])
        net = independent.load_model(path)
        if (sum(w.numel() for w in net.parameters()) != p["physical_parameters"]
                or not torch.equal(net.embed_out.weight[indices], desired[key])
                or not torch.equal(net.embed_out.weight[keep], root_weight[keep])):
            raise ValueError(f"Checkpoint {key} failed physical support verification")
        data[key] = fisher.previous.score(p, net)
        del net
    raw = REPORT / "per_document.json"
    write_json(raw, data)
    result_data = {d: {ref: fisher.statistics.paired(data["exact"][d], data[ref][d]) for ref in data if ref != "exact"}
                   for d in p["tests"]}
    qualified = all(row[ref]["paired_95_percent"][1] < 0 for row in result_data.values() for ref in ("anchor", "donor", "mse"))
    write_json(result, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "comparisons": result_data,
                        "qualified": qualified})
    print(result_data, flush=True)


if __name__ == "__main__":
    run()

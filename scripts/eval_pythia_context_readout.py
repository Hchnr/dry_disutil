"""Fold a two-teacher contextual probability mixture into an existing readout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill import independent
from scripts import audit_pythia_context_alignment as context
from scripts import probe_pythia_output_transfer as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = context.REPORT / "readout_transfer"
WORK = Path("/tmp/dry_disutil_20261218/pythia_context_readout")
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "scores.json"
ROLE = "context_readout"
CONTROLS = ("shuffled_readout", "absolute_readout")
PARAMETERS = 162_322_944


def freeze():
    if LOCK.exists():
        p = read_json(LOCK)
        for file, digest in p["sources"].items():
            verify(Path(file), digest)
        return p
    parent = context.freeze()
    assignments = read_json(context.MAPS)
    verify(context.LOCK, assignments["protocol_sha256"])
    old_docs = prior.freeze()["tasks"]
    models = parent["models"]
    tokenizer_path = Path("data/models") / models[0] / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tests = {}
    for domain, path in context.CORPORA.items():
        blocked = {r["id"] for r in old_docs[domain] + parent["evaluation"][domain]}
        cases = []
        for r in map(json.loads, path.read_text().splitlines()):
            if r["id"] not in blocked:
                ids = tokenizer.encode(r["text"], add_special_tokens=False).ids[:256]
                if len(ids) == 256:
                    cases.append({"id": r["id"], "ids": ids})
        cases.sort(key=lambda row: sha256(f"202612191230/{domain}/{row['id']}".encode()).digest())
        tests[domain] = cases[:32]
        if len(tests[domain]) != 32:
            raise ValueError(f"Insufficient independent {domain} follow-up documents")
    # This whole-readout experiment uses the predecessor assignment, not the previous channel maps.
    files = (Path(__file__), context.LOCK, context.MAPS, prior.LOCK, Path(prior.__file__),
             Path(independent.__file__), tokenizer_path, *context.CORPORA.values())
    p = {"sources": {str(path): sha(path) for path in files}, "teachers": models, "tests": tests,
         "relative_ridge": 0.05, "singleton_preservation_weight": 4.0, "physical_parameters": PARAMETERS,
         "construction": "Use the existing 1024 synthetic target IDs and the already sealed teacher-consensus "
                         "predecessors. Compute the ensemble target as the 50/50 probability mixture. Remove the "
                         "same target token's singleton residual from the target signal and from the anchor hidden "
                         "features. Fit a single regularized closed-form readout update, including a zero-update "
                         "penalty on singleton hidden states. Control A uses the same slotwise scrambled "
                         "predecessors and the same feature/target contrasts. Control B uses the absolute "
                         "paired hidden and ensemble residual instead of contrasts. Both controls match the "
                         "actual post-write FP32 weight displacement. All arms retain the same anchor body, "
                         "original classifier shape and parameter count. No calibration text or gradients.",
         "gate": "In each domain, paired PPL 95% upper bounds must be below zero relative to both native source "
                 "teachers and both matched dose controls. Score the non-deployable probability mixture as a "
                 "reference. No tuning from the separate context-to-channel audit or qualification documents."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def traces(model, seq):
    hidden, log_probs = [], []
    for batch in seq.split(64):
        x = model.gpt_neox(input_ids=batch, use_cache=False).last_hidden_state[:, -1]
        hidden.append(x)
        log_probs.append(F.log_softmax(model.embed_out(x), dim=-1))
    return torch.cat(hidden), torch.cat(log_probs)


def mixture(a, b):
    return torch.logaddexp(a, b) - 0.6931471805599453


def residual(a, b):
    y = mixture(a, b) - a
    return y - y.mean(-1, keepdim=True)


def fit(current, reference, target, p):
    x, base = current.double(), reference.double()
    gram = x.T @ x + p["singleton_preservation_weight"] * (base.T @ base)
    penalty = p["relative_ridge"] * gram.diagonal().mean()
    gram.diagonal().add_(penalty)
    solve = torch.linalg.solve(gram, x.T)
    return target.T.contiguous() @ solve.T.float().contiguous(), float(torch.linalg.cond(gram))


def fix_update(original, proposal, dose=None):
    scale = 1.0 if dose is None else (dose / prior.energy(proposal)) ** 0.5
    weight = original + scale * proposal
    actual = prior.energy(weight - original)
    if dose is not None and abs(actual / dose - 1) > 1e-6:
        raise ValueError("The control does not match the actual FP32 readout displacement")
    return weight, {"physical_dose": actual, "coefficient": scale,
                    "changed_elements": int((weight != original).count_nonzero())}


@torch.inference_mode()
def build(p, a, b):
    parent = context.freeze()
    assignments = read_json(context.MAPS)
    ids = torch.tensor(parent["targets"])
    single = ids[:, None]
    pair, shuffled = [torch.stack((torch.tensor(assignments[key]), ids), dim=1)
                      for key in ("chosen_prefix_ids", "control_prefix_ids")]
    x_single, a_single = traces(a, single)
    _, b_single = traces(b, single)
    expected_single = residual(a_single, b_single)
    del a_single, b_single
    old = a.embed_out.weight.detach()
    variants, info = {}, {}
    dose = None
    for sequence in (pair, shuffled):
        x, pa = traces(a, sequence)
        _, pb = traces(b, sequence)
        expected = residual(pa, pb)
        del pa, pb
        paired = sequence is pair
        role = ROLE if paired else CONTROLS[0]
        edit, cond = fit(x - x_single, x_single, expected - expected_single, p)
        variants[role], info[role] = fix_update(old, edit, dose)
        info[role]["ridge_condition"] = cond
        if paired:
            dose = info[role]["physical_dose"]
            edit, cond = fit(x, x_single, expected, p)
            variants[CONTROLS[1]], info[CONTROLS[1]] = fix_update(old, edit, dose)
            info[CONTROLS[1]]["ridge_condition"] = cond
    return variants, info


@torch.inference_mode()
def score(p, anchor, donor=None):
    result = {}
    for domain, rows in p["tests"].items():
        result[domain] = []
        for offset in range(0, len(rows), 4):
            cases = rows[offset:offset + 4]
            ids = torch.tensor([item["ids"] for item in cases])
            x = ids[:, :-1]
            probs = F.log_softmax(anchor(x, use_cache=False).logits, dim=-1)
            if donor is not None:
                probs = mixture(probs, F.log_softmax(donor(x, use_cache=False).logits, dim=-1))
            nll = -probs.gather(-1, ids[:, 1:, None]).squeeze(-1).sum(-1)
            result[domain].extend({"id": r["id"], "tokens": x.shape[1], "nll": float(value)}
                                  for r, value in zip(cases, nll, strict=True))
    return result


@torch.inference_mode()
def run():
    p = freeze()
    if RESULT.exists():
        verify(LOCK, read_json(RESULT)["protocol_sha256"])
        return
    start = monotonic()
    for name in p["teachers"]:
        verify(Path("data/models") / name / "pytorch_model.bin", independent.FINAL_SHA256[name])
    a, b = [independent.load_model(Path("data/models") / name) for name in p["teachers"]]
    variants, info = build(p, a, b)
    for role, weight in variants.items():
        a.embed_out.weight.copy_(weight)
        path = WORK / role
        a.save_pretrained(path, safe_serialization=True)
        info[role]["weights_sha256"] = sha(path / "model.safetensors")
        info[role]["path"] = str(path)
    write_json(REPORT / "construction.json", {"protocol_sha256": sha(LOCK), "audit": info,
                                              "synthetic_positions_per_teacher": 5120,
                                              "calibration_text_tokens": 0, "gradient_updates": 0})
    print("three readout checkpoints sealed", flush=True)
    a = independent.load_model(Path("data/models") / p["teachers"][0])
    rows = {"anchor": score(p, a), "donor": score(p, b), "ensemble": score(p, a, b)}
    del a, b
    for role, reference in info.items():
        path = Path(reference["path"])
        verify(path / "model.safetensors", reference["weights_sha256"])
        saved = independent.load_model(path)
        if (sum(t.numel() for t in saved.parameters()) != p["physical_parameters"]
                or not torch.equal(saved.embed_out.weight, variants[role])):
            raise ValueError(f"The physical {role} checkpoint validation failed")
        rows[role] = score(p, saved)
        del saved
    raw = REPORT / "per_document.json"
    write_json(raw, rows)
    refs = ("anchor", "donor", *CONTROLS, "ensemble")
    comparisons = {domain: {ref: prior.paired(rows[ROLE][domain], rows[ref][domain]) for ref in refs}
                   for domain in p["tests"]}
    qualified = all(results[ref]["paired_95_percent"][1] < 0 for results in comparisons.values()
                    for ref in refs if ref != "ensemble")
    write_json(RESULT, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "comparisons": comparisons,
                        "qualified": qualified, "seconds": monotonic() - start})
    print(comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    if parser.parse_args().stage == "freeze":
        freeze()
        print(sha(LOCK), flush=True)
    else:
        run()

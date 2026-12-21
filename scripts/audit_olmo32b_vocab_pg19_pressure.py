"""Audit where the frozen 32B PG-19 development penalty is concentrated."""

import argparse
import math
from collections import Counter

import numpy as np
import olmo32b_vocab_context_metric as context_refit
import torch
from olmo32b_vocab_context_metric import GLOBAL, work, shared, joint, multi
from safetensors import safe_open
from safetensors.torch import load_file
from score_olmo32b_gqa_frontier import SEED
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.eval_report import interval, paired_ppl
from drydistill.eval_score import sequences


def data(path):
    return list(read_jsonl(path))


@torch.inference_mode()
def metric_geometry():
    root = context_refit.REPORT
    saved = shared.release.read(root / "training_input_metric.json")
    moments_path = root / "training_input_metric.safetensors"
    if saved["sha256"] != shared.sha256(moments_path):
        raise ValueError("The measured native input moments changed")
    moments = load_file(moments_path, device="cpu")
    pg, wiki = moments["pg19"], moments["wiki"]
    norms = {k: float(v.diagonal().sum()) for k, v in moments.items()}
    angles = float((pg * wiki).sum() / (pg.norm() * wiki.norm()))
    dirs = {"four_anchors_reference": multi.OUT} | {r: context_refit.OUT / r for r in context_refit.ROLES}
    coverage, sources = {}, {}
    for role, directory in dirs.items():
        path = directory / "embedding_common.safetensors"
        with safe_open(path, framework="pt", device="cpu") as handle:
            basis = handle.get_tensor(work.PREFIX + "basis").float()
        q, _ = torch.linalg.qr(basis.T)
        coverage[role] = {domain: float((q * (mat @ q)).sum()) / norms[domain] for domain, mat in moments.items()}
        sources[str(path)] = shared.sha256(path)
    diagnostics = {"pg19_wiki_moment_frobenius_cosine": angles, "fraction_of_empirical_trace_in_realized_basis_span": coverage,
                   "moment_sha256": saved["sha256"], "basis_files_sha256": sources}
    shared.save(root / "metric_geometry.json", diagnostics)
    print(diagnostics)


def main():
    task = "wiki_pg19_validation"
    folder = shared.TASKS[task]
    token_path = work.PARENT / "tokenizer.json"
    tok = Tokenizer.from_file(str(token_path))
    protocol = shared.release.read(shared.REPORT / "protocol.json")
    tail = set(shared.release.read(multi.REPORT / "protocol.json")["mask"])
    paths = {
        "teacher": shared.DEV / "teacher" / f"{task}.jsonl",
        "parent": shared.REPORT / "parent" / "development" / f"{task}.jsonl",
        "shared": work.REPORT / "shared_metric" / "development" / f"{task}.jsonl",
        "joint_anchors": joint.REPORT / joint.ROLE / "development" / f"{task}.jsonl",
        "four_anchors": multi.REPORT / multi.ROLE / "development" / f"{task}.jsonl",
        "transfer_7b": work.REPORT / "transfer_7b_joint_anchors/transferred_7b/development" / f"{task}.jsonl",
    }
    inputs = {role: data(path) for role, path in paths.items()}
    teacher, parent = inputs.pop("teacher"), inputs.pop("parent")
    shape = [(r["id"], r["tokens"]) for r in teacher]
    if any([(r["id"], r["tokens"]) for r in rows] != shape for rows in (parent, *inputs.values())):
        raise ValueError("PG-19 audit expects all archived runs to be paired by actual target positions")
    hits, tokens, unique = Counter(), Counter(), set()
    for row in sequences(folder, task, tok, protocol["development_settings"]["context_length"]):
        exposed = [t for t in row.ids if t in tail]
        tokens[row.item] += len(row.targets)
        hits[row.item] += len(exposed)
        unique.update(exposed)
    if dict(shape) != dict(tokens):
        raise ValueError("Tokenizer audit does not match the scored target inventory")
    no_hit = np.array([hits[i] == 0 for i, _ in shape])
    nums = np.array([n for _, n in shape])
    main = np.array([r["nll"] for r in parent])
    reports = {}
    for role, rows in inputs.items():
        result = np.array([r["nll"] for r in rows])
        delta = result - main
        bounds = []
        for excluded in range(len(rows)):
            resample = paired_ppl(rows[:excluded] + rows[excluded + 1:],
                                  teacher[:excluded] + teacher[excluded + 1:], 10_000, np.random.default_rng(SEED))
            bounds.append(100 * (float(interval(resample)[1]) - 1.0))
        positive = delta.clip(min=0)
        reports[role] = {"vs_parent_nll_total": float(delta.sum()),
                         "vs_parent_ppl_percent": 100 * math.expm1(float(delta.sum()) / int(nums.sum())),
                         "no_hit_exact_rows": int((delta[no_hit] == 0).sum()),
                         "no_hit_max_abs_nll": float(np.abs(delta[no_hit]).max(initial=0)),
                         "five_largest_share_of_positive_document_delta": float(np.sort(positive)[-5:].sum() / positive.sum()),
                         "posthoc_leave_one_document_teacher_ci_upper_percent_range": [min(bounds), max(bounds)],
                         "posthoc_leave_one_document_would_cross_gate_count": sum(b <= 2.0 for b in bounds)}
    report = {"task": task, "posthoc_exposure_diagnostic_not_an_admission_gate": True,
              "documents": len(shape), "target_positions": int(nums.sum()), "tail_inputs": sum(hits.values()),
              "distinct_tail_ids": len(unique), "no_tail_input_documents": int(no_hit.sum()), "variants": reports,
              "source_sha256": {str(path): shared.sha256(path) for path in (*paths.values(), token_path,
                                                                           folder / f"{task}.jsonl", GLOBAL / "protocol.json")}}
    shared.save(work.REPORT / "pg19_development_exposure_audit.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-geometry", action="store_true")
    args = parser.parse_args()
    if args.context_geometry:
        metric_geometry()
    else:
        main()

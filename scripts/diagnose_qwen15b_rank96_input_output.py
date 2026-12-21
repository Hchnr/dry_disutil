"""Swap only the fixed rank-96/128 input and output factors on one native Qwen body."""

import argparse
import csv
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import cross_entropy

from export_qwen15b_rank96_weight_parent import ANCHOR, NATIVE, REPORT
from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
import replay_qwen15b_packed_tail_natural as replay
from report_query_frontier import save as csv_save
import score_qwen15b_packed_tail_natural as scorer
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_rank96_weight_parent import BASE, OUT as SCREEN
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_vocab_subspace import SubspaceInput
from drydistill.qwen_weight_parent_tail_residual import decode_weight_parent


OUT = REPORT / "input_output_factorial"
DEVICE = "cuda:7"
COHORTS = ("ru_exposed", "zh_exposed", "c4_ordinary")
ARMS = ("i128_o128", "i96_o128", "i128_o96", "i96_o96")
BOOT_DRAWS = 10000
BOOT_SEED = 20261218


def freeze():
    source = read(SCREEN / "protocol.json")
    decision = read(SCREEN / "decision.json")
    if (decision["passed_to_old_strict"] or decision["protocol_sha256"] != sha256(SCREEN / "protocol.json")
            or decision["summary_sha256"] != sha256(SCREEN / "summary.csv")):
        raise ValueError("The old failed screen or its paired archive does not reproduce")
    anchor = read(ANCHOR / "construction.json")
    candidate = read(REPORT / "construction.json")
    if source["anchor"] != anchor or source["candidate"] != candidate:
        raise ValueError("The exact physical models differ from the scored original screen")
    common = ("config.json", "model.safetensors", "tokenizer.json")
    if any(anchor["files"][k] != candidate["files"][k] for k in common):
        raise ValueError("The two models do not share exact backbone, vocabulary weight or tokenizer bytes")
    ma, mb = (read(Path(model["path"]) / "mapping.json") for model in (anchor, candidate))
    if any(ma[k] != mb[k] for k in ("tail_to_prototype", "physical_size", "logical_size")):
        raise ValueError("The two ranked factorizations changed original ID order or tail membership")
    refs = (Path(__file__), SCREEN / "protocol.json", SCREEN / "decision.json", SCREEN / "summary.csv", SCREEN / "per_document.csv",
            ANCHOR / "construction.json", REPORT / "construction.json", Path(scorer.__file__), Path(replay.__file__), RECEIPT)
    plan = {"source_sha256": {str(p): sha256(p) for p in refs}, "body_sha256": anchor["files"]["model.safetensors"],
            "anchor": anchor, "candidate": candidate, "rank96_native_head_sha256": sha256(NATIVE), "cohorts": list(COHORTS),
            "fixed_bootstrap_seed": BOOT_SEED, "fixed_bootstrap_documents_draws": BOOT_DRAWS,
            "scope": "Post-hoc causal readback on previously scored fresh RU/ZH exposed documents and ordinary C4. Load one native BF16 body. "
                     "Exactly swap only decoded input factors or output head with unchanged logical IDs and complete softmax; reuse exact "
                     "physical endpoints from their hashed per-document archive. Rescore first unchanged document of each cohort in both "
                     "endpoints for byte-level pairing check. Temporary hybrids are not deployable checkpoints or parameter claims.",
            "contrast": "Input and output effects Fix original other side at rank128. Interaction equals combined delta minus both singles "
                        "on document-paired token-weighted NLL. All role/target scopes were defined before hybrid scoring."}
    lock = OUT / "protocol.json"
    OUT.mkdir(exist_ok=True)
    if lock.exists() and read(lock) != plan:
        raise ValueError("The only unchanged rank factorial protocol differs")
    if not lock.exists():
        save(lock, plan)
    return plan


def replay_inputs():
    def copied_receipt(_, payload):
        save(OUT / "source_replay_receipt.json", payload)

    with patch.object(scorer, "OUT", SCREEN), patch.object(replay, "save", copied_receipt):
        _, docs, mapping = replay.prepare_replay()
    return {key: docs[key] for key in COHORTS}, mapping


def rank96_modules(model, receipt):
    path = Path(receipt["path"])
    if sha256(NATIVE) != receipt["native_runtime_head_base_sha256"]:
        raise ValueError("The rank96 native output receipt changed")
    exact_input, exact_output = model.get_input_embeddings(), model.lm_head
    saved = load_file(path / "vocabulary.safetensors")
    original = runtime_coefficients(saved)
    state = load_file(NATIVE, device=DEVICE)
    if not original.view(torch.int16).equal(state["coefficients"].cpu().view(torch.int16)):
        raise ValueError("Rank96 staged coefficients differ from the actual model file")
    basis = torch.nn.Parameter(saved["basis"].to(DEVICE), requires_grad=False)
    coeff = torch.nn.Parameter(state["coefficients"], requires_grad=False)
    return (SubspaceInput(exact_input.weight, basis, coeff, exact_input.logical_rows),
            MorphologyTailOutput(exact_output.weight, basis, coeff, exact_output.logical_rows,
                                 state["directions"], state["indices"], state["correction"]))


def runtime_coefficients(saved):
    from drydistill.qwen_weight_parent_tail_residual import decode_weight_parent
    return decode_weight_parent(saved["coefficients"], saved["basis"])[0]


@torch.inference_mode()
def score_hybrid(model, cases, mapping, role):
    membership = torch.tensor(mapping["tail_to_prototype"], device=DEVICE) >= mapping["physical_size"]
    records, positions = {}, []
    for name, ids in cases:
        tokens = torch.tensor(ids, device=DEVICE)
        hidden = model.model(input_ids=tokens[None], use_cache=False).last_hidden_state[0, :-1]
        values = []
        for h, want in zip(hidden.split(256), tokens[1:].split(256), strict=True):
            logits = model.lm_head(h).float()
            values.append(cross_entropy(logits, want, reduction="none"))
        actual = torch.cat(values)
        low = membership[tokens[1:]]
        records[name] = {"tokens": actual.numel(), "nll": float(actual.sum()), "rare_tokens": int(low.sum()), "rare_nll": float(actual[low].sum())}
        where = low.nonzero().flatten().tolist()
        for offset, nll in zip(where, actual[low].tolist(), strict=True):
            positions.append({"arm": role, "id": name, "target_position_zero_based": offset + 1, "target_token_id": ids[offset + 1],
                              "full_softmax_nll": float(nll)})
    return records, positions


def summarize(raw):
    formulas = {"both_downgraded": (-1, 0, 0, 1), "input_only_at_o128": (-1, 1, 0, 0), "output_only_at_i128": (-1, 0, 1, 0),
                "input_at_o96": (0, 0, -1, 1), "output_at_i96": (0, -1, 0, 1), "interaction": (1, -1, -1, 1)}
    result = []
    for group in (*COHORTS, "pooled_exposed"):
        documents = [r for r in raw if r["cohort"] == group or (group == "pooled_exposed" and r["cohort"].endswith("_exposed"))]
        for view, prefix in (("full", ""), ("true_tail_targets", "rare_")):
            sample = [r for r in documents if r[prefix + "tokens"] > 0]
            cardinal = np.array([r[prefix + "tokens"] for r in sample], dtype=np.float64)
            levels = np.array([[r[f"{arm}_{prefix}nll"] for arm in ARMS] for r in sample], dtype=np.float64)
            index = np.random.default_rng(BOOT_SEED).integers(len(sample), size=(BOOT_DRAWS, len(sample)))
            sizes = cardinal[index].sum(axis=1)
            for label, formula in formulas.items():
                contrasts = levels @ np.array(formula, dtype=np.float64)
                mid = contrasts.sum() / cardinal.sum()
                lo, hi = np.percentile(contrasts[index].sum(axis=1) / sizes, (2.5, 97.5)).tolist()
                result.append({"cohort": group, "view": view, "comparison": label, "documents": len(sample), "targets": int(cardinal.sum()),
                               "delta_nll_per_target": mid, "delta_nll_95_lower": lo, "delta_nll_95_upper": hi,
                               "relative_ppl_pct": 100 * math.expm1(mid), "ppl_95_lower_pct": 100 * math.expm1(lo),
                               "ppl_95_upper_pct": 100 * math.expm1(hi)})
    return result


@torch.inference_mode()
def run(plan):
    for p, value in plan["source_sha256"].items():
        if sha256(p) != value:
            raise ValueError(f"Frozen diagnostic source changed: {p}")
    for role in ("anchor", "candidate"):
        model = plan[role]
        check_files(Path(model["path"]), model["files"])
    if sha256(NATIVE) != plan["rank96_native_head_sha256"]:
        raise ValueError("Staged rank96 native factors do not reproduce")
    documents, mapping = replay_inputs()
    with (SCREEN / "per_document.csv").open(newline="") as f:
        archived = {(row["cohort"], row["id"]): row for row in csv.DictReader(f)}
    model = prepared_student(plan["anchor"], DEVICE)
    a128, h128 = model.get_input_embeddings(), model.lm_head
    a96, h96 = rank96_modules(model, plan["candidate"])
    if not (a128.weight is h128.weight is a96.weight is h96.weight and a128.basis.size(0) == 128 and a96.basis.size(0) == 96):
        raise ValueError("Hybrids no longer use one physical native body and exact vocabulary")

    def switch(a, h):
        model.set_input_embeddings(a)
        model.set_output_embeddings(h)

    sentinels = []
    for arm, a, h, prefix in (("i128_o128", a128, h128, f"{BASE}_"), ("i96_o96", a96, h96, "")):
        switch(a, h)
        for name, cases in documents.items():
            got, = scorer.score(model, cases[:1], mapping, DEVICE)
            old = archived[name, got["id"]]
            yes = all(got[k] == float(old[prefix + k]) for k in ("nll", "rare_nll"))
            yes = yes and all(got[k] == int(old[k]) for k in ("tokens", "rare_tokens"))
            sentinels.append({"arm": arm, "cohort": name, "id": got["id"], "same_archived_nll_and_tail": yes})
    save(OUT / "archive_anchor_check.json", {"source_raw_sha256": sha256(SCREEN / "per_document.csv"), "sentinels": sentinels})
    if not all(s["same_archived_nll_and_tail"] for s in sentinels):
        raise ValueError("An unchanged physical endpoint did not exactly recover the archived native scores")
    print("Both real source arms matched archived raw NLL sentinels, one common body", flush=True)

    values, target_rows = {}, []
    for role, a, h in (("i96_o128", a96, h128), ("i128_o96", a128, h96)):
        switch(a, h)
        values[role] = {}
        for group, cases in documents.items():
            values[role][group], tail_rows = score_hybrid(model, cases, mapping, role)
            target_rows.extend({"cohort": group, **r} for r in tail_rows)
            print("Rank-input/output diagnostic", role, group, len(cases), len(tail_rows), flush=True)
    raw = []
    for group, cases in documents.items():
        for key, _ in cases:
            old = archived[group, key]
            row = {"cohort": group, "id": key, "tokens": int(old["tokens"]), "rare_tokens": int(old["rare_tokens"])}
            for field in ("nll", "rare_nll"):
                row[f"i128_o128_{field}"] = float(old[f"{BASE}_{field}"])
                row[f"i96_o96_{field}"] = float(old[field])
            for role in ("i96_o128", "i128_o96"):
                hybrid = values[role][group][key]
                if any(hybrid[metric] != row[metric] for metric in ("tokens", "rare_tokens")):
                    raise ValueError("The actual scored targets changed in a diagnostic hybrid")
                row.update({f"{role}_{k}": hybrid[k] for k in ("nll", "rare_nll")})
            raw.append(row)
    csv_save(OUT / "per_document.csv", raw)
    csv_save(OUT / "hybrid_actual_tail_positions.csv", target_rows)
    csv_save(OUT / "factorial_summary.csv", summarize(raw))
    decision = {"protocol_sha256": sha256(OUT / "protocol.json"), "summary_sha256": sha256(OUT / "factorial_summary.csv"),
                "raw_sha256": sha256(OUT / "per_document.csv"), "hybrid_position_sha256": sha256(OUT / "hybrid_actual_tail_positions.csv"),
                "documents": len(raw), "actual_tail_targets": sum(r["rare_tokens"] for r in raw),
                "temporary_scoring_intervention_only": True, "fixed_common_body_instances": 1}
    save(OUT / "diagnosis_receipt.json", decision)
    print("Rank diagnostic complete", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(8)
    plan = freeze()
    if args.action == "run":
        run(plan)

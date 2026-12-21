"""Reuse the immutable vocabulary residual as a weight-only input complement."""

import argparse
import bisect
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn.functional import embedding

import diagnose_qwen15b_ffn_chinese_vocabulary as factorial
import score_qwen15b_ffn_cross_depth as base
from prepare_qwen15b_weight_parent_runtime import prepared_student
from report_query_frontier import relative, save as save_csv
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import normalize
from score_qwen15b_vocab_subspace import EMBED, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace import SubspaceInput

REPORT = base.REPORT.with_name("qwen15b_rank128_ffn_input_complement")
OUT = REPORT / "fresh_capacity_screen"
WORK = base.WORK
ARM = "rank128_weight_parent_ffn264_input_complement"
ANCHOR, DEVICE = base.ANCHOR, "cuda:1"
SCORER, PAIR = factorial.SCORER, factorial.PAIR
SALT = "qwen15b-first-block-input-complement-v1"
WIDTH, RANK, CAP = 1536, 128, .5
screen = base.prior.screen


class InputComplement(SubspaceInput):
    """Apply only a norm-capped missing-basis copy of existing decoded residuals."""

    def __init__(self, native, head, right_projection):
        super().__init__(native.weight, native.basis, native.coefficients, native.logical_rows)
        self.register_buffer("indices", head.indices, persistent=False)
        self.register_buffer("directions", head.directions, persistent=False)
        self.register_buffer("correction", head.correction, persistent=False)
        self.register_buffer("right_projection", right_projection, persistent=False)

    def supplement(self, native_rows, physical_tail):
        indexes = self.indices.index_select(0, physical_tail)
        gain = self.correction.index_select(0, physical_tail)
        directions = embedding(indexes[:, :-1], self.directions).float()
        residual = (directions * gain[:, :-1, None]).sum(1)
        boundary = len(self.directions)
        last = indexes[:, -1]
        learned = embedding(last.clamp_max(boundary - 1), self.directions)
        exact = embedding((last - boundary).clamp_min(0), self.weight)
        summed = residual + torch.where(last[:, None] < boundary, learned, exact).float() * gain[:, -1, None]
        complement = summed - (summed @ self.right_projection) @ self.basis.float()
        clip = (CAP * native_rows.float().norm(dim=-1) / complement.norm(dim=-1).clamp_min(1e-20)).clamp_max(1)
        return (native_rows.float() + complement * clip[:, None]).bfloat16()

    def forward(self, input_ids):
        native = super().forward(input_ids)
        rows = self.logical_rows[input_ids.reshape(-1)]
        boundary = len(self.weight)
        positions = (rows >= boundary).nonzero().squeeze(1)
        if len(positions):
            original = native.view(-1, WIDTH)
            refined = self.supplement(original.index_select(0, positions), rows[positions] - boundary)
            original.index_copy_(0, positions, refined)
        return native


@torch.inference_mode()
def install(model):
    first, head = model.get_input_embeddings(), model.get_output_embeddings()
    if (first.weight is not head.weight or first.basis is not head.basis
            or first.coefficients is not head.coefficients or first.basis.shape != (RANK, WIDTH)):
        raise ValueError("Input complement needs the original tied BF16 rank128 model")
    layer = model.model.layers[0]
    b = first.basis.double()
    g = layer.input_layernorm.weight.double()
    t = b.T.contiguous().clone()
    for matrix in (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight):
        w = matrix.double() * g
        t += (w.T @ (w @ b.T)) * (WIDTH / (3 * w.square().sum()))
    metric = b @ t
    right = torch.linalg.solve(metric, t.T).T.float().contiguous()
    if not torch.allclose(b.float() @ right, torch.eye(RANK, device=right.device), atol=2e-6, rtol=2e-6):
        raise ValueError("The analytic input direction does not preserve the original basis coordinates")
    model.set_input_embeddings(InputComplement(first, head, right))
    return {"derived_projection_bytes": right.numel() * right.element_size(),
            "metric_condition": float(torch.linalg.cond(metric)),
            "unchanged_decoder": model.get_output_embeddings() is head}


def last_factorial_exclusions():
    files = factorial.REPORT / "protocol.json"
    protocol = read(files)
    used_rows, used_texts, opened = set(), set(), {}
    for cohort in protocol["fresh"]["cohorts"].values():
        info = cohort["publication"]
        source = Path(info["file"])
        if source not in opened:
            if sha256(source) != info["sha256"]:
                raise ValueError("The previously opened Chinese source changed")
            parquet = pq.ParquetFile(source)
            bound = [0]
            for i in range(parquet.num_row_groups):
                bound.append(bound[-1] + parquet.metadata.row_group(i).num_rows)
            opened[source] = parquet, bound, {}
        parquet, bound, cache = opened[source]
        for doc in cohort["documents"]:
            for row_id in doc["source_row_ids"]:
                i = bisect.bisect_right(bound, row_id) - 1
                if i not in cache:
                    cache[i] = parquet.read_row_group(i, columns=["translation"]).column(0).to_pylist()
                text = cache[i][row_id - bound[i]]
                used_rows.add(row_id)
                used_texts.update(normalize(x) for x in text.values())
    return used_rows, used_texts, files


def freeze():
    old = read(base.REPORT / "plan.json")
    starting = read(base.REPORT / "construction.json")
    strict = read(base.REPORT / "strict_prior_natural/decision.json")
    if strict["strict_all_ten_pass"] or set(strict["failures"]) != {"fresh_zh"}:
        raise ValueError("Expected the frozen physical 3.080678% narrow backbone")
    path = Path(starting["path"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    mapping = read(path / "mapping.json")
    seen, ids, refs = factorial.earlier_opus(tokenizer)
    prior_rows, prior_texts, witness = last_factorial_exclusions()
    ids[PAIR].update(prior_rows)
    refs[str(witness)] = sha256(witness)
    excluded = seen | prior_texts, ids, refs
    with patch.multiple(SCORER, WORK=factorial.RAW_POOL, SALT=SALT, LANGS={"zh": PAIR}, EXPOSED=72,
                        UNEXPOSED=36, MAX_GROUPS=384, historical_opus=lambda _: excluded):
        cases, selection = SCORER.choose_opus(tokenizer, mapping)
    approx = np.asarray(mapping["tail_to_prototype"]) >= mapping["physical_size"]
    targets, downstream = counts(cases, approx)
    if targets < 72 or downstream < 1500:
        raise ValueError("The new Chinese cohort lacks the prespecified natural input exposure")
    sources = (Path(__file__), Path(factorial.__file__), Path(base.__file__), base.REPORT / "plan.json",
               base.REPORT / "construction.json", base.REPORT / "strict_prior_natural/decision.json",
               factorial.REPORT / "protocol.json", factorial.REPORT / "audit.json", base.prior.RECEIPT)
    protocol = {"start": starting, "anchor": old["anchor"], "teacher": old["teacher"],
                "teacher_parameters": old["teacher_parameters"], "parameters": old["parameters"],
                "additional_parameters_removed": old["additional_parameters_removed"],
                "source_sha256": {str(p): sha256(p) for p in sources}, "new_opus": selection,
                "device": DEVICE, "fit_input_tokens": 0,
                "unchanged_main_checkpoint_and_output": starting["files"],
                "frozen_new_approximate_targets": targets, "frozen_new_downstream_exact_targets": downstream,
                "algorithm": "Recover the existing rank128 output residual for each encountered low input using "
                             "its fixed auxiliary direction and exact parent words. Project that vector out of "
                             "the old input span under a positive metric given by identity plus normalized "
                             "RMS-gain-weighted Q, K and V input Grams of the first decoder layer. Limit the L2 "
                             "norm to half the old reconstructed input norm and round the additive BF16 input once. "
                             "Full parameter, BF16 weights, mapping, tokenizer, output head, and backbone stay fixed. "
                             "Use no teacher checkpoint to initialize the candidate and no data to fit or tune.",
                "primary": "On a new 72/36 Chinese exposure cohort, require a paired PPL upper ≤+0.5% against the "
                           "original 3.001874%-qualified model for exposed whole documents, paired upper <0 "
                           "vs the same backbone native input on subsequent exact targets after compressed input, "
                           "and exact unchanged NLL on every position without any compressed input in causal prefix. "
                           "Advance to unchanged 800 then original utility only by these conditional gates."}
    return protocol, cases, mapping


def counts(cases, approximate):
    target_count = subsequent = 0
    for docs in cases.values():
        for _, ids in docs:
            tokens = np.asarray(ids)
            tail = approximate[tokens[1:]]
            prefix = np.maximum.accumulate(approximate[tokens[:-1]])
            target_count += int(tail.sum())
            subsequent += int((~tail & prefix).sum())
    return target_count, subsequent


def native(device):
    model = base.native(device)
    before = {k: id(v) for k, v in model.named_parameters() if "embed_tokens." not in k}
    result = install(model)
    after = {k: id(v) for k, v in model.named_parameters() if "embed_tokens." not in k}
    if before != after or not result["unchanged_decoder"]:
        raise ValueError("Input-only reconstruction changed the head or backbone")
    return model


@torch.inference_mode()
def geometry(model, teacher_path, mapping):
    source = model.get_input_embeddings()
    approximate = np.asarray(mapping["tail_to_prototype"]) >= mapping["physical_size"]
    logical = np.flatnonzero(approximate)
    physical = np.asarray(mapping["tail_to_prototype"])[logical] - mapping["physical_size"]
    representatives = np.array([logical[i] for i in np.unique(physical, return_index=True)[1]])
    if len(representatives) != len(source.coefficients):
        raise ValueError("Full near-vocabulary geometry lost a physical row")
    with safe_open(teacher_path / "model.safetensors", framework="pt", device="cpu") as f:
        wanted = f.get_tensor(EMBED)[torch.from_numpy(representatives)]
    word = torch.tensor(representatives, device=DEVICE)
    squared, local = [], []
    for ids, goal in zip(word.split(512), wanted.split(512), strict=True):
        old = SubspaceInput.forward(source, ids).float()
        alt = source(ids).float()
        goal = goal.to(DEVICE).float()
        squared.append(torch.stack(((old - goal).square().sum(1), (alt - goal).square().sum(1),
                                    goal.square().sum(1))))
        local.append((alt - old).norm(dim=1) / old.norm(dim=1).clamp_min(1e-20))
    error = torch.cat(squared, dim=1)
    energy = error[2].sum()
    change = torch.cat(local)
    return {"near_rows": len(word), "relative_RMSE_native": float((error[0].sum() / energy).sqrt()),
            "relative_RMSE_new": float((error[1].sum() / energy).sqrt()),
            "improved_BF16_rows": int((error[1] < error[0]).sum()),
            "worse_BF16_rows": int((error[1] > error[0]).sum()),
            "median_norm_change_pct": 100 * float(change.median()), "max_norm_change_pct": 100 * float(change.max())}


def summarize(results, cases, mapping):
    members = np.asarray(mapping["tail_to_prototype"]) >= mapping["physical_size"]
    raw, groups = [], {}
    exact_positions = 0
    for cohort, cases_group in cases.items():
        groups[cohort] = {}
        for key, ids in cases_group:
            labels = np.asarray(ids)
            values = {role: scored[cohort][key] for role, scored in results.items()}
            is_hit = members[labels[1:]]
            prefix = np.maximum.accumulate(members[labels[:-1]])
            if not np.array_equal(values["candidate"][~prefix], values["native"][~prefix]):
                raise ValueError("A position without compressed input changed exact NLL")
            exact_positions += int((~prefix).sum())
            masks = {"all": np.ones(len(is_hit), dtype=bool), "rare_target": is_hit,
                     "downstream_exact": ~is_hit & prefix, "unaffected_prefix": ~prefix}
            for scope, mask in masks.items():
                if not mask.any():
                    continue
                r = {"id": key, "tokens": int(mask.sum()), **{mode: float(loss[mask].sum()) for mode, loss in values.items()}}
                groups[cohort].setdefault(scope, []).append(r)
                raw.append({"cohort": cohort, "scope": scope, **r})
    summary = []
    for cohort, cohorts in groups.items():
        for scope, rows in cohorts.items():
            for control in ("native", "anchor", "teacher"):
                def shaped(key):
                    return [{"id": r["id"], "tokens": r["tokens"], "nll": r[key]} for r in rows]
                _, point, lo, hi = relative(shaped("candidate"), shaped(control))
                summary.append({"cohort": cohort, "scope": scope, "reference": control, "documents": len(rows),
                                "tokens": sum(r["tokens"] for r in rows), "point_pct": point, "lower_pct": lo, "upper_pct": hi})
    return raw, summary, exact_positions


@torch.inference_mode()
def run(plan, cases, mapping):
    prepared = factorial.packed_history.inputs(cases)
    for receipt in (plan["start"], plan["anchor"], plan["teacher"]):
        check_files(Path(receipt["path"]), receipt["files"])
    model = base.native(DEVICE)
    count = sum(p.numel() for p in model.parameters())
    head = model.get_output_embeddings()
    correct = model.get_input_embeddings()
    result = {"native": factorial.score_all(model, prepared)}
    preserved = {k: v.data_ptr() for k, v in model.model.named_parameters() if not k.startswith("embed_tokens.")}
    print("New held-out Chinese, fixed native arm scored", flush=True)
    repair = install(model)
    if (sum(p.numel() for p in model.parameters()) != count or count != plan["parameters"]
            or model.get_output_embeddings() is not head or repair["unchanged_decoder"] is not True
            or preserved != {k: v.data_ptr() for k, v in model.model.named_parameters() if not k.startswith("embed_tokens.")}):
        raise ValueError("Input restore grew a parameter or changed the main-trunk/output objects")
    src = model.get_input_embeddings()
    if (src.weight is not correct.weight or src.basis is not correct.basis or src.coefficients is not correct.coefficients
            or src.indices is not head.indices or src.correction is not head.correction or src.directions is not head.directions):
        raise ValueError("The input supplement duplicated or replaced original learned tensors")
    save(REPORT / "construction.json", {**plan["start"], "plan_sha256": sha256(REPORT / "plan.json"),
         "output_tensor_preservation": True, "main_trunk_same_storage_tensors": len(preserved),
         "runtime_overlay": str(Path(__file__)), **repair, "added_persisted_parameters": 0, "added_persisted_tensor_bytes": 0})
    static = geometry(model, Path(plan["teacher"]["path"]), mapping)
    save(REPORT / "weight_geometry.json", {**static, "scope": "Post-construction diagnostic. No values used for construction.",
         "construction_sha256": sha256(REPORT / "construction.json")})
    result["candidate"] = factorial.score_all(model, prepared)
    print("New held-out Chinese, fixed input complement scored", static, flush=True)
    del model, correct, head, src
    gc.collect()
    for role in ("anchor", "teacher"):
        model = (prepared_student(plan["anchor"], DEVICE) if role == "anchor"
                 else load_checkpoint(Path(plan["teacher"]["path"]), DEVICE))
        result[role] = factorial.score_all(model, prepared)
        del model
        gc.collect()
        print("New held-out Chinese reference", role, flush=True)
    raw, stats, exact_positions = summarize(result, cases, mapping)
    save_csv(OUT / "per_document.csv", raw)
    save_csv(OUT / "summary.csv", stats)
    bounds = {(r["cohort"], r["scope"], r["reference"]): r["upper_pct"] for r in stats}
    downstream = bounds["zh_exposed", "downstream_exact", "native"]
    all_doc = bounds["zh_exposed", "all", "anchor"]
    accepted = downstream < 0 and all_doc <= .5
    decision = {"passed_to_old_strict": accepted, "exposed_vs_qualified_upper_pct": all_doc,
                "downstream_exact_vs_identical_native_upper_pct": downstream,
                "positions_without_compressed_input_bitwise_identical": exact_positions,
                "parameters": count, "protocol_sha256": sha256(OUT / "protocol.json"),
                "summary_sha256": sha256(OUT / "summary.csv")}
    save(OUT / "decision.json", decision)
    print("New Chinese input complement decision", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True, parents=True)
    prereg, cases, mapping = freeze()
    for path in (REPORT / "plan.json", OUT / "protocol.json"):
        if path.exists():
            import json
            if read(path) != json.loads(json.dumps(prereg)):
                raise ValueError("The frozen Chinese candidate or prospective cohort changed")
        else:
            save(path, prereg)
    if action == "run":
        run(prereg, cases, mapping)

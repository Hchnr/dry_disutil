"""Joint native V/O writeback on the fixed 96-direction Qwen GQA mask."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F

import score_qwen15b_value_rank_reallocation as base
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = base.REPORT.with_name("qwen15b_rank128_value_sequential_output_fold")
WORK = base.WORK.with_name(REPORT.name)
OUT, STRICT = REPORT / "fresh_capacity_screen", REPORT / "strict_prior_natural"
ARM = "rank128_value_sequential_output_fold96"
SOURCE, PRIOR, VALUES, READOUT = base.SOURCE, base.prior, base.VALUES, base.READOUT
DEVICE, DIM = base.DEVICE, base.DIM
RIDGE, CAP = .1, .04
read = base.read


def freeze():
    source = read(base.REPORT / "plan.json")
    hand = read(base.REPORT / "frozen_rank_choices.json")
    basis = read(PRIOR.REPORT / "plan.json")
    schedule = hand["arm_results"]["local_O_rank"]["removed_per_group"]
    if (hand["plan_sha256"] != sha256(base.REPORT / "plan.json")
            or hand["nested_axes_sha256"] != sha256(base.REPORT / "omitted_axes_fp64.safetensors")
            or sum(map(sum, schedule)) != 96):
        raise ValueError("The frozen prior exactly matched mask or axis reference changed")
    _, original, _, _ = SOURCE.DEPTH.prior.calibration.inputs()
    exclusions = ((VALUES.REPORT / "plan.json", "data"),
                  (SOURCE.history.qp.traces.REPORT / "plan.json", "sample_inputs"),
                  (SOURCE.history.qp.REPORT / "plan.json", "samples"),
                  (SOURCE.history.REPORT / "plan.json", "samples"),
                  (SOURCE.REPORT / "plan.json", "data"),
                  (PRIOR.REPORT / "plan.json", "samples"), (base.REPORT / "plan.json", "data"))
    ids_seen, text_seen, pieces = set(), set(), set()
    for path, key in exclusions:
        for groups in read(path)[key].values():
            for docs in groups.values():
                for doc in docs:
                    ids_seen.add(doc["id"])
                    text_seen.add(doc["normalized_prefix_sha256"])
                    pieces.update(VALUES.shingles(doc["input_ids"]))
    for group in original.values():
        for records in group.values():
            for sequence in records:
                pieces.update(VALUES.shingles(sequence))
    for record, sequence in SOURCE.history.old_natural_inputs():
        ids_seen.add(record)
        pieces.update(VALUES.shingles(sequence))
    tok = Tokenizer.from_file(str(Path(source["start"]["path"]) / "tokenizer.json"))
    new = {d: [] for d in PRIOR.DOMAINS}
    for domain, sources in VALUES.SOURCES.items():
        for path in sources:
            salt = f"qwen-native-o-sequential-v1/{domain}/{path}/"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            picked = 0
            for doc in sorted(records, key=lambda x: digest((salt+x["id"]).encode()).digest()):
                key = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                if doc["id"] in ids_seen or key in text_seen:
                    continue
                ids = tok.encode(doc["text"], add_special_tokens=False).ids[:256]
                window = VALUES.shingles(ids)
                if len(ids) != 256 or pieces & window:
                    continue
                new[domain].append({"id": doc["id"], "input_ids": ids, "path": str(path),
                                    "normalized_prefix_sha256": key,
                                    "source_text_sha256": digest(doc["text"].encode()).hexdigest()})
                ids_seen.add(doc["id"])
                text_seen.add(key)
                pieces.update(window)
                picked += 1
                if picked == 2:
                    break
            if picked != 2:
                raise ValueError(f"No independent fixed cohort for {domain} from {path}")
    refs = (Path(__file__), Path(base.__file__), Path(PRIOR.__file__), Path(READOUT.__file__),
            base.REPORT / "frozen_rank_choices.json", base.REPORT / "omitted_axes_fp64.safetensors",
            *(path for path, _ in exclusions), *(path for paths in VALUES.SOURCES.values() for path in paths))
    fit = {d: [*basis["samples"]["fit"][d], *source["data"]["fit"][d]] for d in PRIOR.DOMAINS}
    plan = {key: source[key] for key in ("start", "teacher", "teacher_parameters", "parameters", "new_removed_parameters")}
    plan.update({"source_sha256": {str(p): sha256(p) for p in refs}, "fixed_removed_per_group": schedule,
                 "data": {"fit": fit, "blind_probe": new}, "source_group_axes_original_widths": source["original_value_ranks"],
                 "calibration": {"tokens": 3136, "documents": 28, "new_texts": 0, "labels_used": 0,
                                 "split": "two native B14 batches of 128 and 96 input tokens; each source equal in the score by document energy"},
                 "unseen_probe_tokens": 7168,
                 "method": "First attention remains untouched. For each subsequent layer run actual native BF16 full128 and "
                           "fixed-width compact GQA on exactly the same current upstream. Target is their actual BF16 O output "
                           "difference. Use the full retained O input across 12 heads including all contextual interactions. "
                           "Normalize each document by the full output energy, scale retained columns by weighted RMS, "
                           "solve exact ridge normal equations with 0.1 dimensionless ridge in standardized space. "
                           "Clip each O column update to 4% of its original norm and round once to BF16. All upstream "
                           "compensated O blocks are live when fitting the next layer. Only existing O weights change.",
                 "controls": "Identical basis, mask, input tokenizer, vocabulary factors, FFN, Q/K/V and RoPE. "
                             "Straight narrow physical cut has no O fit. Matched parallel O fit uses the identical "
                             "replay, ridge and cap, with no earlier layer writeback present until after all solves.",
                 "gate": "Candidate alone must satisfy both new document-disjoint seven-domain probe and original PROBE: "
                         "every domain true-label mean delta NLL <=.005, macro <=.002, each full-vocabulary KL <=.003. "
                         "Only then persist physical weights, verify native reload and proceed."})
    path = REPORT / "plan.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("Frozen native O-writeback protocol changed")
    else:
        save(path, plan)
    return plan, original, basis


class LayerCaptured(Exception):
    pass


@torch.inference_mode()
def capture(model, i, prompts):
    a = model.model.layers[i].self_attn
    calls = []
    def done(layer, args, out):
        calls.append((args[0].index_select(-1, layer.keep), out))
        raise LayerCaptured
    with a.o_proj.register_forward_hook(done):
        for series in prompts:
            try:
                model.model(input_ids=series, use_cache=False)
            except LayerCaptured:
                continue
            raise ValueError("The native target layer did not run")
    if len(calls) != len(prompts):
        raise ValueError("The layer hook did not produce both preserved native batches")
    return calls


@torch.inference_mode()
def regression(narrow, full, original):
    x, y, weights = [], [], []
    for (kept, projected), (_, target) in zip(narrow, full, strict=True):
        x.append(kept.flatten(0,1).float())
        y.append((target.float()-projected.float()).flatten(0,1))
        energy = target.float().square().sum((1,2)).clamp_min(1e-20)
        weights.append(energy.rsqrt()[:, None].expand(target.shape[:2]).flatten())
    X = torch.cat(x)
    Y = torch.cat(y)
    weighted_rows = torch.cat(weights)
    Z = X * weighted_rows[:, None]
    scale = Z.square().sum(0).clamp_min(1e-15).sqrt()
    Z = Z / scale
    gram = Z.T @ Z
    gram = (gram+gram.T)*.5
    gram.diagonal().add_(RIDGE)
    chol = torch.linalg.cholesky(gram)
    theta = torch.cholesky_solve(Z.T @ (Y*weighted_rows[:, None]),chol) / scale[:, None]
    delta = theta.T
    rel_cap = (CAP * original.float().norm(dim=0) / delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    realized = (original.float() + delta*rel_cap).bfloat16()
    before, after, at = [], [], 0
    new_outputs = []
    for (kept, projected), (_, target) in zip(narrow, full, strict=True):
        next_out = F.linear(kept, realized)
        energy = target.float().square().sum((1,2))
        pair = ((projected.float()-target.float()).square().sum((1,2))/energy,
                (next_out.float()-target.float()).square().sum((1,2))/energy)
        before.extend(pair[0].tolist())
        after.extend(pair[1].tolist())
        new_outputs.append(next_out)
        at += kept.shape[0]*kept.shape[1]
    if at != 3136 or not realized.isfinite().all():
        raise ValueError("Actual original fitting positions or BF16 weights changed")
    relative = (realized.float()-original.float()).norm(dim=0) / original.float().norm(dim=0).clamp_min(1e-20)
    diagonal = chol.diagonal().square()
    return realized, new_outputs, {"before_relative_error_per_doc": before, "after_relative_error_per_doc": after,
                         "ridge_normal_cholesky_diagonal_min": float(diagonal.min()),
                         "ridge_normal_cholesky_diagonal_max": float(diagonal.max()),
                         "active_column_norm_relative_max_BF16": float(relative.max()),
                         "changed_BF16_fraction": float((realized != original).float().mean()),
                         "fraction_columns_clipped": float((rel_cap < 1).float().mean())}


def set_outputs(model, factors, schedule, writebacks):
    base.set_all(model, factors, schedule)
    for i, weight in enumerate(writebacks, start=1):
        model.model.layers[i].self_attn.o_proj.weight = nn.Parameter(weight, requires_grad=False)


def fit(model, factors, schedule, prompts, progressive):
    base.set_all(model, factors, schedule)
    out, details = [], []
    for i, pair in enumerate(schedule, start=1):
        base.set_layer(model, i, factors, [0,0])
        reference = capture(model, i, prompts)
        base.set_layer(model, i, factors, pair)
        unadjusted = capture(model, i, prompts)
        layer = model.model.layers[i].self_attn
        old = layer.o_proj.weight.detach()
        w, predicted, stat = regression(unadjusted, reference, old)
        if progressive:
            layer.o_proj.weight = nn.Parameter(w, requires_grad=False)
            rerun = capture(model, i, prompts)
            if any(not torch.equal(actual, expected) for actual, expected in zip([x[1] for x in rerun],predicted,strict=True)):
                raise ValueError("The actual native model differed from its candidate local BF16 replay")
        out.append(w)
        details.append({"physical_layer": i+1, "widths": [DIM-k for k in pair], **stat})
        print("Actual native O fit", "sequential" if progressive else "parallel", i+1, flush=True)
    return out, details


def run(plan, original, basis):
    model = SOURCE.ENDPOINT.qualified.native(DEVICE)
    construction = VALUES.sequence_inputs(basis["samples"]["fit"])
    prev = read(base.REPORT / "plan.json")
    allocation = VALUES.sequence_inputs(prev["data"]["fit"])
    fit_prompts = tuple(torch.tensor(list(seqs.values()), device=DEVICE) for seqs in (construction, allocation))
    widths = [[DIM-r for r in pair] for pair in prev["original_value_ranks"][1:]]
    with patch.object(base, "REPORT", REPORT):
        factors, _, _ = base.make_factors(model, construction, widths)
    original_axes = load_file(base.REPORT / "omitted_axes_fp64.safetensors")
    repeated_axes = load_file(REPORT / "omitted_axes_fp64.safetensors")
    if original_axes.keys()!=repeated_axes.keys() or not all(torch.equal(v,repeated_axes[k]) for k,v in original_axes.items()):
        raise ValueError("The frozen prior group's deleted basis did not re-create bitwise")
    schedule = plan["fixed_removed_per_group"]
    parallel, details_p = fit(model, factors, schedule, fit_prompts, False)
    sequence, details_s = fit(model, factors, schedule, fit_prompts, True)
    roles = {"same_mask_no_fold": None, "same_mask_parallel_local_fold": parallel, "same_mask_sequential_local_fold": sequence}
    teacher = SOURCE.ENDPOINT.qualified.native(DEVICE)
    training = {}
    with torch.inference_mode():
        reference = tuple([(lp, lp.exp()) for lp in base.head_chunks(teacher,p)] for p in fit_prompts)
        for role, updates in roles.items():
            if updates is None:
                base.set_all(model, factors, schedule)
            else:
                set_outputs(model, factors, schedule, updates)
            training[role] = [base.kl(model, p, lp) for p, lp in zip(fit_prompts,reference,strict=True)]
    del reference
    save(REPORT / "fit_schedule.json", {"plan_sha256": sha256(REPORT / "plan.json"), "prior_axes_bitwise_equal": True,
         "fixed_group_ranks": [[DIM]*2, *[[DIM-k for k in pair] for pair in schedule]], "calibration_full_KL_per_doc": training,
         "per_layer_parallel": details_p, "per_layer_sequential": details_s})
    seq = VALUES.sequence_inputs(plan["data"]["blind_probe"])
    old = {(domain,j+1): ids for domain, group in original.items() for j, ids in enumerate(group["probe"])}
    panels = {}
    for panel, rows in (("new_blind_probe",seq), ("original_probe",old)):
        ref = READOUT.run_reference(teacher, rows, DEVICE)
        raw = {}
        for role, updates in roles.items():
            if updates is None:
                base.set_all(model, factors, schedule)
            else:
                set_outputs(model, factors, schedule, updates)
            count = sum(p.numel() for p in model.parameters())
            if count != plan["parameters"]:
                raise ValueError("Physical candidate count changed after O writeback")
            raw[role] = READOUT.measure(model, role, DEVICE, rows, ref)
        del ref
        path = REPORT / f"{panel}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(path, [x for arm in raw.values() for x in arm])
        stats = VALUES.by_domain(rows, raw)
        gates = {name: VALUES.verdict({d: {"constrained": arm[name]} for d,arm in stats.items()}) for name in roles}
        panels[panel] = {"native_probe_each_domain": stats, "admission_each_arm": gates, "raw_sha256": sha256(path)}
        print("Prospective native O writeback verdict", panel, gates, flush=True)
    main = "same_mask_sequential_local_fold"
    passed = all(p["admission_each_arm"][main]["passed"] for p in panels.values())
    save(REPORT / "static_rank_transfer.json", {"same_vm_loaded_parameter_count": count, "native_probes": panels,
          "admitted_for_export": passed, "fit_schedule_sha256": sha256(REPORT / "fit_schedule.json")})
    if passed:
        pairs = [[0,0], *schedule]
        widths = [[DIM-k for k in row] for row in pairs]
        weights = [base.two_groups(node,row) for node,row in zip(factors,pairs,strict=True)]
        weights = [weights[0], *((v,b,o) for (v,b,_),o in zip(weights[1:],sequence,strict=True))]
        with patch.multiple(SOURCE, REPORT=REPORT, WORK=WORK, ARM=ARM):
            SOURCE.export(widths, weights, plan)
            restored = SOURCE.native(DEVICE)
            x = torch.tensor(next(iter(seq.values()))[:64], device=DEVICE)[None]
            with torch.inference_mode():
                pred = restored(input_ids=x, use_cache=True)
                ids = restored.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=8)
            if pred.logits.shape != (1,64,151936) or ids.shape != (1,72) or not pred.logits.isfinite().all():
                raise ValueError("Physical O-fit checkpoint failed full-vocab reload")
            save(REPORT / "generation_probe.json", {"logits_shape": list(pred.logits.shape),
                 "greedy_tail_ids": ids[0,-8:].tolist(), "construction_sha256": sha256(REPORT / "construction.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "export", "fresh", "run", "utility"))
    action = p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if action in ("freeze", "export"):
        args = freeze()
        if action == "export" and not (REPORT / "static_rank_transfer.json").exists():
            run(*args)
    else:
        with patch.multiple(SOURCE, REPORT=REPORT, OUT=OUT, STRICT=STRICT, WORK=WORK, ARM=ARM):
            SOURCE.continue_gate(action)

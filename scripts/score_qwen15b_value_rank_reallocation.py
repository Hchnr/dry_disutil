"""Allocate 96 GQA V/O directions by same-background full native softmax KL."""

import argparse
import gc
from hashlib import sha256 as digest
import json
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
from torch import nn

import score_qwen15b_value_output_subspace_96 as prior
from drydistill.eval_data import sha256
from drydistill.eval_run import save


SOURCE, PRECISION, VALUES = prior.prior, prior.precision, prior.VALUES
REPORT = prior.REPORT.with_name("qwen15b_rank128_value_rank_reallocation")
WORK = prior.WORK.with_name(REPORT.name)
OUT, STRICT = REPORT / "fresh_capacity_screen", REPORT / "strict_prior_natural"
ARM = "rank128_value_conditional_rank96"
READOUT, DEVICE = prior.READOUT, prior.DEVICE
DIM, WIDTH, HEADS = prior.DIM, prior.WIDTH, prior.HEADS
LIMIT, TOTAL, CHUNK = 4, 96, 128
read = prior.read


def plan_inputs():
    previous = read(prior.REPORT / "plan.json")
    raw_plans = ((VALUES.REPORT / "plan.json", "data"),
                 (SOURCE.history.qp.traces.REPORT / "plan.json", "sample_inputs"),
                 (SOURCE.history.qp.REPORT / "plan.json", "samples"),
                 (SOURCE.history.REPORT / "plan.json", "samples"),
                 (SOURCE.REPORT / "plan.json", "data"),
                 (prior.REPORT / "plan.json", "samples"))
    _, original, _, _ = SOURCE.DEPTH.prior.calibration.inputs()
    ids_seen, text_seen, shingles = set(), set(), set()
    for file, key in raw_plans:
        for domains in read(file)[key].values():
            for docs in domains.values():
                for doc in docs:
                    ids_seen.add(doc["id"])
                    text_seen.add(doc["normalized_prefix_sha256"])
                    shingles.update(VALUES.shingles(doc["input_ids"]))
    for d in original.values():
        for records in d.values():
            for ids in records:
                shingles.update(VALUES.shingles(ids))
    for ident, ids in SOURCE.history.old_natural_inputs():
        ids_seen.add(ident)
        shingles.update(VALUES.shingles(ids))
    tokenizer = Tokenizer.from_file(str(Path(previous["start"]["path"]) / "tokenizer.json"))
    data = {}
    for label, width, need in (("fit", 96, 1), ("blind_probe", 256, 2)):
        data[label] = {d: [] for d in prior.DOMAINS}
        for domain, sources in VALUES.SOURCES.items():
            for path in sources:
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                prefix = f"conditional-vo-rank-v1/{label}/{domain}/{path}/"
                n = 0
                for doc in sorted(rows, key=lambda x: digest((prefix + x["id"]).encode()).digest()):
                    key = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                    if doc["id"] in ids_seen or key in text_seen:
                        continue
                    ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids[:width]
                    fragments = VALUES.shingles(ids)
                    if len(ids) != width or fragments & shingles:
                        continue
                    data[label][domain].append({"id": doc["id"], "path": str(path), "input_ids": ids,
                                                "normalized_prefix_sha256": key,
                                                "source_text_sha256": digest(doc["text"].encode()).hexdigest()})
                    ids_seen.add(doc["id"])
                    text_seen.add(key)
                    shingles.update(fragments)
                    n += 1
                    if n == need:
                        break
                if n != need:
                    raise ValueError(f"Insufficient disjoint selections in {path}, {domain}, {label}")
    deps = (Path(__file__), Path(prior.__file__), Path(SOURCE.__file__), Path(PRECISION.__file__),
            Path(READOUT.__file__), prior.REPORT / "fit_schedule.json", SOURCE.REPORT / "fit_schedule.json",
            prior.REPORT / "static_rank_transfer.json", *(f for f, _ in raw_plans),
            *(x for files in VALUES.SOURCES.values() for x in files))
    plan = {key: previous[key] for key in ("start", "teacher", "teacher_parameters", "parameters", "new_removed_parameters")}
    plan.update({"data": data, "source_sha256": {str(f): sha256(f) for f in deps},
                 "original_value_ranks": previous["same_value_widths"], "new_input_fit_tokens": 1344,
                 "reused_protected_axis_fit_tokens": 1792, "new_blind_tokens": 7168,
                 "axis_rule": "Recompute frozen protected basis per group. Preserve all original removed directions, "
                              "plus project extra directions onto the orthogonal complement of those and the same 13 "
                              "response normals. Extra directions are the lowest eigenvectors in the equally "
                              "trace-normalized native contextual and O fanout Gram sum. Complete with an orthogonal "
                              "basis, preserve old lost axes first, apply the same balanced factor scaling and BF16 rounding.",
                 "conditional_rule": "Against the frozen qualified 3.109% model, measure KL on all 151936 logical IDs, "
                                     "same native BF16 attention. For each of 54 groups score k=0..4 with all other "
                                     "groups fixed at the antecedent width within the same expanded basis. "
                                     "Global integer DP minimizes sum of 0.75 times the mean plus 0.25 times "
                                     "the worst-document KL increments, totaling exactly 96 removals. "
                                     "No next-token labels are used to allocate. Use one B14 body context, chunk "
                                     "full vocab head application by 128 places; include last causal context because "
                                     "it has no label dependence. No candidate tuning from calibration replay.",
                 "controls": "Matched expanded basis at fixed group widths and matched expanded basis DP using only "
                             "layer-local real projected O energy. Primary comparison third arm conditional rank. "
                             "First layer stays original for input complement. Same total counts and original Q/K/FFN/vocab.",
                 "gate": "Both new blind probe and original PROBE use unchanged per-domain NLL +.005, macro +.002, "
                         "full-vocab KL +.003. Only then export and run verified independent natural gates."})
    return plan, original, previous


def freeze():
    plan, original, previous = plan_inputs()
    path = REPORT / "plan.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("The rank reallocation plan changed")
    else:
        save(path, plan)
    return plan, original, previous


def condition_axis(x, output, bias, energy, k):
    old, _ = prior.choose_subspace(x, output, bias, energy, k)
    with torch.no_grad():
        x, O, b, e = x.double(), output.double(), bias.double(), energy.double().clamp_min(1e-20)
        hard, _, _ = prior.bases(x, e, O, b, k)
        lost_old = old[:, -k:]
        frame, s, _ = torch.linalg.svd(torch.cat((hard, lost_old), dim=1), full_matrices=True)
        allowed = frame[:, int((s > 1e-7*s[0]).sum()):]
        scaled = (x/e[:, None, None, None].sqrt()).reshape(-1, DIM)
        input_gram = scaled.T @ scaled
        flat = O.reshape(-1, DIM)
        output_gram = flat.T @ flat
        metric = input_gram / input_gram.trace() + output_gram / output_gram.trace()
        projected = allowed.T @ metric @ allowed
        _, smallest = torch.linalg.eigh((projected + projected.T) * .5)
        lost = torch.cat((lost_old, allowed @ smallest[:, :LIMIT-k]), dim=1)
        whole, _ = torch.linalg.qr(lost, mode="complete")
        axes = torch.cat((whole[:, LIMIT:], lost), dim=1)
        identity = torch.eye(DIM, dtype=torch.float64, device=axes.device)
        if (axes.T @ axes - identity).abs().max() > 1e-10 or (hard.T @ lost).abs().max() > 1e-8:
            raise ValueError("The rotated GQA cuts violate orthogonality or protected directions")
        local = [0.0 * e]
        local.extend(prior.errors(x, O, e, lost[:, :n]) for n in range(1, LIMIT+1))
        return axes, torch.stack(local).cpu().tolist(), float((hard.T @ lost).abs().max())


def make_factors(model, construction, fixed):
    states = SOURCE.capture(model, construction)
    options, locals_, metadata, stored = [], [], [], {}
    for i, (vs, bs, os, _) in enumerate(SOURCE.parts(model)):
        if i == 0:
            options.append([[(v,b,o)] for v,b,o in zip(vs,bs,os,strict=True)])
            continue
        groups_ = []
        for g in range(prior.GROUPS):
            start = g*HEADS*DIM
            x = torch.stack([by_layer[i][0][:, start:start+HEADS*DIM].reshape(-1, HEADS, DIM)
                             for by_layer in states.values()])
            e = torch.stack([by_layer[i][1] for by_layer in states.values()])
            axes, local, projection = condition_axis(x, os[g], bs[g], e, fixed[i-1][g])
            with torch.no_grad():
                w, b, o = axes.T @ vs[g].double(), axes.T @ bs[g].double(), os[g].double() @ axes
                scale = (o.reshape(-1, DIM).norm(dim=0)/(w.square().sum(1)+b.square()).sqrt()).sqrt()
                full_error = float((o @ b - os[g].double() @ bs[g].double()).abs().max())
                if full_error > 1e-9:
                    raise ValueError("FP64 affine bias equivalence failed")
                w, b, o = (w * scale[:, None]).bfloat16(), (b * scale).bfloat16(), (o / scale).bfloat16()
                ids = torch.arange(DIM, device=DEVICE)
                group = []
                for k in range(LIMIT+1):
                    keep = (ids < DIM-LIMIT) | (ids >= DIM-LIMIT+k)
                    group.append((w[keep], b[keep], o[:, :, keep]))
            groups_.append(group)
            locals_.append(local)
            stored[f"l{i+1}_g{g+1}"] = axes[:, -LIMIT:].cpu().contiguous()
            metadata.append({"layer": i+1, "kv_group": g+1, "same_width_removed": fixed[i-1][g],
                             "protected_projection_max": projection, "full_width_bias_error_max": full_error})
        options.append(groups_)
        print("Recreated frozen protected V/O frame", i+1, flush=True)
    save_file(stored, REPORT / "omitted_axes_fp64.safetensors")
    return options, locals_, metadata


def two_groups(options, pair):
    return PRECISION.compose(*zip(*(group[k] for group, k in zip(options, pair, strict=True)), strict=True))


@torch.inference_mode()
def set_layer(model, i, targets, pair):
    v, b, o = two_groups(targets[i], pair)
    ranks = [DIM - k for k in pair]
    attention = model.model.layers[i].self_attn
    attention.v_proj = PRECISION.CompactBiasedValues(WIDTH, ranks, DIM, device="meta", dtype=torch.bfloat16)
    attention.o_proj = PRECISION.CompactOutput(WIDTH, [r for r in ranks for _ in range(HEADS)], DIM,
                                               device="meta", dtype=torch.bfloat16)
    attention.v_proj.keep = attention.v_proj.keep.to(DEVICE)
    attention.o_proj.keep = attention.o_proj.keep.to(DEVICE)
    attention.v_proj.weight = nn.Parameter(v, requires_grad=False)
    attention.v_proj.bias = nn.Parameter(b, requires_grad=False)
    attention.o_proj.weight = nn.Parameter(o, requires_grad=False)


def set_all(model, factors, rows):
    for i, pair in enumerate(rows, start=1):
        set_layer(model, i, factors, pair)


@torch.inference_mode()
def head_chunks(model, prompts):
    hidden = model.model(input_ids=prompts, use_cache=False).last_hidden_state
    if hidden.dtype != torch.bfloat16:
        raise ValueError("Expected native BF16 final state")
    for rows in hidden.flatten(0,1).split(CHUNK):
        logits = model.lm_head(rows)
        if logits.shape != (len(rows), 151936) or logits.dtype != torch.bfloat16:
            raise ValueError("Native BF16 logical head changed")
        yield logits.float().log_softmax(-1)


@torch.inference_mode()
def kl(model, prompts, anchor):
    document = torch.cat([(p*(logp-now)).sum(-1, dtype=torch.float64)
                          for (logp,p), now in zip(anchor, head_chunks(model, prompts), strict=True)])
    if len(document) != prompts.numel() or not document.isfinite().all() or document.min() < -5e-6:
        raise ValueError("Invalid complete-vocabulary causal KL")
    return document.view_as(prompts).mean(-1).cpu().tolist()


def ranked(costs):
    dp = {0: (0., ())}
    for source in costs:
        choices = {}
        for old, (loss, schedule) in dp.items():
            for k in range(LIMIT+1):
                count = old+k
                if count <= TOTAL:
                    trial = (loss + source[k], (*schedule, k))
                    if count not in choices or trial < choices[count]:
                        choices[count] = trial
        dp = choices
    loss, selected = dp[TOTAL]
    return [list(selected[i:i+2]) for i in range(0, len(selected), 2)], loss


def robust(xs):
    return .75 * sum(xs)/len(xs) + .25*max(xs)


def measurement(model, prompts, factors, fixed, locals_, items):
    with torch.inference_mode():
        anchor = [(p, p.exp()) for p in head_chunks(model, prompts)]
    set_all(model, factors, [[0,0] for _ in fixed])
    full = kl(model, prompts, anchor)
    set_all(model, factors, fixed)
    base = kl(model, prompts, anchor)
    conditionals = []
    for i, row in enumerate(fixed, start=1):
        for g, old in enumerate(row):
            costs = []
            for k in range(LIMIT+1):
                if k == old:
                    costs.append(base)
                else:
                    node = row.copy()
                    node[g] = k
                    set_layer(model, i, factors, node)
                    costs.append(kl(model, prompts, anchor))
            conditionals.append(costs)
        set_layer(model, i, factors, row)
        partial = {"complete_layers": i, "conditional_forward_count": 8*i,
                   "same_basis_full128_per_doc_KL": full, "same_basis_fixed_per_doc_KL": base,
                   "groups": [{**entry, "full_KL_per_doc_per_width": x, "construction_O_energy_per_doc_per_width": v}
                              for entry, x, v in zip(items[:2*i], conditionals, locals_[:2*i], strict=True)]}
        save(REPORT / "allocation_interventions.json", partial)
        print("Measured complete-vocab conditional native V/O", i+1, 8*i, flush=True)
    conditional_costs = [[robust([x-b for x,b in zip(doc,base,strict=True)]) for doc in widths] for widths in conditionals]
    local_costs = [[robust(doc) for doc in widths] for widths in locals_]
    allocation, c = ranked(conditional_costs)
    local, l = ranked(local_costs)
    schedules = {"same_basis_fixed_width": fixed, "local_O_rank": local, "conditional_whole_model_rank": allocation}
    results = {"full_range_audit": full, "fixed_reference": base}
    for role, schedule in schedules.items():
        set_all(model, factors, schedule)
        actual = kl(model, prompts, anchor)
        flat = [k for row in schedule for k in row]
        if sum(flat) != TOTAL:
            raise ValueError("The exact matched 96 rank budget changed")
        predicted = [b+sum(x[k][j]-b for k,x in zip(flat, conditionals,strict=True)) for j,b in enumerate(base)]
        results[role] = {"measured_KL": actual, "additive_predicted_KL": predicted,
                         "removed_per_group": schedule, "parameters": sum(p.numel() for p in model.parameters())}
    save(REPORT / "frozen_rank_choices.json", {"plan_sha256": sha256(REPORT / "plan.json"),
         "interventions_sha256": sha256(REPORT / "allocation_interventions.json"),
         "nested_axes_sha256": sha256(REPORT / "omitted_axes_fp64.safetensors"),
         "conditional_cost": c, "local_cost": l, "arm_results": results})
    return schedules


def run(plan, original, previous):
    model = SOURCE.ENDPOINT.qualified.native(DEVICE)
    fixed = [[DIM-r for r in pair] for pair in plan["original_value_ranks"][1:]]
    construction = VALUES.sequence_inputs(previous["samples"]["fit"])
    allocation = VALUES.sequence_inputs(plan["data"]["fit"])
    prompts = torch.tensor(list(allocation.values()), device=DEVICE)
    factors, sensitivity, group_info = make_factors(model, construction, fixed)
    gc.collect()
    schedules = measurement(model, prompts, factors, fixed, sensitivity, group_info)
    probe = VALUES.sequence_inputs(plan["data"]["blind_probe"])
    old = {(d,j+1): row for d, groups in original.items() for j,row in enumerate(groups["probe"])}
    panels = {}
    for panel, seq in (("new_blind_probe",probe), ("original_probe",old)):
        teacher = SOURCE.ENDPOINT.qualified.native(DEVICE)
        anchor = READOUT.run_reference(teacher, seq, DEVICE)
        del teacher
        raw = {}
        for name, schedule in schedules.items():
            set_all(model, factors, schedule)
            n = sum(p.numel() for p in model.parameters())
            if n != plan["parameters"]:
                raise ValueError("Actual BF16 compact count mismatches plan")
            raw[name] = READOUT.measure(model, name, DEVICE, seq, anchor)
        del anchor
        path = REPORT / f"{panel}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(path, [row for arm in raw.values() for row in arm])
        stats = VALUES.by_domain(seq, raw)
        gates = {name: VALUES.verdict({d: {"constrained": a[name]} for d,a in stats.items()}) for name in schedules}
        panels[panel] = {"native_probe_each_domain": stats, "admission_each_arm": gates, "raw_sha256": sha256(path)}
        print("Whole-model conditional rank heldout", panel, gates, flush=True)
    main = "conditional_whole_model_rank"
    passed = all(p["admission_each_arm"][main]["passed"] for p in panels.values())
    save(REPORT / "static_rank_transfer.json", {"same_vm_loaded_parameter_count": n, "native_probes": panels,
          "fit_schedule_sha256": sha256(REPORT / "frozen_rank_choices.json"), "admitted_for_export": passed})
    if passed:
        solution = [[0,0], *schedules[main]]
        widths = [[DIM-k for k in row] for row in solution]
        weights = [two_groups(node, row) for node, row in zip(factors, solution, strict=True)]
        with patch.multiple(SOURCE, REPORT=REPORT, WORK=WORK, ARM=ARM):
            SOURCE.export(widths, weights, plan)
            restored = SOURCE.native(DEVICE)
            input_ids = torch.tensor(next(iter(probe.values()))[:64], device=DEVICE)[None]
            with torch.inference_mode():
                pred = restored(input_ids=input_ids, use_cache=True)
                ids = restored.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                        do_sample=False, max_new_tokens=8)
            if pred.logits.shape != (1,64,151936) or ids.shape != (1,72) or not pred.logits.isfinite().all():
                raise ValueError("Physical reload invalid after joint allocation")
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

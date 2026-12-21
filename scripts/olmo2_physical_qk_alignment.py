"""Select physically aligned OLMo 2 Q/K channels within the archived RoPE bound."""
import argparse
import csv
import gc
import json
import math
import shutil
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from olmo2_bounded_axes import axis_view, plane_bound, plane_view
from olmo2_plane_validation import score
from query_layered_frontier import write_student
from report_query_frontier import relative
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save
from drydistill.query_compact import PROJECTION_CONFIGS, read_weights

ROOT = Path("/tmp/dry_disutil_20261218/olmo2_7b")
SOURCE = Path("data/models/olmo2-7b")
CONTROL = ROOT / "ffn_diagonal_propagation_4pct"
OLD = ROOT / "product_rank16"
TARGET = ROOT / "physical-qk-aligned"
REPORT = Path("reports/query_compact/olmo2_physical_qk_alignment")
OUT = Path("results/olmo2_physical_qk_alignment")
PRIOR = Path("reports/query_compact/olmo2_ffn_diagonal_propagation/holdout/freeze.json")
ARCHIVE = Path("results/olmo2_ffn_diagonal_propagation_holdout")
BOUND_PLAN = Path("reports/query_compact/olmo2_bounded_axes/plan.json")
PLAN = REPORT / "plan.json"
QUALITY = REPORT / "quality_protocol.json"
ALIGNMENTS = (64, 32, 16, 8)
EPS = 1e-12
UNCHANGED_FFN_WIDTH = 10752
ROLES = tuple(PROJECTION_CONFIGS)


def read(path):
    return json.loads(path.read_text())


def verify(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Changed immutable file: {path}")


def seal(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"The frozen document differs at {path}")
    else:
        save(path, value)
    return value


def open_teacher(stack):
    mapping = read(SOURCE / "model.safetensors.index.json")["weight_map"]
    shards = {s: stack.enter_context(safe_open(SOURCE / s, framework="pt", device="cpu"))
              for s in sorted(set(mapping.values()))}

    def get(key):
        return shards[mapping[key]].get_tensor(key)

    return get


def prefix(layer, side):
    return f"model.layers.{layer}.self_attn.{ROLES[side]}"


def masks(config):
    n = config["hidden_size"]
    entries = [[(config[PROJECTION_CONFIGS[role]][i]) for role in ROLES]
               for i in range(config["num_hidden_layers"])]
    remove = torch.ones(len(entries), len(ROLES), n, dtype=torch.bool)
    for i, layer in enumerate(entries):
        for side, options in enumerate(layer):
            if not options["diagonal"] or options["rank"] < 1:
                raise ValueError("The reference needs the diagonal RMS row")
            remove[i, side, options["keep"]] = False
    return entries, remove


def supported_states(gain, baseline, original, cap):
    """At each plane, keep the most K removals for each Q removal count."""
    before = baseline.reshape(-1, 2, 2)
    retain = original.reshape(-1, 2, 2)
    gain = gain.reshape(-1, 2, 2)
    n = gain.shape[0]
    max_k = np.full((n, 3), -1, dtype=np.int8)
    scores = np.full((n, 3), np.inf)
    codes = np.full((n, 3), 255, dtype=np.uint8)
    lookup = []
    for code in range(16):
        flag = torch.tensor([bool(code & (1 << j)) for j in range(4)]).reshape(1, 2, 2)
        proposed = before | flag
        lookup.append(proposed.numpy())
        ok = (plane_bound(gain, before, proposed) <= cap + EPS).numpy()
        q, k = proposed.sum(-1).numpy().T
        added = proposed & ~retain
        restored = retain & ~proposed
        # Protect the existing mask first, then prefer smaller new gains and larger restored gains.
        cost = ((proposed != retain).sum((-2, -1)) * 1_000_000
                + ((added.double() - restored.double()) * gain).sum((-2, -1))).numpy()
        for band in range(3):
            wins = ok & (q == band) & ((k > max_k[:, band]) | ((k == max_k[:, band]) & (cost < scores[:, band])))
            max_k[wins, band] = k[wins]
            scores[wins, band] = cost[wins]
            codes[wins, band] = code
    return max_k, scores, codes, np.asarray(lookup)


def aligned_layer(gain, baseline, original, ranks, cap, alignment):
    """Find the lowest exact aligned width, with Q/K jointly constrained by the original certificate."""
    kcounts, costs, choices, lookup = supported_states(gain, baseline, original, cap)
    count = len(kcounts)
    size = count * 2
    best = np.full(size + 1, -10_000, dtype=np.int16)
    loss = np.full(size + 1, np.inf)
    best[0], loss[0] = 0, 0
    moved = np.full((count, size + 1), 255, dtype=np.uint8)
    reached = 0
    for plane in range(count):
        available = np.flatnonzero(kcounts[plane] >= 0)
        new_top = reached + int(available[-1])
        width = reached + 1
        next_best = np.full(new_top + 1, -10_000, dtype=np.int16)
        next_loss = np.full(new_top + 1, np.inf)
        for q in available:
            dest = slice(q, q + width)
            v = best[:width] + kcounts[plane, q]
            effort = loss[:width] + costs[plane, q]
            better = (best[:width] >= 0) & ((v > next_best[dest]) | ((v == next_best[dest]) & (effort < next_loss[dest])))
            np.copyto(next_best[dest], v, where=better)
            np.copyto(next_loss[dest], effort, where=better)
            np.copyto(moved[plane, dest], choices[plane, q], where=better)
        best[:new_top+1], loss[:new_top+1] = next_best, next_loss
        reached = new_top
    old_q, old_k = (size - int(original[..., s, :].sum()) + ranks[s] - 1 for s in range(2))
    candidates = []
    for qwidth in range(alignment, size + 1, alignment):
        q = size + ranks[0] - 1 - qwidth
        if q < 0 or q > reached or best[q] < 0:
            continue
        min_k = size + ranks[1] - 1 - int(best[q])
        kwidth = ((min_k + alignment - 1) // alignment) * alignment
        k = size + ranks[1] - 1 - kwidth
        if not 0 < k <= best[q] or kwidth > size:
            continue
        if k < int(baseline[..., 1, :].sum()):
            continue
        width_dist = abs(qwidth - old_q) + abs(kwidth - old_k)
        candidates.append((qwidth + kwidth, width_dist, loss[q], qwidth, kwidth, q, k))
    if not candidates:
        return None
    _, _, _, qwidth, kwidth, q, k = min(candidates)
    q_target = q
    result = np.zeros_like(lookup[0])
    for plane in range(count - 1, -1, -1):
        path = moved[plane, q]
        if path == 255:
            raise ValueError("Could not replay the weight-only mask solve")
        result[plane] = lookup[path, plane]
        q -= int(result[plane, 0].sum())
    if q or int(result[:, 0].sum()) != q_target:
        raise ValueError("Incorrect Q removal count during traceback")
    original = original.reshape(count, 2, 2)
    baseline = baseline.reshape(count, 2, 2)
    gain = gain.reshape(count, 2, 2)
    restore = int(result[:, 1].sum()) - k
    possible = np.argwhere(result[:, 1] & ~baseline[:, 1].numpy())
    ordered = sorted(possible, key=lambda ik: (bool(original[ik[0], 1, ik[1]]),
                                              -float(gain[ik[0], 1, ik[1]]), *ik))
    for p, axis in ordered[:restore]:
        result[p, 1, axis] = False
    result = torch.from_numpy(result)
    if int(result[:, 1].sum()) != k or float(plane_bound(gain, baseline, result).max()) > cap + EPS:
        raise ValueError("The final aligned support violates the fixed old bound or width")
    return result, (old_q, old_k), (qwidth, kwidth)


def plan():
    hold = read(PRIOR)
    ref = read(CONTROL / "mapping.json")
    if PLAN.exists():
        prior = read(PLAN)
        for path, digest in prior["inputs"].items():
            verify(Path(path), digest)
        return prior
    bound = read(BOUND_PLAN)
    for name, digest in hold["teacher_hashes"].items():
        verify(SOURCE / name, digest)
    for name, digest in hold["modes"][CONTROL.name].items():
        verify(CONTROL / name, digest)
    verify(OLD / "config.json", bound["base_config_sha256"])
    config, product = [read(p / "config.json") for p in (CONTROL, OLD)]
    entries, original = masks(config)
    _, baseline = masks(product)
    n, h, layers = (config[key] for key in ("hidden_size", "num_attention_heads", "num_hidden_layers"))
    if h != config["num_key_value_heads"] or config["intermediate_size"] != UNCHANGED_FFN_WIDTH:
        raise ValueError("Expected the frozen 4.033% OLMo 2 entity with native MHA")
    with ExitStack() as stack:
        get = open_teacher(stack)
        values = torch.stack([torch.stack([get(prefix(i, s) + "_norm.weight").float()
                     for s in range(2)]) for i in range(layers)])
    gains = torch.maximum(values.abs(), values.bfloat16().float().abs()).double()
    gp = plane_view(gains, layers, h, n // h)
    old = plane_view(original, layers, h, n // h)
    bp = plane_view(baseline, layers, h, n // h)
    cap = math.log(bound["allowed_fixed_rms_per_key_probability_ratio"]) / 2
    scale = n / math.sqrt(n // h)
    infeasible, choices = {}, {}
    for alignment in ALIGNMENTS:
        current = []
        for layer in range(layers):
            ranks = [e["rank"] for e in entries[layer]]
            pick = aligned_layer(gp[layer], bp[layer], old[layer], ranks, cap / scale, alignment)
            if pick is None:
                infeasible[str(alignment)] = {
                    "first_infeasible_layer": layer + 1, "repair_ranks": ranks,
                    "old_gemm_width": [n-int(original[layer,s].sum())+ranks[s]-1 for s in range(2)],
                    "max_gemm_width_under_product_mask": [n-int(baseline[layer,s].sum())+ranks[s]-1 for s in range(2)],
                }
                print("unsupported exact alignment", alignment, infeasible[str(alignment)], flush=True)
                break
            current.append(pick)
        if len(current) == layers:
            choices = current
            break
    if not choices:
        seal(REPORT / "infeasibility.json", {"alignments": infeasible, "control_sha256": sha256(CONTROL / "mapping.json"),
                                             "plane_allowed_direct_logit_cap": cap})
        raise ValueError("No full-network exact aligned support satisfies the frozen constraints")
    chosen, diagnostics = [], []
    for layer, (selected, before, after) in enumerate(choices):
        ranks = [e["rank"] for e in entries[layer]]
        certified = float(plane_bound(gp[layer].reshape(-1, 2, 2), bp[layer].reshape(-1,2,2), selected).max()) * scale
        removed = axis_view(selected.reshape(1, h, n//(2*h), 2, 2), 1, n)[0]
        if any(int((~removed[s]).sum()) + ranks[s] - 1 != after[s] for s in range(2)):
            raise ValueError("Incorrect axis layout after alignment")
        added = removed & ~original[layer]
        restored = ~removed & original[layer]
        chosen.append([{"keep": (~removed[s]).nonzero().flatten().tolist(), "rank": ranks[s], "diagonal": True}
                       for s in range(2)])
        diagnostics.append({"layer": layer+1, "old_gemm_rows": list(before), "new_gemm_rows": list(after),
                            "old_per_plane_lower_bound_new_rows": (-sum(before)) % alignment,
                            "added_parameters": (sum(after) - sum(before)) * n, "certified_direct_logit_bound": certified,
                            "dropped_new_axes": added.sum(1).tolist(), "restored_old_axes": restored.sum(1).tolist(),
                            "max_newly_dropped_gain": float(torch.where(added, gains[layer], 0).max()),
                            "sum_newly_dropped_gain_squared": float((gains[layer][added]).square().sum())})
        print("layer", layer+1, "GEMM", before, "→", after, "new drops", added.sum(1).tolist(),
              "restored", restored.sum(1).tolist(), flush=True)
    params = ref["parameters"] + sum(s["added_parameters"] for s in diagnostics)
    frozen = {
        "inputs": {str(p): sha256(p) for p in (Path(__file__), CONTROL / "config.json", CONTROL / "mapping.json",
                  OLD / "config.json", SOURCE / "source.json", SOURCE / "config.json", SOURCE / "tokenizer.json",
                  SOURCE / "model.safetensors.index.json", PRIOR, BOUND_PLAN, Path("scripts/olmo2_bounded_axes.py"),
                  Path("scripts/olmo2_plane_validation.py"))},
        "source_paths": {"teacher": str(SOURCE), "control": str(CONTROL), "product": str(OLD)},
        "physical_gemm_row_multiple": alignment, "physically_infeasible_larger_alignments": infeasible,
        "physical_ffn_width": UNCHANGED_FFN_WIDTH,
        "rms_rule": "Keep each original rank and diagonal correction; refit original bounded_axes PCA and trace-diagonal recipe only where support changes.",
        "preservation": "Fixed FFN, original native RoPE, untouched non-Q/K tensors, retain all adaptive repair ranks, old 1.02 direct softmax certificate.",
        "selection": "Use the largest fully feasible exact multiple in 64, 32, 16, 8. At each layer find minimal joint "
                     "Q/K aligned width under the old relative-to-product RoPE plane bound. "
                     "At tied total widths prefer nearby source widths, then minimal mask changes and low new gains.",
        "alternative_limit": "Because bounded_axes originally maximized every plane's removable-axis count, "
                             "each layer can only preserve or increase its combined Q+K width at the same ranks and cap.",
        "parameters": params, "original_parameters": ref["original_parameters"], "reference_parameters": ref["parameters"],
        "reduction_percent": (1 - params/ref["original_parameters"]) * 100,
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "plane_allowed_direct_logit_cap": cap,
        "architecture": {PROJECTION_CONFIGS[role]: [chosen[i][s] for i in range(layers)] for s, role in enumerate(ROLES)},
        "layers": diagnostics,
    }
    return seal(PLAN, frozen)


@torch.inference_mode()
def export(device, frozen):
    if (TARGET / "mapping.json").exists():
        info = read(TARGET / "mapping.json")
        verify(PLAN, info["plan_sha256"])
        verify(TARGET / "model.safetensors", info["model_sha256"])
        return
    started = time.monotonic()
    hold, bound = read(PRIOR), read(BOUND_PLAN)
    for file, digest in hold["teacher_shards_sha256"].items():
        verify(SOURCE / file, digest)
    verify(CONTROL / "model.safetensors", hold["candidate_weights_sha256"][CONTROL.name])
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    state = read_weights(CONTROL)
    cfg = read(CONTROL / "config.json")
    before, _ = masks(cfg)
    cfg.update(frozen["architecture"])
    after, _ = masks(cfg)
    audit = []
    alignment = frozen["physical_gemm_row_multiple"]
    with ExitStack() as stack:
        get = open_teacher(stack)
        for i, entries in enumerate(after):
            for side, entry in enumerate(entries):
                if entry == before[i][side]:
                    continue
                name = prefix(i, side)
                key, norm = name + "_proj.weight", name + "_norm.weight"
                rank = entry["rank"]
                source = get(key).to(device)
                keep = torch.tensor(entry["keep"], device=device)
                dropped = torch.ones(len(source), dtype=torch.bool, device=device)
                dropped[keep] = False
                rows = source[dropped].float()
                rank_cap = min(bound["repair_max_rows_per_projection"], len(rows) - 1)
                if rank > rank_cap:
                    raise ValueError(f"The original rank no longer saves parameters in {name}")
                with torch.random.fork_rng(devices=[device.index]):
                    torch.manual_seed(bound["seed"]+i)
                    _, singular, right = torch.pca_lowrank(rows, q=min(rank_cap+7, *rows.shape), center=False, niter=3)
                sketch = singular[:rank-1, None] * right[:, :rank-1].T
                teacher_diag = rows.square().sum(0)
                diagonal = (teacher_diag - sketch.square().sum(0)).clamp_min(0).sqrt()[None]
                diag_written = sketch.to(source.dtype).float().square().sum(0) + diagonal.to(source.dtype)[0].float().square()
                bfloat_diag = sketch.bfloat16().float().square().sum(0) + diagonal.bfloat16()[0].float().square()
                denom = teacher_diag.norm().clamp_min(1e-15)
                audit.append({"matrix": key, "rank": rank,
                              "saved_diag_relative_l2": float((diag_written-teacher_diag).norm()/denom),
                              "bf16_diag_relative_l2": float((bfloat_diag-teacher_diag).norm()/denom)})
                state[key] = torch.cat((source[keep], sketch.to(source.dtype), diagonal.to(source.dtype))).cpu()
                state[norm] = get(norm).masked_fill(dropped.cpu(), 0)
                if (state[key].shape[0]-1) % alignment:
                    raise ValueError("Writeback GEMM width lost its exact multiple")
    count = sum(w.numel() for w in state.values())
    if count != frozen["parameters"]:
        raise ValueError("Export missed the advertised parameter count")
    content = write_student(state, cfg, CONTROL, TARGET)
    with safe_open(TARGET / "model.safetensors", framework="pt", device="cpu") as written:
        if sum(math.prod(written.get_slice(k).get_shape()) for k in written.keys()) != count:
            raise ValueError("Physical count mismatch")
        for i in range(len(after)):
            for s in range(2):
                shape = written.get_slice(prefix(i,s)+"_proj.weight").get_shape()
                if (shape[0]-1) % alignment or shape[0] != len(after[i][s]["keep"]) + after[i][s]["rank"]:
                    raise ValueError(f"Unaligned physical shape at ({i},{s})")
    save(TARGET / "mapping.json", {"mode": TARGET.name, "parameters": count, "original_parameters": frozen["original_parameters"],
                                  "model_sha256": content, "plan_sha256": sha256(PLAN), "base": str(CONTROL),
                                  "base_model_sha256": hold["candidate_weights_sha256"][CONTROL.name],
                                  "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
                                  "seconds": time.monotonic()-started, "denominator_audit": audit})
    save(REPORT / "export.json", read(TARGET / "mapping.json"))
    print("physical export", count, content, flush=True)


def lock_quality():
    hold = read(PRIOR)
    model = read(TARGET / "mapping.json")
    verify(PLAN, model["plan_sha256"])
    verify(TARGET / "model.safetensors", model["model_sha256"])
    verified = {}
    documents = PRIOR.parent / "per_document.csv"
    checksum_list = PRIOR.parent.parent / "SHA256SUMS"
    original_digest = {name: digest for digest, name in (line.split() for line in checksum_list.read_text().splitlines())}
    verify(documents, original_digest[str(documents)])
    with documents.open() as file:
        archive = {(r["task"], r["id"]): (int(r["tokens"]), float(r[CONTROL.name+"_nll"])) for r in csv.DictReader(file)}
    for cohort, entry in hold["cohorts"].items():
        for name in ("teacher", CONTROL.name):
            folder = ARCHIVE / cohort / name
            expected = hold["baseline_records"].get(f"{cohort}/{name}")
            meta, rows = read_run(folder)
            if expected is None:
                task = entry["task"]
                raw = rows[task]
                if len(raw) != entry["documents"] or any(
                    archive[(task,r["id"])] != (r["tokens"],r["nll"]) for r in raw
                ):
                    raise ValueError("The original accepted student's scores differ from the archived per-document CSV")
                expected = {rel: sha256(folder / rel) for rel in ("collected.json", f"{task}.jsonl")}
            for rel, digest in expected.items():
                verify(folder / rel, digest)
            hashes = hold["teacher_hashes"] if name == "teacher" else hold["modes"][name]
            if meta["config"] != hashes["config.json"] or meta["weights_manifest"] != hashes["source.json" if name == "teacher" else "mapping.json"]:
                raise ValueError("The archived paired reference is a different model")
            verified[str(folder)] = expected
    return seal(QUALITY, {"export_sha256": sha256(TARGET/"mapping.json"), "old_protocol_sha256": sha256(PRIOR),
                          "cohorts": hold["cohorts"], "baseline_receipts": verified,
                          "accepted_student_per_document_archive_sha256": sha256(documents),
                          "scoring_code": {name: hold["code_sha256"][name] for name in ("scripts/olmo2_plane_validation.py",
                          "src/drydistill/eval_score.py")}, "paired_95_upper_limit_percent": 2.0})


def evaluate(device):
    fixed = lock_quality()
    for path, digest in fixed["scoring_code"].items():
        verify(Path(path), digest)
    results = []
    for label, cohort in fixed["cohorts"].items():
        task, source = cohort["task"], Path(cohort["data"])
        folder = OUT / label
        verify(source / "manifest.json", cohort["manifest_sha256"])
        verify(source / f"{task}.jsonl", cohort["corpus_sha256"])
        for name in ("teacher", CONTROL.name):
            if not (folder / name).exists():
                shutil.copytree(ARCHIVE / label / name, folder / name)
            for rel, digest in fixed["baseline_receipts"][str(ARCHIVE / label / name)].items():
                verify(folder / name / rel, digest)
        score(SimpleNamespace(teacher=SOURCE, device=device, students=[CONTROL,TARGET], task=task, data=source, output=folder))
        current_meta, current = read_run(folder / TARGET.name)
        current = current[task]
        if current_meta["parameters"] != read(PLAN)["parameters"]:
            raise ValueError("The scorer loaded the wrong parameter count")
        for name in ("teacher", CONTROL.name):
            prior_meta, prior = read_run(folder / name)
            prior = prior[task]
            if any(current_meta[k] != prior_meta[k] for k in ("protocol", "data", "tokenizer_sha256")):
                raise ValueError("The source score uses a different protocol")
            if [(r["id"], r["tokens"]) for r in prior] != [(r["id"], r["tokens"]) for r in current]:
                raise ValueError("Mismatched document positions")
            ppl, change, lo, hi = relative(current, prior)
            item = {"cohort": label, "reference": name, "ppl": ppl, "change_percent": change, "paired_95_percent": [lo,hi],
                    "documents": len(current), "tokens": sum(r["tokens"] for r in current),
                    "candidate_result_sha256": sha256(folder / TARGET.name / f"{task}.jsonl")}
            results.append(item)
            print(item, flush=True)
        save(REPORT / "quality.json", {"quality_protocol_sha256": sha256(QUALITY), "paired": results,
                                      "passes_old_teacher_gate": len(results)==4 and all(
                                          r["paired_95_percent"][1] <= fixed["paired_95_upper_limit_percent"]
                                          for r in results if r["reference"]=="teacher")})
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("plan", "export", "quality"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.step == "quality":
        evaluate(args.device)
    else:
        frozen = plan()
        print("fixed mask", frozen["parameters"], frozen["reduction_percent"], sha256(PLAN), flush=True)
        if args.step == "export":
            export(torch.device(args.device), frozen)

"""Refit fixed Other residual ranks under real readout geometry and identity."""

import argparse
from hashlib import sha256
import json
from math import log
import os
from pathlib import Path
import shutil
from time import monotonic
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from scripts import eval_qwen05_ascii_partition_calibration as ascii_cal
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

rate, scriptwise, parent, old, base = ascii_cal.rate, ascii_cal.scriptwise, ascii_cal.parent, ascii_cal.old, ascii_cal.base
V, D, EXACT = rate.V, rate.D, rate.EXACT
ROOT = ascii_cal.ROOT.parent / "readout_metric_residual"
WORK = ascii_cal.WORK.parent / "readout_metric_residual"
LOCK = ROOT / "protocol.json"
CANDIDATE = "covariance_other"
CONTROL = "identity_other"
ROLES = ("teacher", "native49k", "cross49k", "incumbent", CONTROL, CANDIDATE)
CORPORA = {"c4": (old.CORPORA["c4"], 64), "wiki_validation": (Path("data/eval/wiki_validation.jsonl"), 48),
           "zh": (Path("data/opus100_vocab_eval/zh.jsonl"), 48), "ar": (Path("data/opus100_vocab_eval/ar.jsonl"), 48)}


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, h in p["sources"].items():
            path = Path(f)
            if sha(path) != h and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, h)
        return p
    incumbent_proof = ascii_cal.ROOT / "construction.json"
    receipt = base.read(incumbent_proof)
    verify(ascii_cal.LOCK, receipt["protocol_sha256"])
    origin = base.read(ascii_cal.LOCK)
    old_protocols = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    previous = [x for f in old_protocols for x in old.prior_rows(base.read(f))]
    used_ids = {x["id"] for x in previous}
    seen_start = {ascii_cal.selection_identity(x["text"]) for x in previous}
    seen_lines = {ascii_cal.selection_identity(y) for x in previous for y in x["text"].splitlines() if len(y) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    for language, (path, count) in CORPORA.items():
        docs[language] = []
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        def sample_order(row):
            return sha256(f"qwen05-fixed-metric-v1/{language}/{row['id']}".encode()).digest()
        for row in sorted(rows, key=sample_order):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            k = ascii_cal.selection_identity(text)
            if (row["id"] in used_ids or k in seen_start or len(text.encode()) < 128
                    or text != unicodedata.normalize("NFC", text) or any(x in text for x in special)):
                continue
            if language == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if language == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            if language in ("zh", "ar") and any(ascii_cal.selection_identity(t) in seen_lines for t in text.splitlines() if len(t) >= 48):
                continue
            used_ids.add(row["id"])
            seen_start.add(k)
            docs[language].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[language]) == count:
                break
        if len(docs[language]) != count:
            raise ValueError(f"Insufficient newly eligible {language} documents, found {len(docs[language])}")
    refs = (Path(__file__), Path(ascii_cal.__file__), Path(rate.__file__), Path(scriptwise.__file__), Path(old.__file__),
            Path(parent.__file__), incumbent_proof, *old_protocols, *(x[0] for x in CORPORA.values()))
    p = {"roles": list(ROLES), "docs": docs, "calibration": origin["calibration"],
         "models": {k: origin["models"][k] for k in ("teacher", "native49k", "cross49k")} | {"incumbent": receipt["models"][ascii_cal.CANDIDATE]},
         "sources": {str(f): sha(f) for f in refs}, "previous_exclusion_protocols": len(old_protocols),
         "mixed_identity_trace_fraction": .5, "real_student_construction_tokens": 2048,
         "real_student_construction_model_forwards": 4, "construction_teacher_forwards": 0, "construction_gradient_backwards": 0,
         "formula": "Keep physical row rank, parents/scales, whole body, exact rows, Han/Arabic basis/coefficients and all ASCII "
                    "bias/calibration parameters bitwise identical. Measure uncentered C=mean h h^T from the final-normalized native "
                    "incumbent states on exactly the previously frozen four 512-token WikiText training windows. Compare PSD metric "
                    "M=0.5I+0.5*D*C/tr(C) to M=I using an identical independently materialized greedy nested residual construction. "
                    "Within each fixed rank interval, collect teacher-minus-actual-parent residual covariance of rows supporting "
                    "this new interval, in Cholesky metric coordinates and projected off preceding directions. Use the leading new "
                    "orthogonal eigenvectors, transform back, store BF16 and refit coefficients against the actual rounded basis using "
                    "the analogous objective. No model outputs or text from assessment determine any metric, arm or rule.",
         "admission": "Candidate vs identity and old incumbent must improve both English domains for robust output-metric value. "
                      "Against native 49k, each English paired 95% upper endpoint <=0 closes that domain. Non-English paired upper "
                      "relative to incumbent <=+0.01 BPB bounds regression. Evaluate both new arms regardless of any static measurements."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Output-metric residual preregistration", sha(LOCK), {d: len(v) for d, v in docs.items()}, flush=True)
    return base.read(LOCK)


def raw_metric(plan, device):
    saved = WORK / "same_wikitext2048_hidden_moment.safetensors"
    info = ROOT / "training_moment_receipt.json"
    if saved.exists() and info.exists():
        expected = base.read(info)
        verify(saved, expected["stats_sha256"])
        verify(LOCK, expected["protocol_sha256"])
        return load_file(saved)["second_moment"].to(device)
    anchor = plan["models"]["incumbent"]
    verify(Path(anchor["path"]) / "ascii_partition.json", anchor["manifest_sha256"])
    model = ascii_cal.load_ascii(Path(anchor["path"]), device)
    scatter = torch.zeros((D, D), dtype=torch.float64, device=device)
    trace_by_item = {}
    for row in plan["calibration"]:
        ids = row["native_ids"]
        tensor = torch.tensor([[151643, *ids[:-1]]], device=device)
        hidden = model.model(tensor, use_cache=False).last_hidden_state[0].double()
        scatter.add_(hidden.T @ hidden)
        trace_by_item[row["id"]] = {"positions": len(ids), "mean_hidden_square_norm": float(hidden.square().sum(1).mean())}
    count = sum(x["positions"] for x in trace_by_item.values())
    if count != 2048 or not torch.isfinite(scatter).all():
        raise ValueError("Expected the original fixed 2,048 actual native final-norm calibration positions")
    cov = scatter / count
    vals = torch.linalg.eigvalsh(cov)
    trace = vals.sum()
    values = .5 + .5 * D * vals / trace
    receipt = {"protocol_sha256": sha(LOCK), "positions": count, "student_forward_calls": len(trace_by_item),
               "teacher_forward_calls": 0, "backwards": 0, "by_training_row": trace_by_item,
               "covariance_trace": float(trace), "cov_top8_trace_fraction": float(vals[-8:].sum() / trace),
               "cov_top64_trace_fraction": float(vals[-64:].sum() / trace),
               "trace_normalized_mixed_condition_number": float(values[-1] / values[0]),
               "mixed_metric_eigenvalue_minimum": float(values[0]), "mixed_metric_eigenvalue_maximum": float(values[-1])}
    WORK.mkdir(parents=True, exist_ok=True)
    save_file({"second_moment": cov.cpu()}, saved)
    base.seal(info, receipt | {"stats_sha256": sha(saved), "stats_path": str(saved)})
    del model
    print("Final readout moments measured on exact fixed inputs", sha(info), receipt["cov_top8_trace_fraction"], flush=True)
    return cov


def greedy_basis(transformed, widths):
    covariance = torch.zeros((D, D), device=transformed[0].device, dtype=torch.float64)
    scatters = []
    for section in reversed(transformed):
        covariance = covariance + section.T @ section
        scatters.append(covariance)
    axes = torch.empty((0, D), device=covariance.device, dtype=covariance.dtype)
    I = torch.eye(D, device=covariance.device, dtype=covariance.dtype)
    for width, G in zip(widths, reversed(scatters), strict=True):
        if len(axes):
            q = I - axes.T @ axes
            G = q @ G @ q
        _, eig = torch.linalg.eigh(G)
        added = eig[:, -(width - len(axes)):].T.flip(0).contiguous()
        axes = torch.cat((axes, added), dim=0)
    if not torch.allclose(axes @ axes.T, I[:len(axes), :len(axes)], atol=5e-8, rtol=0):
        raise ValueError("Nested metric coordinates are not an orthonormal greedy basis")
    return axes


def fit_method(metric, comparison, weights, reference, eligible_groups, widths):
    L = torch.linalg.cholesky(metric)
    transformed = [entry["residual"] @ L for entry in eligible_groups]
    axes = greedy_basis(transformed, widths)
    b = torch.linalg.solve_triangular(L.T, axes.T, upper=True).T.contiguous().bfloat16()
    total = np.zeros(6, dtype=np.float64)
    all_coefficients = []
    group_audit = {}
    for i, (w, item, target) in enumerate(zip(widths, eligible_groups, transformed, strict=True)):
        rounded = b[:w].double() @ L
        projection = torch.linalg.solve(rounded @ rounded.T, rounded).T.contiguous()
        c = (target @ projection).bfloat16()
        all_coefficients.append(c.cpu())
        reconstructed = torch.addcmul(F.linear(c, b[:w].T), item["parent"], item["scale"][:, None])
        before = torch.addcmul(F.linear(item["old_coef"], reference[:w].T), item["parent"], item["scale"][:, None])
        den = item["w"].double()
        raw_error = den - reconstructed.double()
        ref_error = den - before.double()
        objective = torch.stack((den.square().sum(), raw_error.square().sum(), ref_error.square().sum(),
                                 (den @ comparison).square().sum(), (raw_error @ comparison).square().sum(),
                                 (ref_error @ comparison).square().sum())).cpu().numpy()
        total += objective
        group_audit[str(i)] = {"rank": w, "rows": len(c), "new_euclidean_squared_error_fraction": float(objective[1] / objective[0]),
                               "old_euclidean_squared_error_fraction": float(objective[2] / objective[0]),
                               "new_real_metric_squared_error_fraction": float(objective[4] / objective[3]),
                               "old_real_metric_squared_error_fraction": float(objective[5] / objective[3])}
    material = dict(weights)
    material["basis0"] = torch.cat((b.cpu(), weights["basis0"][len(b):]), dim=0)
    for i, c in enumerate(all_coefficients):
        material[f"coeff{i}"] = c
    return material, {"old_euclidean_squared_error_fraction": float(total[2] / total[0]),
                      "new_euclidean_squared_error_fraction": float(total[1] / total[0]),
                      "old_real_metric_squared_error_fraction": float(total[5] / total[3]),
                      "new_real_metric_squared_error_fraction": float(total[4] / total[3]), "declared_rank_groups": group_audit}


def build(plan, device):
    proof = ROOT / "construction.json"
    if proof.exists():
        p = base.read(proof)
        verify(LOCK, p["protocol_sha256"])
        for arm in p["models"].values():
            verify(Path(arm["path"]) / "ascii_partition.json", arm["manifest_sha256"])
            for file, digest in arm["files"].items():
                verify(Path(arm["path"]) / file, digest)
        return p
    raw = raw_metric(plan, device)
    I = torch.eye(D, dtype=torch.float64, device=device)
    metric = .5 * I + .5 * D * raw / raw.trace()
    M = torch.linalg.cholesky(metric)
    prior = plan["models"]["incumbent"]
    checkpoint = Path(prior["path"])
    verify(checkpoint / "ascii_partition.json", prior["manifest_sha256"])
    for f, h in prior["files"].items():
        verify(checkpoint / f, h)
    weights = load_file(checkpoint / "vocabulary.safetensors")
    exact, parents, _ = parent.demux(checkpoint)
    rank_codes = rate.code_bins(checkpoint)
    positions = [np.flatnonzero(rank_codes == code) for code in range(rate.CODE_COUNT)]
    sizes = [len(p) for p in positions]
    starts = np.cumsum([0, *sizes]).tolist()
    teacher_record = plan["models"]["teacher"]
    t = Path(teacher_record["path"]) / "model.safetensors"
    verify(t, teacher_record["model_sha256"])
    teacher = load_file(t)
    embedding = teacher.pop(base.EMBED)
    if not torch.equal(embedding[exact].view(torch.int16), weights["weight"].view(torch.int16)):
        raise ValueError("Actual exact parent bank differs from the teacher")
    body = load_file(checkpoint / "model.safetensors")
    if set(body) != set(teacher) or any(not torch.equal(x.view(torch.int16), body[k].view(torch.int16)) for k, x in teacher.items()):
        raise ValueError("Physical teacher body changed before rebuilding its allowed residual widths")
    previous_b = weights["basis0"].to(device)
    scales = weights["scales"].to(device)
    E = weights["weight"].to(device)
    tail = embedding[~exact]
    other = []
    widths = []
    for code in range(5):
        first, last = starts[code:code+2]
        ids = positions[code]
        scale = scales[first:last]
        parent_rows = E[torch.from_numpy(parents[ids]).to(device)]
        w = tail[ids].to(device)
        r = w.double() - parent_rows.double() * scale.double()[:, None]
        coef = weights[f"coeff{code}"].to(device)
        other.append({"w": w, "parent": parent_rows, "scale": scale, "residual": r, "old_coef": coef})
        widths.append(coef.size(1))
    if widths != [63, 95, 117, 143, 175]:
        raise ValueError(f"Incumbent physical Other ranks are unexpectedly {widths}")
    result = {}
    for arm, metric_choice in ((CONTROL, I), (CANDIDATE, metric)):
        torch.cuda.reset_peak_memory_stats(device)
        mem = torch.cuda.memory_allocated(device)
        start = monotonic()
        factors, metrics = fit_method(metric_choice, M, weights, previous_b, other, widths)
        fit_peak = torch.cuda.max_memory_allocated(device) - mem
        target = WORK / arm
        target.mkdir(parents=True, exist_ok=True)
        for f in (*old.ASSETS, "logical_index.bin", "rate_codes.bin", "removed_padding_bias_ids.bin", "ascii_calibration.safetensors"):
            shutil.copyfile(checkpoint / f, target / f)
            verify(target / f, prior["files"][f])
        if not (target / "model.safetensors").exists():
            os.link(checkpoint / "model.safetensors", target / "model.safetensors")
        verify(target / "model.safetensors", prior["files"]["model.safetensors"])
        save_file(factors, target / "vocabulary.safetensors")
        actual = load_file(target / "vocabulary.safetensors")
        allowed = {"basis0", *(f"coeff{k}" for k in range(5))}
        frozen = [k for k in weights if k not in allowed]
        if (any(actual[k].shape != v.shape or actual[k].dtype != torch.bfloat16 for k, v in weights.items())
                or any(not torch.equal(actual[k].view(torch.int16), weights[k].view(torch.int16)) for k in frozen)
                or not torch.equal(actual["basis0"][175:].view(torch.int16), weights["basis0"][175:].view(torch.int16))):
            raise ValueError("Reconstruction changed a frozen physical tensor or residual width")
        bias = load_file(target / "ascii_calibration.safetensors")
        parameters = sum(x.numel() for x in (*body.values(), *actual.values(), *bias.values()))
        named = ("model.safetensors", "vocabulary.safetensors", "ascii_calibration.safetensors", "logical_index.bin", "rate_codes.bin",
                 "removed_padding_bias_ids.bin")
        physical = sum((target / n).stat().st_size for n in named)
        if parameters != prior["parameters"] or physical > prior["bytes"]:
            raise ValueError("New geometry changed the exact parameter or byte budget")
        files = {k: sha(target / k) for k in (*old.ASSETS, *named)}
        metadata = {"parameters": parameters, "bytes": physical, "files": files,
                    "ascii_group_sha256": prior["ascii_group_sha256"], "physical_group_sizes": sizes}
        base.seal(target / "ascii_partition.json", metadata)
        result[arm] = metadata | {"path": str(target), "manifest_sha256": sha(target / "ascii_partition.json"),
                                  "fit_weight_geometry": metrics, "fixed_BF16_tensors": frozen,
                                  "changed_BF16_tensors": [k for k in weights if k in allowed],
                                  "fit_extra_peak_cuda_allocated_bytes": fit_peak, "observed_export_seconds": monotonic() - start}
        print("Real tighter output basis export", arm, physical, metrics["new_euclidean_squared_error_fraction"],
              metrics["new_real_metric_squared_error_fraction"], flush=True)
    obj = {"protocol_sha256": sha(LOCK), "models": result, "calibration_receipt_sha256": sha(ROOT / "training_moment_receipt.json"),
           "fixed_other_physical_widths": widths, "fixed_Arabic_and_Han_matrix_coefficients": True,
           "fixed_ASCII_calibration_file_sha256": prior["files"]["ascii_calibration.safetensors"]}
    base.seal(proof, obj)
    print("Final paired same-width output-metric physical weights", sha(proof), flush=True)
    return obj


def compare(plan, results, runtime):
    rng = np.random.default_rng(20261224)
    output = {}
    for domain, docs in plan["docs"].items():
        ids = [r["id"] for r in docs]
        size = np.array([r["bytes"] for r in docs])
        rows = {name: r[domain] for name, r in results.items()}
        if any(ids != [r["id"] for r in v] or size.tolist() != [r["bytes"] for r in v] for v in rows.values()):
            raise ValueError("Locked raw same-document row pairing changed")
        loss = {k: np.array([r["nll"] for r in v]) for k, v in rows.items()}
        draw = rng.integers(0, len(docs), (10000, len(docs)))
        b = log(2) * size[draw].sum(1)
        pair = {}
        for name in (CONTROL, CANDIDATE):
            pair[name] = {}
            for other in ROLES:
                if name == other:
                    continue
                diff = loss[name] - loss[other]
                pair[name][other] = {"delta_bpb": float(diff.sum() / (log(2) * size.sum())),
                                     "ci95_bpb": np.quantile(diff[draw].sum(1) / b, [.025, .975]).tolist()}
        row_group = {}
        for key in scriptwise.TARGET_GROUPS:
            detail = {k: [r["same_id_target_groups"][key] for r in rows[k]] for k in ("teacher", "incumbent", CONTROL, CANDIDATE)}
            count = [r["count"] for r in detail["teacher"]]
            if any([r["count"] for r in v] != count for v in detail.values()):
                raise ValueError("Disagreement on native same-token subgroup")
            row_group[key] = {"targets": sum(count), "nll_by_model": {k: sum(r["nll"] for r in v) for k, v in detail.items()}}
        output[domain] = {"n_docs": len(docs), "bytes": int(size.sum()), "paired": pair, "same_logical_id_attribution": row_group,
                          "bpb": {name: float(v.sum() / (log(2) * size.sum())) for name, v in loss.items()}}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "per_document_sha256": sha(ROOT / "per_document.json"), "domains": output, "runtime": runtime,
              "total_assessment_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Scored actual output-aware same-width residual", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        built = build(p, device)
        rows = rate.encodings(p)
        source = Path(p["models"]["incumbent"]["path"])
        exact, _, _ = parent.demux(source)
        decode = rate.code_bins(source)
        label = np.zeros(V, dtype=np.uint8)
        label[~exact] = decode // len(rate.RANKS) + 1
        result, timing = {}, {}
        for arm in ROLES:
            m = built["models"][arm] if arm in (CONTROL, CANDIDATE) else p["models"][arm]
            path = Path(m["path"])
            torch.cuda.empty_cache()
            if arm in ("incumbent", CONTROL, CANDIDATE):
                verify(path / "ascii_partition.json", m["manifest_sha256"])
                model = ascii_cal.load_ascii(path, device)
            else:
                verify(path / "model.safetensors", m["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            base_mem = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t = monotonic()
            index = arm if arm in ("native49k", "cross49k") else "teacher"
            result[arm] = scriptwise.score(model, index, rows, m.get("boundary_id", 151643), label, device)
            torch.cuda.synchronize(device)
            timing[arm] = {"observed_elapsed_seconds": monotonic() - t, "cuda_resident": base_mem,
                           "cuda_peak_increment": torch.cuda.max_memory_allocated(device) - base_mem,
                           "physical_runtime_parameter_count": sum(x.numel() for x in model.parameters())}
            del model
            print("Finished same-text output geometry arm", arm, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "roles": result})
    compare(p, result, timing)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(6)
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu)

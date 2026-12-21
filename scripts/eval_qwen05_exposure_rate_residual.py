"""Allocate fixed vocabulary residual storage by live same-state readout exposure."""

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

from scripts import eval_qwen05_readout_metric_residual as current
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ascii_cal, rate, scriptwise, parent, old, base = current.ascii_cal, current.rate, current.scriptwise, current.parent, current.old, current.base
V, D, EXACT = rate.V, rate.D, rate.EXACT
RANKS = (47, 79, 111, 143, 207)
ROOT = current.ROOT.parent / "exposure_rate_residual"
WORK = current.WORK.parent / "exposure_rate_residual"
LOCK = ROOT / "protocol.json"
CANDIDATE = "function_rate"
CONTROL = "static_rate"
ROLES = ("teacher", "native49k", "cross49k", "incumbent", CONTROL, CANDIDATE)
CORPORA = {"c4": (old.CORPORA["c4"], 64), "wiki_en": (Path("data/wiki40b_body_exchange_native_utf8/en.jsonl"), 48),
           "zh": (Path("data/opus100_envelope_validation/zh.jsonl"), 48),
           "ar": (Path("data/opus100_envelope_validation/ar.jsonl"), 48)}


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, h in p["sources"].items():
            actual = Path(f)
            if sha(actual) != h and actual.name == "protocol.json" and actual.with_name("nondeterministic_protocol.json").exists():
                actual = actual.with_name("nondeterministic_protocol.json")
            verify(actual, h)
        return p
    incumbent = current.ROOT / "construction.json"
    previous = base.read(incumbent)
    verify(current.LOCK, previous["protocol_sha256"])
    original = base.read(current.LOCK)
    prior = sorted(p for p in base.ROOT.rglob("protocol.json") if ROOT not in p.parents)
    records = [r for p in prior for r in old.prior_rows(base.read(p))]
    used = {r["id"] for r in records}
    heads = {ascii_cal.selection_identity(r["text"]) for r in records}
    lines = {ascii_cal.selection_identity(x) for r in records for x in r["text"].splitlines() if len(x) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    for domain, (path, target) in CORPORA.items():
        docs[domain] = []
        raw = [json.loads(l) for l in path.read_text().splitlines()]
        def selection(r):
            return sha256(f"qwen05-live-rate-v1/{domain}/{r['id']}".encode()).digest()
        for r in sorted(raw, key=selection):
            text = r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            key = ascii_cal.selection_identity(text)
            if (r["id"] in used or key in heads or len(text.encode()) < 128
                    or text != unicodedata.normalize("NFC", text) or any(x in text for x in special)):
                continue
            if domain == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            if domain in ("zh", "ar") and any(ascii_cal.selection_identity(q) in lines for q in text.splitlines() if len(q) >= 48):
                continue
            used.add(r["id"])
            heads.add(key)
            docs[domain].append({"id": r["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[domain]) == target:
                break
        if len(docs[domain]) != target:
            raise ValueError(f"Only {len(docs[domain])} independently eligible frozen {domain} items")
    sources = (Path(__file__), Path(current.__file__), Path(ascii_cal.__file__), Path(rate.__file__), Path(scriptwise.__file__),
               Path(parent.__file__), Path(old.__file__), Path(base.__file__), incumbent, *prior, *(s[0] for s in CORPORA.values()))
    p = {"roles": list(ROLES), "docs": docs, "fit_documents": original["calibration"], "earlier_protocols_checked": len(prior),
         "models": {k: original["models"][k] for k in ("teacher", "native49k", "cross49k")} | {"incumbent": previous["models"][current.CANDIDATE]},
         "sources": {str(f): sha(f) for f in sources}, "ranks_in_both_arms": list(RANKS), "native49k_storage_cap": 803908888,
         "fit_positions": 2048, "body_teacher_forward_calls": 0, "student_body_forward_calls": 4, "model_gradient_backwards": 0,
         "preservation": "Keep exact 151936-ID tokenizer, body, all exact rows and parent identities, per-logical parent scales and "
                         "old BF16 moment biases, ASCII six parameters, Han and Arabic basis and coefficients unchanged. "
                         "Only Other row widths and their residual basis/coefficients can change. Expand the validated "
                         "175-dimension Other basis using the highest orthogonal residual directions under its already-frozen "
                         "real-output mixed covariance metric, and reuse that basis in both matched arms.",
         "fit": "On the same 2048 previous native WikiText training positions, score the unchanged incumbent p and project "
                "the frozen teacher's full original output rows on exactly the same physical student hidden vectors to get q. "
                "No teacher body forwards. Row-temporal exposure is their average with clipping and shrinkage. In the control, "
                "BPE ID supplies the static priority and h covariance weights logit error equally across contexts. In the functional "
                "arm, priorities are clip(sqrt(V mean exposure), .6, 4); combine half raw squared row error with half trace-normalized "
                "output squared error, averaging unconditioned and row-exposure-weighted context loss equally. Row exposure "
                "weights are clipped at 32, divided by their true mean, with 1e-6 denominator floor. Both arms buy the same exact "
                "available coefficient count via independent shadow price and deterministic 32-coefficient budget fill.",
         "decision": "Claim robust English advantage over the allocation control only if paired 95% upper <0 in BOTH English "
                     "domains; old incumbent and same-native-budget 49k both re-evaluated. Guard of +.01 BPB paired upper relative "
                     "to incumbent for Chinese and Arabic. Both arms always score the same frozen fresh docs."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Readout-exposure rate protocol locked", sha(LOCK), {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def live_exposure(plan, teacher, other_ids, device):
    anchor = plan["models"]["incumbent"]
    verify(Path(anchor["path"]) / "ascii_partition.json", anchor["manifest_sha256"])
    model = ascii_cal.load_ascii(Path(anchor["path"]), device)
    all_h, all_support = [], []
    other = torch.from_numpy(other_ids).to(device)
    measure_start = monotonic()
    chunk_count = 0
    for row in plan["fit_documents"]:
        ids = row["native_ids"]
        x = torch.tensor([[151643, *ids[:-1]]], device=device)
        features = model.model(x, use_cache=False).last_hidden_state[0]
        all_h.append(features)
        for h in features.split(32):
            real = model.lm_head(h).float()
            dense = F.linear(h, teacher).float()
            p = (real.index_select(-1, other) - torch.logsumexp(real, -1, keepdim=True)).exp()
            q = (dense.index_select(-1, other) - torch.logsumexp(dense, -1, keepdim=True)).exp()
            all_support.append(((p + q) * .5).to(torch.bfloat16))
            chunk_count += 1
    H = torch.cat(all_h).contiguous()
    support = torch.cat(all_support, dim=0).contiguous()
    if H.shape != (2048, D) or support.shape != (2048, len(other_ids)):
        raise ValueError("Expected exactly the same fixed 2,048 true native final-norm positions")
    mean = support.float().mean(0)
    record = {"protocol_sha256": sha(LOCK), "unique_real_fit_positions": H.shape[0], "incumbent_body_forwards": len(all_h),
              "full_teacher_body_forwards": 0, "teacher_dense_readout_projection_chunks": chunk_count,
              "student_full_readout_chunks": chunk_count, "dense_original_rows": V,
              "predicted_average_teacher_student_other_probability_mass": float(mean.sum()),
              "mean_row_exposure_quantiles": torch.quantile(mean, torch.tensor([0., .1, .5, .9, 1.], device=device)).tolist(),
              "observed_fit_seconds": monotonic() - measure_start}
    WORK.mkdir(parents=True, exist_ok=True)
    save_file({"final_hidden": H.cpu(), "mean_native_other_support": mean.cpu()}, WORK / "training_evidence.safetensors")
    record["final_hidden_and_mean_exposure_sha256"] = sha(WORK / "training_evidence.safetensors")
    base.seal(ROOT / "training_evidence.json", record)
    del model
    return H, support, mean


def extended_basis(incumbent, errors, metric):
    L = torch.linalg.cholesky(metric)
    present = incumbent[:175].double() @ L
    Q, _ = torch.linalg.qr(present.T)
    projection = torch.eye(D, device=Q.device, dtype=Q.dtype) - Q @ Q.T
    cov = torch.zeros((D, D), device=Q.device, dtype=Q.dtype)
    for e in errors.split(4096):
        y = e.double() @ L @ projection
        cov.add_(y.T @ y)
    _, basis = torch.linalg.eigh(cov)
    added = basis[:, -(RANKS[-1] - 175):].T.flip(0).contiguous()
    mapped = torch.linalg.solve_triangular(L.T, added.T, upper=True).T.bfloat16()
    return torch.cat((incumbent[:175], mapped), dim=0).contiguous()


def solve_coefficients(b, L, error):
    rounded = b.double() @ L
    inverse = torch.linalg.solve(rounded @ rounded.T, rounded).T.contiguous()
    return ((error.double() @ L) @ inverse).bfloat16()


def measure_distortions(H, support, mean, basis, L, residual, w, parent_rows, scales, ids):
    geometry_trace = H.double().square().sum() / len(H)
    n = len(ids)
    static_priority = np.minimum(np.sqrt(151665 / (ids + 1)), 3.)
    static_priority[ids >= 151665] = .25
    mass_priority = (V * mean).sqrt().clamp(.6, 4.).cpu().numpy()
    mass_priority[ids >= 151665] = .25
    fixed = torch.empty((n, len(RANKS)), dtype=torch.float64, device="cpu")
    live = torch.empty_like(fixed)
    for i, rank in enumerate(RANKS):
        for start in range(0, n, 4096):
            end = min(n, start + 4096)
            c = solve_coefficients(basis[:rank], L, residual[start:end])
            approximate = torch.addcmul(F.linear(c, basis[:rank].T), parent_rows[start:end], scales[start:end, None])
            error = (w[start:end].float() - approximate.float())
            euclidean = error.square().sum(-1).double()
            projected_error = (H.double() @ error.double().T).square()
            mean_error = projected_error.mean(0)
            exposure = (support[:, start:end].float() / (mean[start:end] + 1e-6)).clamp_max(32).double()
            conditional = (projected_error * exposure).mean(0) / exposure.mean(0).clamp_min(1e-8)
            fixed[start:end, i] = (.5 * euclidean + .5 * D / geometry_trace * mean_error).cpu()
            live[start:end, i] = (.5 * euclidean + .5 * D / geometry_trace * (.5 * mean_error + .5 * conditional)).cpu()
    return fixed.numpy() * static_priority[:, None], live.numpy() * mass_priority[:, None], static_priority, mass_priority


def allocate(values, budget):
    ranks = np.array(RANKS)
    advantage = values - values[:, :1]

    def select(rate):
        k = np.argmin(advantage + rate * ranks, axis=1)
        return k, int(ranks[k].sum())

    low, high = 0., 1.
    while select(high)[1] > budget:
        high *= 2
    for _ in range(50):
        middle = (high + low) / 2
        if select(middle)[1] > budget:
            low = middle
        else:
            high = middle
    indices, total = select(high)
    goal = total
    while total < budget:
        eligible = np.flatnonzero(indices < 3)
        if not len(eligible) or budget - total < 32:
            raise ValueError("Cannot fill common budget in exact rank increments")
        old_index = indices[eligible]
        swap = eligible[np.argmax(values[eligible, old_index] - values[eligible, old_index + 1])]
        indices[swap] += 1
        total += 32
    if total != budget:
        raise ValueError("The two physical arms must match the same exact tensor coefficient budget")
    return indices, high, total - goal


def export(plan, device):
    marker = ROOT / "construction.json"
    if marker.exists():
        result = base.read(marker)
        verify(LOCK, result["protocol_sha256"])
        for a in result["models"].values():
            verify(Path(a["path"]) / "ascii_partition.json", a["manifest_sha256"])
            for f, h in a["files"].items():
                verify(Path(a["path"]) / f, h)
        return result
    incumbent = plan["models"]["incumbent"]
    path = Path(incumbent["path"])
    verify(path / "ascii_partition.json", incumbent["manifest_sha256"])
    for name, digest in incumbent["files"].items():
        verify(path / name, digest)
    actual_vocab = load_file(path / "vocabulary.safetensors")
    actual_cal = load_file(path / "ascii_calibration.safetensors")
    exact, parents, _ = parent.demux(path)
    code = rate.code_bins(path)
    order = np.concatenate([np.flatnonzero(code == i) for i in range(rate.CODE_COUNT)])
    readout_order = np.argsort(order)
    eligible = code < 5
    other_ids = np.flatnonzero(~exact)[eligible]
    old_physical_other = np.flatnonzero(eligible)
    exact_bank = actual_vocab["weight"].to(device)
    previous_scales = actual_vocab["scales"][readout_order]
    scales = previous_scales[eligible].to(device)
    parent_rows = exact_bank[torch.from_numpy(parents[eligible]).to(device)]
    teacher_record = plan["models"]["teacher"]
    teacher_file = Path(teacher_record["path"]) / "model.safetensors"
    verify(teacher_file, teacher_record["model_sha256"])
    teacher = load_file(teacher_file)
    teacher_vocab = teacher.pop(base.EMBED)
    if not torch.equal(teacher_vocab[exact].view(torch.int16), actual_vocab["weight"].view(torch.int16)):
        raise ValueError("Frozen teacher exact parent rows differ from the incumbent")
    original = teacher_vocab[other_ids].to(device)
    errors = original.double() - parent_rows.double() * scales.double()[:, None]
    start = monotonic()
    H, support, mean = live_exposure(plan, teacher_vocab.to(device), other_ids, device)
    C = H.double().T @ H.double() / len(H)
    L = torch.linalg.cholesky(.5 * torch.eye(D, dtype=torch.float64, device=device) + .5 * D * C / C.trace())
    basis = extended_basis(actual_vocab["basis0"].to(device), errors, L @ L.T)
    static, functional, static_priority, live_priority = measure_distortions(H, support, mean, basis, L, errors, original, parent_rows, scales, other_ids)
    print("Exposure-distortion rank curves complete", len(other_ids), flush=True)
    archived_slots = np.frombuffer((path / "removed_padding_bias_ids.bin").read_bytes(), dtype="<u4").astype(np.int64)
    bias_size = actual_cal["compact_bias"].numel() + len(archived_slots)
    mask = np.ones(bias_size, dtype=bool)
    mask[archived_slots] = False
    inserted = torch.zeros(bias_size, dtype=torch.bfloat16)
    inserted[mask] = actual_cal["compact_bias"]
    logical_bias = torch.zeros(rate.TAIL, dtype=torch.bfloat16)
    logical_bias[order[:bias_size]] = inserted
    padded = order[archived_slots]
    original_other_count = sum(actual_vocab[f"coeff{i}"].numel() for i in range(5))
    width_tax = basis.numel() - actual_vocab["basis0"].numel()
    target = original_other_count - width_tax
    budget = len(other_ids) * RANKS[0] + 32 * ((target - len(other_ids) * RANKS[0]) // 32)
    original_nparams = incumbent["parameters"]
    body = load_file(path / "model.safetensors")
    if set(body) != set(teacher) or any(not torch.equal(body[k].view(torch.int16), x.view(torch.int16)) for k, x in teacher.items()):
        raise ValueError("Weight-only physical body changed")
    arms = {}
    for arm, objective in ((CONTROL, static), (CANDIDATE, functional)):
        part, price, fill = allocate(objective, budget)
        newcode = code.copy()
        newcode[eligible] = part
        full_order = np.concatenate([np.flatnonzero(newcode == i) for i in range(rate.CODE_COUNT)])
        new_inverse = np.argsort(full_order)
        widths = np.bincount(newcode, minlength=rate.CODE_COUNT).tolist()
        relocated_padding = np.sort(new_inverse[padded])
        flag = np.ones(bias_size, dtype=bool)
        flag[relocated_padding] = False
        compact = logical_bias[full_order[:bias_size]][flag]
        store = dict(actual_vocab)
        store["basis0"] = basis.cpu()
        store["scales"] = previous_scales[full_order]
        for i, r in enumerate(RANKS):
            use = part == i
            blocks = [solve_coefficients(basis[:r], L, e).cpu() for e in errors[use].split(4096)]
            store[f"coeff{i}"] = torch.cat(blocks) if blocks else torch.empty((0, r), dtype=torch.bfloat16)
        cfg = Path(WORK / arm)
        cfg.mkdir(parents=True, exist_ok=True)
        for f in (*old.ASSETS, "logical_index.bin"):
            shutil.copyfile(path / f, cfg / f)
            verify(cfg / f, incumbent["files"][f])
        if not (cfg / "model.safetensors").exists():
            os.link(path / "model.safetensors", cfg / "model.safetensors")
        save_file(store, cfg / "vocabulary.safetensors")
        save_file({"theta": actual_cal["theta"], "compact_bias": compact}, cfg / "ascii_calibration.safetensors")
        packed = newcode.reshape(-1, 2)
        (cfg / "rate_codes.bin").write_bytes((packed[:, 0] | packed[:, 1] << 4).tobytes())
        (cfg / "removed_padding_bias_ids.bin").write_bytes(relocated_padding.astype("<u4").tobytes())
        stored = load_file(cfg / "vocabulary.safetensors")
        ca = load_file(cfg / "ascii_calibration.safetensors")
        actual_params = sum(t.numel() for t in (*body.values(), *stored.values(), *ca.values()))
        preserve = [k for k in actual_vocab if k not in ("basis0", "scales", *(f"coeff{i}" for i in range(5)))]
        reconstructed_cal = torch.zeros(bias_size, dtype=torch.bfloat16)
        reconstructed_cal[flag] = ca["compact_bias"]
        physical_to_logical = torch.zeros(rate.TAIL, dtype=torch.bfloat16)
        physical_to_logical[full_order[:bias_size]] = reconstructed_cal
        changed_files = ("model.safetensors", "vocabulary.safetensors", "ascii_calibration.safetensors", "logical_index.bin",
                         "rate_codes.bin", "removed_padding_bias_ids.bin")
        actual_bytes = sum((cfg / n).stat().st_size for n in changed_files)
        if (actual_params != original_nparams - (target - budget) or actual_bytes > plan["native49k_storage_cap"]
                or any(not torch.equal(stored[k].view(torch.int16), actual_vocab[k].view(torch.int16)) for k in preserve)
                or not torch.equal(stored["scales"][new_inverse].view(torch.int16), previous_scales.view(torch.int16))
                or not torch.equal(physical_to_logical.view(torch.int16), logical_bias.view(torch.int16))
                or not torch.equal(ca["theta"].view(torch.int16), actual_cal["theta"].view(torch.int16))
                or not np.array_equal(rate.code_bins(cfg), newcode)):
            raise ValueError("One fixed full-ID architecture, common real budget or logically preserved state failed")
        files = {n: sha(cfg / n) for n in (*old.ASSETS, *changed_files)}
        manifest = {"path": str(cfg), "parameters": actual_params, "bytes": actual_bytes, "files": files,
                    "ascii_group_sha256": incumbent["ascii_group_sha256"], "physical_group_sizes": widths}
        base.seal(cfg / "ascii_partition.json", manifest)
        k = np.arange(len(part))
        meta = {"selected_allocation_bag": widths[:5], "calibration_only_static_risk": float(static[k, part].sum()),
                "calibration_only_exposure_risk": float(functional[k, part].sum()), "shadow_price": price,
                "extra_slots_after_discrete_shadow_price": fill,
                "mean_allocated_rank_by_static_priority_quartile": [], "mean_allocated_rank_by_live_priority_quartile": [],
                "allocation_mean_rank": float(np.array(RANKS)[part].mean()), "fit_coefficient_count": budget,
                "preserved_physical_factors_names": preserve}
        for name, w in (("static", static_priority), ("live", live_priority)):
            key = f"mean_allocated_rank_by_{name}_priority_quartile"
            for idx in np.array_split(np.argsort(w), 4):
                meta[key].append(float(np.array(RANKS)[part[idx]].mean()))
        arms[arm] = manifest | {"manifest_sha256": sha(cfg / "ascii_partition.json"), "fit": meta}
        print("Physical same-byte functional rank candidate", arm, actual_params, actual_bytes, meta["selected_allocation_bag"], flush=True)
    if len({m["parameters"] for m in arms.values()}) != 1 or len({m["bytes"] for m in arms.values()}) != 1:
        raise ValueError("Physical live and static matched controls must have identical counts and bytes")
    coverage = {"protocol_sha256": sha(LOCK), "models": arms, "training_evidence_sha256": sha(ROOT / "training_evidence.json"),
                "elapsed_seconds": monotonic() - start, "other_tail_rows": len(other_ids),
                "common_width_increase_basis_parameters": width_tax, "unused_coefficients_relative_to_incumbent": target - budget,
                "original_other_native_counts": len(old_physical_other), "old_ASCII_values_and_moment_bias_per_logical_id_bitwise_preserved": True}
    base.seal(marker, coverage)
    print("Shared budget exposure allocation frozen", sha(marker), flush=True)
    return coverage


def summarize(plan, data, timing):
    output = {}
    rng = np.random.default_rng(20261225)
    for domain, docs in plan["docs"].items():
        ids = [d["id"] for d in docs]
        b = np.array([d["bytes"] for d in docs])
        rows = {name: v[domain] for name, v in data.items()}
        if any(ids != [r["id"] for r in v] or b.tolist() != [r["bytes"] for r in v] for v in rows.values()):
            raise ValueError("Native physical confidence arms differ in actual raw bytes or item ordering")
        loss = {k: np.array([r["nll"] for r in v]) for k, v in rows.items()}
        draw = rng.integers(0, len(docs), size=(10000, len(docs)))
        unit = log(2) * b[draw].sum(1)
        compared = {}
        for arm in (CONTROL, CANDIDATE):
            compared[arm] = {}
            for k in ROLES:
                if k != arm:
                    v = loss[arm] - loss[k]
                    compared[arm][k] = {"point_delta_bpb": float(v.sum() / (log(2) * b.sum())),
                                        "paired_ci95_bpb": np.quantile(v[draw].sum(1) / unit, [.025, .975]).tolist()}
        attribution = {}
        for g in scriptwise.TARGET_GROUPS:
            q = {k: [r["same_id_target_groups"][g] for r in rows[k]] for k in ("teacher", "incumbent", CONTROL, CANDIDATE)}
            N = [x["count"] for x in q["teacher"]]
            if any(N != [r["count"] for r in x] for x in q.values()):
                raise ValueError("Native subgroup comparison changed logical token IDs")
            attribution[g] = {"targets": sum(N), "model_total_nlls": {k: sum(x["nll"] for x in v) for k, v in q.items()}}
        output[domain] = {"documents": len(docs), "byte_count": int(b.sum()), "comparisons": compared,
                          "bpb": {k: float(v.sum() / (log(2) * b.sum())) for k, v in loss.items()},
                          "native_group_attribution": attribution}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": output, "runtime": timing,
              "number_evaluation_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Matched functional rate native performance", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        built = export(plan, device)
        rows = rate.encodings(plan)
        location = Path(plan["models"]["incumbent"]["path"])
        exact, _, _ = parent.demux(location)
        group = np.zeros(V, dtype=np.uint8)
        group[~exact] = rate.code_bins(location) // 5 + 1
        scores, timing = {}, {}
        for role in ROLES:
            state = built["models"][role] if role in (CONTROL, CANDIDATE) else plan["models"][role]
            checkpoint = Path(state["path"])
            torch.cuda.empty_cache()
            if role in ("incumbent", CONTROL, CANDIDATE):
                verify(checkpoint / "ascii_partition.json", state["manifest_sha256"])
                model = ascii_cal.load_ascii(checkpoint, device)
            else:
                verify(checkpoint / "model.safetensors", state["model_sha256"])
                model = load_checkpoint(checkpoint, device)
            torch.cuda.synchronize(device)
            mem = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t = monotonic()
            view = role if role in ("native49k", "cross49k") else "teacher"
            scores[role] = scriptwise.score(model, view, rows, state.get("boundary_id", 151643), group, device)
            torch.cuda.synchronize(device)
            timing[role] = {"observed_wall_seconds": monotonic() - t, "cuda_resident_bytes": mem,
                            "cuda_extra_peak_bytes": torch.cuda.max_memory_allocated(device) - mem,
                            "physical_runtime_parameters": sum(t.numel() for t in model.parameters())}
            del model
            print("Finished actual readout-exposure scoring arm", role, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "all_native_scores": scores})
    summarize(plan, scores, timing)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "probe"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(6)
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(args.gpu)
    else:
        ascii_cal.ROOT = ROOT
        ascii_cal.CANDIDATE = CANDIDATE
        ascii_cal.probe(args.gpu)

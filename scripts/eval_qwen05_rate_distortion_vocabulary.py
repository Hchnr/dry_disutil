"""Allocate actual BF16 tail rank per vocabulary row without reading text."""

import argparse
from hashlib import sha256
import json
from math import log
import os
from pathlib import Path
import shutil
from time import monotonic
import unicodedata

from accelerate import init_empty_weights
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from scripts import eval_qwen05_scriptwise_parent_vocabulary as scriptwise
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

parent, old, base = scriptwise.parent, scriptwise.old, scriptwise.base
V, D, EXACT, TAIL = parent.V, parent.D, parent.EXACT, parent.TAIL
RANKS = (64, 96, 118, 144, 176)
AR = 10
CODE_COUNT = 11
ARABIC_RANK = 118
CANDIDATE = "rate_distortion"
ROOT = scriptwise.ROOT.parent / "rate_distortion_parent_vocabulary"
WORK = scriptwise.WORK.parent / "rate_distortion_parent_vocabulary"
LOCK = ROOT / "protocol.json"
ROLES = ("teacher", "native49k", "cross49k", "old_rank122", "parent_rank120", "scriptwise118", CANDIDATE)


def freeze():
    if LOCK.exists():
        locked = base.read(LOCK)
        for f, h in locked["sources"].items():
            verify(Path(f), h)
        return locked
    previous_file = scriptwise.ROOT / "construction.json"
    previous = base.read(previous_file)
    verify(scriptwise.LOCK, previous["protocol_sha256"])
    p = base.read(scriptwise.LOCK)
    prior = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    seen = [r for path in prior for r in old.prior_rows(base.read(path))]

    def norm_head(text):
        return old.han.audit.normalize(text.encode()[:128].decode(errors="ignore"))

    taken_ids = {x["id"] for x in seen}
    taken_norm = {norm_head(x["text"]) for x in seen}
    _, _, _, _, qa, sa = base.vocabularies()
    docs = {}
    for domain, corpus in old.CORPORA.items():
        docs[domain] = []
        entries = [json.loads(line) for line in corpus.read_text().splitlines()]
        def salt(r):
            return sha256(f"qwen05-rate-distortion-v1/{domain}/{r['id']}".encode()).digest()
        for r in sorted(entries, key=salt):
            text = r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            norm = norm_head(text)
            if r["id"] in taken_ids or norm in taken_norm or len(text.encode()) < 128:
                continue
            if text != unicodedata.normalize("NFC", text) or any(k in text for k in qa.keys() | sa.keys()):
                continue
            if domain == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            docs[domain].append({"id": r["id"], "text": text, "bytes": len(text.encode())})
            taken_ids.add(r["id"])
            taken_norm.add(norm)
            if len(docs[domain]) == 24:
                break
        if len(docs[domain]) != 24:
            raise ValueError(f"Expected one fixed and independent 24-document cohort in {domain}")
    src = (Path(__file__), Path(scriptwise.__file__), Path(parent.__file__), Path(old.__file__), Path(base.__file__),
           previous_file, *prior, *old.CORPORA.values())
    budget = previous["parameters"]
    locked = {"models": p["models"] | {"scriptwise118": previous}, "docs": docs, "roles": list(ROLES),
              "sources": {str(f): sha(f) for f in src}, "excluded_previous_protocols": len(prior),
              "parameter_cap": budget, "weight_and_binary_index_byte_cap": previous["native49k_tensor_storage_bytes"],
              "rank_choices": list(RANKS), "arabic_rank_fixed": ARABIC_RANK,
              "construction_tokens": 0, "construction_teacher_forwards": 0, "construction_backward_calls": 0,
              "rules": "Preserve all exact rows, parent IDs, BF16 scales and the Arabic old basis and row coefficients bitwise. "
                       "For each Han and Other tail group, reverse the existing rank-118 basis so strongest axes come first and "
                       "append 58 covariance directions from its orthogonal complement. At each allowed true rank evaluate the "
                       "actual BF16 input reconstruction, multiplying row error by sqrt(151665/(1+source_BPE_ID)) clipped to 3, "
                       "with a fixed coefficient 0.25 for inaccessible padding IDs >=151665. Buy ranks by one shadow price to "
                       "improve weighted errors at the frozen parameter cap. Only the source vocabulary and model weights inform "
                       "any ranking; all scored text is excluded from selection. Pack the 11 script/rank alternatives into 4-bit IDs."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, locked)
    print("Rate-distortion vocabulary prelock", sha(LOCK), budget, flush=True)
    return locked


def enlarged_basis(w, parents, scale, exact, before):
    old_basis = before.flip(0).contiguous()
    q, _ = torch.linalg.qr(old_basis.double().T)
    projector = torch.eye(D, dtype=torch.float64, device=w.device) - q @ q.T
    cov = torch.zeros((D, D), dtype=torch.float64, device=w.device)
    for x, idx, s in zip(w.split(4096), parents.split(4096), scale.split(4096), strict=True):
        residual = (x.double() - exact[idx].double() * s.double()[:, None]) @ projector
        cov.add_(residual.T @ residual)
    _, directions = torch.linalg.eigh(cov)
    add = RANKS[-1] - ARABIC_RANK
    extension = directions[:, -add:].T.flip(0).contiguous().bfloat16()
    return torch.cat((old_basis, extension), dim=0)


def tier_errors(w, parents, scales, exact, full_b, original_coef):
    result = []
    for rank in RANKS:
        basis = full_b[:rank]
        b = basis.double()
        project = torch.linalg.solve(b @ b.T, b).T.contiguous()
        score = []
        for x, idx, s, prior in zip(w.split(4096), parents.split(4096), scales.split(4096), original_coef.split(4096), strict=True):
            p = exact[idx]
            residual = x.double() - p.double() * s.double()[:, None]
            coefficients = prior.flip(1).contiguous() if rank == ARABIC_RANK else (residual @ project).bfloat16()
            approx = torch.addcmul(F.linear(coefficients, basis.T), p, s[:, None])
            score.append((x.float() - approx.float()).square().sum(-1, dtype=torch.float64).cpu())
        result.append(torch.cat(score))
    return torch.stack(result, dim=1).numpy()


def allocate(loss, ids, max_coefficients):
    ranks = np.array(RANKS)
    scale = np.minimum(np.sqrt(151665 / (ids + 1)), 3.0)
    scale[ids >= 151665] = .25
    costs = (loss - loss[:, :1]) * scale[:, None]

    def choose(rate):
        pick = (costs + rate * ranks[None]).argmin(axis=1)
        return pick, int(ranks[pick].sum())

    low, high = 0., 1.
    while choose(high)[1] > max_coefficients:
        high *= 2
    for _ in range(46):
        middle = (low + high) / 2
        if choose(middle)[1] > max_coefficients:
            low = middle
        else:
            high = middle
    pick, total = choose(high)
    if max_coefficients < total or max_coefficients - total > 112:
        raise ValueError("Rate allocation did not reach a feasible budget within one full rank jump")
    return pick, total, high, scale


def coefficients(w, parents, scale, exact, full_b, original, rank):
    if rank == ARABIC_RANK:
        return original.flip(1).contiguous().cpu()
    b = full_b[:rank].double()
    project = torch.linalg.solve(b @ b.T, b).T.contiguous()
    parts = []
    for x, idx, s in zip(w.split(4096), parents.split(4096), scale.split(4096), strict=True):
        r = x.double() - exact[idx].double() * s.double()[:, None]
        parts.append((r @ project).bfloat16().cpu())
    return torch.cat(parts) if parts else torch.empty((0, rank), dtype=torch.bfloat16)


def code_bins(path):
    packed = np.frombuffer((path / "rate_codes.bin").read_bytes(), dtype=np.uint8)
    out = np.column_stack((packed & 15, packed >> 4)).reshape(-1)
    if len(out) != TAIL or np.any(out >= CODE_COUNT):
        raise ValueError("Unexpected variable-rank code payload")
    return out


def export(plan, device):
    result_path = ROOT / "construction.json"
    if result_path.exists():
        saved = base.read(result_path)
        verify(LOCK, saved["protocol_sha256"])
        for f, h in saved["files"].items():
            verify(Path(saved["path"]) / f, h)
        return saved
    prior = plan["models"]["scriptwise118"]
    src = Path(prior["path"])
    for f, digest in prior["files"].items():
        verify(src / f, digest)
    verify(src / "scriptwise_vocabulary.json", prior["manifest_sha256"])
    exact, parent_ids, _ = parent.demux(src)
    scripts = scriptwise.decoded_scripts(src)
    sorted_ids = np.concatenate([np.flatnonzero(scripts == i) for i in range(3)])
    inverse = np.argsort(sorted_ids)
    prior_w = load_file(src / "vocabulary.safetensors")
    baseline_coeff = prior_w["coefficients"][inverse]
    baseline_scale = prior_w["scales"][inverse]
    teacher_info = plan["models"]["teacher"]
    source = Path(teacher_info["path"]) / "model.safetensors"
    verify(source, teacher_info["model_sha256"])
    teacher = load_file(source)
    table = teacher.pop(base.EMBED)
    if table.shape != (V, D) or not torch.equal(table[exact].view(torch.int16), prior_w["weight"].view(torch.int16)):
        raise ValueError("Fixed teacher exact rows changed")
    tail = table[~exact]
    logical_ids = np.flatnonzero(~exact)
    arabic = scripts == 2
    const_coeff = int(arabic.sum()) * ARABIC_RANK
    fixed_amount = sum(v.numel() for v in teacher.values()) + EXACT * D + TAIL + D * (2 * RANKS[-1] + ARABIC_RANK) + const_coeff
    budget = plan["parameter_cap"] - fixed_amount
    torch.cuda.reset_peak_memory_stats(device)
    idle = torch.cuda.memory_allocated(device)
    start = monotonic()
    E = prior_w["weight"].to(device)
    errors = np.zeros((TAIL, len(RANKS)), dtype=np.float64)
    new_bases = []
    for k in range(2):
        keep = scripts == k
        w, ids, scales = tail[keep].to(device), torch.from_numpy(parent_ids[keep]).to(device), baseline_scale[keep].to(device)
        basis = enlarged_basis(w, ids, scales, E, prior_w["basis"][k].to(device))
        errors[keep] = tier_errors(w, ids, scales, E, basis, baseline_coeff[keep].to(device))
        new_bases.append(basis.cpu())
        print("Weight-only variable rank distortion curve built", scriptwise.SCRIPTS[k], int(keep.sum()), flush=True)
    choice, priced, rate, priority = allocate(errors[~arabic], logical_ids[~arabic], budget)
    codes = np.full(TAIL, AR, dtype=np.uint8)
    codes[~arabic] = scripts[~arabic] * len(RANKS) + choice
    order = np.concatenate([np.flatnonzero(codes == i) for i in range(CODE_COUNT)])
    physical = {"weight": prior_w["weight"], "scales": baseline_scale[order], "basis0": new_bases[0],
                "basis1": new_bases[1], "basis2": prior_w["basis"][2], "coeff10": baseline_coeff[arabic]}
    for k in range(AR):
        keep = codes == k
        physical[f"coeff{k}"] = coefficients(tail[keep].to(device), torch.from_numpy(parent_ids[keep]).to(device),
                                                baseline_scale[keep].to(device), E, new_bases[k // 5].to(device),
                                                baseline_coeff[keep].to(device), RANKS[k % 5])
    established = load_file(src / "model.safetensors")
    if established.keys() != teacher.keys() or any(not torch.equal(v.view(torch.int16), established[k].view(torch.int16)) for k, v in teacher.items()):
        raise ValueError("The whole unchanged model body must remain bitwise identical")
    WORK.mkdir(parents=True, exist_ok=True)
    for f in (*old.ASSETS, "logical_index.bin"):
        shutil.copyfile(src / f, WORK / f)
    if not (WORK / "model.safetensors").exists():
        os.link(src / "model.safetensors", WORK / "model.safetensors")
    bits = codes.reshape(-1, 2)
    (WORK / "rate_codes.bin").write_bytes((bits[:, 0] | bits[:, 1] << 4).tobytes())
    save_file(physical, WORK / "vocabulary.safetensors")
    check = load_file(WORK / "vocabulary.safetensors")
    files = {f: sha(WORK / f) for f in (*old.ASSETS, "logical_index.bin", "rate_codes.bin", "model.safetensors", "vocabulary.safetensors")}
    actual = sum(t.numel() for t in check.values()) + sum(t.numel() for t in established.values())
    nbytes = sum((WORK / k).stat().st_size for k in ("logical_index.bin", "rate_codes.bin", "model.safetensors", "vocabulary.safetensors"))
    if (actual != fixed_amount + priced or actual > plan["parameter_cap"] or nbytes > plan["weight_and_binary_index_byte_cap"]
            or not np.array_equal(codes, code_bins(WORK)) or files["logical_index.bin"] != prior["files"]["logical_index.bin"]
            or any(not torch.equal(check[k].view(torch.int16), v.view(torch.int16)) for k, v in physical.items())
            or not torch.equal(check["scales"][np.argsort(order)].view(torch.int16), baseline_scale.view(torch.int16))
            or not torch.equal(check["coeff10"].view(torch.int16), prior_w["coefficients"][-int(arabic.sum()):].view(torch.int16))):
        raise ValueError("Persisted variable ranks, budget or frozen Arabic coefficients fail strict check")
    shapes = np.bincount(codes, minlength=CODE_COUNT).tolist()
    manifest = {"files": files, "sizes": shapes, "parameters": actual, "total_weight_and_index_bytes": nbytes}
    base.seal(WORK / "rate_vocabulary.json", manifest)
    priority = np.ones(TAIL, dtype=np.float64)
    priority[~arabic] = np.minimum(np.sqrt(151665 / (logical_ids[~arabic] + 1)), 3.0)
    priority[logical_ids >= 151665] = .25
    summary = {}
    for i in range(2):
        keep = scripts == i
        pool = errors[keep]
        picked = pool[np.arange(keep.sum()), codes[keep] % len(RANKS)]
        w = priority[keep]
        plain = float(tail[keep].float().square().sum(dtype=torch.float64))
        summary[scriptwise.SCRIPTS[i]] = {"rows": int(keep.sum()), "bins": shapes[i * 5:(i + 1) * 5],
            "mean_rank": float(np.average(RANKS, weights=shapes[i * 5:(i + 1) * 5])),
            "before_raw_error_fraction": float(pool[:, 2].sum() / plain), "after_raw_error_fraction": float(picked.sum() / plain),
            "relative_change_weighted_error": float((w @ picked) / (w @ pool[:, 2]) - 1)}
    rec = manifest | {"path": str(WORK), "protocol_sha256": sha(LOCK), "manifest_sha256": sha(WORK / "rate_vocabulary.json"),
          "fixed_arabic_rows": int(arabic.sum()), "arabic_basis_coeff_scales_parents_reconstruction_bitwise_preserved": True,
          "parent_rows_exact_and_main_body_preserved": True, "choice_shadow_price": rate, "subgroup_errors": summary,
          "measured_peak_extra_cuda_bytes": torch.cuda.max_memory_allocated(device) - idle, "observed_export_seconds": monotonic() - start}
    base.seal(result_path, rec)
    print("Rate-distortion vocabulary physical export", sha(result_path), actual, nbytes, summary, flush=True)
    return rec


class RateInput(parent.ParentInput):
    def __init__(self, tensors, logical, parents, counts):
        super().__init__(tensors, logical, parents)
        ends = np.cumsum([0, *counts]).tolist()
        self.bins = [(k, l, r) for k, (l, r) in enumerate(zip(ends[:-1], ends[1:], strict=True)) if r > l]

    def factors(self, code):
        coeff = getattr(self, f"coeff{code}")
        grp = code // len(RANKS)
        basis = getattr(self, f"basis{grp}")
        return coeff, basis[:, :]

    def forward(self, ids):
        where = self.logical[ids.reshape(-1)]
        x = F.embedding(where.clamp_max(EXACT - 1), self.weight)
        where = where - EXACT
        for code, first, last in self.bins:
            positions = ((where >= first) & (where < last)).nonzero().flatten()
            rows = where[positions]
            a, b = self.factors(code)
            parents = F.embedding(self.parents[rows], self.weight)
            residual = F.linear(F.embedding(rows - first, a), b[:a.size(1)].T)
            x.index_copy_(0, positions, torch.addcmul(residual, parents, self.scales[rows, None]))
        return x.view(*ids.shape, D)


class RateHead(RateInput):
    def forward(self, x):
        exact = F.linear(x, self.weight)
        projected = [F.linear(x, getattr(self, f"basis{k}")) for k in range(3)]
        bins = [exact]
        for code, first, last in self.bins:
            coef = getattr(self, f"coeff{code}")
            tail = F.linear(projected[code // len(RANKS)][..., :coef.size(1)], coef)
            parent_logits = exact.index_select(-1, self.parents[first:last])
            bins.append(torch.addcmul(tail, parent_logits, self.scales[first:last]))
        return torch.cat(bins, dim=-1).index_select(-1, self.logical)


def load_rate_model(path, device):
    path = Path(path)
    manifest = base.read(path / "rate_vocabulary.json")
    for k, h in manifest["files"].items():
        verify(path / k, h)
    exact, parents, _ = parent.demux(path)
    codes = code_bins(path)
    sizes = np.bincount(codes, minlength=CODE_COUNT).tolist()
    if sizes != manifest["sizes"]:
        raise ValueError("Persisted variable-rate index group sizes disagree")
    order = np.concatenate([np.flatnonzero(codes == i) for i in range(CODE_COUNT)])
    slots = np.empty(V, dtype=np.int64)
    slots[exact] = np.arange(EXACT)
    slots[np.flatnonzero(~exact)[order]] = EXACT + np.arange(TAIL)
    logical = torch.from_numpy(slots)
    indices = torch.from_numpy(parents[order])
    physical = load_file(path / "vocabulary.safetensors")
    sizes_by_key = {"weight": (EXACT, D), "scales": (TAIL,), "basis0": (RANKS[-1], D), "basis1": (RANKS[-1], D),
                    "basis2": (ARABIC_RANK, D), "coeff10": (sizes[-1], ARABIC_RANK)}
    sizes_by_key.update({f"coeff{i}": (sizes[i], RANKS[i % 5]) for i in range(AR)})
    if physical.keys() != sizes_by_key.keys() or any(v.shape != sizes_by_key[k] or v.dtype != torch.bfloat16 for k, v in physical.items()):
        raise ValueError("Physically persisted variable-rank factors differ from their widths")
    shared = {k: nn.Parameter(v, requires_grad=False) for k, v in physical.items()}
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if (cfg.model_type, cfg.vocab_size, cfg.hidden_size, cfg.tie_word_embeddings) != ("qwen2", V, D, True):
        raise ValueError("Source native full-ID model configuration differs")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    model.set_input_embeddings(RateInput(shared, logical, indices, sizes))
    model.set_output_embeddings(RateHead(shared, logical, indices, sizes))
    missing, new = model.load_state_dict(load_file(path / "model.safetensors"), assign=True, strict=False)
    allow = {f"{head}.{k}" for head in ("model.embed_tokens", "lm_head") for k in shared}
    if set(missing) != allow or new or any(w.is_meta for w in model.parameters()):
        raise ValueError(f"Runtime shape audit failed: {missing}, {new}")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device).eval()
    a, b = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(p.numel() for p in model.parameters()) != manifest["parameters"]
            or any(p.dtype != torch.bfloat16 for p in model.parameters())
            or any(getattr(a, k) is not getattr(b, k) for k in shared)):
        raise ValueError("The independent BF16 loader did not restore parameter aliasing or physical size")
    return model


def encodings(plan):
    _, _, vocab, _, _, _ = base.vocabularies()
    qbytes = {i: base.payload(s) for s, i in vocab.items()}
    tokenizer = Tokenizer.from_file(str(base.SOURCE / "tokenizer.json"))
    cross = old.han.HanExchangeBPE(Path(plan["models"]["cross49k"]["path"]))
    vis, _ = old.load_visible_qwen(Path(plan["models"]["native49k"]["path"]))
    vb = {i: qbytes[j] for i, j in enumerate(vis.student_to_graph_ids) if j in qbytes}
    result = {}
    for domain, docs in plan["docs"].items():
        result[domain] = []
        for row in docs:
            text = row["text"]
            teacher, _ = base.segment(text, lambda x: tokenizer.encode(x, add_special_tokens=False).ids, qbytes)
            native, _ = base.segment(text, lambda x: vis.encode(x, add_special_tokens=False).ids, vb)
            crossed, _ = base.segment(text, cross.encode, cross.physical_bytes)
            if vis.graph_ids(text) != teacher:
                raise ValueError("Native graph mapping changed")
            result[domain].append({"id": row["id"], "bytes": row["bytes"], "teacher": teacher,
                                   "cross49k": crossed, "native49k": native})
    return result


def summarize(plan, actual, runtime):
    out = {}
    rng = np.random.default_rng(20261220)
    for d, docs in plan["docs"].items():
        expected_ids = [x["id"] for x in docs]
        byte_sizes = np.array([x["bytes"] for x in docs])
        a = {k: v[d] for k, v in actual.items()}
        if any([x["id"] for x in v] != expected_ids or [x["bytes"] for x in v] != byte_sizes.tolist() for v in a.values()):
            raise ValueError("Actual candidate or control score has stale document coordinates")
        loss = {k: np.array([x["nll"] for x in v]) for k, v in a.items()}
        draw = rng.integers(0, len(docs), (10000, len(docs)))
        comparison = {}
        denominator = log(2) * byte_sizes[draw].sum(axis=1)
        for k in ROLES[:-1]:
            difference = loss[CANDIDATE] - loss[k]
            comparison[k] = {"delta_bpb": float(difference.sum() / (log(2) * byte_sizes.sum())),
                             "paired_ci95_bpb": np.quantile(difference[draw].sum(axis=1) / denominator, [.025, .975]).tolist()}
        subgroups = {}
        for group in scriptwise.TARGET_GROUPS:
            candidate = [r["same_id_target_groups"][group] for r in a[CANDIDATE]]
            baseline = [r["same_id_target_groups"][group] for r in a["scriptwise118"]]
            n = np.array([r["count"] for r in candidate])
            if n.tolist() != [r["count"] for r in baseline]:
                raise ValueError("Native role attribution must compare identical original projected targets")
            delta = np.array([x["nll"] - y["nll"] for x, y in zip(candidate, baseline, strict=True)])
            valid = n[draw].sum(axis=1) > 0
            d_rate = delta[draw].sum(axis=1)[valid] / n[draw].sum(axis=1)[valid]
            subgroups[group] = {"targets": int(n.sum()), "delta_nats": float(delta.sum()),
                                "rate_ci95": np.quantile(d_rate, [.025, .975]).tolist() if valid.any() else None}
        out[d] = {"byte_total": int(byte_sizes.sum()), "bpb": {k: float(v.sum() / (log(2) * byte_sizes.sum())) for k, v in loss.items()},
                  "candidate_pairs": comparison, "same_target_groups_vs_scriptwise118": subgroups}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": out, "runtime": runtime,
              "total_native_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        c = export(p, device)
        rows = encodings(p)
        old_path = Path(p["models"]["scriptwise118"]["path"])
        exact, _, _ = parent.demux(old_path)
        labels = np.zeros(V, dtype=np.uint8)
        labels[~exact] = scriptwise.decoded_scripts(old_path) + 1
        result, runtime = {}, {}
        for role in ROLES:
            m = c if role == CANDIDATE else p["models"][role]
            path = Path(m["path"])
            torch.cuda.empty_cache()
            if role == CANDIDATE:
                model = load_rate_model(path, device)
            elif role == "scriptwise118":
                model = scriptwise.load_scriptwise(path, device)
            elif role == "parent_rank120":
                model = parent.load_parent_residual(path, device)
            elif role == "old_rank122":
                model = old.load_factorized_qwen(path, device)
            else:
                verify(path / "model.safetensors", m["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            idle = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t = monotonic()
            coordinate = role if role in ("native49k", "cross49k") else "teacher"
            result[role] = scriptwise.score(model, coordinate, rows, m.get("boundary_id", 151643), labels, device)
            torch.cuda.synchronize(device)
            runtime[role] = {"physical_params": sum(w.numel() for w in model.parameters()), "cuda_resident": idle,
                             "cuda_extra_peak": torch.cuda.max_memory_allocated(device) - idle, "observed_seconds": monotonic() - t}
            del model
            print("Weight-only rate-distortion arm scored", role, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "results": result})
    summarize(p, result, runtime)
    print("Variable-rate real review", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def probe(gpu):
    path = WORK
    lock = base.read(ROOT / "construction.json")
    verify(path / "rate_vocabulary.json", lock["manifest_sha256"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    teacher = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    exact, _, _ = parent.demux(path)
    logical_types = np.full(V, -1, dtype=np.int8)
    logical_types[~exact] = code_bins(path)
    cases = []
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        model = load_rate_model(path, device)
        for prompt in (*parent.native_probe.PROMPTS, "海龘罭𠮷曌齉雨。 أضواء متناثرة في الأرجاء، وبالخصوص المساء."):
            batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            ids = batch.input_ids[0].tolist()
            if ids != teacher(prompt, add_special_tokens=False).input_ids:
                raise ValueError("Independent full-ID tokenizer verification failed")
            x = batch.input_ids.to(device)
            attn = batch.attention_mask.to(device)
            first = model(x, attention_mask=attn, use_cache=True)
            n = int(first.past_key_values.get_seq_length())
            greedy = first.logits[:, -1].argmax(-1, keepdim=True)
            cached = model(greedy, past_key_values=first.past_key_values, use_cache=True)
            full = model(torch.cat((x, greedy), dim=1), use_cache=False).logits[:, -1:]
            generated = model.generate(x, attention_mask=attn, max_new_tokens=2, do_sample=False)[0, n:].tolist()
            expected = [int(greedy.item()), int(cached.logits.argmax().item())]
            if (n != len(ids) or first.logits.shape != (1, n, V) or cached.logits.shape != (1, 1, V)
                    or cached.past_key_values.get_seq_length() != n + 1 or cached.logits.dtype != torch.bfloat16
                    or not torch.isfinite(first.logits).all() or not torch.isfinite(cached.logits).all()
                    or not generated or generated != expected[:len(generated)]):
                raise ValueError("Stock generate or full BF16 cached logit check failed")
            cases.append({"ids": ids, "variable_rate_group_sequence_minus1_is_exact": logical_types[ids].tolist(),
                          "generated": generated, "native_output_shape": list(first.logits.shape),
                          "cached_vs_contiguous_max_abs": float((cached.logits.float() - full.float()).abs().max()),
                          "cached_vs_contiguous_top1_equal": bool(cached.logits.argmax() == full.argmax())})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "probes": cases})
    print("Real variable width independent native generate", sha(ROOT / "native_probe.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "probe"))
    cli.add_argument("--gpu", default=5, type=int)
    args = cli.parse_args()
    torch.set_num_threads(6)
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(args.gpu)
    else:
        probe(args.gpu)

"""Zero-text weight-parent plus BF16 residual for Qwen's complete tied vocabulary."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log, sqrt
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
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from scripts import eval_qwen05_full_id_factor_vocabulary as previous
from scripts import verify_qwen05_full_id_factor_vocabulary as native_probe
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify


ROOT = previous.ROOT.parent / "parent_residual_vocabulary"
WORK = previous.WORK.parent / "parent_residual_vocabulary"
LOCK = ROOT / "protocol.json"
BASE = previous.base
V, D, EXACT = previous.V, previous.D, previous.ANCHOR
TAIL = V - EXACT
RANK = 120
CANDIDATE = "parent_rank120"
ROLES = ("teacher", "native49k", "cross49k", "old_rank122", CANDIDATE)
GROUPS = ("exact", "lexical_parent", "global_parent")
SEED = 20261220
POSITIVE_NEAR_TIE = 0.99
COMPLEMENT_WEIGHT = 3.0


def freeze():
    if LOCK.exists():
        protocol = BASE.read(LOCK)
        for path, digest in protocol["sources"].items():
            verify(Path(path), digest)
        return protocol
    old_roll = sorted(p for p in BASE.ROOT.rglob("protocol.json") if ROOT not in p.parents)
    previous_artifacts = previous.ROOT / "artifacts.json"
    original = BASE.read(previous.LOCK)
    archive = BASE.read(previous_artifacts)
    verify(previous.LOCK, archive["protocol_sha256"])
    models = original["models"] | {"old_rank122": archive["models"]["exact32768_rank122"]}
    earlier = [r for f in old_roll for r in previous.prior_rows(BASE.read(f))]
    used_ids = {r["id"] for r in earlier}

    def prefix_identity(text):
        prefix = text.encode()[:128].decode(errors="ignore")
        return previous.han.audit.normalize(prefix)

    used_prefix = {prefix_identity(r["text"]) for r in earlier}
    _, _, _, _, q_added, s_added = BASE.vocabularies()
    controls = q_added.keys() | s_added.keys()
    docs = {}
    for domain, corpus in previous.CORPORA.items():
        rows = [json.loads(line) for line in corpus.read_text().splitlines()]
        docs[domain] = []
        for row in sorted(rows, key=lambda r: sha256(f"qwen05-parent-residual-v1/{domain}/{r['id']}".encode()).digest()):
            text = row["text"].encode()[:BASE.BYTE_CAP].decode(errors="ignore")
            key = prefix_identity(text)
            if row["id"] in used_ids or key in used_prefix or len(text.encode()) < 128:
                continue
            if text != unicodedata.normalize("NFC", text) or any(special in text for special in controls):
                continue
            if domain == "zh" and sum(previous.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(previous.parent.depth.arabic(c) for c in text) < 20:
                continue
            docs[domain].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            used_ids.add(row["id"])
            used_prefix.add(key)
            if len(docs[domain]) == 24:
                break
        if len(docs[domain]) != 24:
            raise ValueError(f"Expected 24 previously unseen {domain} documents")
    old_path = Path(models["old_rank122"]["path"])
    files = (Path(__file__), Path(previous.__file__), Path(native_probe.__file__), Path(BASE.__file__),
             Path(load_checkpoint.__code__.co_filename), previous_artifacts, *old_roll, *previous.CORPORA.values(),
             *(BASE.SOURCE / name for name in previous.ASSETS), old_path / "factor_vocabulary.json")
    parameters = original["body_parameters"] + EXACT * D + TAIL + RANK * (TAIL + D)
    mapping_bytes = TAIL * 2 + V // 8 + TAIL // 8
    budget = original["physical_budget_reference"]
    if parameters * 2 + mapping_bytes > budget * 2:
        raise ValueError("The complete candidate parameter payload plus index must fit the declared byte budget")
    protocol = {
        "roles": list(ROLES), "models": models, "docs": docs,
        "parameters": parameters, "base_parameters": original["body_parameters"], "original_rank": 122,
        "physical_budget_reference": budget, "rank": RANK, "logical_rows": V,
        "exact_ids": original["exact_ids"], "metadata_payload_bytes": mapping_bytes,
        "complement_metric_weight": COMPLEMENT_WEIGHT, "lexical_squared_improvement_near_tie": POSITIVE_NEAR_TIE,
        "sources": {str(p): sha(p) for p in files}, "old_protocols_count": len(old_roll),
        "notes": "One fixed zero-data parent + residual arm. Use the 120 largest directions of the frozen old rank-122 "
                 "BF16 basis, orthonormalized, to score exact parents by positive squared projection in a metric with "
                 "3x weight on that subspace's complement. Strongest lexical proper byte prefix or suffix of at least 2 "
                 "bytes wins if it provides at least 99% of the squared improvement of the unconstrained best parent. "
                 "Store an actual BF16 projection scalar for every tail row. Fit rank-120 original-space covariance "
                 "of the resulting residuals, and FP64 coefficients against the rounded basis. No corpus used for weight "
                 "or parent selection. All five models score the same 72 new documents; compare 95% paired BPB and native "
                 "exact/lexical/global loss groups on common original target IDs.",
        "calibration_tokens": 0, "construction_teacher_forwards": 0, "construction_backward_calls": 0,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    BASE.seal(LOCK, protocol)
    print("Vocabulary-parent protocol sealed", sha(LOCK), parameters, mapping_bytes, flush=True)
    return BASE.read(LOCK)


def lexical_parents(exact_ids, tail_ids):
    _, _, vocab, _, _, _ = BASE.vocabularies()
    token_bytes = {i: BASE.payload(t) for t, i in vocab.items()}
    exact_bytes = {token_bytes[i]: n for n, i in enumerate(exact_ids) if i in token_bytes}
    options = np.zeros((len(tail_ids), 2), dtype=np.int64) - 1
    for row, token in enumerate(tail_ids):
        value = token_bytes.get(token, b"")
        for col, prefix in enumerate((True, False)):
            for length in range(len(value) - 1, 1, -1):
                key = value[:length] if prefix else value[-length:]
                parent = exact_bytes.get(key)
                if parent is not None:
                    options[row, col] = parent
                    break
    return torch.from_numpy(options)


def select_parents(exact, tail, lexical, old_basis):
    directions, _ = torch.linalg.qr(old_basis[-RANK:].double().T)
    directions = directions.float()

    def metric_image(x):
        x = x.float()
        return x + (sqrt(COMPLEMENT_WEIGHT) - 1) * (x - (x @ directions) @ directions.T)

    exact_projected = metric_image(exact)
    norms = exact_projected.norm(dim=1).clamp_min(1e-8)
    unit = exact_projected / norms[:, None]
    index_results, scalar_results, lexical_results = [], [], []
    for w, options in zip(tail.split(2048), lexical.split(2048), strict=True):
        sample = metric_image(w)
        value, index = (sample @ unit.T).max(dim=-1)
        choices = options.clamp_min(0)
        lexical_scores = (sample[:, None, :] * unit[choices]).sum(dim=-1).masked_fill(options < 0, -torch.inf)
        lex_value, j = lexical_scores.max(dim=-1)
        is_lexical = (lex_value > 0) & (lex_value >= sqrt(POSITIVE_NEAR_TIE) * value)
        lexical_index = choices.gather(1, j[:, None]).flatten()
        index = torch.where(is_lexical, lexical_index, index)
        scale = (torch.where(is_lexical, lex_value, value).clamp_min(0) / norms[index]).bfloat16()
        index_results.append(index)
        scalar_results.append(scale)
        lexical_results.append(is_lexical)
    return tuple(torch.cat(parts) for parts in (index_results, scalar_results, lexical_results))


def fit_factors(exact, tail, parents, scales, old_basis, old_coefficients):
    device = exact.device
    cov = torch.zeros((D, D), dtype=torch.float64, device=device)
    for w, idx, scale in zip(tail.split(4096), parents.split(4096), scales.split(4096), strict=True):
        residual = w.double() - exact[idx].double() * scale.double()[:, None]
        cov.add_(residual.T @ residual)
    values, vectors = torch.linalg.eigh(cov)
    basis = vectors[:, -RANK:].T.contiguous().bfloat16()
    actual_basis = basis.double()
    projector = torch.linalg.solve(actual_basis @ actual_basis.T, actual_basis).T.contiguous()
    chunks, scores = [], []
    for w, idx, scale, old_coeff in zip(tail.split(4096), parents.split(4096), scales.split(4096),
                                        old_coefficients.split(4096), strict=True):
        p = exact[idx]
        residual = w.double() - p.double() * scale.double()[:, None]
        coeff = (residual @ projector).bfloat16()
        chunks.append(coeff.cpu())
        fitted = torch.addcmul(F.linear(coeff, basis.T), p, scale[:, None])
        old = F.linear(old_coeff, old_basis.T)
        energy = w.float().square().sum(-1)
        scores.append(torch.stack((energy, residual.square().sum(-1),
                                   (w.float() - fitted.float()).square().sum(-1),
                                   (w.float() - old.float()).square().sum(-1)), dim=1).cpu())
    return basis.cpu(), torch.cat(chunks), torch.cat(scores), float(values[-RANK:].sum() / values.sum())


def packed_bool(value):
    return np.packbits(np.asarray(value, dtype=np.uint8), bitorder="little").tobytes()


def demux(path):
    raw = (path / "logical_index.bin").read_bytes()
    if len(raw) != V // 8 + TAIL * 2 + TAIL // 8:
        raise ValueError("Persisted index payload has the wrong fixed shape")
    exact = np.unpackbits(np.frombuffer(raw[:V // 8], dtype=np.uint8), bitorder="little").astype(bool)
    parent = np.frombuffer(raw[V // 8:V // 8 + TAIL * 2], dtype="<u2").astype(np.int64)
    lexical = np.unpackbits(np.frombuffer(raw[-TAIL // 8:], dtype=np.uint8), bitorder="little").astype(bool)
    if exact.sum() != EXACT or len(parent) != TAIL or np.any(parent >= EXACT):
        raise ValueError("Persisted logical IDs or parent rows are outside the physical slots")
    return exact, parent, lexical


def export(protocol, device):
    archive_path = ROOT / "construction.json"
    if archive_path.exists():
        result = BASE.read(archive_path)
        verify(LOCK, result["protocol_sha256"])
        for k, h in result["files"].items():
            verify(Path(result["path"]) / k, h)
        return result
    start = monotonic()
    theta = protocol["models"]["teacher"]
    teacher_path = Path(theta["path"])
    verify(teacher_path / "model.safetensors", theta["model_sha256"])
    source = load_file(teacher_path / "model.safetensors")
    row = source.pop(BASE.EMBED)
    if row.shape != (V, D) or row.dtype != torch.bfloat16 or "lm_head.weight" in source:
        raise ValueError("Expected one tied BF16 teacher vocabulary")
    old = protocol["models"]["old_rank122"]
    old_path = Path(old["path"])
    verify(old_path / "factor_vocabulary.json", old["storage_manifest_sha256"])
    verify(old_path / "model.safetensors", old["model_sha256"])
    verify(old_path / "vocabulary.safetensors", old["vocabulary_sha256"])
    old_factors = load_file(old_path / "vocabulary.safetensors")
    exact_mask = np.zeros(V, dtype=bool)
    exact_mask[protocol["exact_ids"]] = True
    if not torch.equal(old_factors["weight"], row[exact_mask]):
        raise ValueError("Old and new exact row anchors must be identical to the original teacher")
    lexical_options = lexical_parents(protocol["exact_ids"], np.flatnonzero(~exact_mask).tolist())
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    exact, tail = row[exact_mask].to(device), row[~exact_mask].to(device)
    old_basis = old_factors["basis"].to(device)
    index, scales, lexical = select_parents(exact, tail, lexical_options.to(device), old_basis)
    print("Physical parents chosen", int(lexical.sum()), len(index), flush=True)
    basis, coeff, error, captured = fit_factors(exact, tail, index, scales, old_basis, old_factors["coefficients"].to(device))
    metadata = packed_bool(exact_mask) + index.cpu().numpy().astype("<u2").tobytes() + packed_bool(lexical.cpu())
    if len(metadata) != protocol["metadata_payload_bytes"]:
        raise ValueError("Physical index encoding exceeds its reserved storage")
    peak = torch.cuda.max_memory_allocated(device) - before
    WORK.mkdir(parents=True, exist_ok=True)
    for name in previous.ASSETS:
        shutil.copyfile(teacher_path / name, WORK / name)
    body_file = WORK / "model.safetensors"
    if not body_file.exists():
        os.link(old_path / "model.safetensors", body_file)
    resident = load_file(body_file)
    if resident.keys() != source.keys() or any(not torch.equal(source[k].view(torch.int16), resident[k].view(torch.int16)) for k in source):
        raise ValueError("Persisted body is not bitwise identical to the source teacher")
    factors = {"weight": row[exact_mask], "basis": basis, "coefficients": coeff, "scales": scales.cpu()}
    tensor_file = WORK / "vocabulary.safetensors"
    save_file(factors, tensor_file)
    (WORK / "logical_index.bin").write_bytes(metadata)
    reopened = load_file(tensor_file)
    true_count = sum(t.numel() for t in resident.values()) + sum(t.numel() for t in reopened.values())
    if true_count != protocol["parameters"] or any(not torch.equal(reopened[k], v) for k, v in factors.items()):
        raise ValueError("The actual tensor budget or stored BF16 values changed")
    exact_disk, chosen_disk, lexical_disk = demux(WORK)
    if not (np.array_equal(exact_disk, exact_mask) and np.array_equal(chosen_disk, index.cpu().numpy())
            and np.array_equal(lexical_disk, lexical.cpu().numpy())):
        raise ValueError("Persisted exact or parent identity decoding changed")
    provenance = {name: sha(WORK / name) for name in (*previous.ASSETS, "model.safetensors", "vocabulary.safetensors", "logical_index.bin")}
    manifest = {"parameters": true_count, "files": provenance, "rank": RANK, "exact": EXACT, "logical_rows": V}
    BASE.seal(WORK / "parent_residual_vocabulary.json", manifest)
    mask = lexical.cpu()
    raw = {}
    for group, g in (("all_tail", torch.ones(TAIL, dtype=torch.bool)), ("lexical_parent", mask), ("global_parent", ~mask)):
        energy, p, new, old_score = error[g].sum(dim=0)
        raw[group] = {"rows": int(g.sum()), "teacher_weight_energy": float(energy),
                      "parent_only_squared_residual_fraction": float(p / energy),
                      "parent_and_factors_BF16_squared_residual_fraction": float(new / energy),
                      "old_no_parent_rank122_BF16_squared_residual_fraction": float(old_score / energy)}
    storage_bytes = sum((WORK / name).stat().st_size for name in ("model.safetensors", "vocabulary.safetensors", "logical_index.bin"))
    result = {"path": str(WORK), "protocol_sha256": sha(LOCK), "parameters": true_count,
              "files": provenance | {"parent_residual_vocabulary.json": sha(WORK / "parent_residual_vocabulary.json")},
              "body_tensors_bitwise_equal": len(source), "actual_storage_bytes_including_binary_index": storage_bytes,
              "index_payload_bytes": len(metadata), "shape": {k: list(v.shape) for k, v in factors.items()},
              "weight_residual": raw, "residual_energy_retained_by_unrounded_subspace": captured,
              "scales_quantiles": scales.float().quantile(torch.tensor([0., .1, .5, .9, 1.], device=device)).tolist(),
              "weight_fit_peak_cuda_extra_bytes": peak, "build_seconds_observed": monotonic() - start}
    BASE.seal(archive_path, result)
    print("Physical vocabulary-parent candidate sealed", sha(archive_path), raw, flush=True)
    return result


class ParentInput(nn.Module):
    def __init__(self, tensors, logical, parents):
        super().__init__()
        for name, tensor in tensors.items():
            self.register_parameter(name, tensor)
        self.register_buffer("logical", logical, persistent=False)
        self.register_buffer("parents", parents, persistent=False)

    def forward(self, input_ids):
        slots = self.logical[input_ids.reshape(-1)]
        value = F.embedding(slots.clamp_max(EXACT - 1), self.weight)
        mask = (slots >= EXACT).nonzero().flatten()
        tail = slots[mask] - EXACT
        principal = F.embedding(self.parents[tail], self.weight)
        residual = F.linear(F.embedding(tail, self.coefficients), self.basis.T)
        reconstructed = torch.addcmul(residual, principal, self.scales[tail, None])
        value.index_copy_(0, mask, reconstructed)
        return value.view(*input_ids.shape, D)


class ParentOutput(ParentInput):
    def forward(self, hidden):
        exact = F.linear(hidden, self.weight)
        residual = F.linear(F.linear(hidden, self.basis), self.coefficients)
        tail = torch.addcmul(residual, exact.index_select(-1, self.parents), self.scales)
        return torch.cat((exact, tail), dim=-1).index_select(-1, self.logical)


@torch.inference_mode()
def load_parent_residual(path, device):
    path = Path(path)
    manifest = BASE.read(path / "parent_residual_vocabulary.json")
    for name, digest in manifest["files"].items():
        verify(path / name, digest)
    exact, parent, _ = demux(path)
    slots = np.empty(V, dtype=np.int64)
    slots[exact] = np.arange(EXACT)
    slots[~exact] = EXACT + np.arange(TAIL)
    logical = torch.from_numpy(slots)
    parents = torch.from_numpy(parent)
    saved = load_file(path / "vocabulary.safetensors")
    expected = {"weight": (EXACT, D), "basis": (RANK, D), "coefficients": (TAIL, RANK), "scales": (TAIL,)}
    if saved.keys() != expected.keys() or any(v.shape != expected[k] or v.dtype != torch.bfloat16 for k, v in saved.items()):
        raise ValueError("Unexpected saved parent residual parameters")
    shared = {k: nn.Parameter(v, requires_grad=False) for k, v in saved.items()}
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if cfg.model_type != "qwen2" or cfg.vocab_size != V or not cfg.tie_word_embeddings or cfg.hidden_size != D:
        raise ValueError("Original stock-vocabulary Qwen configuration changed")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    model.set_input_embeddings(ParentInput(shared, logical, parents))
    model.set_output_embeddings(ParentOutput(shared, logical, parents))
    missing, unknown = model.load_state_dict(load_file(path / "model.safetensors"), strict=False, assign=True)
    allowed = {f"{prefix}.{k}" for prefix in ("model.embed_tokens", "lm_head") for k in shared}
    if set(missing) != allowed or unknown or any(p.is_meta for p in model.parameters()):
        raise ValueError(f"Native required checkpoint tensors have changed: {missing}, {unknown}")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device).eval()
    input_module, output_module = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(p.numel() for p in model.parameters()) != manifest["parameters"]
            or any(p.dtype != torch.bfloat16 for p in model.parameters())
            or not all(getattr(input_module, n) is getattr(output_module, n) for n in shared)):
        raise ValueError("Actual runtime parameters are not the expected tied BF16 artifact")
    return model


def tokenize(protocol):
    _, _, vocab, _, _, _ = BASE.vocabularies()
    byte_lookup = {i: BASE.payload(s) for s, i in vocab.items()}
    tokenizer = Tokenizer.from_file(str(BASE.SOURCE / "tokenizer.json"))
    cross = previous.han.HanExchangeBPE(Path(protocol["models"]["cross49k"]["path"]))
    native, _ = previous.load_visible_qwen(Path(protocol["models"]["native49k"]["path"]))
    visible_bytes = {i: byte_lookup[x] for i, x in enumerate(native.student_to_graph_ids) if x in byte_lookup}
    items, segmentation = {}, {}
    for domain, docs in protocol["docs"].items():
        items[domain], totals = [], Counter()
        for row in docs:
            text = row["text"]
            ids, e = BASE.segment(text, lambda x: tokenizer.encode(x, add_special_tokens=False).ids, byte_lookup)
            crossing, c = BASE.segment(text, cross.encode, cross.physical_bytes)
            visible, n = BASE.segment(text, lambda x: native.encode(x, add_special_tokens=False).ids, visible_bytes)
            if native.graph_ids(text) != ids:
                raise ValueError("Native visible graph's original Qwen tokenizer changed")
            items[domain].append({"id": row["id"], "bytes": row["bytes"], "teacher": ids,
                                  "native49k": visible, "cross49k": crossing, "old_rank122": ids, CANDIDATE: ids})
            chars = set(np.cumsum([len(x.encode()) for x in text]).tolist())
            for role, t, end in (("teacher", ids, e), ("native49k", visible, n), ("cross49k", crossing, c)):
                totals.update({f"{role}_tokens": len(t), f"{role}_intra_utf8": sum(k not in chars for k in end[:-1])})
        segmentation[domain] = dict(totals)
    BASE.seal(ROOT / "segmentation.json", {"protocol_sha256": sha(LOCK), "domains": segmentation})
    return items


def score_role(model, role, segments, boundary, group, device):
    values = {}
    for domain, items in segments.items():
        values[domain] = []
        for row in items:
            ids = row[role]
            x = torch.tensor([[boundary, *ids[:-1]]], device=device)
            y = torch.tensor(ids, device=device)
            hidden = model.model(x, use_cache=False).last_hidden_state[0]
            losses = []
            for h, targets in zip(hidden.split(128), y.split(128), strict=True):
                logits = model.lm_head(h)
                if logits.dtype != torch.bfloat16 or logits.size(-1) != model.config.vocab_size:
                    raise ValueError("Expected native BF16 output with all declared logical IDs")
                losses.append(F.cross_entropy(logits.float(), targets, reduction="none"))
            loss = torch.cat(losses).double().cpu().numpy()
            if not np.isfinite(loss).all():
                raise ValueError("Non-finite raw model result")
            result = {"id": row["id"], "bytes": row["bytes"], "tokens": len(ids), "nll": float(loss.sum())}
            if role in ("teacher", "old_rank122", CANDIDATE):
                label = group[np.asarray(ids)]
                result["target_groups"] = {k: {"count": int(np.count_nonzero(label == i)),
                                                "nll": float(loss[label == i].sum())} for i, k in enumerate(GROUPS)}
            values[domain].append(result)
    return values


def summarize(protocol, role_rows, timing):
    rng = np.random.default_rng(SEED)
    metrics = {}
    for domain, docs in protocol["docs"].items():
        row_ids = [x["id"] for x in docs]
        total_bytes = np.array([x["bytes"] for x in docs])
        for r in ROLES:
            rows = role_rows[r][domain]
            if row_ids != [x["id"] for x in rows] or total_bytes.tolist() != [x["bytes"] for x in rows]:
                raise ValueError("Paired document cohort, order or UTF-8 byte inventory differs")
        loss = {k: np.array([x["nll"] for x in role_rows[k][domain]]) for k in ROLES}
        draw = rng.integers(0, len(docs), size=(10000, len(docs)))
        comparisons = {}
        for ref in ROLES[:-1]:
            change = loss[CANDIDATE] - loss[ref]
            diff = change[draw].sum(axis=1) / (log(2) * total_bytes[draw].sum(axis=1))
            comparisons[ref] = {"delta_bpb": float(change.sum() / (log(2) * total_bytes.sum())),
                                "ci95_bpb": np.quantile(diff, [.025, .975]).tolist()}
        detailed = {}
        for group in GROUPS:
            native_roles = ("teacher", "old_rank122", CANDIDATE)
            per_group = {k: [r["target_groups"][group] for r in role_rows[k][domain]] for k in native_roles}
            counts = np.array([r["count"] for r in per_group["teacher"]])
            if any(counts.tolist() != [r["count"] for r in per_group[k]] for k in native_roles):
                raise ValueError("Target comparisons must share exactly the same original logical IDs")
            nll = {k: np.array([r["nll"] for r in per_group[k]]) for k in native_roles}
            difference = nll[CANDIDATE] - nll["old_rank122"]
            drawn_counts = counts[draw].sum(axis=1)
            usable = drawn_counts > 0
            rate = difference[draw].sum(axis=1)[usable] / drawn_counts[usable]
            detailed[group] = {"target_count": int(counts.sum()),
                               "mean_nll_nats_per_target": {k: float(nll[k].sum() / counts.sum()) for k in native_roles},
                               "candidate_vs_old_rank122_delta_nats": float(difference.sum()),
                               "candidate_vs_old_rank122_ci95_nats_per_target": np.quantile(rate, [.025, .975]).tolist()}
        metrics[domain] = {"documents": len(docs), "total_bytes": int(total_bytes.sum()),
                           "bpb": {k: float(v.sum() / (log(2) * total_bytes.sum())) for k, v in loss.items()},
                           "paired_candidate": comparisons, "native_target_attribution": detailed}
    BASE.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": metrics, "runtime": timing,
              "scoring_forwards": len(ROLES) * sum(map(len, protocol["docs"].values())), "construction_tokens": 0})


def lease(gpu):
    lock = Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.cuda.set_device(gpu)
    torch.set_float32_matmul_precision("highest")
    return lock


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with lease(gpu):
        construction = export(p, device)
        encodings = tokenize(p)
        exact, _, lexical = demux(Path(construction["path"]))
        labels = np.zeros(V, dtype=np.uint8)
        labels[~exact] = np.where(lexical, 1, 2)
        scores, timing = {}, {}
        for role in ROLES:
            entry = construction if role == CANDIDATE else p["models"][role]
            directory = Path(entry["path"])
            torch.cuda.empty_cache()
            if role == CANDIDATE:
                model = load_parent_residual(directory, device)
            elif role == "old_rank122":
                model = previous.load_factorized_qwen(directory, device)
            else:
                verify(directory / "model.safetensors", entry["model_sha256"])
                model = load_checkpoint(directory, device)
            torch.cuda.synchronize(device)
            resident = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            scores[role] = score_role(model, role, encodings, entry.get("boundary_id", 151643), labels, device)
            torch.cuda.synchronize(device)
            timing[role] = {"resident_cuda_allocated_bytes": resident,
                            "score_peak_extra_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) - resident,
                            "observed_seconds": monotonic() - start,
                            "actual_parameter_count": sum(t.numel() for t in model.parameters())}
            del model
            print("Native same-document arm complete", role, flush=True)
    BASE.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "roles": scores})
    summarize(p, scores, timing)
    print("All parent-vocabulary arms scored", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def probe(gpu):
    import transformers

    c = BASE.read(ROOT / "construction.json")
    path = Path(c["path"])
    for name, fingerprint in c["files"].items():
        verify(path / name, fingerprint)
    source = transformers.AutoTokenizer.from_pretrained(BASE.SOURCE, local_files_only=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    exact, _, lexical = demux(path)
    categories = np.zeros(V, dtype=np.uint8)
    categories[~exact] = np.where(lexical, 1, 2)
    device = f"cuda:{gpu}"
    rows = []
    with lease(gpu):
        net = load_parent_residual(path, device)
        for text in native_probe.PROMPTS:
            ids = source(text, add_special_tokens=False).input_ids
            actual = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            if actual.flatten().tolist() != ids:
                raise ValueError("Fresh process must run the exact teacher tokenizer")
            raw = net(actual, use_cache=True)
            seq_length = int(raw.past_key_values.get_seq_length())
            first = raw.logits[:, -1].argmax(-1, keepdim=True)
            cache = net(first, past_key_values=raw.past_key_values, use_cache=True)
            full = net(torch.cat((actual, first), dim=1), use_cache=False).logits[:, -1:]
            gen = net.generate(actual, attention_mask=torch.ones_like(actual), do_sample=False, max_new_tokens=2)
            expected = [int(first.item()), int(cache.logits.argmax(-1).item())]
            completion = gen[0, actual.size(1):].tolist()
            if (not completion or completion != expected[:len(completion)] or cache.past_key_values.get_seq_length() != seq_length + 1
                    or raw.logits.shape != (1, len(ids), V) or cache.logits.shape != (1, 1, V)
                    or full.dtype != torch.bfloat16 or not torch.isfinite(raw.logits).all() or not torch.isfinite(cache.logits).all()):
                raise ValueError("Native tied parent-Factor cache/generation probe failed")
            rows.append({"text": text, "the_original_ids": ids, "generated_ids": completion,
                         "prompt_group_counts": dict(zip(GROUPS, np.bincount(categories[np.asarray(ids)], minlength=3).tolist(), strict=True)),
                         "prefill_shape": list(raw.logits.shape), "cached_shape": list(cache.logits.shape),
                         "cached_vs_full_absolute_logit_delta_max": float((cache.logits.float() - full.float()).abs().max()),
                         "cached_vs_full_top1_equal": bool(cache.logits.argmax() == full.argmax())})
    BASE.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "probes": rows})
    print("Native parent residual generate verified", sha(ROOT / "native_probe.json"), flush=True)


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
        probe(args.gpu)

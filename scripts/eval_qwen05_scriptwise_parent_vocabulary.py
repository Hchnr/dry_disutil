"""Shared exact parents followed by three weight-only residual subspaces."""

import argparse
from collections import Counter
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
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from scripts import eval_qwen05_parent_residual_vocabulary as parent
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

old = parent.previous
base = parent.BASE
V, D, EXACT, TAIL = parent.V, parent.D, parent.EXACT, parent.TAIL
RANK = 118
N_GROUPS = 3
ROOT = parent.ROOT.parent / "scriptwise_parent_vocabulary"
WORK = parent.WORK.parent / "scriptwise_parent_vocabulary"
LOCK = ROOT / "protocol.json"
SOURCE = parent.ROOT / "construction.json"
CANDIDATE = "scriptwise_parent_rank118"
NATIVE_ROLES = ("teacher", "old_rank122", "parent_rank120", CANDIDATE)
ROLES = ("teacher", "native49k", "cross49k", "old_rank122", "parent_rank120", CANDIDATE)
SCRIPTS = ("other", "han", "arabic")
TARGET_GROUPS = ("exact", *SCRIPTS)


def fit_group(text):
    for c in text:
        if old.han.calibration.han(c):
            return 1
        if unicodedata.category(c).startswith("L") and "ARABIC" in unicodedata.name(c, ""):
            return 2
    return 0


def freeze():
    if LOCK.exists():
        locked = base.read(LOCK)
        for f, digest in locked["source_files_sha256"].items():
            verify(Path(f), digest)
        return locked
    locked_parent = base.read(parent.LOCK)
    construction = base.read(SOURCE)
    verify(parent.LOCK, construction["protocol_sha256"])
    models = locked_parent["models"] | {"parent_rank120": construction}
    earlier = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    ref = [item for f in earlier for item in old.prior_rows(base.read(f))]

    def dedup(text):
        return old.han.audit.normalize(text.encode()[:128].decode(errors="ignore"))

    used_ids = {r["id"] for r in ref}
    used_bytes = {dedup(r["text"]) for r in ref}
    _, _, _, _, q_added, s_added = base.vocabularies()
    controls = q_added.keys() | s_added.keys()
    docs = {}
    for domain, path in old.CORPORA.items():
        docs[domain] = []
        source = [json.loads(line) for line in path.read_text().splitlines()]
        salted = lambda row: sha256(f"qwen05-parent-scriptwise-v1/{domain}/{row['id']}".encode()).digest()
        for row in sorted(source, key=salted):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            norm = dedup(text)
            if row["id"] in used_ids or norm in used_bytes or len(text.encode()) < 128:
                continue
            if unicodedata.normalize("NFC", text) != text or any(x in text for x in controls):
                continue
            if domain == "zh" and sum(old.han.calibration.han(x) for x in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(x) for x in text) < 20:
                continue
            docs[domain].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            used_ids.add(row["id"])
            used_bytes.add(norm)
            if len(docs[domain]) == 24:
                break
        if len(docs[domain]) != 24:
            raise ValueError(f"Expected 24 genuinely unused {domain} documents")
    parameters = locked_parent["base_parameters"] + EXACT * D + TAIL + RANK * (N_GROUPS * D + TAIL)
    metadata = locked_parent["metadata_payload_bytes"] + TAIL // 4
    budget = locked_parent["physical_budget_reference"]
    if 2 * parameters + metadata > 2 * budget:
        raise ValueError("Failed the common byte and parameter cap")
    sources = (Path(__file__), Path(parent.__file__), Path(old.__file__), Path(base.__file__), SOURCE, *earlier,
               *old.CORPORA.values(), *(base.SOURCE / n for n in old.ASSETS))
    p = {"models": models, "docs": docs, "roles": list(ROLES), "rank_each": RANK, "groups": list(SCRIPTS),
         "exclusions_protocol_count": len(earlier), "parameters": parameters, "physical_budget_reference": budget,
         "binary_index_bytes": metadata, "source_files_sha256": {str(f): sha(f) for f in sources},
         "upstream_parent_construction_sha256": sha(SOURCE), "construction_text_tokens": 0,
         "construction_teacher_forwards": 0, "construction_backward_calls": 0,
         "design": "Hold all saved exact rows, per-token parent slots and BF16 parent scales fixed. Tag each tail token "
                   "by the first recognizable Han or Arabic letter in its serialized BPE bytes. Unrecognized and other "
                   "spellings use the other group. Learn exactly one rank-118 weight-residual subspace per group via "
                   "its FP64 uncentered covariance and refit to the actual rounded BF16 basis. Use the same three "
                   "sets of factors for input and output. Do not select or change the design from model quality.",
         "assessment": "Rescore original teacher, both fixed 49k artifacts, frozen shared-parent rank120, frozen no-parent rank122, "
                       "and one scriptwise student on new byte-matched text. Measure predeclared BPB differences, direct "
                       "native same-ID losses by target script, runtime resident/temporary allocation and generation parity."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Scriptwise residual protocol frozen", sha(LOCK), parameters, metadata, flush=True)
    return base.read(LOCK)


def encoded_scripts(tags):
    bits = tags.reshape(-1, 4).astype(np.uint8)
    return (bits[:, 0] | (bits[:, 1] << 2) | (bits[:, 2] << 4) | (bits[:, 3] << 6)).tobytes()


def decoded_scripts(path):
    words = np.frombuffer((path / "script_index.bin").read_bytes(), dtype=np.uint8)
    tags = ((words[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(-1)
    if len(tags) != TAIL or np.any(tags >= N_GROUPS):
        raise ValueError("Script indexing no longer covers exactly the declared logical tail")
    return tags


def compute_tags(exact):
    _, _, vocab, _, _, _ = base.vocabularies()
    name = {i: base.payload(s).decode(errors="ignore") for s, i in vocab.items()}
    return np.array([fit_group(name.get(i, "")) for i in np.flatnonzero(~exact)], dtype=np.uint8)


def fit_script(exact, teacher, rows, scales, old_c, old_basis):
    scat = torch.zeros((D, D), dtype=torch.float64, device=teacher.device)
    for w, j, a in zip(teacher.split(4096), rows.split(4096), scales.split(4096), strict=True):
        r = w.double() - exact[j].double() * a.double()[:, None]
        scat.add_(r.T @ r)
    eig, vectors = torch.linalg.eigh(scat)
    basis = vectors[:, -RANK:].T.contiguous().bfloat16()
    rounded = basis.double()
    coef_projector = torch.linalg.solve(rounded @ rounded.T, rounded).T.contiguous()
    coefficients = []
    total = torch.zeros(4, dtype=torch.float64, device=teacher.device)
    for w, j, a, prior in zip(teacher.split(4096), rows.split(4096), scales.split(4096), old_c.split(4096), strict=True):
        p = exact[j]
        r = w.double() - p.double() * a.double()[:, None]
        c = (r @ coef_projector).bfloat16()
        coefficients.append(c.cpu())
        new = torch.addcmul(F.linear(c, basis.T), p, a[:, None])
        reference = torch.addcmul(F.linear(prior, old_basis.T), p, a[:, None])
        total += torch.stack((w.float().square().sum(dtype=torch.float64), r.square().sum(),
                              (w.float() - new.float()).square().sum(dtype=torch.float64),
                              (w.float() - reference.float()).square().sum(dtype=torch.float64)))
    return basis.cpu(), torch.cat(coefficients), total.tolist(), float(eig[-RANK:].sum() / eig.sum())


def export(plan, device):
    out = ROOT / "construction.json"
    if out.exists():
        physical = base.read(out)
        verify(LOCK, physical["protocol_sha256"])
        for n, digest in physical["files"].items():
            verify(Path(physical["path"]) / n, digest)
        return physical
    previous = plan["models"]["parent_rank120"]
    before_path = Path(previous["path"])
    for name, h in previous["files"].items():
        verify(before_path / name, h)
    saved = load_file(before_path / "vocabulary.safetensors")
    exact, parents, lexical = parent.demux(before_path)
    tags = compute_tags(exact)
    teacher_record = plan["models"]["teacher"]
    teacher_file = Path(teacher_record["path"]) / "model.safetensors"
    verify(teacher_file, teacher_record["model_sha256"])
    original = load_file(teacher_file)
    w = original.pop(base.EMBED)
    if w.shape != (V, D) or not torch.equal(w[exact], saved["weight"]):
        raise ValueError("Original teacher and validated exact rows changed")
    start = monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    idle = torch.cuda.memory_allocated(device)
    exact_weights = saved["weight"].to(device)
    remaining = w[~exact]
    basis, coeff, group_scales, proof = [], [], [], {}
    for i, group in enumerate(SCRIPTS):
        keep = tags == i
        count = int(keep.sum())
        if count < RANK:
            raise ValueError(f"Too few frozen {group} tokens for its reserved rank")
        b, c, metrics, captured = fit_script(exact_weights, remaining[keep].to(device),
                                              torch.from_numpy(parents[keep]).to(device), saved["scales"][keep].to(device),
                                              saved["coefficients"][keep].to(device), saved["basis"].to(device))
        basis.append(b)
        coeff.append(c)
        group_scales.append(saved["scales"][keep])
        energy, pure_parent, new, prior = metrics
        proof[group] = {"tails": count, "lexical_parent_rows": int(lexical[keep].sum()), "teacher_energy": energy,
                        "pure_parent_residual_energy": pure_parent, "new_error_energy": new, "old_error_energy": prior,
                        "residual_energy_capture_before_BF16": captured,
                        "new_bf16_error_fraction": new / energy, "old_bf16_error_fraction": prior / energy}
        print("Weight-only script group fit", group, count, prior / energy, new / energy, flush=True)
    resident = load_file(before_path / "model.safetensors")
    if resident.keys() != original.keys() or any(not torch.equal(resident[n].view(torch.int16), t.view(torch.int16)) for n, t in original.items()):
        raise ValueError("Unchanged physical body failed audit")
    physical = {"weight": saved["weight"], "basis": torch.stack(basis), "coefficients": torch.cat(coeff),
                "scales": torch.cat(group_scales)}
    WORK.mkdir(parents=True, exist_ok=True)
    for n in (*old.ASSETS, "logical_index.bin"):
        shutil.copyfile(before_path / n, WORK / n)
    if not (WORK / "model.safetensors").exists():
        os.link(before_path / "model.safetensors", WORK / "model.safetensors")
    (WORK / "script_index.bin").write_bytes(encoded_scripts(tags))
    save_file(physical, WORK / "vocabulary.safetensors")
    actual = load_file(WORK / "vocabulary.safetensors")
    total = sum(w.numel() for w in resident.values()) + sum(w.numel() for w in actual.values())
    true_tags = decoded_scripts(WORK)
    reverse = np.argsort(np.concatenate([np.flatnonzero(tags == i) for i in range(N_GROUPS)]))
    if (not np.array_equal(true_tags, tags) or total != plan["parameters"]
            or sha(WORK / "logical_index.bin") != sha(before_path / "logical_index.bin")
            or not torch.equal(actual["scales"][reverse].view(torch.int16), saved["scales"].view(torch.int16))
            or any(not torch.equal(actual[k].view(torch.int16), v.view(torch.int16)) for k, v in physical.items())):
        raise ValueError("New scale / parent identity or physical storage audit failed")
    asset_names = (*old.ASSETS, "model.safetensors", "vocabulary.safetensors", "logical_index.bin", "script_index.bin")
    files = {n: sha(WORK / n) for n in asset_names}
    storage = sum((WORK / n).stat().st_size for n in asset_names[-4:])
    visible_bytes = (Path(plan["models"]["native49k"]["path"]) / "model.safetensors").stat().st_size
    if storage > visible_bytes:
        raise ValueError("Actual tensor storage plus both persisted indices exceeds the native 49k tensor bytes")
    manifest = {"files": files, "parameters": total, "storage_bytes": storage, "rank_each": RANK,
                "group_widths": [proof[k]["tails"] for k in SCRIPTS]}
    base.seal(WORK / "scriptwise_vocabulary.json", manifest)
    result = manifest | {"path": str(WORK), "protocol_sha256": sha(LOCK),
                         "native49k_tensor_storage_bytes": visible_bytes, "weight_residual": proof,
                         "manifest_sha256": sha(WORK / "scriptwise_vocabulary.json"),
                         "original_body_tensor_count": len(original), "physical_shapes": {k: list(v.shape) for k, v in actual.items()},
                         "actual_fit_peak_extra_cuda_bytes": torch.cuda.max_memory_allocated(device) - idle,
                         "observed_build_seconds": monotonic() - start, "parents_scales_exact_rows_bitwise_preserved": True}
    base.seal(out, result)
    print("Scriptwise physical factors written", sha(out), storage, visible_bytes, flush=True)
    return result


class ScriptwiseInput(parent.ParentInput):
    def __init__(self, tensors, logical, parents, sizes):
        super().__init__(tensors, logical, parents)
        ends = np.cumsum([0, *sizes]).tolist()
        self.sections = tuple(zip(ends[:-1], ends[1:], strict=True))

    def forward(self, input_ids):
        slots = self.logical[input_ids.reshape(-1)]
        value = F.embedding(slots.clamp_max(EXACT - 1), self.weight)
        tail = slots - EXACT
        for g, (first, last) in enumerate(self.sections):
            positions = ((tail >= first) & (tail < last)).nonzero().flatten()
            ids = tail[positions]
            principal = F.embedding(self.parents[ids], self.weight)
            residual = F.linear(F.embedding(ids, self.coefficients), self.basis[g].T)
            value.index_copy_(0, positions, torch.addcmul(residual, principal, self.scales[ids, None]))
        return value.view(*input_ids.shape, D)


class ScriptwiseHead(ScriptwiseInput):
    def forward(self, hidden):
        exact = F.linear(hidden, self.weight)
        parts = [exact]
        for g, (first, last) in enumerate(self.sections):
            residual = F.linear(F.linear(hidden, self.basis[g]), self.coefficients[first:last])
            principal = exact.index_select(-1, self.parents[first:last])
            parts.append(torch.addcmul(residual, principal, self.scales[first:last]))
        return torch.cat(parts, dim=-1).index_select(-1, self.logical)


def load_scriptwise(path, device):
    path = Path(path)
    m = base.read(path / "scriptwise_vocabulary.json")
    for name, digest in m["files"].items():
        verify(path / name, digest)
    exact, parents, _ = parent.demux(path)
    tags = decoded_scripts(path)
    sizes = np.bincount(tags, minlength=N_GROUPS).tolist()
    if sizes != m["group_widths"]:
        raise ValueError("Wrong sizes after decoding the compact script tag buffer")
    order = np.concatenate([np.flatnonzero(tags == g) for g in range(N_GROUPS)])
    slots = np.empty(V, dtype=np.int64)
    slots[exact] = np.arange(EXACT)
    slots[np.flatnonzero(~exact)[order]] = EXACT + np.arange(TAIL)
    logical = torch.from_numpy(slots)
    indices = torch.from_numpy(parents[order])
    factors = load_file(path / "vocabulary.safetensors")
    expected_shapes = {"weight": (EXACT, D), "basis": (N_GROUPS, RANK, D), "coefficients": (TAIL, RANK), "scales": (TAIL,)}
    if set(factors) != set(expected_shapes) or any(t.shape != expected_shapes[k] or t.dtype != torch.bfloat16 for k, t in factors.items()):
        raise ValueError("Wrong physical scriptwise BF16 tensors")
    shared = {name: nn.Parameter(t, requires_grad=False) for name, t in factors.items()}
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if (cfg.model_type, cfg.vocab_size, cfg.hidden_size, cfg.tie_word_embeddings) != ("qwen2", V, D, True):
        raise ValueError("Original Qwen vocabulary configuration is required")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    model.set_input_embeddings(ScriptwiseInput(shared, logical, indices, sizes))
    model.set_output_embeddings(ScriptwiseHead(shared, logical, indices, sizes))
    missing, unknown = model.load_state_dict(load_file(path / "model.safetensors"), strict=False, assign=True)
    legal = {f"{p}.{k}" for p in ("model.embed_tokens", "lm_head") for k in shared}
    if set(missing) != legal or unknown or any(p.is_meta for p in model.parameters()):
        raise ValueError(f"Model body does not strictly match the source architecture: {missing}, {unknown}")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device).eval()
    a, b = model.get_input_embeddings(), model.get_output_embeddings()
    if (any(getattr(a, k) is not getattr(b, k) for k in shared) or sum(p.numel() for p in model.parameters()) != m["parameters"]
            or any(p.dtype != torch.bfloat16 for p in model.parameters())):
        raise ValueError("Native embedding and readout have lost exact parameter sharing")
    return model


def segment(plan):
    _, _, vocab, _, _, _ = base.vocabularies()
    byte_forms = {i: base.payload(t) for t, i in vocab.items()}
    tokenizer = Tokenizer.from_file(str(base.SOURCE / "tokenizer.json"))
    cross = old.han.HanExchangeBPE(Path(plan["models"]["cross49k"]["path"]))
    vis, _ = old.load_visible_qwen(Path(plan["models"]["native49k"]["path"]))
    vb = {i: byte_forms[j] for i, j in enumerate(vis.student_to_graph_ids) if j in byte_forms}
    rows, totals = {}, {}
    for d, docs in plan["docs"].items():
        rows[d], count = [], Counter()
        for row in docs:
            text = row["text"]
            original, primitive = base.segment(text, lambda x: tokenizer.encode(x, add_special_tokens=False).ids, byte_forms)
            native, native_ends = base.segment(text, lambda x: vis.encode(x, add_special_tokens=False).ids, vb)
            crossed, cross_ends = base.segment(text, cross.encode, cross.physical_bytes)
            if vis.graph_ids(text) != original:
                raise ValueError("The native 49k comparison does not start from the original graph")
            characters = set(np.cumsum([len(c.encode()) for c in text]).tolist())
            for name, ids, ends in (("teacher", original, primitive), ("native49k", native, native_ends), ("cross49k", crossed, cross_ends)):
                count[name + "_tokens"] += len(ids)
                count[name + "_intra_utf8"] += sum(e not in characters for e in ends[:-1])
            rows[d].append({"id": row["id"], "bytes": row["bytes"], "native49k": native, "cross49k": crossed}
                           | {role: original for role in NATIVE_ROLES})
        totals[d] = dict(count)
    base.seal(ROOT / "segmentation.json", {"protocol_sha256": sha(LOCK), "domains": totals})
    return rows


def score(model, role, rows, boundary, labels, device):
    results = {}
    for d, docs in rows.items():
        results[d] = []
        for doc in docs:
            ids = doc[role]
            x = torch.tensor([[boundary, *ids[:-1]]], device=device)
            y = torch.tensor(ids, device=device)
            h = model.model(x, use_cache=False).last_hidden_state[0]
            nll = []
            for hh, yy in zip(h.split(128), y.split(128), strict=True):
                p = model.lm_head(hh)
                if p.dtype != torch.bfloat16 or p.size(-1) != model.config.vocab_size:
                    raise ValueError("Full BF16 native output tensor was not scored")
                nll.append(F.cross_entropy(p.float(), yy, reduction="none"))
            loss = torch.cat(nll).double().cpu().numpy()
            if not np.isfinite(loss).all():
                raise ValueError("Undefined document loss")
            item = {"id": doc["id"], "bytes": doc["bytes"], "tokens": len(ids), "nll": float(loss.sum())}
            if role in NATIVE_ROLES:
                groups = labels[np.asarray(ids)]
                item["same_id_target_groups"] = {k: {"count": int((groups == i).sum()), "nll": float(loss[groups == i].sum())}
                                                  for i, k in enumerate(TARGET_GROUPS)}
            results[d].append(item)
    return results


def summarize(plan, raw, runtime):
    rng = np.random.default_rng(20261220)
    out = {}
    for domain, docs in plan["docs"].items():
        ids = [x["id"] for x in docs]
        sizes = np.array([x["bytes"] for x in docs])
        outcomes = {k: raw[k][domain] for k in ROLES}
        if any(ids != [x["id"] for x in v] or sizes.tolist() != [x["bytes"] for x in v] for v in outcomes.values()):
            raise ValueError("Arm outputs are not paired on the locked document sequence")
        loss = {k: np.array([x["nll"] for x in v]) for k, v in outcomes.items()}
        pairs = rng.integers(0, len(docs), size=(10000, len(docs)))
        diffs = {}
        for role in ROLES[:-1]:
            difference = loss[CANDIDATE] - loss[role]
            draws = difference[pairs].sum(axis=1) / (log(2) * sizes[pairs].sum(axis=1))
            diffs[role] = {"delta_bpb": float(difference.sum() / (log(2) * sizes.sum())),
                           "ci95_bpb": np.quantile(draws, [.025, .975]).tolist()}
        attribution = {}
        for key in TARGET_GROUPS:
            values = {k: [x["same_id_target_groups"][key] for x in outcomes[k]] for k in NATIVE_ROLES}
            n = np.array([x["count"] for x in values["teacher"]])
            if any(n.tolist() != [x["count"] for x in v] for v in values.values()):
                raise ValueError("Same-ID subgroup differs by role")
            if not n.sum():
                attribution[key] = {"targets": 0}
                continue
            l = {k: np.array([x["nll"] for x in v]) for k, v in values.items()}
            delta = l[CANDIDATE] - l["parent_rank120"]
            valid = n[pairs].sum(axis=1) > 0
            nat_draw = delta[pairs].sum(axis=1)[valid] / n[pairs].sum(axis=1)[valid]
            attribution[key] = {"targets": int(n.sum()), "delta_nats": float(delta.sum()),
                                "ci95_delta_nats_per_target": np.quantile(nat_draw, [.025, .975]).tolist(),
                                "nll_nats_per_target": {k: float(x.sum() / n.sum()) for k, x in l.items()}}
        out[domain] = {"documents": len(docs), "bytes": int(sizes.sum()), "candidate_paired": diffs,
                       "bpb": {k: float(v.sum() / (log(2) * sizes.sum())) for k, v in loss.items()}, "attribution": attribution}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "per_document_sha256": sha(ROOT / "per_document.json"), "arm_stats": runtime, "domains": out,
              "number_of_assessment_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        candidate = export(p, device)
        rows = segment(p)
        exact, _, _ = parent.demux(Path(candidate["path"]))
        labels = np.zeros(V, dtype=np.uint8)
        labels[~exact] = decoded_scripts(Path(candidate["path"])) + 1
        scores, runtime = {}, {}
        for role in ROLES:
            item = candidate if role == CANDIDATE else p["models"][role]
            path = Path(item["path"])
            torch.cuda.empty_cache()
            if role == CANDIDATE:
                model = load_scriptwise(path, device)
            elif role == "parent_rank120":
                model = parent.load_parent_residual(path, device)
            elif role == "old_rank122":
                model = old.load_factorized_qwen(path, device)
            else:
                verify(path / "model.safetensors", item["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            resident = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t = monotonic()
            scores[role] = score(model, role, rows, item.get("boundary_id", 151643), labels, device)
            torch.cuda.synchronize(device)
            runtime[role] = {"parameters": sum(x.numel() for x in model.parameters()), "cuda_resident": resident,
                             "cuda_peak_extra": torch.cuda.max_memory_allocated(device) - resident,
                             "observed_score_seconds": monotonic() - t}
            del model
            print("Scriptwise study scored", role, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "arms": scores})
    summarize(p, scores, runtime)
    print("Completed scriptwise parent comparison", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def probe(gpu):
    c = base.read(ROOT / "construction.json")
    path = Path(c["path"])
    verify(path / "scriptwise_vocabulary.json", c["manifest_sha256"])
    current = AutoTokenizer.from_pretrained(path, local_files_only=True)
    source = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    device = f"cuda:{gpu}"
    proofs = []
    exact, _, _ = parent.demux(path)
    labels = np.zeros(V, dtype=np.uint8)
    labels[~exact] = decoded_scripts(path) + 1
    prompts = (*parent.native_probe.PROMPTS, "海龘罭𠮷曌齉雨。 أضواء متناثرة في الأرجاء، وبالخصوص المساء.")
    with parent.lease(gpu):
        model = load_scriptwise(path, device)
        for text in prompts:
            raw = current(text, return_tensors="pt", add_special_tokens=False)
            ids = raw.input_ids[0].tolist()
            if source(text, add_special_tokens=False).input_ids != ids:
                raise ValueError("Independent native tokenizer differs from the original")
            x = raw.input_ids.to(device)
            attn = raw.attention_mask.to(device)
            prefill = model(x, attention_mask=attn, use_cache=True)
            first = prefill.logits[:, -1].argmax(-1, keepdim=True)
            before = int(prefill.past_key_values.get_seq_length())
            kv = model(first, past_key_values=prefill.past_key_values, use_cache=True)
            full = model(torch.cat((x, first), dim=1), use_cache=False).logits[:, -1:]
            gen = model.generate(x, attention_mask=attn, max_new_tokens=2, do_sample=False)[0, len(ids):].tolist()
            expected = [int(first.item()), int(kv.logits.argmax(-1).item())]
            if (prefill.logits.shape != (1, len(ids), V) or kv.logits.shape != (1, 1, V) or kv.logits.dtype != torch.bfloat16
                    or not torch.isfinite(kv.logits).all() or not torch.isfinite(prefill.logits).all()
                    or before != len(ids) or int(kv.past_key_values.get_seq_length()) != before + 1
                    or not gen or gen != expected[:len(gen)]):
                raise ValueError("Original tokenizer / full BF16 prefill / KV / generate verification failed")
            proofs.append({"prompt": text, "source_ids": ids, "output_ids": gen, "prefill_logits": list(prefill.logits.shape),
                           "cached_logits": list(kv.logits.shape), "cache_length": before + 1,
                           "cache_vs_full_logit_max_abs": float((full.float() - kv.logits.float()).abs().max()),
                           "cache_vs_full_top_1_agree": bool(full.argmax() == kv.logits.argmax()),
                           "prompt_target_groups": dict(zip(TARGET_GROUPS, np.bincount(labels[ids], minlength=4).tolist(), strict=True))})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "probes": proofs})
    print("Strict native scriptwise vocabulary deployment verified", sha(ROOT / "native_probe.json"), flush=True)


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

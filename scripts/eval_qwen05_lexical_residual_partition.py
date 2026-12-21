"""Matched lexical versus nonlexical Other residual geometry at fixed storage."""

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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from scripts import eval_qwen05_exposure_rate_residual as rate_study
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

current, rate, ascii_cal = rate_study.current, rate_study.rate, rate_study.ascii_cal
scriptwise, parent, old, base = rate_study.scriptwise, rate_study.parent, rate_study.old, rate_study.base
V, D, EXACT, TAIL = rate.V, rate.D, rate.EXACT, rate.TAIL
ROOT = rate_study.ROOT.parent / "lexical_residual_partition"
WORK = rate_study.WORK.parent / "lexical_residual_partition"
LOCK = ROOT / "protocol.json"
CANDIDATE, CONTROL = "lexical_partition", "hash_partition"
ROLES = ("teacher", "native49k", "cross49k", "incumbent_cov", "incumbent_static", CONTROL, CANDIDATE)
CORPORA = {"c4": (Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"), 64),
           "wiki_en": rate_study.CORPORA["wiki_en"], "zh": rate_study.CORPORA["zh"], "ar": rate_study.CORPORA["ar"]}
BINS = 16


def freeze():
    if LOCK.exists():
        frozen = base.read(LOCK)
        for f, h in frozen["sources"].items():
            file = Path(f)
            if sha(file) != h and file.name == "protocol.json" and file.with_name("nondeterministic_protocol.json").exists():
                file = file.with_name("nondeterministic_protocol.json")
            verify(file, h)
        return frozen
    previous_file = rate_study.ROOT / "construction.json"
    previous = base.read(previous_file)
    cov_file = current.ROOT / "construction.json"
    cov = base.read(cov_file)
    fit_stats = current.ROOT / "training_moment_receipt.json"
    previous_plan = base.read(rate_study.LOCK)
    verify(rate_study.LOCK, previous["protocol_sha256"])
    verify(current.LOCK, cov["protocol_sha256"])
    verify(fit_stats, cov["calibration_receipt_sha256"])
    prior = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    rows = [r for f in prior for r in old.prior_rows(base.read(f))]
    used_ids = {r["id"] for r in rows}
    starts = {ascii_cal.selection_identity(r["text"]) for r in rows}
    long_lines = {ascii_cal.selection_identity(q) for r in rows for q in r["text"].splitlines() if len(q) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    for domain, (path, limit) in CORPORA.items():
        docs[domain] = []
        source = [json.loads(l) for l in path.read_text().splitlines()]
        def ordering(r):
            return sha256(f"qwen05-lexical-partition-v1/{domain}/{r['id']}".encode()).digest()
        for r in sorted(source, key=ordering):
            text = r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            key = ascii_cal.selection_identity(text)
            if (r["id"] in used_ids or key in starts or len(text.encode()) < 128
                    or text != unicodedata.normalize("NFC", text) or any(x in text for x in special)):
                continue
            if domain == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            if domain in ("zh", "ar") and any(ascii_cal.selection_identity(x) in long_lines for x in text.splitlines() if len(x) >= 48):
                continue
            used_ids.add(r["id"])
            starts.add(key)
            docs[domain].append({"id": r["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[domain]) == limit:
                break
        if len(docs[domain]) != limit:
            raise ValueError(f"Only {len(docs[domain])} new independently eligible {domain} items")
    select_roles = {k: previous_plan["models"][k] for k in ("teacher", "native49k", "cross49k")}
    sources = (Path(__file__), Path(rate_study.__file__), Path(current.__file__), Path(ascii_cal.__file__), Path(rate.__file__),
               Path(scriptwise.__file__), Path(parent.__file__), Path(base.__file__), Path(old.__file__), previous_file, cov_file,
               fit_stats, *prior, *(s[0] for s in CORPORA.values()))
    p = {"roles": list(ROLES), "docs": docs, "sources": {str(f): sha(f) for f in sources},
         "previous_protocol_count": len(prior), "native49k_byte_cap": 803908888,
         "models": select_roles | {"incumbent_cov": cov["models"][current.CANDIDATE],
                                   "incumbent_static": previous["models"][rate_study.CONTROL]},
         "metric_receipt": str(fit_stats), "inherited_frozen_metric_native_positions": 2048,
         "additional_calibration_positions": 0, "additional_fit_student_forwards": 0, "teacher_body_forwards": 0, "model_backward_calls": 0,
         "design": "Only split Other. Label one family if native BPE payload consists of exactly one leading ASCII space then "
                   "an uppercase/lowercase ASCII letter, followed only by letters or internal apostrophes/hyphens, ending in "
                   "a letter. Other tails not meeting the definition use the complementary family. The nonlexical comparator "
                   "chooses exactly the same count of members inside EACH of the five fixed previous rank bins by SHA of the "
                   "native token ID. Both use the same fixed old real hidden moment (M=.5I+.5D*C/tr(C)), matched greedy nested "
                   "residual algorithm in metric coordinates and BF16 refit. Deduct exactly two coefficients from every "
                   "Other tail in every arm and add the second separate Other basis. Encode 2x5 Other, 5 Han and 1 Arabic "
                   "bins in the same packed 4-bit code width. All original ASCII/output offsets, exact input rows, parent maps, "
                   "Han and Arabic factors, and per-logical-row scales/old bias stay unchanged.",
         "criteria": "English lexical grouping beats nonlexical only if BOTH paired 95% upper endpoints <0. Compare the same "
                     "frozen teacher/original 49k and two old artifacts on genuinely new raw text. Chinese and Arabic each require "
                     "paired upper <=.01 BPB versus old static anchor for the guard. One fixed lexical and one fixed hash arm only."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Lexical output residual preregistration", sha(LOCK), {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def labels(codes, ids):
    _, _, vocab, _, _, _ = base.vocabularies()
    surface = {i: base.payload(t) for t, i in vocab.items()}
    english_letters = set(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    matched = np.zeros(len(codes), dtype=bool)
    for k in np.flatnonzero(codes < 5):
        value = surface.get(ids[k], b"")
        matched[k] = (len(value) >= 2 and value[0] == 32 and value[1] in english_letters and value[-1] in english_letters
                      and all(c in english_letters or c in (39, 45) for c in value[2:-1]))
    random = np.zeros(len(codes), dtype=bool)
    counts = []
    for i in range(5):
        pool = np.flatnonzero(codes == i)
        n = int(matched[pool].sum())
        ranked = sorted(pool, key=lambda k: sha256(f"qwen05-word-start-control-v1/{int(ids[k])}".encode()).digest())
        random[ranked[:n]] = True
        counts.append(n)
    if any(x < 207 for x in counts):
        raise ValueError("A frozen lexical rank bin has too little independent weight content to fit")
    return matched, random, counts


def decode(path):
    raw = np.frombuffer((Path(path) / "rate_codes.bin").read_bytes(), dtype=np.uint8)
    code = np.column_stack((raw & 15, raw >> 4)).reshape(-1)
    if len(code) != TAIL:
        raise ValueError("Four-bit partition map is not the original complete tail vocabulary size")
    return code


def scoped_basis(w, parents, scales, row_codes, family, L):
    subsets, whitened = [], []
    widths = [r - 2 for r in rate_study.RANKS]
    for rank, limit in enumerate(widths):
        keep = family & (row_codes == rank)
        x, parent_vec, s = w[keep], parents[keep], scales[keep]
        t = (x.double() - parent_vec.double() * s.double()[:, None]) @ L
        subsets.append((x, parent_vec, s, t))
        whitened.append(t)
    directions = current.greedy_basis(whitened, widths)
    b = torch.linalg.solve_triangular(L.T, directions.T, upper=True).T.contiguous().bfloat16()
    coefficients, audits = [], []
    for width, x in zip(widths, subsets, strict=True):
        raw, p, s, t = x
        restored = b[:width].double() @ L
        c = (t @ torch.linalg.solve(restored @ restored.T, restored).T).bfloat16()
        coefficients.append(c.cpu())
        actual = torch.addcmul(F.linear(c, b[:width].T), p, s[:, None])
        error = raw.double() - actual.double()
        audits.append([float(raw.double().square().sum()), float(error.square().sum()),
                       float((raw.double() @ L).square().sum()), float((error @ L).square().sum())])
    return b.cpu(), coefficients, np.array(audits)


def export(plan, device):
    out_file = ROOT / "construction.json"
    if out_file.exists():
        v = base.read(out_file)
        verify(LOCK, v["protocol_sha256"])
        for arm in v["models"].values():
            verify(Path(arm["path"]) / "ascii_partition.json", arm["manifest_sha256"])
            for f, h in arm["files"].items():
                verify(Path(arm["path"]) / f, h)
        return v
    metric = base.read(Path(plan["metric_receipt"]))
    verify(Path(metric["stats_path"]), metric["stats_sha256"])
    C = load_file(metric["stats_path"])["second_moment"].to(device)
    L = torch.linalg.cholesky(.5 * torch.eye(D, device=device, dtype=torch.float64) + .5 * D * C / C.trace())
    anchor = plan["models"]["incumbent_static"]
    source = Path(anchor["path"])
    verify(source / "ascii_partition.json", anchor["manifest_sha256"])
    for name, h in anchor["files"].items():
        verify(source / name, h)
    old_f = load_file(source / "vocabulary.safetensors")
    oldcal = load_file(source / "ascii_calibration.safetensors")
    exact, original_parents, _ = parent.demux(source)
    prev_codes = rate.code_bins(source)
    initial_order = np.concatenate([np.flatnonzero(prev_codes == i) for i in range(rate.CODE_COUNT)])
    old_inverse = np.argsort(initial_order)
    old_scale = old_f["scales"][old_inverse]
    ids = np.flatnonzero(~exact)
    lexical, hashed, counts = labels(prev_codes, ids)
    selection = prev_codes < 5
    train = plan["models"]["teacher"]
    teacher_file = Path(train["path"]) / "model.safetensors"
    verify(teacher_file, train["model_sha256"])
    teacher = load_file(teacher_file)
    embedding = teacher.pop(base.EMBED)
    body = load_file(source / "model.safetensors")
    if (not torch.equal(embedding[exact].view(torch.int16), old_f["weight"].view(torch.int16)) or set(body) != set(teacher)
            or any(not torch.equal(v.view(torch.int16), body[k].view(torch.int16)) for k, v in teacher.items())):
        raise ValueError("Protected teacher body and teacher exact rows should remain bitwise fixed")
    w = embedding[ids[selection]].to(device)
    parents = old_f["weight"].to(device)[torch.from_numpy(original_parents[selection]).to(device)]
    scales = old_scale[selection].to(device)
    rank_codes = prev_codes[selection]
    old_reference = [old_f[f"coeff{i}"].to(device) for i in range(5)]
    reference_basis = old_f["basis0"].to(device)
    original_data = np.zeros(4, dtype=np.float64)
    for i in range(5):
        m = rank_codes == i
        p = parents[m]
        c = old_reference[i]
        x = w[m]
        est = torch.addcmul(F.linear(c, reference_basis[:c.size(1)].T), p, scales[m, None])
        delta = x.double() - est.double()
        original_data += np.array([float(x.double().square().sum()), float(delta.square().sum()),
                                   float((x.double() @ L).square().sum()), float((delta @ L).square().sum())])
    old_slots = np.frombuffer((source / "removed_padding_bias_ids.bin").read_bytes(), dtype="<u4").astype(np.int64)
    n_bias = oldcal["compact_bias"].numel() + len(old_slots)
    mask = np.ones(n_bias, dtype=bool)
    mask[old_slots] = False
    old_physical_bias = torch.zeros(n_bias, dtype=torch.bfloat16)
    old_physical_bias[mask] = oldcal["compact_bias"]
    bias_logical = torch.zeros(TAIL, dtype=torch.bfloat16)
    bias_logical[initial_order[:n_bias]] = old_physical_bias
    pad_logical = initial_order[old_slots]
    arms = {}
    for arm, family in ((CONTROL, hashed), (CANDIDATE, lexical)):
        t = monotonic()
        base_mem = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        b0, c0, e0 = scoped_basis(w, parents, scales, rank_codes, family[selection], L)
        b1, c1, e1 = scoped_basis(w, parents, scales, rank_codes, ~family[selection], L)
        newcode = prev_codes + 5
        newcode[selection] = prev_codes[selection] + np.where(family[selection], 0, 5)
        if np.any(newcode > 15):
            raise ValueError("Called for extra per-token storage beyond the available 4-bit partition code")
        order = np.concatenate([np.flatnonzero(newcode == i) for i in range(BINS)])
        inverse = np.argsort(order)
        sizes = np.bincount(newcode, minlength=BINS).tolist()
        fresh_slots = np.sort(inverse[pad_logical])
        retained = np.ones(n_bias, dtype=bool)
        retained[fresh_slots] = False
        material = {"weight": old_f["weight"], "scales": old_scale[order], "basis0": b0, "basis1": b1,
                    "basis2": old_f["basis1"], "basis3": old_f["basis2"]}
        material |= {f"coeff{i}": tensor for i, tensor in enumerate((*c0, *c1))}
        material |= {f"coeff{i+5}": old_f[f"coeff{i}"] for i in range(5, 11)}
        out = WORK / arm
        out.mkdir(parents=True, exist_ok=True)
        for f in (*old.ASSETS, "logical_index.bin"):
            shutil.copyfile(source / f, out / f)
        if not (out / "model.safetensors").exists():
            os.link(source / "model.safetensors", out / "model.safetensors")
        save_file(material, out / "vocabulary.safetensors")
        save_file({"theta": oldcal["theta"], "compact_bias": bias_logical[order[:n_bias]][retained]}, out / "ascii_calibration.safetensors")
        arr = newcode.reshape(-1, 2)
        (out / "rate_codes.bin").write_bytes((arr[:, 0] | arr[:, 1] << 4).tobytes())
        (out / "removed_padding_bias_ids.bin").write_bytes(fresh_slots.astype("<u4").tobytes())
        tensors = load_file(out / "vocabulary.safetensors")
        calbits = load_file(out / "ascii_calibration.safetensors")
        physical_slot_bias = torch.zeros(n_bias, dtype=torch.bfloat16)
        physical_slot_bias[retained] = calbits["compact_bias"]
        restored = torch.zeros(TAIL, dtype=torch.bfloat16)
        restored[order[:n_bias]] = physical_slot_bias
        files = ("model.safetensors", "vocabulary.safetensors", "ascii_calibration.safetensors", "logical_index.bin", "rate_codes.bin", "removed_padding_bias_ids.bin")
        parameters = sum(t.numel() for t in (*body.values(), *tensors.values(), *calbits.values()))
        actual_bytes = sum((out / n).stat().st_size for n in files)
        stable = {"basis2": old_f["basis1"], "basis3": old_f["basis2"], "weight": old_f["weight"]} | {f"coeff{i+5}": old_f[f"coeff{i}"] for i in range(5,11)}
        if (not np.array_equal(decode(out), newcode) or not torch.equal(tensors["scales"][inverse].view(torch.int16), old_scale.view(torch.int16))
                or not torch.equal(calbits["theta"].view(torch.int16), oldcal["theta"].view(torch.int16))
                or not torch.equal(restored.view(torch.int16), bias_logical.view(torch.int16))
                or any(not torch.equal(x.view(torch.int16), tensors[k].view(torch.int16)) for k, x in stable.items())
                or actual_bytes > plan["native49k_byte_cap"]):
            raise ValueError("Exact-script physical factors, ASCII map, storage budget, or native order changed")
        manifest = {"path": str(out), "parameters": parameters, "bytes": actual_bytes, "physical_group_sizes": sizes,
                    "ascii_group_sha256": anchor["ascii_group_sha256"],
                    "files": {f: sha(out / f) for f in (*old.ASSETS, *files)}}
        base.seal(out / "lexical_partition.json", manifest)
        weight_error = e0.sum(0) + e1.sum(0)
        arms[arm] = manifest | {"manifest_sha256": sha(out / "lexical_partition.json"),
                      "extra_fit_cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(device) - base_mem,
                      "observed_export_elapsed_seconds": monotonic() - t,
                      "metric_error_common_basis_before": float(original_data[3] / original_data[2]),
                      "metric_error_after": float(weight_error[3] / weight_error[2]),
                      "metric_error_lexical_first_candidate_group": float(e0.sum(0)[3] / e0.sum(0)[2]),
                      "metric_error_second_candidate_group": float(e1.sum(0)[3] / e1.sum(0)[2]),
                      "euclidean_error_before": float(original_data[1] / original_data[0]),
                      "euclidean_error_after": float(weight_error[1] / weight_error[0]),
                      "first_family_overlap_with_true_word_start": int((family & lexical).sum())}
        print("Finished physical lexical partition", arm, parameters, actual_bytes, arms[arm]["metric_error_after"], flush=True)
    if len({a["bytes"] for a in arms.values()}) != 1 or len({a["parameters"] for a in arms.values()}) != 1:
        raise ValueError("The exact code- and group-matched arms must have identical physical bytes and parameters")
    pair = {"protocol_sha256": sha(LOCK), "models": arms, "initial_lexical_count_per_rank": counts,
            "original_other_widths": rate_study.RANKS, "new_actual_other_widths": [x - 2 for x in rate_study.RANKS],
            "inherited_metric_file_sha256": metric["stats_sha256"], "no_new_calibration_forwards": True,
            "unchanged_logical_row_parent_scale_bias_and_ASCII_theta_bitwise": True}
    base.seal(out_file, pair)
    print("Matched lexical family physical construction saved", sha(out_file), flush=True)
    return pair


class LexicalHead(ascii_cal.PartitionHead):
    def unmodified_head(self, hidden):
        exact = F.linear(hidden, self.weight)
        projected = [F.linear(hidden, getattr(self, f"basis{i}")) for i in range(4)]
        parts = [exact]
        for code, first, last in self.bins:
            coeff = getattr(self, f"coeff{code}")
            residual = F.linear(projected[code // 5][..., :coeff.size(1)], coeff)
            result = torch.addcmul(residual, exact.index_select(-1, self.parents[first:last]), self.scales[first:last])
            if code < 15:
                result = result + self.filled_moment_bias[first:last]
            parts.append(result)
        return torch.cat(parts, dim=-1).index_select(-1, self.logical)


def load_lexical(path, device):
    path = Path(path)
    manifest = base.read(path / "lexical_partition.json")
    for name, fingerprint in manifest["files"].items():
        verify(path / name, fingerprint)
    marked = decode(path)
    group_sizes = np.bincount(marked, minlength=BINS).tolist()
    if group_sizes != manifest["physical_group_sizes"]:
        raise ValueError("Physical lexical group sizes disagree with native indexed layout")
    exact, parent_ids, _ = parent.demux(path)
    order = np.concatenate([np.flatnonzero(marked == i) for i in range(BINS)])
    physical = np.empty(V, dtype=np.int64)
    physical[exact] = np.arange(EXACT)
    physical[np.flatnonzero(~exact)[order]] = EXACT + np.arange(TAIL)
    slots, parents = torch.from_numpy(physical), torch.from_numpy(parent_ids[order])
    state = load_file(path / "vocabulary.safetensors")
    shared = {k: nn.Parameter(v, requires_grad=False) for k, v in state.items()}
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if (config.model_type, config.vocab_size, config.hidden_size, config.tie_word_embeddings) != ("qwen2", V, D, True):
        raise ValueError("Expected the original native, tied Qwen vocabulary")
    weights = load_file(path / "ascii_calibration.safetensors")
    pad = np.frombuffer((path / "removed_padding_bias_ids.bin").read_bytes(), dtype="<u4").astype(np.int64)
    ascii_groups = ascii_cal.word_index(exact)
    if sha256(ascii_groups.tobytes()).hexdigest() != manifest["ascii_group_sha256"]:
        raise ValueError("Immutable learned ASCII surface partition changed")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model.set_input_embeddings(rate.RateInput(shared, slots, parents, group_sizes))
    model.set_output_embeddings(LexicalHead(shared, slots, parents, group_sizes, weights["compact_bias"], pad,
                                           weights["theta"], ascii_groups))
    missing, extra = model.load_state_dict(load_file(path / "model.safetensors"), assign=True, strict=False)
    expected = {f"{side}.{k}" for side in ("model.embed_tokens", "lm_head") for k in shared}
    expected |= {"lm_head.moment_bias", "lm_head.partition_params"}
    if set(missing) != expected or extra or any(w.is_meta for w in model.parameters()):
        raise ValueError(f"Native model weight shape mismatch: {missing}, {extra}")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device).eval()
    a, b = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(q.numel() for q in model.parameters()) != manifest["parameters"]
            or any(q.dtype != torch.bfloat16 for q in model.parameters())
            or not all(getattr(a, k) is getattr(b, k) for k in shared)):
        raise ValueError("Native lexical Qwen lost shared BF16 factors or its real physical budget")
    return model


def compare(plan, data, time):
    rng = np.random.default_rng(20261226)
    output = {}
    for domain, docs in plan["docs"].items():
        ids = [r["id"] for r in docs]
        sizes = np.array([r["bytes"] for r in docs])
        rows = {k: v[domain] for k, v in data.items()}
        if any(ids != [r["id"] for r in v] or sizes.tolist() != [r["bytes"] for r in v] for v in rows.values()):
            raise ValueError("Paired actual original-text cohorts no longer match")
        losses = {k: np.array([r["nll"] for r in v]) for k, v in rows.items()}
        boot = rng.integers(0, len(docs), (10000, len(docs)))
        units = log(2) * sizes[boot].sum(axis=1)
        pairs = {}
        for arm in (CANDIDATE, CONTROL):
            pairs[arm] = {}
            for reference in ROLES:
                if reference == arm:
                    continue
                delta = losses[arm] - losses[reference]
                pairs[arm][reference] = {"point_delta_bpb": float(delta.sum() / (log(2) * sizes.sum())),
                                         "ci95_bpb": np.quantile(delta[boot].sum(axis=1) / units, [.025, .975]).tolist()}
        attribution = {}
        names = ("exact", "lexical_word_start_Other", "remaining_Other", "Han_or_Arabic_tail")
        for key, label in zip(scriptwise.TARGET_GROUPS, names, strict=True):
            measure = {k: [r["same_id_target_groups"][key] for r in rows[k]]
                       for k in ("teacher", "incumbent_static", CANDIDATE, CONTROL)}
            ns = [r["count"] for r in measure["teacher"]]
            if any(ns != [r["count"] for r in sequence] for sequence in measure.values()):
                raise ValueError("True lexical same-token target coordinate differs across scorer arms")
            attribution[label] = {"targets": sum(ns), "nll": {k: sum(x["nll"] for x in a) for k, a in measure.items()}}
        output[domain] = {"documents": len(docs), "utf8_bytes": int(sizes.sum()), "paired_bpb": pairs,
                          "bpb": {k: float(x.sum() / (log(2) * sizes.sum())) for k, x in losses.items()},
                          "native_lexical_target_groups": attribution}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": output, "runtime": time,
              "native_assessment_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Independent same-budget lexical partition result", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        built = export(p, device)
        encoded = rate.encodings(p)
        prior = Path(p["models"]["incumbent_static"]["path"])
        exact, _, _ = parent.demux(prior)
        old_codes = rate.code_bins(prior)
        lex, _, _ = labels(old_codes, np.flatnonzero(~exact))
        groups = np.zeros(V, dtype=np.uint8)
        groups[~exact] = np.where(old_codes >= 5, 3, np.where(lex, 1, 2))
        all_arms, timing = {}, {}
        for name in ROLES:
            entry = built["models"][name] if name in (CANDIDATE, CONTROL) else p["models"][name]
            folder = Path(entry["path"])
            torch.cuda.empty_cache()
            if name in (CANDIDATE, CONTROL):
                verify(folder / "lexical_partition.json", entry["manifest_sha256"])
                model = load_lexical(folder, device)
            elif name in ("incumbent_cov", "incumbent_static"):
                verify(folder / "ascii_partition.json", entry["manifest_sha256"])
                model = ascii_cal.load_ascii(folder, device)
            else:
                verify(folder / "model.safetensors", entry["model_sha256"])
                model = load_checkpoint(folder, device)
            torch.cuda.synchronize(device)
            idle = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t = monotonic()
            role = name if name in ("cross49k", "native49k") else "teacher"
            all_arms[name] = scriptwise.score(model, role, encoded, entry.get("boundary_id", 151643), groups, device)
            torch.cuda.synchronize(device)
            timing[name] = {"actual_runtime_parameters": sum(q.numel() for q in model.parameters()), "resident_cuda_bytes": idle,
                            "malloc_peak_extra_cuda_bytes": torch.cuda.max_memory_allocated(device) - idle,
                            "observed_seconds": monotonic() - t}
            del model
            print("Scored physical lexical same-text comparison", name, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "models": all_arms})
    compare(p, all_arms, timing)


@torch.inference_mode()
def probe(gpu):
    d = base.read(ROOT / "construction.json")
    item = d["models"][CANDIDATE]
    path = Path(item["path"])
    verify(path / "lexical_partition.json", item["manifest_sha256"])
    a = AutoTokenizer.from_pretrained(path, local_files_only=True)
    original = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    device = f"cuda:{gpu}"
    probes = []
    with parent.lease(gpu):
        model = load_lexical(path, device)
        unaffected = torch.ones(V, dtype=torch.bool, device=device)
        unaffected[model.lm_head.eligible] = False
        for text in (*parent.native_probe.PROMPTS, "The corporation negotiated renewable electricity rates for laboratory staff."):
            batch = a(text, add_special_tokens=False, return_tensors="pt")
            ids = batch.input_ids[0].tolist()
            if ids != original(text, add_special_tokens=False).input_ids:
                raise ValueError("Original full vocabulary input token IDs changed")
            x = batch.input_ids.to(device)
            attn = batch.attention_mask.to(device)
            first = model(x, attention_mask=attn, output_hidden_states=True, use_cache=True)
            before_ascii = model.lm_head.unmodified_head(first.hidden_states[-1])
            if not torch.equal(before_ascii[..., unaffected].view(torch.int16), first.logits[..., unaffected].view(torch.int16)):
                raise ValueError("Frozen ASCII calibration altered some noneligible logits")
            front = first.logits[:, -1].argmax(-1, keepdim=True)
            n = int(first.past_key_values.get_seq_length())
            cached = model(front, past_key_values=first.past_key_values, use_cache=True)
            full = model(torch.cat((x, front), dim=1), use_cache=False).logits[:, -1:]
            gen = model.generate(x, attention_mask=attn, max_new_tokens=2, do_sample=False)[0, n:].tolist()
            expected = [int(front.item()), int(cached.logits.argmax().item())]
            if (first.logits.shape != (1, n, V) or cached.logits.shape != (1, 1, V) or first.logits.dtype != torch.bfloat16
                    or n != len(ids) or cached.past_key_values.get_seq_length() != n + 1 or not gen or gen != expected[:len(gen)]):
                raise ValueError("Original-tokenizer full BF16 logits or native greedy/cache functionality failed")
            probes.append({"prompt": text, "native_ids": ids, "native_shape": list(first.logits.shape), "generated_ids": gen,
                           "noncalibrated_logits_bitwise_unchanged": True,
                           "native_cache_vs_full_same_top1": bool(full.argmax() == cached.logits.argmax()),
                           "native_cache_vs_full_max_logit_difference": float((full.float() - cached.logits.float()).abs().max()),
                           "native_final_log_partition_max_delta_BF16": float((torch.logsumexp(first.logits.float(), dim=-1)
                                                         - torch.logsumexp(before_ascii.float(), dim=-1)).abs().max())})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "native_probes": probes})
    print("Independent lexical-partition full native generation", sha(ROOT / "native_probe.json"), flush=True)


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

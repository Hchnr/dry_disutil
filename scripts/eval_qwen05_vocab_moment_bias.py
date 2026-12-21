"""Replace one residual coefficient with a zero-text readout moment correction."""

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

from scripts import eval_qwen05_rate_distortion_vocabulary as rate
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

scriptwise, parent, old, base = rate.scriptwise, rate.parent, rate.old, rate.base
V, D, EXACT, TAIL = rate.V, rate.D, rate.EXACT, rate.TAIL
CANDIDATE = "moment_bias"
ARMS = ("zero_bias", "shuffled_bias", CANDIDATE)
ROLES = ("teacher", "native49k", "cross49k", "scriptwise118", "variable_rank", *ARMS)
ROOT = rate.ROOT.parent / "vocab_moment_bias"
WORK = rate.WORK.parent / "vocab_moment_bias"
LOCK = ROOT / "protocol.json"
CAP = log(4.)
DOCS_PER_DOMAIN = 32
CORPORA = {"c4": old.CORPORA["c4"], "zh": Path("data/opus100_envelope_validation/zh.jsonl"),
           "ar": Path("data/opus100_envelope_validation/ar.jsonl")}


def freeze():
    if LOCK.exists():
        protocol = base.read(LOCK)
        for name, digest in protocol["source_files"].items():
            verify(Path(name), digest)
        return protocol
    reference_file = rate.ROOT / "construction.json"
    anchor = base.read(reference_file)
    verify(rate.LOCK, anchor["protocol_sha256"])
    start = base.read(rate.LOCK)
    prior = sorted(p for p in base.ROOT.rglob("protocol.json") if ROOT not in p.parents)
    items = [r for f in prior for r in old.prior_rows(base.read(f))]

    def norm(text):
        return old.han.audit.normalize(text.encode()[:128].decode(errors="ignore"))

    seen_ids = {x["id"] for x in items}
    seen_text = {norm(x["text"]) for x in items}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    for domain, corpus in CORPORA.items():
        entries = [json.loads(line) for line in corpus.read_text().splitlines()]
        docs[domain] = []
        def sort_key(x):
            return sha256(f"qwen05-vocab-moment-bias-v1/{domain}/{x['id']}".encode()).digest()
        for row in sorted(entries, key=sort_key):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            key = norm(text)
            if row["id"] in seen_ids or key in seen_text or len(text.encode()) < 128:
                continue
            if text != unicodedata.normalize("NFC", text) or any(x in text for x in special):
                continue
            if domain == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            docs[domain].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            seen_ids.add(row["id"])
            seen_text.add(key)
            if len(docs[domain]) == DOCS_PER_DOMAIN:
                break
        if len(docs[domain]) != DOCS_PER_DOMAIN:
            raise ValueError(f"Expected {DOCS_PER_DOMAIN} unused eligible documents in {domain}, found {len(docs[domain])}")
    files = (Path(__file__), Path(rate.__file__), Path(scriptwise.__file__), Path(parent.__file__), Path(old.__file__),
             Path(base.__file__), reference_file, *prior, *CORPORA.values(), *(base.SOURCE / n for n in old.ASSETS),
             Path("data/opus100_envelope_validation/manifest.json"))
    protocol = {"roles": list(ROLES), "models": start["models"] | {"variable_rank": anchor}, "docs": docs,
                "source_files": {str(p): sha(p) for p in files}, "old_protocols_examined": len(prior),
                "stored_parameter_count": anchor["parameters"], "maximum_bytes": start["weight_and_binary_index_byte_cap"],
                "assessment_sources": {k: str(v) for k, v in CORPORA.items()},
                "abs_logit_bias_cap_nats_before_rounding": CAP, "construction_text_tokens": 0,
                "construction_teacher_forwards": 0, "construction_backward_calls": 0,
                "rule": "Keep original body, exact rows, parents, scales, rank assignments and all Arabic effects. In each non-Arabic "
                        "tail rank bin exchange exactly one BF16 coefficient per row for one BF16 output bias. Form the projection "
                        "row from its unchanged parent and shortened, otherwise bitwise kept BF16 coefficients. The unnormalized "
                        "lognormal mass proxy under h=diag(final_RMS_gain)z, z~N(0,I), gives b=0.5(||g*w_source||^2-||g*w_short||^2). "
                        "Prespecify symmetric clipping in [-ln4,ln4] and round to BF16. No active data, hidden activation or model "
                        "scores in fit. Controls use all-zero offsets or fixed half-rotation inside each rank and source-ID quartile, "
                        "which preserves the multiset of physically persisted offsets over these stratified bins."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, protocol)
    print("Moment-correction experiment frozen", sha(LOCK), anchor["parameters"], flush=True)
    return base.read(LOCK)


def shuffled_block(x):
    shifted = []
    for part in x.tensor_split(4):
        shifted.append(part.roll(shifts=(max(1, part.numel() // 2) if part.numel() else 0)))
    return torch.cat(shifted)


def build_biases(plan, device):
    construction = ROOT / "construction.json"
    if construction.exists():
        previous = base.read(construction)
        verify(LOCK, previous["protocol_sha256"])
        for a, v in previous["models"].items():
            for n, digest in v["files"].items():
                verify(Path(v["path"]) / n, digest)
        return previous
    anchor = plan["models"]["variable_rank"]
    source = Path(anchor["path"])
    for n, h in anchor["files"].items():
        verify(source / n, h)
    verify(source / "rate_vocabulary.json", anchor["manifest_sha256"])
    prior_w = load_file(source / "vocabulary.safetensors")
    exact, parents, _ = parent.demux(source)
    codes = rate.code_bins(source)
    order = np.concatenate([np.flatnonzero(codes == i) for i in range(rate.CODE_COUNT)])
    widths = np.bincount(codes, minlength=rate.CODE_COUNT).tolist()
    starts = np.cumsum([0, *widths]).tolist()
    teacher_record = plan["models"]["teacher"]
    teacher_file = Path(teacher_record["path"]) / "model.safetensors"
    verify(teacher_file, teacher_record["model_sha256"])
    true = load_file(teacher_file)
    all_rows = true.pop(base.EMBED)
    norm_gains = true["model.norm.weight"].to(device).double()
    if all_rows.shape != (V, D) or not torch.equal(all_rows[exact], prior_w["weight"]):
        raise ValueError("Original exact vocabulary weight audit failed")
    body = load_file(source / "model.safetensors")
    if set(body) != set(true) or any(not torch.equal(value.view(torch.int16), body[k].view(torch.int16)) for k, value in true.items()):
        raise ValueError("Prior model does not have the exact frozen teacher body")
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    E = prior_w["weight"].to(device)
    tail = all_rows[~exact]
    corrected_factors = dict(prior_w)
    intended, shuffled, stats = [], [], {}
    for code in range(rate.AR):
        start, end = starts[code:code+2]
        ids = order[start:end]
        coef = prior_w[f"coeff{code}"][:, :-1].contiguous()
        corrected_factors[f"coeff{code}"] = coef
        b = prior_w[f"basis{code // len(rate.RANKS)}"][:coef.size(1)].to(device).double()
        unbounded, energy = [], []
        for teacher, index, scale, c in zip(tail[ids].split(4096), np.array_split(parents[ids], [i for i in range(4096, len(ids), 4096)]),
                                             prior_w["scales"][start:end].split(4096), coef.split(4096), strict=True):
            raw = teacher.to(device).double()
            idx = torch.from_numpy(index).to(device)
            approx = E[idx].double() * scale.to(device).double()[:, None] + c.to(device).double() @ b
            original = (raw * norm_gains).square().sum(dim=-1)
            fitted = (approx * norm_gains).square().sum(dim=-1)
            unbounded.append(.5 * (original - fitted).cpu())
            energy.append(torch.stack((original, fitted), dim=1).cpu())
        proposal = torch.cat(unbounded)
        mass = torch.cat(energy)
        offset = proposal.clamp(-CAP, CAP).bfloat16()
        control = shuffled_block(offset)
        if not torch.equal(offset.sort().values, control.sort().values):
            raise ValueError("Matched control offsets may not change per-rank dose")
        intended.append(offset)
        shuffled.append(control)
        stats[str(code)] = {"rows": len(offset), "teacher_norm_gain_weighted_square_mean": float(mass[:, 0].mean()),
                            "compressed_norm_gain_weighted_square_mean": float(mass[:, 1].mean()),
                            "nonzero_bias_fraction": float((offset != 0).double().mean()),
                            "clipped_fraction": float((proposal.abs() > CAP).double().mean()),
                            "intended_bias_quantiles": torch.quantile(offset.float(), torch.tensor([0., .1, .5, .9, 1.])).tolist(),
                            "retained_proxy_log_mass_rmse": float(((proposal - offset.double()).square().mean()).sqrt()),
                            "zero_bias_proxy_log_mass_rmse": float(proposal.square().mean().sqrt()),
                            "permuted_bias_proxy_log_mass_rmse": float(((proposal - control.double()).square().mean()).sqrt())}
    values = {CANDIDATE: torch.cat(intended), "shuffled_bias": torch.cat(shuffled), "zero_bias": torch.zeros_like(torch.cat(intended))}
    WORK.mkdir(parents=True, exist_ok=True)
    shared_file = WORK / "shared_shortened.safetensors"
    save_file(corrected_factors, shared_file)
    if not torch.equal(corrected_factors["coeff10"], prior_w["coeff10"]) or not torch.equal(corrected_factors["basis2"], prior_w["basis2"]):
        raise ValueError("Protected Arabic factors changed")
    result = {}
    for arm in ARMS:
        out = WORK / arm
        out.mkdir(parents=True, exist_ok=True)
        for f in (*old.ASSETS, "logical_index.bin", "rate_codes.bin"):
            shutil.copyfile(source / f, out / f)
        for fn, link in (("model.safetensors", source / "model.safetensors"), ("vocabulary.safetensors", shared_file)):
            if not (out / fn).exists():
                os.link(link, out / fn)
        save_file({"bias": values[arm]}, out / "readout_bias.safetensors")
        readout = load_file(out / "readout_bias.safetensors")["bias"]
        read_factor = load_file(out / "vocabulary.safetensors")
        params = sum(t.numel() for t in body.values()) + sum(t.numel() for t in read_factor.values()) + readout.numel()
        tracked = ("model.safetensors", "vocabulary.safetensors", "readout_bias.safetensors", "logical_index.bin", "rate_codes.bin")
        size = sum((out / k).stat().st_size for k in tracked)
        if (params != plan["stored_parameter_count"] or size > plan["maximum_bytes"]
                or not torch.equal(readout.view(torch.int16), values[arm].view(torch.int16))
                or any(not torch.equal(read_factor[k].view(torch.int16), t.view(torch.int16)) for k, t in corrected_factors.items())):
            raise ValueError("Readout-only control left the declared exact parameter/byte budget or changed saved factors")
        files = {n: sha(out / n) for n in (*old.ASSETS, *tracked)}
        manifest = {"files": files, "parameters": params, "total_binary_bytes": size, "group_counts": widths,
                    "native_logits": V, "bias_rows": readout.numel()}
        base.seal(out / "moment_vocabulary.json", manifest)
        result[arm] = manifest | {"path": str(out), "storage_manifest_sha256": sha(out / "moment_vocabulary.json")}
    lock = {"protocol_sha256": sha(LOCK), "models": result, "norm_gain_parameter": "model.norm.weight",
            "norm_gain_sha256": sha256(true["model.norm.weight"].view(torch.int16).contiguous().numpy().tobytes()).hexdigest(),
            "frozen_body_tensors": len(body), "replaced_coefficients_per_non_arabic_tail_row": 1,
            "arabic_rows_and_exact_weights_bitwise_retained": True, "weight_only_bias_diagnostics_by_old_rank": stats,
            "fit_peak_increment_cuda_bytes": torch.cuda.max_memory_allocated(device) - before}
    base.seal(construction, lock)
    print("Physical solved/zero/permuted moment corrections", sha(construction), {k: v["total_binary_bytes"] for k, v in result.items()}, flush=True)
    return lock


class MomentHead(rate.RateHead):
    def __init__(self, tensors, logical, parents, counts, bias):
        super().__init__(tensors, logical, parents, counts)
        self.readout_bias = nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        exact = F.linear(x, self.weight)
        projected = [F.linear(x, getattr(self, f"basis{k}")) for k in range(3)]
        bins = [exact]
        for code, first, last in self.bins:
            coef = getattr(self, f"coeff{code}")
            residual = F.linear(projected[code // len(rate.RANKS)][..., :coef.size(1)], coef)
            principal = exact.index_select(-1, self.parents[first:last])
            tail = torch.addcmul(residual, principal, self.scales[first:last])
            if code < rate.AR:
                tail = tail + self.readout_bias[first:last]
            bins.append(tail)
        return torch.cat(bins, dim=-1).index_select(-1, self.logical)


def load_moment_model(path, device):
    path = Path(path)
    p = base.read(path / "moment_vocabulary.json")
    for f, h in p["files"].items():
        verify(path / f, h)
    exact, parents, _ = parent.demux(path)
    codes = rate.code_bins(path)
    sizes = np.bincount(codes, minlength=rate.CODE_COUNT).tolist()
    if sizes != p["group_counts"]:
        raise ValueError("Original mixed-rank code inventory changed")
    order = np.concatenate([np.flatnonzero(codes == i) for i in range(rate.CODE_COUNT)])
    slots = np.empty(V, dtype=np.int64)
    slots[exact] = np.arange(EXACT)
    slots[np.flatnonzero(~exact)[order]] = EXACT + np.arange(TAIL)
    logical = torch.from_numpy(slots)
    indices = torch.from_numpy(parents[order])
    material = load_file(path / "vocabulary.safetensors")
    readout = load_file(path / "readout_bias.safetensors")["bias"]
    shapes = {"weight": (EXACT, D), "scales": (TAIL,), "basis0": (rate.RANKS[-1], D), "basis1": (rate.RANKS[-1], D),
              "basis2": (rate.ARABIC_RANK, D), "coeff10": (sizes[-1], rate.ARABIC_RANK)}
    shapes.update({f"coeff{i}": (sizes[i], rate.RANKS[i % 5] - 1) for i in range(rate.AR)})
    if (set(shapes) != set(material) or any(t.shape != shapes[k] or t.dtype != torch.bfloat16 for k, t in material.items())
            or readout.numel() != sum(sizes[:rate.AR]) or readout.dtype != torch.bfloat16):
        raise ValueError("Moment correction carrier did not exactly exchange one BF16 coefficient for one BF16 bias")
    shared = {k: nn.Parameter(v, requires_grad=False) for k, v in material.items()}
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if (cfg.model_type, cfg.vocab_size, cfg.hidden_size, cfg.tie_word_embeddings) != ("qwen2", V, D, True):
        raise ValueError("Original Qwen architecture and tokenizer vocabulary are required")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    model.set_input_embeddings(rate.RateInput(shared, logical, indices, sizes))
    model.set_output_embeddings(MomentHead(shared, logical, indices, sizes, readout))
    missing, extra = model.load_state_dict(load_file(path / "model.safetensors"), assign=True, strict=False)
    allowed = {f"{location}.{k}" for location in ("model.embed_tokens", "lm_head") for k in shared} | {"lm_head.readout_bias"}
    if set(missing) != allowed or extra or any(param.is_meta for param in model.parameters()):
        raise ValueError(f"Unexpected full native model parameter coordinates: {missing}, {extra}")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device).eval()
    a, b = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(t.numel() for t in model.parameters()) != p["parameters"] or any(t.dtype != torch.bfloat16 for t in model.parameters())
            or any(getattr(a, k) is not getattr(b, k) for k in shared)):
        raise ValueError("Native embedding and readout failed exact BF16 parameter sharing")
    return model


def summarize(protocol, scores, runtime):
    result = {}
    rng = np.random.default_rng(20261221)
    for domain, docs in protocol["docs"].items():
        bytecounts = np.array([r["bytes"] for r in docs])
        ids = [r["id"] for r in docs]
        rows = {k: scores[k][domain] for k in ROLES}
        if any([r["id"] for r in group] != ids or [r["bytes"] for r in group] != bytecounts.tolist() for group in rows.values()):
            raise ValueError("Actual physical scoring arms must match frozen document coordinates")
        N = {k: np.array([x["nll"] for x in group]) for k, group in rows.items()}
        draw = rng.integers(0, len(docs), (10000, len(docs)))
        units = log(2) * bytecounts[draw].sum(axis=1)
        pairs = {}
        for model in ARMS:
            pairs[model] = {}
            for ref in ROLES:
                if ref == model:
                    continue
                delta = N[model] - N[ref]
                pairs[model][ref] = {"delta_bpb": float(delta.sum() / (log(2) * bytecounts.sum())),
                                     "ci95_bpb": np.quantile(delta[draw].sum(axis=1) / units, [.025, .975]).tolist()}
        groups = {}
        for g in scriptwise.TARGET_GROUPS:
            arms = {k: [r["same_id_target_groups"][g] for r in rows[k]] for k in ARMS}
            counts = np.array([r["count"] for r in arms["zero_bias"]])
            if any(counts.tolist() != [x["count"] for x in value] for value in arms.values()):
                raise ValueError("Target decomposition model IDs do not pair")
            nll = {k: np.array([r["nll"] for r in a]) for k, a in arms.items()}
            draws = counts[draw].sum(axis=1)
            valid = draws > 0
            groups[g] = {"targets": int(counts.sum()), "total_nll_by_arm": {k: float(v.sum()) for k, v in nll.items()},
                         "candidate_vs_zero_ci95_nats_per_target": np.quantile((nll[CANDIDATE] - nll["zero_bias"])[draw].sum(axis=1)[valid] / draws[valid], [.025, .975]).tolist() if valid.any() else None}
        result[domain] = {"docs": len(docs), "bytes": int(bytecounts.sum()), "bpb": {k: float(v.sum() / (log(2) * bytecounts.sum())) for k, v in N.items()},
                          "paired_bpb": pairs, "native_target_groups": groups}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "native_forward_calls": len(ROLES) * sum(map(len, protocol["docs"].values())),
              "domains": result, "runtime": runtime})


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        work = build_biases(plan, device)
        encoded = rate.encodings(plan)
        role_path = Path(plan["models"]["scriptwise118"]["path"])
        exact, _, _ = parent.demux(role_path)
        label = np.zeros(V, dtype=np.uint8)
        label[~exact] = scriptwise.decoded_scripts(role_path) + 1
        scores, runtime = {}, {}
        for role in ROLES:
            info = work["models"][role] if role in ARMS else plan["models"][role]
            path = Path(info["path"])
            torch.cuda.empty_cache()
            if role in ARMS:
                model = load_moment_model(path, device)
            elif role == "variable_rank":
                model = rate.load_rate_model(path, device)
            elif role == "scriptwise118":
                model = scriptwise.load_scriptwise(path, device)
            else:
                verify(path / "model.safetensors", info["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            idle = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t = monotonic()
            coordinate = role if role in ("native49k", "cross49k") else "teacher"
            scores[role] = scriptwise.score(model, coordinate, encoded, info.get("boundary_id", 151643), label, device)
            torch.cuda.synchronize(device)
            runtime[role] = {"params": sum(t.numel() for t in model.parameters()), "cuda_resident_bytes": idle,
                             "cuda_peak_extra": torch.cuda.max_memory_allocated(device) - idle, "wall_seconds": monotonic() - t}
            del model
            print("Scored native moment control and original strings", role, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "all_arms": scores})
    summarize(plan, scores, runtime)
    print("Final native moment-correction comparison", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def probe(gpu):
    receipt = base.read(ROOT / "construction.json")
    teacher = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    device = f"cuda:{gpu}"
    roles, embeddings = {}, {}
    with parent.lease(gpu):
        for role, arm in receipt["models"].items():
            path = Path(arm["path"])
            verify(path / "moment_vocabulary.json", arm["storage_manifest_sha256"])
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = load_moment_model(path, device)
            rows = []
            for text in parent.native_probe.PROMPTS:
                batch = tokenizer(text, return_tensors="pt", add_special_tokens=False)
                ids = batch.input_ids[0].tolist()
                if ids != teacher(text, add_special_tokens=False).input_ids:
                    raise ValueError("Original tokenizer IDs must remain exact")
                x = batch.input_ids.to(device)
                attn = batch.attention_mask.to(device)
                embed = model.get_input_embeddings()(x)
                sha_embed = sha256(embed.cpu().view(torch.int16).contiguous().numpy().tobytes()).hexdigest()
                embeddings.setdefault(text, sha_embed)
                if sha_embed != embeddings[text]:
                    raise ValueError("Readout bias mechanism controls changed their shared input function")
                a = model(x, attention_mask=attn, use_cache=True)
                seq = int(a.past_key_values.get_seq_length())
                first = a.logits[:, -1].argmax(-1, keepdim=True)
                b = model(first, past_key_values=a.past_key_values, use_cache=True)
                full = model(torch.cat((x, first), dim=1), use_cache=False).logits[:, -1:]
                out = model.generate(x, attention_mask=attn, max_new_tokens=2, do_sample=False)[0, seq:].tolist()
                expected = [int(first.item()), int(b.logits.argmax().item())]
                if (a.logits.shape != (1, seq, V) or b.logits.shape != (1, 1, V) or b.logits.dtype != torch.bfloat16
                        or b.past_key_values.get_seq_length() != seq + 1 or seq != len(ids)
                        or not torch.isfinite(a.logits).all() or not out or out != expected[:len(out)]):
                    raise ValueError("Original-layout BF16 native cached decode and generate failed")
                rows.append({"logical_ids": ids, "actual_generated_ids": out, "prefill_shape": list(a.logits.shape),
                             "input_embedding_sha256": sha_embed,
                             "cache_vs_full_max_abs": float((b.logits.float() - full.float()).abs().max()),
                             "cache_vs_full_top1_equal": bool(b.logits.argmax() == full.argmax())})
            roles[role] = rows
            del model
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "probes": roles})
    print("Physical moments natural native generate control verified", sha(ROOT / "native_probe.json"), flush=True)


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

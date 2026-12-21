"""Reuse two frozen rank-16 readout bases to adjust only within-word-start odds."""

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
from scipy.optimize import minimize
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import confirm_qwen05_wordstart_mass as evidence
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

paired, wordstart, lex, rate, scriptwise, parent, old, base, ascii_cal = (
    evidence.paired, evidence.wordstart, evidence.lex, evidence.rate, evidence.scriptwise,
    evidence.parent, evidence.old, evidence.base, evidence.ascii_cal)
V, RANK = evidence.V, paired.RANK
ROOT = paired.ROOT / "wordstart_internal_mixing"
WORK = paired.WORK.parent / "wordstart_internal_mixing"
LOCK = ROOT / "protocol.json"
FULL, DIAGONAL, ZERO = "direction_mix", "diagonal_mix", "zero_mix"
ARMS = (ZERO, DIAGONAL, FULL)
ROLES = ("teacher", "native49k", "same_state_prior", *ARMS)
C = wordstart.ENGLISH_EWT.parent
PUD = {"zh": (C / "zh_pud-ud-test.conllu", "UD_Chinese-PUD", "7b54411fb8cec041c4f8794413e08878605792f3",
              "e12582af2e2bbc2e27155ca7dc12b6fc4a037dbc716e1f805d67e34ffb2596b3"),
       "ar": (C / "ar_pud-ud-test.conllu", "UD_Arabic-PUD", "2865170299b7bc25ae742fd5a0c62ca62022170c",
              "befc6dd18b5b8803644ae8208e2e5f52c0957a36437627c05110914ec42281a3")}
CORPORA = {"c4": (wordstart.CORPORA["c4"][0], 96), "ewt": (wordstart.ENGLISH_EWT, 28),
           "zh": (PUD["zh"][0], 40), "ar": (PUD["ar"][0], 40)}
RIDGE = .012
MATRIX_BOUND = .4


def original_docs(domain, path):
    if domain not in PUD:
        return wordstart.source_documents(domain, path)
    _, name, _, digest = PUD[domain]
    verify(path, digest)
    lines = [s.removeprefix("# text = ") for s in path.read_text().splitlines() if s.startswith("# text = ")]
    if len(lines) != 1000:
        raise ValueError("Expected the official original PUD source sentence inventory")
    return [{"id": f"{name}/r2.17/test/{i:04d}-{i+7:04d}", "text": "\n".join(lines[i:i+8])} for i in range(0, len(lines), 8)]


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, h in p["source_sha256"].items():
            path = Path(f)
            if sha(path) != h and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, h)
        return p
    source_model = paired.ROOT / "construction.json"
    previous = base.read(source_model)
    verify(paired.LOCK, previous["protocol_sha256"])
    plan = base.read(paired.LOCK)
    old_fit_file = paired.ROOT / "closed_form_fit.json"
    fit = base.read(old_fit_file)
    verify(old_fit_file, previous["fit_sha256"])
    verify(Path(fit["frozen_actual_hidden_path"]), fit["frozen_actual_hidden_file_sha256"])
    before = sorted(p for p in base.ROOT.rglob("protocol.json") if ROOT not in p.parents)
    earlier = [r for f in before for r in old.prior_rows(base.read(f))]
    used_ids = {x["id"] for x in earlier}
    starts = {ascii_cal.selection_identity(r["text"]) for r in earlier}
    prior_lines = {ascii_cal.selection_identity(t) for r in earlier for t in r["text"].splitlines() if len(t) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    for d, (path, count) in CORPORA.items():
        docs[d] = []
        def order(r):
            return sha256(f"qwen05-wordstart-internal-v1/{d}/{r['id']}".encode()).digest()
        for row in sorted(original_docs(d, path), key=order):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            key = ascii_cal.selection_identity(text)
            if (row["id"] in used_ids or key in starts or len(text.encode()) < 128 or text != unicodedata.normalize("NFC", text)
                    or any(x in text for x in special)):
                continue
            if d == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if d == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            if d in PUD and any(ascii_cal.selection_identity(l) in prior_lines for l in text.splitlines() if len(l) >= 48):
                continue
            docs[d].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            used_ids.add(row["id"])
            starts.add(key)
            if len(docs[d]) == count:
                break
        if len(docs[d]) != count:
            raise ValueError(f"Only {len(docs[d])} fresh eligible {d} items")
    files = (Path(__file__), Path(evidence.__file__), Path(paired.__file__), Path(wordstart.__file__), Path(lex.__file__),
             Path(ascii_cal.__file__), Path(base.__file__), Path(old.__file__), Path(rate.__file__), Path(scriptwise.__file__),
             source_model, old_fit_file, Path(fit["frozen_actual_hidden_path"]), *before, *(p[0] for p in CORPORA.values()))
    p = {"docs": docs, "roles": list(ROLES), "reused_fit_documents": plan["train"], "exclude_verified_previous_protocols": len(before),
         "models": {k: plan["models"][k] for k in ("teacher", "native49k", "cross49k")} | {"same_state_prior": previous["models"][paired.CONTROL]},
         "source_SHA_frozen_state_file": fit["frozen_actual_hidden_file_sha256"], "state_path": fit["frozen_actual_hidden_path"],
         "source_sha256": {str(f): sha(f) for f in files}, "additional_student_body_forwards": 0,
         "additional_teacher_body_forwards": 0, "actual_reused_fit_native_positions": 2048, "native49k_total_weight_cap": 803908888,
         "PUD_source_versions": {k: {"repo": d[1], "release": "r2.17", "commit": d[2], "original_byte_sha256": d[3], "split": "test"} for k, d in PUD.items()},
         "objective": "Apply a learned 16x16 BF16 matrix solely between the existing fixed state and lexical readout projections. "
                      "Calibrate within the same native word-start subset W, using student native BF16 base logits. New correction "
                      "row equals hA times K times the derived native W*B projection. Normalize the logits of W to exactly retain "
                      "its previous total mass in each context before final BF16 rounding. Preserve all outside-W raw logits. "
                      "Standardize each fixed feature's RMS with floor .05 on recorded native inputs or actual word projections. "
                      "Optimize the convex entropy cross-target with .75 from original teacher readout on those same cached student "
                      "states (weighted by its ASCII-conditional word-start mass) and .25 from actual earlier W next-token IDs. "
                      "Fit native teacher lexical distribution only within W. Shared ridge .012, normalized matrix entries bounded "
                      "at +/-0.4, no repeating scored text. Evaluate three equal physical [16,16] BF16 artifacts: zero, fitted "
                      "diagonal in this fixed RMS basis, and full fitted matrix.",
         "gates": "Primary C4 vs native49k requires paired upper endpoint <=0. EWT and each non-English domain remain "
                  "non-inferior to the same-state prior if paired upper <=+.01 BPB. Full vs diagonal compare C4 under the same "
                  "real storage budget and fixed word-start total mass. No choice based on any held scores."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Frozen within-word-start native probability experiment", sha(LOCK), {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def fit(plan, device):
    source = plan["models"]["same_state_prior"]
    location = Path(source["path"])
    verify(location / "paired_state_adapter.json", source["manifest_sha256"])
    model = paired.load_adapter(location, device)
    state = Path(plan["state_path"])
    verify(state, plan["source_SHA_frozen_state_file"])
    H = load_file(state)["incumbent_final"].to(device)
    original_ids = torch.tensor([i for row in plan["reused_fit_documents"] for i in row["native_ids"]], dtype=torch.long, device=device)
    if H.shape != (2048, paired.D) or original_ids.shape != (2048,):
        raise ValueError("Expected exactly the originally sealed true student positions")
    head = model.get_output_embeddings()
    target_words = head.target_ids
    ascii_ids = head.eligible
    teacher_entry = plan["models"]["teacher"]
    teacher_file = Path(teacher_entry["path"]) / "model.safetensors"
    verify(teacher_file, teacher_entry["model_sha256"])
    T = load_file(teacher_file)[base.EMBED].to(device)
    T_w = T[target_words]
    T_ascii = T[ascii_ids]
    base_parts, target_parts, mass_parts = [], [], []
    for h in H.split(64):
        baseline = head(h).index_select(-1, target_words).float()
        raw_teacher = F.linear(h, T_w).float()
        teacher_total = torch.logsumexp(F.linear(h, T_ascii).float(), dim=-1)
        teacher_W = torch.logsumexp(raw_teacher, dim=-1)
        base_parts.append(baseline)
        target_parts.append(raw_teacher.softmax(dim=-1))
        mass_parts.append((teacher_W - teacher_total).exp())
    Z = torch.cat(base_parts).contiguous()
    P = torch.cat(target_parts).contiguous()
    masses = torch.cat(mass_parts)
    soft_weight = .75 * masses / masses.sum()
    targets_index = torch.full((V,), -1, dtype=torch.long, device=device)
    targets_index[target_words] = torch.arange(len(target_words), device=device)
    target = targets_index[original_ids]
    active = target >= 0
    if int(active.sum()) < 32:
        raise ValueError("Too few genuine training word-start goals for the predeclared conditional shape loss")
    target_weight = .25 / active.sum()
    p_normalizer = soft_weight + active * target_weight
    state_raw = F.linear(H, head.state_analysis.T).float()
    readout_raw = head.derived_BF16_projection_of_target_rows.float()
    a_scale = state_raw.square().mean(0).sqrt().clamp_min(.05)
    b_scale = readout_raw.square().mean(0).sqrt().clamp_min(.05)
    L = (state_raw / a_scale).contiguous()
    R = (readout_raw / b_scale).contiguous()
    teacher_stat = L.T @ ((P @ R) * soft_weight[:, None]) + target_weight * L[active].T @ R[target[active]]
    teacher_const = (soft_weight * (P * Z).sum(-1)).sum() + target_weight * Z[active, target[active]].sum()
    matrices = {}
    output = {}
    for group in ARMS:
        n = 0 if group == ZERO else RANK if group == DIAGONAL else RANK * RANK

        def fit_value(flat):
            x = torch.tensor(flat, dtype=torch.float32, device=device)
            if group == ZERO:
                coeff = torch.zeros((RANK, RANK), dtype=torch.float32, device=device)
            elif group == DIAGONAL:
                coeff = torch.diag(x)
            else:
                coeff = x.reshape(RANK, RANK)
            with_model = Z + (L @ coeff) @ R.T
            normalizer = torch.logsumexp(with_model, dim=-1)
            Q = (with_model - normalizer[:, None]).exp()
            total = (normalizer * p_normalizer).sum() - teacher_const - (coeff * teacher_stat).sum() + .5 * RIDGE * coeff.square().sum()
            grad = L.T @ ((Q @ R) * p_normalizer[:, None]) - teacher_stat + RIDGE * coeff
            actual = grad.diag() if group == DIAGONAL else grad.flatten()
            return float(total), actual.double().cpu().numpy(), coeff

        if n:
            def scipy_loss(x):
                f, g, _ = fit_value(x)
                return f, g
            result = minimize(scipy_loss, np.zeros(n), method="L-BFGS-B", jac=True,
                              bounds=[(-MATRIX_BOUND, MATRIX_BOUND)] * n,
                              options={"maxiter": 100, "ftol": 5e-8, "gtol": 5e-6, "maxls": 40})
            if not result.success:
                raise ValueError(f"Predeclared convex conditional log-probability fit failed: {result.message}")
            _, _, K = fit_value(result.x)
            calls = int(result.nfev)
        else:
            _, _, K = fit_value(np.empty(0))
            calls = 0
        tensor = (K / a_scale[:, None] / b_scale[None]).bfloat16().cpu().contiguous()
        actual_delta = (state_raw @ tensor.to(device).float()) @ readout_raw.T
        new = Z + actual_delta
        lse = torch.logsumexp(new, -1)
        real_normalized = tensor.to(device).float() * a_scale[:, None] * b_scale[None]
        objective = float((p_normalizer * lse).sum() - teacher_const - (real_normalized * teacher_stat).sum())
        learner_training = float((lse[active] - new[active, target[active]]).mean())
        teacher_soft = float(((lse - (P * new).sum(-1)) * soft_weight).sum() / .75)
        matrices[group] = tensor
        output[group] = {"optimizer_calls": calls, "mixed_conditional_cross_entropy": objective,
                         "pure_teacher_wordstart_cross_entropy": teacher_soft, "real_wordstart_NLL": learner_training,
                         "coefficient_frobenius_after_BF16": float(tensor.float().norm()),
                         "actual_logit_change_max_abs_before_mass_projection": float(actual_delta.abs().max()),
                         "actual_logit_change_mean_abs_before_mass_projection": float(actual_delta.abs().mean())}
        print("Conditional W-only 16D optimizer complete", group, learner_training, teacher_soft, flush=True)
    base.seal(ROOT / "calibration.json", {"protocol_sha256": sha(LOCK), "native_cached_fit_positions": len(H),
              "teacher_subset_readout_chunks_of_64": len(base_parts), "student_head_chunks_of_64": len(base_parts),
              "conditional_true_wordstart_positive_count": int(active.sum()), "frozen_state_sha256": sha(state),
              "W_logical_rows": len(target_words), "teacher_weighted":[.75,.25],
              "mean_teacher_wordstart_prob_conditioned_on_ASCII": float(masses.mean()),
              "new_teacher_body_calls": 0, "new_student_body_calls": 0, "all_train_arms": output})
    return matrices


def build(plan, device):
    receipt = ROOT / "construction.json"
    if receipt.exists():
        result = base.read(receipt)
        verify(LOCK, result["protocol_sha256"])
        for arm in result["models"].values():
            for f, h in arm["files"].items():
                verify(Path(arm["path"]) / f, h)
        return result
    mixture = fit(plan, device)
    prior = plan["models"]["same_state_prior"]
    src = Path(prior["path"])
    verify(src / "paired_state_adapter.json", prior["manifest_sha256"])
    result = {}
    for arm in ARMS:
        path = WORK / arm
        path.mkdir(parents=True, exist_ok=True)
        for f, h in prior["files"].items():
            if not (path / f).exists():
                os.link(src / f, path / f)
            verify(path / f, h)
        shutil.copyfile(src / "paired_state_adapter.json", path / "paired_state_adapter.json")
        verify(path / "paired_state_adapter.json", prior["manifest_sha256"])
        matrix_file = path / "wordstart_internal_mixing.safetensors"
        save_file({"conditional_mix": mixture[arm]}, matrix_file)
        saved = load_file(matrix_file)["conditional_mix"]
        if not torch.equal(saved.view(torch.int16), mixture[arm].view(torch.int16)):
            raise ValueError("Saved matrix changed actual fitting BF16 values")
        n = prior["physical_parameters"] + saved.numel()
        size = prior["physical_weights_and_indices_bytes"] + matrix_file.stat().st_size
        if n != prior["physical_parameters"] + RANK * RANK or size > plan["native49k_total_weight_cap"]:
            raise ValueError("The physically saved matrix must fit the native49k weight/metadata cap")
        files = prior["files"] | {"paired_state_adapter.json": prior["manifest_sha256"], matrix_file.name: sha(matrix_file)}
        manifest = {"files": files, "parameters": n, "bytes": size, "unchanged_source_adapter_sha256": prior["manifest_sha256"],
                    "scope": "exact native wordstart subset only, normalize its previous sum of exponentiated logits"}
        base.seal(path / "wordstart_internal_mixing.json", manifest)
        result[arm] = manifest | {"path": str(path), "manifest_sha256": sha(path / "wordstart_internal_mixing.json")}
    r = {"protocol_sha256": sha(LOCK), "calibration_sha256": sha(ROOT / "calibration.json"), "models": result,
         "added_BF16_scalars": RANK * RANK, "original_head_and_input_coefficients_retained_bitwise": True,
         "identical_deployable_budget_across_arms": len({v["bytes"] for v in result.values()}) == 1}
    base.seal(receipt, r)
    print("Physical within-word-start control matrices frozen", sha(receipt), {k: a["bytes"] for k, a in result.items()}, flush=True)
    return r


class InternalOddsHead(nn.Module):
    def __init__(self, prior, conditional):
        super().__init__()
        self.prior = prior
        self.conditional_mix = nn.Parameter(conditional, requires_grad=False)

    @property
    def weight(self):
        return self.prior.weight

    def forward(self, hidden):
        logits = self.prior(hidden)
        W = self.prior.target_ids
        old = logits.index_select(-1, W).float()
        primary = F.linear(hidden, self.prior.state_analysis.T)
        adjusted = primary.float() @ self.conditional_mix.float()
        delta = adjusted @ self.prior.derived_BF16_projection_of_target_rows.float().T
        proposed = old + delta
        relative = torch.logsumexp(proposed, dim=-1) - torch.logsumexp(old, dim=-1)
        return logits.index_copy_(-1, W, (proposed - relative[..., None]).bfloat16())


def load_head(path, device):
    path = Path(path)
    r = base.read(path / "wordstart_internal_mixing.json")
    for f, h in r["files"].items():
        verify(path / f, h)
    model = paired.load_adapter(path, device)
    K = load_file(path / "wordstart_internal_mixing.safetensors")["conditional_mix"]
    if K.shape != (RANK, RANK) or K.dtype != torch.bfloat16:
        raise ValueError("Native mixer must load exactly one physically persisted BF16 matrix on the frozen 16-dimensional basis")
    model.set_output_embeddings(InternalOddsHead(model.get_output_embeddings(), K.to(device)))
    if (sum(x.numel() for x in model.parameters()) != r["parameters"]
            or model.get_input_embeddings().weight is not model.get_output_embeddings().weight):
        raise ValueError("Original native tied weights or deployed parameter count changed")
    return model.eval()


def summarize(plan, true, stats):
    rng = np.random.default_rng(20261230)
    domains = {}
    for d, docs in plan["docs"].items():
        ids = [r["id"] for r in docs]
        counts = np.array([r["bytes"] for r in docs])
        rows = {k: v[d] for k, v in true.items()}
        if any(ids != [x["id"] for x in v] or counts.tolist() != [x["bytes"] for x in v] for v in rows.values()):
            raise ValueError("Word-start conditional outcomes are not paired on exactly the same original bytes")
        nll = {k: np.array([r["nll"] for r in v]) for k, v in rows.items()}
        obs = rng.integers(0, len(docs), (10000, len(docs)))
        unit = log(2) * counts[obs].sum(1)
        pairs = {}
        for a in ARMS:
            pairs[a] = {}
            for r in ROLES:
                if r == a:
                    continue
                delta = nll[a] - nll[r]
                pairs[a][r] = {"point_bpb_delta": float(delta.sum() / (log(2) * counts.sum())),
                               "paired_95_ci": np.quantile(delta[obs].sum(1) / unit, [.025, .975]).tolist()}
        groups = {}
        for k, title in zip(scriptwise.TARGET_GROUPS, ("exact", "wordstart", "outside_W_tail", "unused"), strict=True):
            v = {name: [r["same_id_target_groups"][k] for r in rows[name]] for name in ("teacher", "same_state_prior", *ARMS)}
            counts_per_doc = [x["count"] for x in v["teacher"]]
            if any(counts_per_doc != [x["count"] for x in q] for q in v.values()):
                raise ValueError("True same-native-target segmentation must remain exact for conditional attribution")
            groups[title] = {"target_count": sum(counts_per_doc), "nll_by_arm": {word: sum(q["nll"] for q in r) for word, r in v.items()}}
        domains[d] = {"documents": len(docs), "total_original_bytes": int(counts.sum()), "paired": pairs,
                      "bpb": {k: float(v.sum() / (log(2) * counts.sum())) for k, v in nll.items()}, "native_targets": groups,
                      "beats_49k_by_strict_upper": pairs[FULL]["native49k"]["paired_95_ci"][1] <= 0,
                      "retains_previous_within_point_01": pairs[FULL]["same_state_prior"]["paired_95_ci"][1] <= .01}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": domains, "runtime": stats,
              "number_of_real_assessment_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Word-start internal directional mixing native result", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        actual = build(p, device)
        docs = rate.encodings(p)
        prior = Path(p["models"]["same_state_prior"]["path"])
        exact, _, _ = parent.demux(prior)
        group = np.zeros(V, dtype=np.uint8)
        group[~exact] = np.where(lex.decode(prior) < 5, 1, 2)
        predictions, timing = {}, {}
        for name in ROLES:
            a = actual["models"][name] if name in ARMS else p["models"][name]
            location = Path(a["path"])
            if name in ARMS:
                verify(location / "wordstart_internal_mixing.json", a["manifest_sha256"])
                model = load_head(location, device)
            elif name == "same_state_prior":
                verify(location / "paired_state_adapter.json", a["manifest_sha256"])
                model = paired.load_adapter(location, device)
            else:
                verify(location / "model.safetensors", a["model_sha256"])
                model = load_checkpoint(location, device)
            torch.cuda.synchronize(device)
            resident = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            coord = name if name == "native49k" else "teacher"
            predictions[name] = scriptwise.score(model, coord, docs, a.get("boundary_id", 151643), group, device)
            torch.cuda.synchronize(device)
            timing[name] = {"physical_parameter_count": sum(q.numel() for q in model.parameters()), "resident_cuda_bytes": resident,
                            "extra_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) - resident,
                            "observed_sequential_seconds": monotonic() - start}
            del model
            print("Scored genuine W-internal matched model", name, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "native_arms": predictions})
    summarize(p, predictions, timing)


@torch.inference_mode()
def probe(gpu):
    plan = base.read(LOCK)
    proof = base.read(ROOT / "construction.json")
    incumbent_path = Path(plan["models"]["same_state_prior"]["path"])
    path = Path(proof["models"][FULL]["path"])
    verify(path / "wordstart_internal_mixing.json", proof["models"][FULL]["manifest_sha256"])
    native = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    device = f"cuda:{gpu}"
    checked = []
    with parent.lease(gpu):
        incumbent = paired.load_adapter(incumbent_path, device)
        model = load_head(path, device)
        W = model.lm_head.prior.target_ids
        outside = torch.ones(V, dtype=torch.bool, device=device)
        outside[W] = False
        for text in (*parent.native_probe.PROMPTS, "Several towns expanded their services and decided to invest in telecommunications."):
            batch = tok(text, return_tensors="pt", add_special_tokens=False)
            ids = batch.input_ids[0].tolist()
            if ids != native(text, add_special_tokens=False).input_ids:
                raise ValueError("Original fully native tokenizer ID sequence changed")
            x = batch.input_ids.to(device)
            attn = batch.attention_mask.to(device)
            old = incumbent(x, attention_mask=attn, output_hidden_states=True, use_cache=False)
            a = model(x, attention_mask=attn, output_hidden_states=True, use_cache=True)
            if not torch.equal(a.hidden_states[-1].view(torch.int16), old.hidden_states[-1].view(torch.int16)) or not torch.equal(a.logits[..., outside].view(torch.int16), old.logits[..., outside].view(torch.int16)):
                raise ValueError("Sealed input/body or the non-W native logits changed")
            selected = a.logits[:, -1].argmax(-1, keepdim=True)
            b = model(selected, past_key_values=a.past_key_values, use_cache=True)
            full = model(torch.cat((x, selected), dim=1), use_cache=False).logits[:, -1:]
            completion = model.generate(x, attention_mask=attn, max_new_tokens=2, do_sample=False)[0, len(ids):].tolist()
            expected = [int(selected.item()), int(b.logits.argmax().item())]
            if a.logits.shape != (1, len(ids), V) or b.logits.shape != (1, 1, V) or b.logits.dtype != torch.bfloat16 or b.past_key_values.get_seq_length() != len(ids) + 1 or not completion or expected[:len(completion)] != completion:
                raise ValueError("Ordinary logical full-vocab greedy cache did not execute")
            checked.append({"native_input_ids": ids, "cached_output_shape": list(b.logits.shape), "generated_ids": completion,
                            "identical_old_hidden_states_and_non_W_logits": True,
                            "cached_vs_contiguous_top1_equal": bool(b.logits.argmax() == full.argmax()),
                            "cached_vs_contiguous_max_absolute_logit_diff": float((b.logits.float() - full.float()).abs().max()),
                            "W_log_mass_max_abs_delta_after_BF16": float((torch.logsumexp(a.logits.index_select(-1, W).float(), -1)
                                                                          - torch.logsumexp(old.logits.index_select(-1, W).float(), -1)).abs().max())})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "scoped_check": checked})
    print("True W-only physical native probe", sha(ROOT / "native_probe.json"), flush=True)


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

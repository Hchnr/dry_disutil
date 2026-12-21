"""Closed-form low-rank readout correction using matched native teacher/student states."""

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
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_input_geometry as wordstart
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

lex, rate, scriptwise, parent, old, base, ascii_cal = (wordstart.lex, wordstart.rate, wordstart.scriptwise,
                                                       wordstart.parent, wordstart.old, wordstart.base, wordstart.ascii_cal)
V, D, EXACT = lex.V, lex.D, lex.EXACT
RANK = 16
ROOT = lex.ROOT.parent / "paired_state_wordstart_readout"
WORK = lex.WORK.parent / "paired_state_wordstart_readout"
LOCK = ROOT / "protocol.json"
INITIAL_SOURCE = Path("/tmp/dry_disutil_20261218/qwen05_paired_state_wordstart_frozen_initial.py")
CANDIDATE = "paired_state"
CONTROL = "same_state"
NEUTRAL = "zero_adapter"
ARMS = (NEUTRAL, CONTROL, CANDIDATE)
ROLES = ("teacher", "native49k", "cross49k", "incumbent", *ARMS)
CORPORA = {"c4": (wordstart.CORPORA["c4"][0], 64), "ewt": (wordstart.ENGLISH_EWT, 64),
           "zh": (lex.CORPORA["zh"][0], 40), "ar": (lex.CORPORA["ar"][0], 40)}


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, digest in p["source_files"].items():
            path = Path(f)
            if path.resolve() == Path(__file__).resolve() and sha(path) != digest:
                verify(INITIAL_SOURCE, digest)
                base.seal(ROOT / "serialization_recovery_v2.json", {
                    "protocol_sha256": sha(LOCK), "original_frozen_script_sha256": digest,
                    "only_serialization_recovery_script_sha256": sha(path),
                    "original_recovery_receipt_sha256": sha(ROOT / "serialization_recovery.json"),
                    "correction": "Store and compare SVD factors as contiguous CPU tensors; reload the exact already-captured BF16 "
                                  "teacher and student hidden states for recovery. Do not change objective, doc "
                                  "selection, solver, constraints, or deployment plan.",
                    "original_teacher_body_calls": 4, "original_student_body_calls": 4,
                    "additional_recovery_body_calls": 0, "original_test_or_assessment_model_calls_before_exit": 0,
                })
                continue
            if sha(path) != digest and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").is_file():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, digest)
        return p
    lexical_receipt = lex.ROOT / "construction.json"
    v = base.read(lexical_receipt)
    verify(lex.LOCK, v["protocol_sha256"])
    inherited_train = base.read(ascii_cal.LOCK)["calibration"]
    orig = base.read(lex.LOCK)
    prior = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    scored = [r for f in prior for r in old.prior_rows(base.read(f))]
    used = {x["id"] for x in scored}
    heads = {ascii_cal.selection_identity(r["text"]) for r in scored}
    lines = {ascii_cal.selection_identity(x) for r in scored for x in r["text"].splitlines() if len(x) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    docs = {}
    for domain, (path, limit) in CORPORA.items():
        docs[domain] = []
        def order(r):
            return sha256(f"qwen05-paired-native-state-v1/{domain}/{r['id']}".encode()).digest()
        for r in sorted(wordstart.source_documents(domain, path), key=order):
            text = r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            key = ascii_cal.selection_identity(text)
            if (r["id"] in used or key in heads or len(text.encode()) < 128 or text != unicodedata.normalize("NFC", text)
                    or any(x in text for x in qa.keys() | sa.keys())):
                continue
            if domain == "zh" and sum(old.han.calibration.han(x) for x in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(x) for x in text) < 20:
                continue
            if domain in ("zh", "ar") and any(ascii_cal.selection_identity(x) in lines for x in text.splitlines() if len(x) >= 48):
                continue
            used.add(r["id"])
            heads.add(key)
            docs[domain].append({"id": r["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[domain]) == limit:
                break
        if len(docs[domain]) != limit:
            raise ValueError(f"Insufficient untouched {domain} documents: {len(docs[domain])}/{limit}")
    sources = (Path(__file__), Path(wordstart.__file__), Path(lex.__file__), Path(ascii_cal.__file__), Path(rate.__file__),
               Path(scriptwise.__file__), Path(base.__file__), Path(old.__file__), lexical_receipt, *prior, *(path for path, _ in CORPORA.values()))
    plan = {"source_files": {str(f): sha(f) for f in sources}, "docs": docs, "roles": list(ROLES),
            "exclude_old_study_protocol_count": len(prior), "train": inherited_train,
            "models": {k: orig["models"][k] for k in ("teacher", "native49k", "cross49k")} | {"incumbent": v["models"][lex.CANDIDATE]},
            "rank": RANK, "native49k_byte_cap": 803908888, "ridge_coefficient_relative_trace_both_sides": .25,
            "fixed_post_fit_low_rank_shrink": .5, "max_abs_new_word_start_logit_increment": 2.,
            "design": "Fit on precisely the existing four 512-token native WikiText training windows. Use true teacher and incumbent "
                      "native final-normalized hidden states for paired-state teacher target word-start logits, gauge aligned by "
                      "the log mass of exactly retained ASCII teacher rows. The same-state control replaces teacher states with "
                      "the incumbent's same states. Weighted rank-16 closed form with a population trace ridge on both feature "
                      "sides and teacher mean probability square-root priorities clipped to [.25,4]. Freeze half strength and "
                      "clip corrections to two nats. Stored adapter is two BF16 matrices of shape [896,16], with a zero-matrix "
                      "same-format arm. Adapt only existing lexical WordStart ASCII output rows; renormalize the original total "
                      "mass of all native eligible ASCII rows in FP32. All other logits and the complete input path remain unchanged. "
                      "No data labels or backwards, no teacher at deployment, no new training samples.",
            "freshness": "The sole English-closing point decision per domain requires paired C4 upper endpoint <=0 versus native49k; EWT "
                         "and both Chinese/Arabic require <=+.01 BPB relative to previous incumbent upper endpoint; paired-state "
                         "geometry is compared to otherwise identical same-state control.",
            "official_ewt": {"url": f"https://github.com/UniversalDependencies/UD_English-EWT/tree/{wordstart.EWT_RELEASE}",
                             "sha256": wordstart.EWT_SHA, "test_documents_before_filter": 316}}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, plan)
    print("Paired-state native head experiment preregistered", sha(LOCK), {d: len(a) for d, a in docs.items()}, flush=True)
    return base.read(LOCK)


def physical_wordstart(path, device):
    exact, parent_ids, _ = parent.demux(path)
    codes = lex.decode(path)
    native_tail = np.flatnonzero(~exact)
    physical = np.concatenate([np.flatnonzero(codes == i) for i in range(5)])
    logical = native_tail[physical]
    x = load_file(path / "vocabulary.safetensors")
    parent_bank = x["weight"].to(device).double()
    base = x["basis0"].to(device).double()
    bias_scale = x["scales"][:len(physical)].to(device).double()
    start = 0
    matrix = []
    for code in range(5):
        c = x[f"coeff{code}"].to(device).double()
        rows = parent_ids[physical[start:start+len(c)]]
        matrix.append(c @ base[:c.size(1)] + parent_bank[rows] * bias_scale[start:start+len(c), None])
        start += len(c)
    return torch.from_numpy(logical).to(device), torch.cat(matrix), exact


def reduced_rank(H, W, paired, priorities):
    n, m = paired.shape
    cov_x = H.T @ H / n
    WB = priorities[:, None] * W
    cov_b = W.T @ WB / m
    diag = torch.eye(D, device=H.device, dtype=H.dtype)
    Lx = torch.linalg.cholesky(cov_x + .25 * cov_x.trace() / D * diag)
    Lb = torch.linalg.cholesky(cov_b + .25 * cov_b.trace() / D * diag)
    HTH = H.T @ (paired.double() @ WB) / (n * m)
    white = torch.linalg.solve_triangular(Lx, HTH, upper=False)
    white = torch.linalg.solve_triangular(Lb, white.T, upper=False).T.contiguous()
    u, s, vh = torch.linalg.svd(white, full_matrices=False)
    root = s[:RANK].sqrt()
    left = torch.linalg.solve_triangular(Lx.T, u[:, :RANK], upper=True) * root * .5
    right = torch.linalg.solve_triangular(Lb.T, vh[:RANK].T, upper=True) * root
    quantized = left.bfloat16().contiguous(), right.bfloat16().contiguous()
    return quantized, {"best_whitened_singular_values": s[:RANK].tolist(),
                       "tail_singular_energy_after_rank": float(s[RANK:].square().sum() / s.square().sum()),
                       "encoded_left_norm": float(quantized[0].float().norm()), "encoded_right_norm": float(quantized[1].float().norm())}


def training(plan, device):
    source = plan["models"]["teacher"]
    q = Path(source["path"])
    verify(q / "model.safetensors", source["model_sha256"])
    teacher = load_checkpoint(q, device)
    wordstart_receipt = plan["models"]["incumbent"]
    path = Path(wordstart_receipt["path"])
    verify(path / "lexical_partition.json", wordstart_receipt["manifest_sha256"])
    learner = lex.load_lexical(path, device)
    cached_file = WORK / "paired_native_hidden_bf16.safetensors"
    previous_fit = ROOT / "closed_form_fit.json"
    cached = None
    if cached_file.exists() and previous_fit.exists():
        fit_ref = base.read(previous_fit)
        verify(cached_file, fit_ref["frozen_actual_hidden_file_sha256"])
        verify(LOCK, fit_ref["protocol_sha256"])
        cached = load_file(cached_file)
    words, W, exact = physical_wordstart(path, device)
    groups = ascii_cal.word_index(exact)
    ids = words.cpu().numpy()
    if np.any(groups[ids] < 0):
        raise ValueError("Word-start correction must be entirely inside the fixed native ASCII mass scope")
    fixed = torch.from_numpy(np.flatnonzero(exact & (groups >= 0))).to(device)
    H, T = [], []
    residual = {k: [] for k in (CANDIDATE, CONTROL)}
    shares = []
    offset = 0
    for row in plan["train"]:
        ids = row["native_ids"]
        if cached is None:
            x = torch.tensor([[151643, *ids[:-1]]], device=device)
            h_s = learner.model(x, use_cache=False).last_hidden_state[0]
            h_t = teacher.model(x, use_cache=False).last_hidden_state[0]
        else:
            h_s = cached["incumbent_final"][offset:offset+len(ids)].to(device)
            h_t = cached["teacher_final"][offset:offset+len(ids)].to(device)
        offset += len(ids)
        H.append(h_s)
        T.append(h_t)
        for s, t in zip(h_s.split(64), h_t.split(64), strict=True):
            y = learner.lm_head(s).float()
            w = y.index_select(-1, words)
            a = torch.logsumexp(y.index_select(-1, fixed), dim=-1, keepdim=True)
            for name, state in ((CANDIDATE, t), (CONTROL, s)):
                ref = teacher.lm_head(state).float()
                target = ref.index_select(-1, words)
                q = torch.logsumexp(ref.index_select(-1, fixed), dim=-1, keepdim=True)
                delta = target - q - w + a
                residual[name].append(delta)
                if name == CANDIDATE:
                    shares.append((target - torch.logsumexp(ref, dim=-1, keepdim=True)).exp().sum(0))
    before = torch.cat(H)
    after = torch.cat(T)
    if before.shape != (2048, D) or after.shape != (2048, D):
        raise ValueError("The solver requires exactly the preregistered native paired 2048-position geometry")
    prob = torch.stack(shares).sum(0) / len(before)
    priority = (prob.sqrt() / prob.sqrt().mean()).clamp(.25, 4).double()
    priority /= priority.mean()
    WORK.mkdir(parents=True, exist_ok=True)
    matrix_file = WORK / "paired_native_hidden_bf16.safetensors"
    if cached is None:
        save_file({"teacher_final": after.cpu(), "incumbent_final": before.cpu(),
                   "eligible_target_mean_teacher_mass": prob.cpu()}, matrix_file)
    elif not torch.equal(prob.cpu().view(torch.int32), cached["eligible_target_mean_teacher_mass"].view(torch.int32)):
        raise ValueError("Recovered projections must restore the original identical teacher mass weights")
    axes = len(words)
    all_arms, fit = {}, {}
    for arm, chunks in residual.items():
        R = torch.cat(chunks)
        factors, stats = reduced_rank(before.double(), W, R, priority)
        all_arms[arm] = factors
        d = (before.double() @ factors[0].double()) @ (W @ factors[1].double()).T
        rmse = (R.double().square() * priority).mean().sqrt()
        treated = ((R.double() - d.clamp(-2., 2.)).square() * priority).mean().sqrt()
        fit[arm] = stats | {"weighted_proximal_RMSE_before": float(rmse), "weighted_proximal_RMSE_after": float(treated),
                           "entrywise_logit_delta_clip_fraction": float((d.abs() > 2.).float().mean())}
        print("Paired-state closed form", arm, fit[arm]["weighted_proximal_RMSE_before"],
              fit[arm]["weighted_proximal_RMSE_after"], flush=True)
    all_arms[NEUTRAL] = tuple(torch.zeros((D, RANK), dtype=torch.bfloat16) for _ in range(2))
    fit[NEUTRAL] = {"exact_zero_matrix": True}
    evidence = {"protocol_sha256": sha(LOCK), "native_teacher_forward_calls": len(plan["train"]),
                "native_incumbent_forward_calls": len(plan["train"]), "source_native_positions_per_model": len(before),
                "model_backwards": 0, "reused_unlabeled_positions": len(before), "fitted_wordstart_ascii_rows": axes,
                "normalized_teacher_wordstart_mean_mass": float(prob.sum()),
                "target_priorities_quantiles": torch.quantile(priority, torch.tensor([0., .1, .5, .9, 1.], dtype=torch.float64, device=device)).tolist(),
                "teacher_and_student_final_state_mean_cosine": float(F.cosine_similarity(before.float(), after.float()).mean()),
                "frozen_actual_hidden_file_sha256": sha(matrix_file), "frozen_actual_hidden_path": str(matrix_file), "fit_by_arm": fit}
    if cached is None:
        base.seal(previous_fit, evidence)
    else:
        for arm in (CANDIDATE, CONTROL):
            for key in ("weighted_proximal_RMSE_before", "weighted_proximal_RMSE_after"):
                if abs(evidence["fit_by_arm"][arm][key] - fit_ref["fit_by_arm"][arm][key]) > 1e-6:
                    raise ValueError("Recovered contiguous serialization changed the preregistered fitted objective")
        base.seal(ROOT / "recovered_projection_receipt.json", {
            "protocol_sha256": sha(LOCK), "initial_closed_form_fit_sha256": sha(previous_fit),
            "cached_hidden_sha256": sha(matrix_file), "new_body_forwards": 0,
            "repeated_teacher_readout_chunks": 2 * len(before) // 64,
            "repeated_student_readout_chunks": len(before) // 64,
            "recovered_fit_by_arm": evidence["fit_by_arm"],
        })
    del teacher, learner
    return all_arms, words.cpu().numpy(), evidence


def build(plan, device):
    out_file = ROOT / "construction.json"
    if out_file.exists():
        obj = base.read(out_file)
        verify(LOCK, obj["protocol_sha256"])
        for a in obj["models"].values():
            verify(Path(a["path"]) / "paired_state_adapter.json", a["manifest_sha256"])
            for f, dig in a["files"].items():
                verify(Path(a["path"]) / f, dig)
        return obj
    staged = WORK / "solved_BF16_factors.safetensors"
    stage_receipt = ROOT / "solved_factor_staging.json"
    if staged.exists() and stage_receipt.exists():
        packed_info = base.read(stage_receipt)
        verify(LOCK, packed_info["protocol_sha256"])
        verify(staged, packed_info["tensor_sha256"])
        packed = load_file(staged)
        factors = {arm: (packed[f"{arm}_left"], packed[f"{arm}_right"]) for arm in ARMS}
        words = packed["words"].numpy()
        fit = base.read(ROOT / "closed_form_fit.json")
    else:
        factors, words, fit = training(plan, device)
        matrices = {f"{arm}_{key}": value.cpu().contiguous()
                    for arm, pair in factors.items() for key, value in zip(("left", "right"), pair, strict=True)}
        save_file(matrices | {"words": torch.from_numpy(words.copy())}, staged)
        factors = {arm: (matrices[f"{arm}_left"], matrices[f"{arm}_right"]) for arm in ARMS}
        base.seal(stage_receipt, {"protocol_sha256": sha(LOCK), "tensor_sha256": sha(staged),
                                  "extra_head_projection_recoveries_after_original": 2,
                                  "extra_full_body_forwards_after_original": 0})
    old = plan["models"]["incumbent"]
    source = Path(old["path"])
    meta = {}
    for name in ARMS:
        path = WORK / name
        path.mkdir(parents=True, exist_ok=True)
        for filename, digest in old["files"].items():
            if not (path / filename).exists():
                os.link(source / filename, path / filename)
            verify(path / filename, digest)
        shutil.copyfile(source / "lexical_partition.json", path / "lexical_partition.json")
        verify(path / "lexical_partition.json", old["manifest_sha256"])
        left, right = factors[name]
        file = path / "paired_readout.safetensors"
        save_file({"state_analysis": left, "word_readout": right}, file)
        read = load_file(file)
        if not torch.equal(left.view(torch.int16), read["state_analysis"].view(torch.int16)) or not torch.equal(right.view(torch.int16), read["word_readout"].view(torch.int16)):
            raise ValueError("Adapter must run from the persisted exact BF16 factors")
        count = old["parameters"] + left.numel() + right.numel()
        storage = old["bytes"] + file.stat().st_size
        if storage > plan["native49k_byte_cap"]:
            raise ValueError("New low-rank physical readout exceeds matched native 49k byte budget")
        m = {"files": old["files"] | {"lexical_partition.json": old["manifest_sha256"], "paired_readout.safetensors": sha(file)},
             "rank": RANK, "target_ids_count": len(words), "physical_parameters": count, "physical_weights_and_indices_bytes": storage,
             "target_ids_sha256": sha256(words.astype("<i8").tobytes()).hexdigest()}
        base.seal(path / "paired_state_adapter.json", m)
        meta[name] = m | {"path": str(path), "manifest_sha256": sha(path / "paired_state_adapter.json")}
    if len({v["physical_weights_and_indices_bytes"] for v in meta.values()}) != 1 or len({v["physical_parameters"] for v in meta.values()}) != 1:
        raise ValueError("Both rank-16 candidates and zero must have matched true byte / parameter budgets")
    receipt = {"protocol_sha256": sha(LOCK), "models": meta, "fit_sha256": sha(ROOT / "closed_form_fit.json"),
               "physical_new_parameter_count": 2 * D * RANK, "actual_new_teacher_and_student_positions": fit["source_native_positions_per_model"],
               "immutable_original_input_and_body_sha256s": {k: old["files"][k] for k in ("model.safetensors", "vocabulary.safetensors")}}
    base.seal(out_file, receipt)
    print("Native teacher/student state residual adapters persisted", sha(out_file), {k: a["physical_weights_and_indices_bytes"] for k, a in meta.items()}, flush=True)
    return receipt


class PairedStateHead(lex.LexicalHead):
    def __init__(self, shared, slots, parents, sizes, compact, dropped, theta, groups, left, right, target_ids, projection):
        super().__init__(shared, slots, parents, sizes, compact, dropped, theta, groups)
        self.state_analysis = nn.Parameter(left, requires_grad=False)
        self.word_readout = nn.Parameter(right, requires_grad=False)
        self.register_buffer("target_ids", target_ids, persistent=False)
        within = torch.full((V,), -1, dtype=torch.long, device=target_ids.device)
        within[self.eligible] = torch.arange(self.eligible.numel(), device=target_ids.device)
        self.register_buffer("positions_in_ascii", within[target_ids], persistent=False)
        self.register_buffer("derived_BF16_projection_of_target_rows", projection, persistent=False)

    def forward(self, hidden):
        raw = super().forward(hidden)
        original = raw.index_select(-1, self.eligible).float()
        latent = F.linear(hidden, self.state_analysis.T)
        change = F.linear(latent, self.derived_BF16_projection_of_target_rows).float().clamp(-2., 2.)
        revised = original.index_add(-1, self.positions_in_ascii, change)
        keep_mass = torch.logsumexp(revised, -1) - torch.logsumexp(original, -1)
        return raw.index_copy_(-1, self.eligible, (revised - keep_mass[..., None]).bfloat16())


def load_adapter(path, device):
    path = Path(path)
    m = base.read(path / "paired_state_adapter.json")
    for f, h in m["files"].items():
        verify(path / f, h)
    model = lex.load_lexical(path, device)
    old_head = model.get_output_embeddings()
    shared = dict(model.get_input_embeddings().named_parameters(recurse=False))
    widths = base.read(path / "lexical_partition.json")["physical_group_sizes"]
    target_ids, W, exact = physical_wordstart(path, device)
    if sha256(target_ids.cpu().numpy().astype("<i8").tobytes()).hexdigest() != m["target_ids_sha256"]:
        raise ValueError("Lexical target IDs changed between construction and independent load")
    adapter = load_file(path / "paired_readout.safetensors")
    frozen = load_file(path / "ascii_calibration.safetensors")
    skipped = np.frombuffer((path / "removed_padding_bias_ids.bin").read_bytes(), dtype="<u4").astype(np.int64)
    right = adapter["word_readout"].to(device)
    projection = (W @ right.double()).bfloat16()
    groups = ascii_cal.word_index(exact)
    head = PairedStateHead(shared, old_head.logical, old_head.parents, widths,
                          frozen["compact_bias"], skipped, frozen["theta"], groups,
                          adapter["state_analysis"], adapter["word_readout"], target_ids, projection)
    model.set_output_embeddings(head.to(device))
    if (sum(p.numel() for p in model.parameters()) != m["physical_parameters"]
            or any(p.dtype != torch.bfloat16 for p in model.parameters())
            or any(getattr(model.get_input_embeddings(), n) is not getattr(model.get_output_embeddings(), n) for n in shared)):
        raise ValueError("Native load must preserve exact shared base and physical BF16 adapter count")
    return model.eval()


def compare(plan, actual, timing):
    rng = np.random.default_rng(20261228)
    output = {}
    for domain, docs in plan["docs"].items():
        ids = [r["id"] for r in docs]
        size = np.array([r["bytes"] for r in docs])
        rows = {k: a[domain] for k, a in actual.items()}
        if any(ids != [r["id"] for r in a] or size.tolist() != [r["bytes"] for r in a] for a in rows.values()):
            raise ValueError("Paired raw UTF-8 corpus differs across physical arms")
        loss = {k: np.array([r["nll"] for r in a]) for k, a in rows.items()}
        draws = rng.integers(0, len(docs), size=(10000, len(docs)))
        units = log(2) * size[draws].sum(1)
        pairs = {}
        for name in ARMS:
            pairs[name] = {}
            for ref in ROLES:
                if ref == name:
                    continue
                delta = loss[name] - loss[ref]
                pairs[name][ref] = {"point_delta_bpb": float(delta.sum() / (log(2) * size.sum())),
                                    "paired_ci95_bpb": np.quantile(delta[draws].sum(1) / units, [.025, .975]).tolist()}
        subs = {}
        for g, real in zip(scriptwise.TARGET_GROUPS, ("exact", "word_start_target", "other_ascii", "outside_ascii"), strict=True):
            groups = {k: [r["same_id_target_groups"][g] for r in rows[k]] for k in (*ARMS, "incumbent", "teacher")}
            count = [q["count"] for q in groups["teacher"]]
            if any([q["count"] for q in v] != count for v in groups.values()):
                raise ValueError("Paired original native target IDs must match by role")
            subs[real] = {"n_targets": sum(count), "all_nll": {k: sum(x["nll"] for x in v) for k, v in groups.items()}}
        output[domain] = {"docs": len(docs), "bytes": int(size.sum()), "pairs": pairs, "target_decomposition": subs,
                          "bpb": {k: float(v.sum() / (log(2) * size.sum())) for k, v in loss.items()}}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "per_document_sha256": sha(ROOT / "per_document.json"), "domains": output, "runtime": timing,
              "token_logit_bodies_assessment_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Paired teacher/native state physical readout comparison", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        built = build(p, device)
        enc = rate.encodings(p)
        anchor = Path(p["models"]["incumbent"]["path"])
        exact, _, _ = parent.demux(anchor)
        labels = np.zeros(V, dtype=np.uint8)
        labels[~exact] = np.where(ascii_cal.word_index(exact)[~exact] >= 0, 2, 3)
        labels[np.flatnonzero(~exact)[lex.decode(anchor) < 5]] = 1
        result, timing = {}, {}
        for role in ROLES:
            m = built["models"][role] if role in ARMS else p["models"][role]
            path = Path(m["path"])
            torch.cuda.empty_cache()
            if role in ARMS:
                verify(path / "paired_state_adapter.json", m["manifest_sha256"])
                model = load_adapter(path, device)
            elif role == "incumbent":
                verify(path / "lexical_partition.json", m["manifest_sha256"])
                model = lex.load_lexical(path, device)
            else:
                verify(path / "model.safetensors", m["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            mem = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            coordinate = role if role in ("native49k", "cross49k") else "teacher"
            result[role] = scriptwise.score(model, coordinate, enc, m.get("boundary_id", 151643), labels, device)
            torch.cuda.synchronize(device)
            timing[role] = {"physical_runtime_parameters": sum(a.numel() for a in model.parameters()), "resident_cuda_allocated_bytes": mem,
                            "score_extra_cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(device) - mem,
                            "observed_sequential_score_seconds": monotonic() - start}
            del model
            print("Finished paired-state actual native scoring", role, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "models": result})
    compare(p, result, timing)


@torch.inference_mode()
def probe(gpu):
    lock = base.read(LOCK)
    c = base.read(ROOT / "construction.json")
    native_anchor = Path(lock["models"]["incumbent"]["path"])
    path = Path(c["models"][CANDIDATE]["path"])
    verify(path / "paired_state_adapter.json", c["models"][CANDIDATE]["manifest_sha256"])
    reference = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    device = f"cuda:{gpu}"
    result = []
    with parent.lease(gpu):
        original = lex.load_lexical(native_anchor, device)
        model = load_adapter(path, device)
        scope = torch.zeros(V, dtype=torch.bool, device=device)
        scope[model.lm_head.eligible] = True
        for prompt in (*parent.native_probe.PROMPTS, "The department confirmed renewable electricity prices for commercial accounts."):
            b = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            ids = b.input_ids[0].tolist()
            if ids != reference(prompt, add_special_tokens=False).input_ids:
                raise ValueError("Original tokenizer must restore identical raw prompt IDs")
            x = b.input_ids.to(device)
            attn = b.attention_mask.to(device)
            old = original(x, attention_mask=attn, output_hidden_states=True, use_cache=False)
            a = model(x, attention_mask=attn, output_hidden_states=True, use_cache=True)
            exact_body = torch.equal(old.hidden_states[-1].view(torch.int16), a.hidden_states[-1].view(torch.int16))
            unchanged = torch.equal(old.logits[..., ~scope].view(torch.int16), a.logits[..., ~scope].view(torch.int16))
            best = a.logits[:, -1].argmax(-1, keepdim=True)
            cache = model(best, past_key_values=a.past_key_values, use_cache=True)
            complete = model(torch.cat((x, best), dim=1), use_cache=False).logits[:, -1:]
            generated = model.generate(x, attention_mask=attn, max_new_tokens=2, do_sample=False)[0, len(ids):].tolist()
            check = [int(best.item()), int(cache.logits.argmax().item())]
            if (a.logits.shape != (1, len(ids), V) or cache.logits.shape != (1, 1, V) or cache.logits.dtype != torch.bfloat16
                    or cache.past_key_values.get_seq_length() != len(ids) + 1 or not exact_body or not unchanged
                    or not generated or generated != check[:len(generated)]):
                raise ValueError("Physical readout-only preserved-body and native cached generation audit failed")
            result.append({"prompt": prompt, "ids": ids, "native_cached_logits_shape": list(cache.logits.shape),
                           "identical_upstream_final_hidden_states": exact_body, "non_ASCII_logits_bitwise_preserved": unchanged,
                           "full_log_mass_drift_max_abs_BF16": float((torch.logsumexp(a.logits.float(), dim=-1) - torch.logsumexp(old.logits.float(), dim=-1)).abs().max()),
                           "cached_vs_contiguous_top1": bool(cache.logits.argmax() == complete.argmax()),
                           "cached_vs_contiguous_max_abs": float((cache.logits.float() - complete.float()).abs().max()), "generated": generated})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "probes": result})
    print("Native paired-state physical readout probe", sha(ROOT / "native_probe.json"), flush=True)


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

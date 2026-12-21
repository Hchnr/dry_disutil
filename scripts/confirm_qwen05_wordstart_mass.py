"""Recalibrate one conditional word-start mass on frozen native student states."""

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
from scipy.special import expit
import torch
from torch import nn
from transformers import AutoTokenizer

from scripts import eval_qwen05_paired_state_wordstart_readout as paired
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

wordstart, lex, rate, scriptwise, parent, old, base, ascii_cal = (paired.wordstart, paired.lex, paired.rate, paired.scriptwise,
                                                                  paired.parent, paired.old, paired.base, paired.ascii_cal)
V = lex.V
ROOT = paired.ROOT / "wordstart_mass_confirmation"
WORK = paired.WORK.parent / "wordstart_mass_confirmation"
LOCK = ROOT / "protocol.json"
CANDIDATE, CONSTANT, ZERO = "adaptive_mass", "constant_mass", "zero_mass"
ARMS = (ZERO, CONSTANT, CANDIDATE)
ROLES = ("teacher", "native49k", "same_state_prior", *ARMS)
UDHOME = wordstart.ENGLISH_EWT.parent
UD = {"zh": (UDHOME / "zh_gsdsimp-ud-dev.conllu", "d03f1eeb93b16071bfbbe6c76b971554be87c9a2307b3f3a820dd7c07f73fb63",
             "UD_Chinese-GSDSimp", "7b61ed473f963e911788efdf1f478154bc1053e4", 500),
      "ar": (UDHOME / "ar_padt-ud-dev.conllu", "0d95ee511cf2f26a64e229e86e5e9b37851555ebc8b53c5ebb261f2dfbc185e7",
             "UD_Arabic-PADT", "e9744f8efb593ce746c46df3edfbfb102957b38a", 909)}
CORPORA = {"c4": (wordstart.CORPORA["c4"][0], 96), "ewt": (wordstart.ENGLISH_EWT, 64),
           "zh": (UD["zh"][0], 40), "ar": (UD["ar"][0], 40)}


def corpus(domain, path):
    if domain not in UD:
        return wordstart.source_documents(domain, path)
    _, h, name, _, expected = UD[domain]
    verify(path, h)
    docs = {}
    key = None
    n = 0
    for line in path.read_text().splitlines():
        if line.startswith("# newdoc id = ") and domain == "ar":
            key = line.removeprefix("# newdoc id = ")
        if not line.startswith("# text = "):
            continue
        if domain == "zh":
            key = f"original-source-order-8line-{n // 8:03d}"
        if key is None:
            raise ValueError("Every Arabic test passage requires an original source article ID")
        docs.setdefault(key, []).append(line.removeprefix("# text = "))
        n += 1
    if n != expected:
        raise ValueError("Unexpected official development sentence count")
    return [{"id": f"{name}/r2.17/dev/{k}", "text": "\n".join(v)} for k, v in docs.items()]


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, h in p["source_files"].items():
            path = Path(f)
            if sha(path) != h and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").is_file():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, h)
        return p
    prior_model = paired.ROOT / "construction.json"
    old = base.read(prior_model)
    verify(paired.LOCK, old["protocol_sha256"])
    fit = paired.ROOT / "closed_form_fit.json"
    state_receipt = base.read(fit)
    verify(paired.LOCK, state_receipt["protocol_sha256"])
    prior_states = Path(state_receipt["frozen_actual_hidden_path"])
    verify(prior_states, state_receipt["frozen_actual_hidden_file_sha256"])
    source = base.read(paired.LOCK)
    found = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    prior = [row for f in found for row in wordstart.old.prior_rows(base.read(f))]
    ids = {r["id"] for r in prior}
    heads = {ascii_cal.selection_identity(r["text"]) for r in prior}
    previous_sentences = {ascii_cal.selection_identity(y) for r in prior for y in r["text"].splitlines() if len(y) >= 48}
    _, _, _, _, q, s = base.vocabularies()
    forbidden_literal = q.keys() | s.keys()
    docs = {}
    for d, (path, count) in CORPORA.items():
        docs[d] = []
        def key(r):
            return sha256(f"qwen05-wordstart-mass-v1/{d}/{r['id']}".encode()).digest()
        for r in sorted(corpus(d, path), key=key):
            text = r["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            uid = ascii_cal.selection_identity(text)
            if (r["id"] in ids or uid in heads or text != unicodedata.normalize("NFC", text)
                    or len(text.encode()) < 128 or any(k in text for k in forbidden_literal)):
                continue
            if d in UD and any(ascii_cal.selection_identity(line) in previous_sentences for line in text.splitlines() if len(line) >= 48):
                continue
            if d == "zh" and sum(wordstart.old.han.calibration.han(c) for c in text) < 20:
                continue
            if d == "ar" and sum(wordstart.old.parent.depth.arabic(c) for c in text) < 20:
                continue
            ids.add(r["id"])
            heads.add(uid)
            docs[d].append({"id": r["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[d]) == count:
                break
        if len(docs[d]) != count:
            raise ValueError(f"Insufficient independently eligible {d}: {len(docs[d])}/{count}")
    files = (Path(__file__), Path(paired.__file__), Path(wordstart.__file__), Path(lex.__file__), Path(scriptwise.__file__),
             Path(ascii_cal.__file__), prior_model, fit, prior_states, *found, *(a[0] for a in CORPORA.values()))
    p = {"roles": list(ROLES), "docs": docs, "calibration": source["train"], "previous_protocol_count": len(found),
         "source_files": {str(f): sha(f) for f in files}, "native49k_byte_cap": 803908888,
         "models": {k: source["models"][k] for k in ("teacher", "native49k", "cross49k")} | {"same_state_prior": old["models"][paired.CONTROL]},
         "fixed_student_states_file": str(prior_states), "fixed_student_states_sha256": state_receipt["frozen_actual_hidden_file_sha256"],
         "minimum_new_unique_train_tokens": 0, "reused_unlabelled_original_positions": 2048, "new_teacher_or_student_main_body_forwards": 0,
         "guard_sources": {d: {"official_release": "r2.17", "official_split": "dev", "repo": a[2], "commit": a[3], "sha256": a[1]} for d, a in UD.items()},
         "design": "Use only saved 2048 true BF16 student final states and their already frozen natural next-token IDs. "
                   "Read the original same-state physical head and compute clipped log-odds exposure between the existing "
                   "word-start target set W and all other members of the exact same ASCII scope. Minimize conditional binary "
                   "NLL on all ASCII-positive positions with fixed ridge (.00025,.002), interceptor bound +/-2 and exposure "
                   "slope bound +/-.35. Exposure feature is (clip(log odds,-8,-1)+4.5)/3.5. Controls use zero or only the "
                   "first constant coefficient; full model uses both. Add a common shift to all W rows, preserving their internal "
                   "ranking and renormalizing total ASCII probability at each position. Add exactly two stored BF16 coefficients "
                   "and no per-row metadata. All base weights, input paths and same-state physical low-rank readout remain fixed.",
         "predeclared_gates": "Adaptive candidate versus native49k C4 paired 95% upper endpoint <=0 required to claim closure. "
                    "In EWT and each non-English domain adaptive minus same-state incumbent paired upper <=+.01 BPB. "
                    "Compare adaptive vs same-width constant on C4 to identify state-dependent effect. Never choose per-corpus dose."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Scalar native word-start confirmation frozen", sha(LOCK), {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def identify_sets(path, device):
    exact, _, _ = parent.demux(path)
    raw = lex.decode(path)
    W = np.flatnonzero(~exact)[raw < 5]
    scope = ascii_cal.word_index(exact) >= 0
    targets = np.zeros(V, dtype=bool)
    targets[W] = True
    if not np.all(scope[W]):
        raise ValueError("Word-start set must be a proper original native ASCII subset")
    W = torch.from_numpy(W).to(device)
    other = torch.from_numpy(np.flatnonzero(scope & ~targets)).to(device)
    S = torch.from_numpy(np.flatnonzero(scope)).to(device)
    return W, other, S


def feature(log_odds):
    return (log_odds.clamp(-8., -1.) + 4.5) / 3.5


def train(plan, device):
    item = plan["models"]["same_state_prior"]
    path = Path(item["path"])
    verify(path / "paired_state_adapter.json", item["manifest_sha256"])
    verify(Path(plan["fixed_student_states_file"]), plan["fixed_student_states_sha256"])
    H = load_file(plan["fixed_student_states_file"])["incumbent_final"].to(device)
    teacher_ids = np.array([i for doc in plan["calibration"] for i in doc["native_ids"]])
    if H.shape != (2048, paired.D) or len(teacher_ids) != len(H):
        raise ValueError("Saved hidden rows must be the original exact 2048 targets")
    model = paired.load_adapter(path, device)
    W, R, S = identify_sets(path, device)
    only_ascii = np.isin(teacher_ids, S.cpu().numpy())
    targets = np.isin(teacher_ids[only_ascii], W.cpu().numpy()).astype(np.float64)
    odds = []
    for h in H.split(128):
        logits = model.lm_head(h)
        x = torch.logsumexp(logits.index_select(-1, W).float(), dim=-1)
        y = torch.logsumexp(logits.index_select(-1, R).float(), dim=-1)
        odds.append((x - y).cpu().double())
    s = torch.cat(odds).numpy()[only_ascii]
    feat = np.column_stack((np.ones(len(s)), (s.clip(-8., -1.) + 4.5) / 3.5))
    reg = np.array([.00025, .002])
    values, diag = {}, {}
    for role in ARMS:
        k = 0 if role == ZERO else 1 if role == CONSTANT else 2
        design = feat[:, :k]
        def objective(beta):
            linear = s + design @ beta
            loss = (np.logaddexp(0, linear) - targets * linear).mean() + .5 * (reg[:k] @ beta**2)
            grad = design.T @ (expit(linear) - targets) / len(s) + reg[:k] * beta
            return loss, grad
        beta = np.zeros(2, dtype=np.float64)
        if k:
            limits = [(-2., 2.)] if k == 1 else [(-2., 2.), (-.35, .35)]
            opt = minimize(objective, np.zeros(k), method="L-BFGS-B", jac=True, bounds=limits,
                           options={"maxiter": 160, "gtol": 1e-11, "ftol": 1e-14})
            if not opt.success:
                raise ValueError(f"Predeclared convex calibration fit did not converge for {role}: {opt.message}")
            beta[:k] = opt.x
        actual = torch.from_numpy(beta).bfloat16()
        y = s + feat @ actual.float().numpy().astype(np.float64)
        values[role] = actual
        diag[role] = {"physical_BF16_bias_and_slope": actual.float().tolist(), "mean_predicted_word_start": float(expit(y).mean()),
                      "binary_conditioned_nll_without_ridge": float((np.logaddexp(0, y) - targets * y).mean())}
    base.seal(ROOT / "calibration.json", {"protocol_sha256": sha(LOCK), "actual_cached_hidden_rows": len(H),
              "actual_ASCIIscope_positive_targets": len(targets), "actual_lexical_word_start_targets": int(targets.sum()),
              "actual_word_start_rate_given_ASCII": float(targets.mean()), "head_log_partitions_log_odds": s.tolist(),
              "binary_target_membership": targets.tolist(), "before_native_model_state_scope_group": len(W),
              "new_main_body_forwards": 0, "new_teacher_head_projections": 0, "new_student_head_chunks_of_128": len(odds),
              "fit": diag})
    del model
    return values


class MassHead(nn.Module):
    def __init__(self, native, coefficients, W, R, S):
        super().__init__()
        self.native = native
        self.word_start_calibration = nn.Parameter(coefficients, requires_grad=False)
        table = torch.full((V,), -1, dtype=torch.long, device=S.device)
        table[S] = torch.arange(len(S), device=S.device)
        self.register_buffer("classified_W", W, persistent=False)
        self.register_buffer("classified_R", R, persistent=False)
        self.register_buffer("classified_ASCII", S, persistent=False)
        self.register_buffer("W_relative_in_ASCII", table[W], persistent=False)

    @property
    def weight(self):
        return self.native.weight

    def forward(self, hidden):
        logits = self.native(hidden)
        all_W = torch.logsumexp(logits.index_select(-1, self.classified_W).float(), dim=-1)
        all_R = torch.logsumexp(logits.index_select(-1, self.classified_R).float(), dim=-1)
        coeff = self.word_start_calibration.float()
        delta = coeff[0] + coeff[1] * feature(all_W - all_R)
        logZ_diff = torch.logaddexp(all_W + delta, all_R) - torch.logaddexp(all_W, all_R)
        raw = logits.index_select(-1, self.classified_ASCII).float()
        bump = delta.unsqueeze(-1).expand(*delta.shape, len(self.classified_W))
        adjusted = (raw.index_add(-1, self.W_relative_in_ASCII, bump) - logZ_diff[..., None]).bfloat16()
        return logits.index_copy_(-1, self.classified_ASCII, adjusted)


def build(plan, device):
    dst = ROOT / "construction.json"
    if dst.exists():
        r = base.read(dst)
        verify(LOCK, r["protocol_sha256"])
        for a in r["models"].values():
            for name, digest in a["files"].items():
                verify(Path(a["path"]) / name, digest)
        return r
    values = train(plan, device)
    same = plan["models"]["same_state_prior"]
    origin = Path(same["path"])
    verify(origin / "paired_state_adapter.json", same["manifest_sha256"])
    models = {}
    for role in ARMS:
        path = WORK / role
        path.mkdir(parents=True, exist_ok=True)
        for f, digest in same["files"].items():
            if not (path / f).exists():
                os.link(origin / f, path / f)
            verify(path / f, digest)
        shutil.copyfile(origin / "paired_state_adapter.json", path / "paired_state_adapter.json")
        verify(path / "paired_state_adapter.json", same["manifest_sha256"])
        f = path / "lexical_mass_calibration.safetensors"
        save_file({"conditional_bias_and_slope": values[role]}, f)
        if not torch.equal(load_file(f)["conditional_bias_and_slope"].view(torch.int16), values[role].view(torch.int16)):
            raise ValueError("Mass calibration must be actual persisted BF16 coefficients")
        nbytes = same["physical_weights_and_indices_bytes"] + f.stat().st_size
        if nbytes > plan["native49k_byte_cap"]:
            raise ValueError("Two physical mass coefficients must fit in the remaining native49k storage")
        manifest = {"files": same["files"] | {f.name: sha(f), "paired_state_adapter.json": same["manifest_sha256"]},
                    "native_scope": "only relative word-start mass, whole ASCII probability normalized at each native position",
                    "parameters": same["physical_parameters"] + 2, "bytes": nbytes}
        base.seal(path / "wordstart_mass.json", manifest)
        models[role] = manifest | {"path": str(path), "manifest_sha256": sha(path / "wordstart_mass.json")}
    r = {"protocol_sha256": sha(LOCK), "model_before_sha256": same["manifest_sha256"], "calibration_sha256": sha(ROOT / "calibration.json"),
         "models": models, "actual_added_parameters_per_model": 2, "unchanged_input_and_main_model": True}
    base.seal(dst, r)
    print("Serialized equal-parameter native mass controls", sha(dst), {k: v["bytes"] for k, v in models.items()}, flush=True)
    return r


def load_mass(path, device):
    path = Path(path)
    a = base.read(path / "wordstart_mass.json")
    for f, b in a["files"].items():
        verify(path / f, b)
    model = paired.load_adapter(path, device)
    m = identify_sets(path, device)
    c = load_file(path / "lexical_mass_calibration.safetensors")["conditional_bias_and_slope"]
    if c.numel() != 2 or c.dtype != torch.bfloat16:
        raise ValueError("Expected two physical BF16 mass calibration scalars")
    model.set_output_embeddings(MassHead(model.get_output_embeddings(), c.to(device), *m))
    if (sum(x.numel() for x in model.parameters()) != a["parameters"] or
            model.get_input_embeddings().weight is not model.get_output_embeddings().weight):
        raise ValueError("Wrapping mass calibration may not alter the source tied weight identity")
    return model.eval()


def summarize(plan, stats, timing):
    rng = np.random.default_rng(20261229)
    domains = {}
    for domain, cohort in plan["docs"].items():
        ids = [r["id"] for r in cohort]
        b = np.array([r["bytes"] for r in cohort])
        rows = {k: x[domain] for k, x in stats.items()}
        if any(ids != [r["id"] for r in v] or b.tolist() != [r["bytes"] for r in v] for v in rows.values()):
            raise ValueError("Lock pairing changed within the native score arms")
        loss = {k: np.array([r["nll"] for r in v]) for k, v in rows.items()}
        take = rng.integers(0, len(cohort), (10000, len(cohort)))
        total = log(2) * b[take].sum(1)
        pair = {}
        for k in ARMS:
            pair[k] = {}
            for ref in ROLES:
                if ref == k:
                    continue
                x = loss[k] - loss[ref]
                pair[k][ref] = {"point_delta_bpb": float(x.sum() / (log(2) * b.sum())),
                                "paired_ci95_bpb": np.quantile(x[take].sum(1) / total, [.025, .975]).tolist()}
        groups = {}
        for original, title in zip(scriptwise.TARGET_GROUPS, ("exact_ascii", "word_start", "other_ascii", "outside_ascii"), strict=True):
            g = {k: [r["same_id_target_groups"][original] for r in rows[k]] for k in ("teacher", "same_state_prior", *ARMS)}
            n = [x["count"] for x in g["teacher"]]
            if any([x["count"] for x in v] != n for v in g.values()):
                raise ValueError("Native lexical attribution is not paired on original IDs")
            groups[title] = {"native_targets": sum(n), "nll_by_arm": {k: sum(x["nll"] for x in v) for k, v in g.items()}}
        domains[domain] = {"documents": len(cohort), "original_utf8_bytes": int(b.sum()), "paired": pair,
                           "native_target_groups": groups,
                           "bpb": {k: float(v.sum() / (log(2) * b.sum())) for k, v in loss.items()}}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "per_document_sha256": sha(ROOT / "per_document.json"), "domains": domains, "runtime": timing,
              "native_scoring_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Matched same-state word-start mass empirical result", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        physical = build(p, device)
        rows = rate.encodings(p)
        actual, trace = {}, {}
        W, _, S = identify_sets(Path(p["models"]["same_state_prior"]["path"]), device)
        exact, _, _ = parent.demux(Path(p["models"]["same_state_prior"]["path"]))
        label = np.full(V, 3, dtype=np.uint8)
        si = S.cpu().numpy()
        label[si] = np.where(exact[si], 0, 2)
        label[W.cpu().numpy()] = 1
        for arm in ROLES:
            info = physical["models"][arm] if arm in ARMS else p["models"][arm]
            path = Path(info["path"])
            if arm in ARMS:
                verify(path / "wordstart_mass.json", info["manifest_sha256"])
                net = load_mass(path, device)
            elif arm == "same_state_prior":
                verify(path / "paired_state_adapter.json", info["manifest_sha256"])
                net = paired.load_adapter(path, device)
            else:
                verify(path / "model.safetensors", info["model_sha256"])
                net = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            mem = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            k = arm if arm == "native49k" else "teacher"
            actual[arm] = scriptwise.score(net, k, rows, info.get("boundary_id", 151643), label, device)
            torch.cuda.synchronize(device)
            trace[arm] = {"observed_seconds": monotonic() - start, "resident_cuda_allocated_bytes": mem,
                          "incremental_cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(device) - mem,
                          "actual_physical_parameters": sum(p.numel() for p in net.parameters())}
            del net
            print("Finished true same-state-family mass arm", arm, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "native_arms": actual})
    summarize(p, actual, trace)


@torch.inference_mode()
def probe(gpu):
    p = base.read(LOCK)
    c = base.read(ROOT / "construction.json")
    original = Path(p["models"]["same_state_prior"]["path"])
    model_path = Path(c["models"][CANDIDATE]["path"])
    verify(model_path / "wordstart_mass.json", c["models"][CANDIDATE]["manifest_sha256"])
    a = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    b = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    device = f"cuda:{gpu}"
    rows = []
    with parent.lease(gpu):
        incumbent = paired.load_adapter(original, device)
        model = load_mass(model_path, device)
        scope = torch.zeros(V, dtype=torch.bool, device=device)
        scope[model.lm_head.classified_ASCII] = True
        for prompt in (*parent.native_probe.PROMPTS, "Some technology companies have established standards for their equipment."):
            item = b(prompt, return_tensors="pt", add_special_tokens=False)
            ids = item.input_ids[0].tolist()
            if ids != a(prompt, add_special_tokens=False).input_ids:
                raise ValueError("Original full tokenizer cannot change in the confirmation model")
            x = item.input_ids.to(device)
            y = item.attention_mask.to(device)
            old = incumbent(x, attention_mask=y, use_cache=False, output_hidden_states=True)
            new = model(x, attention_mask=y, use_cache=True, output_hidden_states=True)
            if (not torch.equal(old.hidden_states[-1].view(torch.int16), new.hidden_states[-1].view(torch.int16))
                    or not torch.equal(old.logits[..., ~scope].view(torch.int16), new.logits[..., ~scope].view(torch.int16))):
                raise ValueError("Frozen underlying native input/body or protected nonASCII row changed")
            first = new.logits[:, -1].argmax(-1, keepdim=True)
            x1 = model(first, past_key_values=new.past_key_values, use_cache=True)
            full = model(torch.cat((x, first), 1), use_cache=False).logits[:, -1:]
            gen = model.generate(x, attention_mask=y, max_new_tokens=2, do_sample=False)[0, len(ids):].tolist()
            expected = [int(first.item()), int(x1.logits.argmax().item())]
            if (new.logits.shape != (1, len(ids), V) or x1.logits.shape != (1, 1, V) or x1.logits.dtype != torch.bfloat16
                    or x1.past_key_values.get_seq_length() != len(ids) + 1 or not gen or gen != expected[:len(gen)]):
                raise ValueError("Native full-ID BF16 cache or greedy functional check failed")
            rows.append({"prompt": prompt, "original_native_ids": ids, "same_body_and_non_ASCII_bitwise": True,
                         "cached_full_vocabulary_shape": list(x1.logits.shape), "generated_ids": gen,
                         "cache_vs_contiguous_top1": bool(x1.logits.argmax() == full.argmax()),
                         "cache_vs_contiguous_max_delta_logits": float((x1.logits.float() - full.float()).abs().max()),
                         "whole_ascii_mass_ln_max_abs_drift_after_BF16": float((torch.logsumexp(new.logits.float(), -1) - torch.logsumexp(old.logits.float(), -1)).abs().max())})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "cases": rows})
    print("Real word-start mass runtime reload checked", sha(ROOT / "native_probe.json"), flush=True)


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

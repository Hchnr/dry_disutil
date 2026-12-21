"""Calibrate native ASCII odds without changing total ASCII log mass."""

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
from scipy.optimize import minimize
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from scripts import eval_qwen05_vocab_moment_bias as moment
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

rate, scriptwise, parent, old, base = moment.rate, moment.scriptwise, moment.parent, moment.old, moment.base
V, D, EXACT = rate.V, rate.D, rate.EXACT
ROOT = moment.ROOT.parent / "ascii_partition_calibration"
WORK = moment.WORK.parent / "ascii_partition_calibration"
LOCK = ROOT / "protocol.json"
INITIAL_SOURCE = Path("/tmp/dry_disutil_20261218/qwen05_ascii_partition_frozen_initial.py")
CANDIDATE = "exposure_partition"
CONTROL_ARMS = ("zero_partition", "global_partition", "group_partition", CANDIDATE)
ROLES = ("teacher", "native49k", "cross49k", "incumbent", *CONTROL_ARMS)
CAL = Path("data/eval/wiki_train.jsonl")
ASSESS = {"c4": (old.CORPORA["c4"], 64), "wiki_test": (Path("data/eval/wiki_test.jsonl"), 48),
          "zh": (Path("data/opus100_vocab_eval/zh.jsonl"), 48), "ar": (Path("data/opus100_vocab_eval/ar.jsonl"), 48)}
PARAMETERS = 6
THETA_L2 = np.array([.00025] * 4 + [.002] * 2, dtype=np.float64)


def selection_identity(text):
    return old.han.audit.normalize(text.encode()[:128].decode(errors="ignore"))


def freeze():
    if LOCK.exists():
        lock = base.read(LOCK)
        for f, h in lock["sources"].items():
            path = Path(f)
            if not path.exists() or sha(path) != h:
                if path.resolve() == Path(__file__).resolve() and INITIAL_SOURCE.exists():
                    verify(INITIAL_SOURCE, h)
                    base.seal(ROOT / "fit_guard_recovery.json", {
                        "protocol_sha256": sha(LOCK), "original_source_sha256": h,
                        "corrected_source_sha256": sha(Path(__file__)),
                        "reason": "Permit zero observed positives in a predeclared group. Its negative exposure and the original "
                                  "strictly positive ridge identify the unchanged convex objective. Unique training and frozen "
                                  "assessment documents stay identical.",
                        "first_attempt_student_forwards_before_guard": 4,
                        "first_attempt_student_positions_before_guard": 2048,
                        "first_attempt_fit_called": False,
                        "first_attempt_any_assessment_forward": False,
                    })
                    continue
                archival = path.with_name("nondeterministic_protocol.json")
                if path.name != "protocol.json" or not archival.is_file():
                    raise ValueError(f"Changed frozen file {path}")
                verify(archival, h)
        return lock
    root_construction = moment.ROOT / "construction.json"
    previous = base.read(root_construction)
    verify(moment.LOCK, previous["protocol_sha256"])
    origin = base.read(moment.LOCK)
    anchor = previous["models"][moment.CANDIDATE]
    earlier = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    observed = [r for f in earlier for r in old.prior_rows(base.read(f))]
    used_ids = {r["id"] for r in observed}
    used_preview = {selection_identity(r["text"]) for r in observed}
    used_lines = {selection_identity(t) for r in observed for t in r["text"].splitlines() if len(t) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    for domain, (path, count) in ASSESS.items():
        candidates = [json.loads(line) for line in path.read_text().splitlines()]
        docs[domain] = []
        def salt(r):
            return sha256(f"qwen05-ascii-exposure-blind-v1/{domain}/{r['id']}".encode()).digest()
        for row in sorted(candidates, key=salt):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            k = selection_identity(text)
            if (row["id"] in used_ids or k in used_preview or len(text.encode()) < 128
                    or text != unicodedata.normalize("NFC", text) or any(x in text for x in special)):
                continue
            if domain == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            if domain in ("zh", "ar") and any(selection_identity(t) in used_lines for t in text.splitlines() if len(t) >= 48):
                continue
            used_ids.add(row["id"])
            used_preview.add(k)
            docs[domain].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[domain]) == count:
                break
        if len(docs[domain]) != count:
            raise ValueError(f"Only {len(docs[domain])} eligible {domain} rows")
    tokenizer = Tokenizer.from_file(str(base.SOURCE / "tokenizer.json"))
    train = [json.loads(line) for line in CAL.read_text().splitlines()]
    calibration = []
    for row in sorted(train, key=lambda x: sha256(f"qwen05-ascii-exposure-cal-v1/{x['id']}".encode()).digest()):
        text = row["text"].encode()[:8192].decode(errors="ignore")
        k = selection_identity(text)
        if (row["id"] in used_ids or k in used_preview or len(text) < 1800
                or len(text.encode()) > 1.03 * len(text) or any(x in text for x in special)):
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:512]
        if len(ids) != 512:
            continue
        actual = tokenizer.decode(ids, skip_special_tokens=False)
        used_preview.add(k)
        used_ids.add(row["id"])
        calibration.append({"id": row["id"], "text": actual, "native_ids": ids, "tokens": len(ids)})
        if len(calibration) == 4:
            break
    if len(calibration) != 4:
        raise ValueError("Expected four distinct WikiText training documents of 512 original Qwen tokens")
    files = (Path(__file__), Path(moment.__file__), Path(rate.__file__), Path(scriptwise.__file__), Path(parent.__file__),
             Path(base.__file__), Path(old.__file__), root_construction, CAL, *earlier, *(x[0] for x in ASSESS.values()),
             base.SOURCE / "tokenizer.json", Path("data/opus100_vocab_eval/manifest.json"))
    lock = {"roles": list(ROLES), "calibration": calibration, "docs": docs, "exclusions_previous_protocols": len(earlier),
            "models": {r: origin["models"][r] for r in ("teacher", "native49k", "cross49k")} | {"incumbent": anchor},
            "sources": {str(f): sha(f) for f in files}, "design": "ASCII-only native logit redistribution, subtract the identical "
              "position-dependent log-partition increase from all eligible ASCII rows. Eligible IDs have source raw bytes all in "
              "[32,126] and at least one ASCII letter/digit; controls and unencodable physical padding are excluded. Five groups "
              "split exact rows at source ID 4096 and alphabetic tail rows at 65000, with other eligible tails in the fifth group. "
              "Fit at most four fixed intercepts, two slopes conditioned on clipped raw ASCII tail/exact log odds ([-10,-1], center "
              "-5, scale 3), convex conditional NLL on WikiText-2 ASCII positive next-token targets. No data selects rule or model. "
              "Use 0, one shared intercept, four unconditional intercepts, and full six coefficients as physical controls. Keep BF16 "
              "parameters by zeroing the six smallest-absolute existing biases among the 271 unencodable padded IDs and replacing "
              "their stored slots with six fitted/control BF16 values. All deployable variants are scored in one run. No teacher "
              "use in fitting, no backpropagation through a model.",
            "holds": "English C4 and WikiText test both against original 49k paired 95% upper <=0 to claim closure. Non-inferiority relative "
                     "to moment incumbent in both non-English domains uses paired 95% upper <=+0.01 BPB. Novelty requires paired "
                     "improvement against both grouped and global controls. Source and control measured even if gates fail.",
            "calibration_tokens": 2048, "numeric_intercept_ridge": THETA_L2.tolist(),
            "relative_group_reference": 0, "absolute_intercept_bound": 6., "absolute_exposure_slope_bound": 2.,
            "physical_parameter_count": anchor["parameters"], "maximum_bytes": origin["maximum_bytes"]}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, lock)
    print("ASCII partition calibration frozen", sha(LOCK), [r["id"] for r in calibration], {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def word_index(exact):
    _, _, qv, _, _, _ = base.vocabularies()
    group = np.zeros(V, dtype=np.int8) - 1
    for symbol, i in qv.items():
        token = base.payload(symbol)
        if any(b < 32 or b > 126 for b in token):
            continue
        form = token.decode("ascii").strip()
        if not any(c.isalnum() for c in form):
            continue
        if exact[i]:
            group[i] = 0 if i < 4096 else 1
        elif all(c.isalpha() or c in "'-" for c in form):
            group[i] = 2 if i < 65000 else 3
        else:
            group[i] = 4
    return group


def group_lses(logits, ids):
    return torch.stack([torch.logsumexp(logits.index_select(-1, members).float(), dim=-1) for members in ids], dim=-1)


def exposure(q):
    return (torch.clamp(torch.logsumexp(q[..., 2:], -1) - torch.logsumexp(q[..., :2], -1), -10., -1.) + 5.) / 3.


def features_np(q):
    f = np.zeros((len(q), 5, PARAMETERS), dtype=np.float64)
    u = np.logaddexp.reduce(q[:, 2:], axis=-1) - np.logaddexp.reduce(q[:, :2], axis=-1)
    z = (u.clip(-10, -1) + 5) / 3
    f[:, [1, 2, 3, 4], [0, 1, 2, 3]] = 1
    f[:, 2:, 4] = z[:, None]
    f[:, 1, 5] = z
    return f, z


def fit(q, y, arm):
    f, exp = features_np(q)
    if arm == "zero_partition":
        return np.zeros(PARAMETERS), {"success": True, "calls": 0}
    if arm == "global_partition":
        mapping = np.array([[0., 1., 1., 1., 0., 0.]]).T
        box = [(-6., 6.)]
    elif arm == "group_partition":
        mapping = np.eye(PARAMETERS)[:, :4]
        box = [(-6., 6.)] * 4
    else:
        mapping = np.eye(PARAMETERS)
        box = [(-6., 6.)] * 4 + [(-2., 2.)] * 2
    design = f @ mapping
    target = design[np.arange(len(y)), y]

    def loss(psi):
        theta = mapping @ psi
        offsets = design @ psi
        v = q + offsets
        v -= v.max(axis=1, keepdims=True)
        mass = np.exp(v)
        pred = mass / mass.sum(axis=1, keepdims=True)
        obj = -np.log(pred[np.arange(len(y)), y]).mean() + .5 * (THETA_L2 @ theta**2)
        grad = ((pred[..., None] * design).sum(axis=1) - target).mean(axis=0) + mapping.T @ (THETA_L2 * theta)
        return obj, grad

    solution = minimize(loss, np.zeros(mapping.shape[1]), method="L-BFGS-B", jac=True, bounds=box,
                        options={"maxiter": 400, "gtol": 1e-10, "ftol": 1e-13})
    if not solution.success:
        raise ValueError(f"The fixed convex exposure fit failed: {solution.message}")
    return mapping @ solution.x, {"success": bool(solution.success), "calls": int(solution.nfev),
                                  "initial_objective": float(loss(np.zeros_like(solution.x))[0]), "final_objective": float(solution.fun),
                                  "observed_training_exposure_feature_quantiles": np.quantile(exp, [0, .1, .5, .9, 1]).tolist()}


class PartitionHead(rate.RateHead):
    def __init__(self, tensors, logical, parents, sizes, compact, removed, theta, groups):
        super().__init__(tensors, logical, parents, sizes)
        self.moment_bias = nn.Parameter(compact, requires_grad=False)
        self.partition_params = nn.Parameter(theta, requires_grad=False)
        kept = np.ones(compact.numel() + PARAMETERS, dtype=bool)
        kept[removed] = False
        reconstructed = torch.zeros(len(kept), dtype=torch.bfloat16)
        reconstructed[kept] = self.moment_bias.detach()
        self.register_buffer("filled_moment_bias", reconstructed, persistent=False)
        self.register_buffer("eligible", torch.from_numpy(np.flatnonzero(groups >= 0)), persistent=False)
        self.register_buffer("eligible_group", torch.from_numpy(groups[groups >= 0].astype(np.int64)), persistent=False)
        for i in range(5):
            self.register_buffer(f"partition_{i}", torch.from_numpy(np.flatnonzero(groups == i)), persistent=False)

    def unmodified_head(self, hidden):
        exact = F.linear(hidden, self.weight)
        project = [F.linear(hidden, getattr(self, f"basis{i}")) for i in range(3)]
        parts = [exact]
        for c, first, last in self.bins:
            coeff = getattr(self, f"coeff{c}")
            tail = F.linear(project[c // len(rate.RANKS)][..., :coeff.size(1)], coeff)
            out = torch.addcmul(tail, exact.index_select(-1, self.parents[first:last]), self.scales[first:last])
            if c < rate.AR:
                out = out + self.filled_moment_bias[first:last]
            parts.append(out)
        return torch.cat(parts, dim=-1).index_select(-1, self.logical)

    def forward(self, hidden):
        raw = self.unmodified_head(hidden)
        idx = tuple(getattr(self, f"partition_{i}") for i in range(5))
        q = group_lses(raw, idx)
        s = exposure(q)
        theta = self.partition_params.float()
        delta = torch.stack((torch.zeros_like(s), theta[0] + theta[5] * s, theta[1] + theta[4] * s,
                             theta[2] + theta[4] * s, theta[3] + theta[4] * s), dim=-1)
        normalization = torch.logsumexp(q + delta, dim=-1) - torch.logsumexp(q, dim=-1)
        original = raw.index_select(-1, self.eligible).float()
        corrected = (original + delta.index_select(-1, self.eligible_group) - normalization[..., None]).bfloat16()
        return raw.index_copy_(-1, self.eligible, corrected)


def load_ascii(path, device):
    path = Path(path)
    receipt = base.read(path / "ascii_partition.json")
    for n, h in receipt["files"].items():
        verify(path / n, h)
    exact, parents, _ = parent.demux(path)
    rate_codes = rate.code_bins(path)
    sizes = np.bincount(rate_codes, minlength=rate.CODE_COUNT).tolist()
    if sizes != receipt["physical_group_sizes"]:
        raise ValueError("Preserved residual code groups no longer restore their shape")
    order = np.concatenate([np.flatnonzero(rate_codes == i) for i in range(rate.CODE_COUNT)])
    logical = np.empty(V, dtype=np.int64)
    logical[exact] = np.arange(EXACT)
    logical[np.flatnonzero(~exact)[order]] = EXACT + np.arange(rate.TAIL)
    groups = word_index(exact)
    if sha256(groups.tobytes()).hexdigest() != receipt["ascii_group_sha256"]:
        raise ValueError("ASCII group construction no longer matches the original tokenizer")
    shared = {k: nn.Parameter(v, requires_grad=False) for k, v in load_file(path / "vocabulary.safetensors").items()}
    moments = load_file(path / "ascii_calibration.safetensors")
    removed = np.frombuffer((path / "removed_padding_bias_ids.bin").read_bytes(), dtype="<u4").astype(np.int64)
    if (len(removed) != PARAMETERS or len(set(removed)) != PARAMETERS or moments["theta"].numel() != PARAMETERS
            or moments["compact_bias"].numel() + PARAMETERS != sum(sizes[:rate.AR]) or np.any(removed >= sum(sizes[:rate.AR]))):
        raise ValueError("Allocation did not exchange exactly six physical scalar slots")
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if (cfg.model_type, cfg.vocab_size, cfg.hidden_size, cfg.tie_word_embeddings) != ("qwen2", V, D, True):
        raise ValueError("Original stock Qwen model geometry changed")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    ix = torch.from_numpy(logical)
    bank = torch.from_numpy(parents[order])
    model.set_input_embeddings(rate.RateInput(shared, ix, bank, sizes))
    model.set_output_embeddings(PartitionHead(shared, ix, bank, sizes, moments["compact_bias"], removed, moments["theta"], groups))
    missing, unexpected = model.load_state_dict(load_file(path / "model.safetensors"), strict=False, assign=True)
    allowed = {f"{p}.{k}" for p in ("model.embed_tokens", "lm_head") for k in shared}
    allowed |= {"lm_head.moment_bias", "lm_head.partition_params"}
    if set(missing) != allowed or unexpected or any(p.is_meta for p in model.parameters()):
        raise ValueError(f"Native ordinary Qwen body and input/output shape audit failed: {missing}, {unexpected}")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = model.to(device).eval()
    a, b = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(x.numel() for x in model.parameters()) != receipt["parameters"]
            or any(x.dtype != torch.bfloat16 for x in model.parameters()) or any(getattr(a, k) is not getattr(b, k) for k in shared)):
        raise ValueError("Exact stored parameter budget or shared native weights changed")
    return model


def build(plan, device):
    proof = ROOT / "construction.json"
    if proof.exists():
        bundle = base.read(proof)
        verify(LOCK, bundle["protocol_sha256"])
        for arm in bundle["models"].values():
            for f, digest in arm["files"].items():
                verify(Path(arm["path"]) / f, digest)
        return bundle
    incumbent = plan["models"]["incumbent"]
    path = Path(incumbent["path"])
    verify(path / "moment_vocabulary.json", incumbent["storage_manifest_sha256"])
    exact, _, _ = parent.demux(path)
    codes = rate.code_bins(path)
    native_ids = np.flatnonzero(~exact)
    code_order = np.concatenate([np.flatnonzero(codes == c) for c in range(rate.CODE_COUNT)])
    inverse = np.argsort(code_order)
    old_bias = load_file(path / "readout_bias.safetensors")["bias"]
    pad_slots = inverse[native_ids >= 151665]
    pad_slots = pad_slots[pad_slots < old_bias.numel()]
    closest = np.lexsort((pad_slots, old_bias[pad_slots].float().abs().numpy()))[:PARAMETERS]
    removed = np.sort(pad_slots[closest])
    if len(removed) != PARAMETERS:
        raise ValueError("Expected six unencodable physical padding slots to release")
    pad_ids = native_ids[code_order[removed]]
    if np.any(pad_ids < 151665):
        raise ValueError("Calibrating the readout may not zero any real tokenizer ID")
    keep_bias = np.ones(len(old_bias), dtype=bool)
    keep_bias[removed] = False
    groups = word_index(exact)
    members = tuple(torch.from_numpy(np.flatnonzero(groups == i)).to(device) for i in range(5))
    model = moment.load_moment_model(path, device)
    observed, positives, per_train = [], [], {}
    for row in plan["calibration"]:
        ids = row["native_ids"]
        x = torch.tensor([[151643, *ids[:-1]]], device=device)
        hidden = model.model(x, use_cache=False).last_hidden_state[0]
        grouped = torch.cat([group_lses(model.lm_head(h), members).cpu() for h in hidden.split(128)]).double().numpy()
        y = groups[ids]
        mask = y >= 0
        observed.append(grouped[mask])
        positives.append(y[mask])
        per_train[row["id"]] = {"native_tokens": len(ids), "actual_ASCII_eligible_targets": int(mask.sum()),
                                "positive_counts_by_group": np.bincount(y[mask], minlength=5).tolist()}
    del model
    Q, Y = np.concatenate(observed), np.concatenate(positives)
    if len(Q) > 2048 or not np.any(Y <= 1) or not np.any(Y >= 2):
        raise ValueError("Calibration requires actual exact and tail positives within the token cap")
    base.seal(ROOT / "fit_group_lses.json", {"protocol_sha256": sha(LOCK), "actual_ascii_group_logits_F64": Q.tolist(),
                                            "actual_group_targets": Y.tolist(), "actual_forward_counts": per_train})
    WORK.mkdir(parents=True, exist_ok=True)
    physical = {}
    for role in CONTROL_ARMS:
        theta, diagnostics = fit(Q, Y, role)
        rounded = torch.from_numpy(theta).bfloat16()
        directory = WORK / role
        directory.mkdir(parents=True, exist_ok=True)
        for name in (*old.ASSETS, "logical_index.bin", "rate_codes.bin"):
            shutil.copyfile(path / name, directory / name)
        for name in ("model.safetensors", "vocabulary.safetensors"):
            if not (directory / name).exists():
                os.link(path / name, directory / name)
        (directory / "removed_padding_bias_ids.bin").write_bytes(removed.astype("<u4").tobytes())
        save_file({"compact_bias": old_bias[keep_bias], "theta": rounded}, directory / "ascii_calibration.safetensors")
        actual = load_file(directory / "ascii_calibration.safetensors")
        if not torch.equal(actual["compact_bias"].view(torch.int16), old_bias[keep_bias].view(torch.int16)):
            raise ValueError("Kept physical moment bias rows changed")
        body = load_file(directory / "model.safetensors")
        tensors = load_file(directory / "vocabulary.safetensors")
        count = sum(v.numel() for v in (*body.values(), *tensors.values(), *actual.values()))
        names = ("model.safetensors", "vocabulary.safetensors", "logical_index.bin", "rate_codes.bin",
                 "removed_padding_bias_ids.bin", "ascii_calibration.safetensors")
        nbytes = sum((directory / name).stat().st_size for name in names)
        if count != plan["physical_parameter_count"] or nbytes > plan["maximum_bytes"]:
            raise ValueError("Fitted model exceeds the same original parameter/byte budget")
        files = {n: sha(directory / n) for n in (*old.ASSETS, *names)}
        manifest = {"parameters": count, "bytes": nbytes, "files": files,
                    "ascii_group_sha256": sha256(groups.tobytes()).hexdigest(),
                    "physical_group_sizes": np.bincount(codes, minlength=rate.CODE_COUNT).tolist()}
        base.seal(directory / "ascii_partition.json", manifest)
        physical[role] = manifest | {"path": str(directory), "manifest_sha256": sha(directory / "ascii_partition.json"),
                                     "fit_intercepts_and_exposure_BF16": rounded.float().tolist(), "fit": diagnostics}
    value = {"protocol_sha256": sha(LOCK), "models": physical, "calibration_wikitext_train_rows": per_train,
             "actual_full_score_teacher_construction_forwards": 0, "actual_student_construction_forwards": 4,
             "repeated_student_construction_forwards_in_aborted_guard_attempt": 4 if (ROOT / "fit_guard_recovery.json").exists() else 0,
             "construction_raw_tokens": 2048, "eligible_calibration_targets": len(Y),
             "pre_fit_group_lses_sha256": sha(ROOT / "fit_group_lses.json"),
             "reused_padding_ids": pad_ids.tolist(), "old_bias_values_on_reused_inaccessible_ids": old_bias[removed].float().tolist(),
             "ascii_group_rows": np.bincount(groups[groups >= 0], minlength=5).tolist()}
    base.seal(proof, value)
    print("ASCII physical heads sealed", sha(proof), {k: v["fit_intercepts_and_exposure_BF16"] for k, v in physical.items()}, flush=True)
    return value


def score(model, role, rows, bos, labels, device):
    result = {}
    for domain, docs in rows.items():
        result[domain] = []
        for record in docs:
            ids = record[role]
            x = torch.tensor([[bos, *ids[:-1]]], device=device)
            y = torch.tensor(ids, device=device)
            hidden = model.model(x, use_cache=False).last_hidden_state[0]
            loss = []
            for h, z in zip(hidden.split(128), y.split(128), strict=True):
                logits = model.lm_head(h)
                if logits.dtype != torch.bfloat16 or logits.size(-1) != model.config.vocab_size:
                    raise ValueError("Native BF16 full-vocabulary logit interface changed")
                loss.append(F.cross_entropy(logits.float(), z, reduction="none"))
            nll = torch.cat(loss).double().cpu().numpy()
            if not np.isfinite(nll).all():
                raise ValueError("Nonfinite document loss")
            item = {"id": record["id"], "bytes": record["bytes"], "tokens": len(ids), "nll": float(nll.sum())}
            if role == "teacher":
                exposed = labels[np.asarray(ids)] >= 0
                item["ascii_eligible"] = {"targets": int(exposed.sum()), "nll": float(nll[exposed].sum())}
                item["untouched"] = {"targets": int((~exposed).sum()), "nll": float(nll[~exposed].sum())}
            result[domain].append(item)
    return result


def summarize(plan, results, runtime):
    rng = np.random.default_rng(20261223)
    output = {}
    for domain, docs in plan["docs"].items():
        ids = [r["id"] for r in docs]
        size = np.array([r["bytes"] for r in docs])
        roles = {r: results[r][domain] for r in ROLES}
        if any([x["id"] for x in v] != ids or [x["bytes"] for x in v] != size.tolist() for v in roles.values()):
            raise ValueError("Assessment controls must pair on the same raw-document UTF-8 bytes")
        N = {k: np.array([r["nll"] for r in v]) for k, v in roles.items()}
        draw = rng.integers(0, len(docs), (10000, len(docs)))
        units = log(2) * size[draw].sum(1)
        pairs = {}
        for arm in CONTROL_ARMS:
            pairs[arm] = {}
            for ref in ROLES:
                if ref == arm:
                    continue
                difference = N[arm] - N[ref]
                pairs[arm][ref] = {"delta_bpb": float(difference.sum() / (log(2) * size.sum())),
                                   "interval95_bpb": np.quantile(difference[draw].sum(1) / units, [.025, .975]).tolist()}
        groups = {}
        for t in ("ascii_eligible", "untouched"):
            values = {k: [r[t] for r in roles[k]] for k in (*CONTROL_ARMS, "incumbent")}
            counts = [x["targets"] for x in values["incumbent"]]
            if any(counts != [x["targets"] for x in v] for v in values.values()):
                raise ValueError("Causal target subgroup coordinates differ")
            groups[t] = {"count": sum(counts), "total_nll_by_arm": {k: sum(x["nll"] for x in v) for k, v in values.items()}}
        output[domain] = {"doc_count": len(docs), "utf8_bytes": int(size.sum()), "paired": pairs, "target_decomposition": groups,
                          "bpb": {k: float(v.sum() / (log(2) * size.sum())) for k, v in N.items()},
                          "vs_native_49k_upper_at_most_0": pairs[CANDIDATE]["native49k"]["interval95_bpb"][1] <= 0,
                          "vs_incumbent_upper_at_most_001": pairs[CANDIDATE]["incumbent"]["interval95_bpb"][1] <= .01}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "model_construction_sha256": sha(ROOT / "construction.json"),
              "per_document_sha256": sha(ROOT / "per_document.json"), "domains": output, "runtime": runtime,
              "number_of_assessment_forwards": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("ASCII partition empirical frozen score", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        construction = build(plan, device)
        rows = rate.encodings(plan)
        original = Path(plan["models"]["incumbent"]["path"])
        exact, _, _ = parent.demux(original)
        label = word_index(exact)
        actual, stats = {}, {}
        for arm in ROLES:
            entry = construction["models"][arm] if arm in CONTROL_ARMS else plan["models"][arm]
            path = Path(entry["path"])
            torch.cuda.empty_cache()
            if arm in CONTROL_ARMS:
                verify(path / "ascii_partition.json", entry["manifest_sha256"])
                model = load_ascii(path, device)
            elif arm == "incumbent":
                model = moment.load_moment_model(path, device)
            else:
                verify(path / "model.safetensors", entry["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            resident = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            native = arm if arm in ("native49k", "cross49k") else "teacher"
            actual[arm] = score(model, native, rows, entry.get("boundary_id", 151643), label, device)
            torch.cuda.synchronize(device)
            stats[arm] = {"cuda_resident_bytes": resident, "cuda_peak_increment_bytes": torch.cuda.max_memory_allocated(device) - resident,
                          "observed_document_loop_seconds": monotonic() - start,
                          "actual_parameter_count": sum(q.numel() for q in model.parameters())}
            del model
            print("Completed same exact raw assessment", arm, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "roles": actual})
    summarize(plan, actual, stats)


@torch.inference_mode()
def probe(gpu):
    info = base.read(ROOT / "construction.json")
    path = Path(info["models"][CANDIDATE]["path"])
    verify(path / "ascii_partition.json", info["models"][CANDIDATE]["manifest_sha256"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    original = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    device = f"cuda:{gpu}"
    cases = []
    with parent.lease(gpu):
        model = load_ascii(path, device)
        keep = torch.ones(V, dtype=torch.bool, device=device)
        keep[model.lm_head.eligible] = False
        for text in (*parent.native_probe.PROMPTS, "What time will we finish the English report? A few names and figures: 1982, 2026."):
            batch = tokenizer(text, add_special_tokens=False, return_tensors="pt")
            if batch.input_ids[0].tolist() != original(text, add_special_tokens=False).input_ids:
                raise ValueError("Original full native tokenizer no longer matches")
            x = batch.input_ids.to(device)
            attn = batch.attention_mask.to(device)
            a = model(x, attention_mask=attn, output_hidden_states=True, use_cache=True)
            raw = model.lm_head.unmodified_head(a.hidden_states[-1])
            z = torch.logsumexp(a.logits.float(), dim=-1) - torch.logsumexp(raw.float(), dim=-1)
            if not torch.equal(a.logits[..., keep].view(torch.int16), raw[..., keep].view(torch.int16)):
                raise ValueError("Selective odds calibration modified some ineligible native logits")
            greedy = a.logits[:, -1].argmax(-1, keepdim=True)
            n = int(a.past_key_values.get_seq_length())
            b = model(greedy, past_key_values=a.past_key_values, use_cache=True)
            full = model(torch.cat((x, greedy), dim=1), use_cache=False).logits[:, -1:]
            gen = model.generate(x, attention_mask=attn, do_sample=False, max_new_tokens=2)[0, n:].tolist()
            expected = [int(greedy.item()), int(b.logits.argmax().item())]
            if (a.logits.shape != (1, n, V) or b.logits.shape != (1, 1, V) or b.logits.dtype != torch.bfloat16
                    or b.past_key_values.get_seq_length() != n + 1 or not gen or gen != expected[:len(gen)]):
                raise ValueError("Ordinary native full-vocab greedy or dynamic KV verification failed")
            cases.append({"prompt": text, "native_logit_shape": list(a.logits.shape), "full_log_partition_max_abs_after_BF16": float(z.abs().max()),
                          "noneligible_native_logits_bitwise_unchanged": True, "generated_ids": gen,
                          "cached_vs_contiguous_max_logit_delta": float((full.float() - b.logits.float()).abs().max()),
                          "cached_vs_contiguous_top1_equal": bool(full.argmax() == b.logits.argmax())})
    base.seal(ROOT / "native_probe.json", {"construction_sha256": sha(ROOT / "construction.json"), "probes": cases})
    print("Native scoped full vocabulary and generate checked", sha(ROOT / "native_probe.json"), flush=True)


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

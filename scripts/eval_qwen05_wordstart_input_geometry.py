"""Equal-byte 4-bit-per-axis word-start input/readout geometry intervention."""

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
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_lexical_residual_partition as lex
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

rate, scriptwise, parent, old, base, ascii_cal = lex.rate, lex.scriptwise, lex.parent, lex.old, lex.base, lex.ascii_cal
V, D, EXACT = lex.V, lex.D, lex.EXACT
ROOT = lex.ROOT.parent / "wordstart_input_geometry"
WORK = lex.WORK.parent / "wordstart_input_geometry"
LOCK = ROOT / "protocol.json"
CANDIDATE = "input_qkv"
EUCLIDEAN = "input_euclidean"
READOUT = "readout_qkv"
NEUTRAL = "same_bytes_neutral"
ARMS = (NEUTRAL, EUCLIDEAN, READOUT, CANDIDATE)
ROLES = ("teacher", "native49k", "cross49k", "incumbent", *ARMS)
ENGLISH_EWT = Path("/tmp/dry_disutil_20261218/qwen05_moment_confirmation_corpora/en_ewt-ud-test.conllu")
EWT_RELEASE = "c5baffde1e106bcd828c520109eb905bfc3ac06f"
EWT_SHA = "b837531faddd54f5c89cf5259cfe5306b075556a9ff19b2271393df29c6b02f8"
CORPORA = {"c4": (Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"), 64),
           "ewt": (ENGLISH_EWT, 64),
           "zh": (Path("data/opus100_envelope_validation/zh.jsonl"), 48),
           "ar": (Path("data/opus100_envelope_validation/ar.jsonl"), 48)}
FILE = "wordstart_gain_indices.bin"


def source_documents(domain, path):
    if domain != "ewt":
        return [json.loads(line) for line in path.read_text().splitlines()]
    verify(path, EWT_SHA)
    paragraphs = {}
    document = None
    for line in path.read_text().splitlines():
        if line.startswith("# newdoc id = "):
            document = line.removeprefix("# newdoc id = ")
            paragraphs[document] = []
        if line.startswith("# text = "):
            if document is None:
                raise ValueError("Missing original EWT source document ID")
            paragraphs[document].append(line.removeprefix("# text = "))
    if len(paragraphs) != 316:
        raise ValueError("Unexpected original English-EWT official test document count")
    return [{"id": f"UD-English-EWT/r2.17/test/{k}", "text": "\n".join(lines)} for k, lines in paragraphs.items()]


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, h in p["source_files"].items():
            path = Path(f)
            if sha(path) != h and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, h)
        return p
    anchor_receipt = lex.ROOT / "construction.json"
    prior = base.read(anchor_receipt)
    verify(lex.LOCK, prior["protocol_sha256"])
    before = base.read(lex.LOCK)
    earlier = sorted(p for p in base.ROOT.rglob("protocol.json") if ROOT not in p.parents)
    records = [item for f in earlier for item in old.prior_rows(base.read(f))]
    used_ids = {x["id"] for x in records}
    used_start = {ascii_cal.selection_identity(x["text"]) for x in records}
    old_lines = {ascii_cal.selection_identity(l) for x in records for l in x["text"].splitlines() if len(l) >= 48}
    _, _, _, _, qa, sa = base.vocabularies()
    controls = qa.keys() | sa.keys()
    docs = {}
    for domain, (path, count) in CORPORA.items():
        items = source_documents(domain, path)
        docs[domain] = []
        def ordinal(row):
            return sha256(f"qwen05-word-start-input-geometry-v1/{domain}/{row['id']}".encode()).digest()
        for row in sorted(items, key=ordinal):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            head = ascii_cal.selection_identity(text)
            if (row["id"] in used_ids or head in used_start or len(text.encode()) < 128 or any(c in text for c in controls)
                    or unicodedata.normalize("NFC", text) != text):
                continue
            if domain == "zh" and sum(old.han.calibration.han(c) for c in text) < 20:
                continue
            if domain == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 20:
                continue
            if domain in ("zh", "ar") and any(ascii_cal.selection_identity(x) in old_lines for x in text.splitlines() if len(x) >= 48):
                continue
            used_ids.add(row["id"])
            used_start.add(head)
            docs[domain].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            if len(docs[domain]) == count:
                break
        if len(docs[domain]) != count:
            raise ValueError(f"Insufficient fresh {domain} cohort: {len(docs[domain])}/{count}")
    sources = (Path(__file__), Path(lex.__file__), Path(ascii_cal.__file__), Path(rate.__file__), Path(parent.__file__),
               Path(base.__file__), Path(scriptwise.__file__), anchor_receipt, *earlier, *(k[0] for k in CORPORA.values()))
    plan = {"docs": docs, "roles": list(ROLES), "previous_exclusion_protocols": len(earlier), "source_files": {str(f): sha(f) for f in sources},
            "official_EWT_source": {"repo": "UniversalDependencies/UD_English-EWT", "release": "r2.17", "commit": EWT_RELEASE,
                                    "file": ENGLISH_EWT.name, "sha256": EWT_SHA, "source_documents": 316, "split": "test",
                                    "parsing": "Join exact native # text fields within their original # newdoc id."},
            "models": {k: before["models"][k] for k in ("teacher", "native49k", "cross49k")} | {"incumbent": prior["models"][lex.CANDIDATE]},
            "maximum_native49k_bytes": 803908888, "preserved_tokenizer_count": V, "new_text_tokens": 0,
            "new_teacher_model_forwards": 0, "new_student_model_forwards": 0, "model_gradient_backwards": 0,
            "a_grid": [1 + (k - 6) / 16 for k in range(16)], "b_grid": [(k - 8) / 16 for k in range(16)],
            "geometry": "Use the preexisting ASCII-space-prefixed Other family only. Each tuned row is a*reconstructed+b*exact_parent, "
                        "with one stored byte indexing two fixed BF16 grid coefficients. Select grid points by either pure fractional "
                        "row Euclidean error, or its equally weighted sum with fractional initial RMS-normalized Q/K/V projection "
                        "error against the exact original teacher row. Use exact teacher first input RMS scale and epsilon and form "
                        "the PSD metric from its weight Gram matrices, adding each Q/K/V Gram divided by its trace. "
                        "Probe identical qkv-selected codes in input only and in output only, and compare true equal-byte identity "
                        "and Euclidean input controls. Preserve all original shared factors, parents, ranks, body, exact rows, "
                        "entire Han/Arabic routes, moment and six ASCII calibration parameters. No empirical model inference or "
                        "scored data is used for this new scalar geometry.",
            "decision": "Predeclared input-QKV candidate versus native49k needs 95% paired upper endpoint <=0 in both fresh English "
                        "domains for closure. Other arms diagnose transfer only. Both non-English paired upper endpoints <=+.01 BPB "
                        "against prior incumbent for no meaningful regression. Input-only advantaged over readout-only is tested "
                        "on the same stored code vector and no score picks a deployment mode."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, plan)
    print("Root input/readout orthogonal word-start study frozen", sha(LOCK), {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def vectors(device):
    a = torch.arange(16, dtype=torch.float64, device=device) / 16 + .625
    b = (torch.arange(16, dtype=torch.float64, device=device) - 8) / 16
    return a, b


def metric(body, device):
    scale = body["model.layers.0.input_layernorm.weight"].to(device).double()
    G = torch.zeros((D, D), dtype=torch.float64, device=device)
    pieces = {}
    for name in ("q_proj", "k_proj", "v_proj"):
        w = body[f"model.layers.0.self_attn.{name}.weight"].to(device).double() * scale
        weight = w.T @ w
        tr = weight.trace()
        pieces[name] = float(tr)
        G.add_(weight / tr)
    return G / 3, pieces


def quadratics(x, p, w, G):
    e = torch.stack((x, p, w), dim=1).double()
    direct = e @ e.transpose(1, 2)
    transformed = (e @ G) @ e.transpose(1, 2)
    return direct, transformed


def grid_losses(x, p, w, G, epsilon):
    scales, alphas = vectors(x.device)
    A = scales.repeat_interleave(16)[None, :]
    B = alphas.repeat(16)[None, :]
    plain, F = quadratics(x, p, w, G)
    n2 = (A.square() * plain[:, 0, 0, None] + 2 * A * B * plain[:, 0, 1, None] + B.square() * plain[:, 1, 1, None]).clamp_min(1e-20)
    dot = A * plain[:, 0, 2, None] + B * plain[:, 1, 2, None]
    err = (n2 - 2 * dot + plain[:, 2, 2, None]) / plain[:, 2, 2, None].clamp_min(1e-20)
    v = A.square() * F[:, 0, 0, None] + 2 * A * B * F[:, 0, 1, None] + B.square() * F[:, 1, 1, None]
    ref_v = F[:, 2, 2, None] / (plain[:, 2, 2, None] + D * epsilon)
    cross = A * F[:, 0, 2, None] + B * F[:, 1, 2, None]
    denom = n2 + D * epsilon
    proj = (v / denom + ref_v - 2 * cross / (denom * (plain[:, 2, 2, None] + D * epsilon)).sqrt()) / ref_v.clamp_min(1e-20)
    return err.argmin(-1).to(torch.uint8), (err + proj).argmin(-1).to(torch.uint8)


def residual_metrics(x, w, G, eps):
    a, b = x.double(), w.double()
    transformed = a / (a.square().sum(-1, keepdim=True) + D * eps).sqrt()
    target = b / (b.square().sum(-1, keepdim=True) + D * eps).sqrt()
    d = transformed - target
    return torch.stack(((a - b).square().sum(-1) / b.square().sum(-1),
                        ((d @ G) * d).sum(-1) / ((target @ G) * target).sum(-1)), dim=1)


def reconstruct_input(x, p, code):
    a = ((code >> 4).to(torch.bfloat16) / 16 + .625)
    b = ((code & 15).to(torch.bfloat16) - 8) / 16
    return torch.addcmul(x * a[:, None], p, b[:, None])


def build(plan, device):
    final = ROOT / "construction.json"
    if final.exists():
        receipt = base.read(final)
        verify(LOCK, receipt["protocol_sha256"])
        for m in receipt["models"].values():
            for k, dig in m["files"].items():
                verify(Path(m["path"]) / k, dig)
        return receipt
    anchor = plan["models"]["incumbent"]
    path = Path(anchor["path"])
    verify(path / "lexical_partition.json", anchor["manifest_sha256"])
    for f, h in anchor["files"].items():
        verify(path / f, h)
    weights = load_file(path / "vocabulary.safetensors")
    exact, parents, _ = parent.demux(path)
    tags = lex.decode(path)
    order = np.concatenate([np.flatnonzero(tags == i) for i in range(lex.BINS)])
    rows = np.flatnonzero(~exact)
    teacher = plan["models"]["teacher"]
    teacher_weights = Path(teacher["path"]) / "model.safetensors"
    verify(teacher_weights, teacher["model_sha256"])
    original = load_file(teacher_weights)
    true = original.pop(base.EMBED)
    if not torch.equal(weights["weight"].view(torch.int16), true[exact].view(torch.int16)):
        raise ValueError("Actual fixed teacher parent weights changed")
    epsilon = base.read(path / "config.json")["rms_norm_eps"]
    G, traces = metric(original, device)
    w = weights["weight"].to(device)
    basis = weights["basis0"].to(device)
    start = 0
    plain, qkv = [], []
    numbers = torch.zeros((3, 2), dtype=torch.float64, device=device)
    for k in range(5):
        coeff = weights[f"coeff{k}"]
        input_indices = order[start:start+len(coeff)]
        for offset in range(0, len(coeff), 2048):
            stop = min(offset + 2048, len(coeff))
            idx = torch.from_numpy(parents[input_indices[offset:stop]]).to(device)
            p = w[idx]
            c = coeff[offset:stop].to(device)
            s = weights["scales"][start+offset:start+stop].to(device)
            x = torch.addcmul(F.linear(c, basis[:c.size(1)].T), p, s[:, None])
            y = true[rows[input_indices[offset:stop]]].to(device)
            eu, ge = grid_losses(x, p, y, G, epsilon)
            plain.append(eu.cpu())
            qkv.append(ge.cpu())
            actual = (x, reconstruct_input(x, p, eu), reconstruct_input(x, p, ge))
            for i, value in enumerate(actual):
                numbers[i] += residual_metrics(value, y, G, epsilon).sum(0)
        start += len(coeff)
    codes = {EUCLIDEAN: torch.cat(plain), CANDIDATE: torch.cat(qkv)}
    codes[READOUT] = codes[CANDIDATE]
    codes[NEUTRAL] = torch.full((start,), (6 << 4) + 8, dtype=torch.uint8)
    if any(len(x) != start for x in codes.values()):
        raise ValueError("Physical scalar slots must cover exactly the locked word-start rows")
    work = {}
    for arm, code in codes.items():
        out = WORK / arm
        out.mkdir(parents=True, exist_ok=True)
        for f, h in anchor["files"].items():
            if not (out / f).exists():
                os.link(path / f, out / f)
            verify(out / f, h)
        shutil.copyfile(path / "lexical_partition.json", out / "lexical_partition.json")
        verify(out / "lexical_partition.json", anchor["manifest_sha256"])
        (out / FILE).write_bytes(code.numpy().tobytes())
        if not np.array_equal(np.frombuffer((out / FILE).read_bytes(), dtype=np.uint8), code.numpy()):
            raise ValueError("Written coefficients are not the actual shared input/readout scalar codes")
        bytes_total = anchor["bytes"] + (out / FILE).stat().st_size
        if bytes_total > plan["maximum_native49k_bytes"]:
            raise ValueError("Model and exact gain metadata exceed the native49k cap")
        placement = "input" if arm in (EUCLIDEAN, CANDIDATE) else "output" if arm == READOUT else "neutral"
        files = anchor["files"] | {FILE: sha(out / FILE), "lexical_partition.json": anchor["manifest_sha256"]}
        manifest = {"files": files, "placement": placement, "original_word_start_count": start,
                    "parameters": anchor["parameters"], "bytes": bytes_total}
        base.seal(out / "wordstart_override.json", manifest)
        work[arm] = manifest | {"path": str(out), "manifest_sha256": sha(out / "wordstart_override.json"),
                                 "nonidentity_code_rows": int((code != codes[NEUTRAL]).sum())}
    summary = {"protocol_sha256": sha(LOCK), "models": work, "RMS_epsilon": epsilon, "source_QKV_weight_traces": traces,
               "numeric_input_row_objectives_after_actual_BF16": {g: {"fractional_euclidean_error_mean": float(numbers[i, 0] / start),
                   "fractional_QKV_preactivation_error_mean": float(numbers[i, 1] / start)} for i, g in enumerate((NEUTRAL, EUCLIDEAN, CANDIDATE))},
               "original_word_start_count": start, "same_codes_for_input_and_output": work[CANDIDATE]["files"][FILE] == work[READOUT]["files"][FILE],
               "additional_weight_parameters": 0, "additional_persisted_gain_bytes_per_word_start_row": 1}
    base.seal(final, summary)
    print("Word-start orthogonal input/readout equal-byte entities frozen", sha(final), start, summary["numeric_input_row_objectives_after_actual_BF16"], flush=True)
    return summary


class GainInput(rate.RateInput):
    def __init__(self, tensors, logical, parents, counts, gain):
        super().__init__(tensors, logical, parents, counts)
        self.register_buffer("word_start_code", gain, persistent=False)

    def forward(self, ids):
        x = super().forward(ids).view(-1, D)
        tail_slots = self.logical[ids.reshape(-1)] - EXACT
        chosen = ((tail_slots >= 0) & (tail_slots < len(self.word_start_code))).nonzero().flatten()
        index = tail_slots[chosen]
        p = F.embedding(self.parents[index], self.weight)
        update = reconstruct_input(x[chosen], p, self.word_start_code[index])
        return x.index_copy_(0, chosen, update).view(*ids.shape, D)


class GainHead(lex.LexicalHead):
    def __init__(self, tensors, logical, parents, counts, compact, removed, theta, groups, gain):
        super().__init__(tensors, logical, parents, counts, compact, removed, theta, groups)
        self.register_buffer("word_start_code", gain, persistent=False)

    def unmodified_head(self, hidden):
        exact = F.linear(hidden, self.weight)
        projected = [F.linear(hidden, getattr(self, f"basis{i}")) for i in range(4)]
        parts = [exact]
        for code, first, last in self.bins:
            coef = getattr(self, f"coeff{code}")
            residual = F.linear(projected[code // 5][..., :coef.size(1)], coef)
            p = exact.index_select(-1, self.parents[first:last])
            result = torch.addcmul(residual, p, self.scales[first:last])
            if code < 5:
                g = self.word_start_code[first:last]
                a = (g >> 4).to(torch.bfloat16) / 16 + .625
                b = ((g & 15).to(torch.bfloat16) - 8) / 16
                result = torch.addcmul(result * a, p, b)
            if code < 15:
                result = result + self.filled_moment_bias[first:last]
            parts.append(result)
        return torch.cat(parts, dim=-1).index_select(-1, self.logical)


def load_orthogonal(path, device):
    path = Path(path)
    m = base.read(path / "wordstart_override.json")
    for f, h in m["files"].items():
        verify(path / f, h)
    model = lex.load_lexical(path, device)
    saved = base.read(path / "lexical_partition.json")
    sizes = saved["physical_group_sizes"]
    raw = np.frombuffer((path / FILE).read_bytes(), dtype=np.uint8).copy()
    if len(raw) != m["original_word_start_count"] or len(raw) != sum(sizes[:5]):
        raise ValueError("Actual word-start byte vector must only cover the true lexical family")
    gain = torch.from_numpy(raw).to(device)
    old_input = model.get_input_embeddings()
    tensors = dict(old_input.named_parameters(recurse=False))
    if m["placement"] == "input":
        model.set_input_embeddings(GainInput(tensors, old_input.logical, old_input.parents, sizes, gain))
    elif m["placement"] == "output":
        a = load_file(path / "ascii_calibration.safetensors")
        exact, _, _ = parent.demux(path)
        excluded = np.frombuffer((path / "removed_padding_bias_ids.bin").read_bytes(), dtype="<u4").astype(np.int64)
        head = GainHead(tensors, old_input.logical, old_input.parents, sizes, a["compact_bias"], excluded, a["theta"],
                        ascii_cal.word_index(exact), gain)
        model.set_output_embeddings(head.to(device))
    elif m["placement"] != "neutral":
        raise ValueError("Unknown native word-start correction placement")
    x, y = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(p.numel() for p in model.parameters()) != m["parameters"]
            or any(getattr(x, n) is not getattr(y, n) for n in tensors)
            or any(t.dtype != torch.bfloat16 for t in model.parameters())):
        raise ValueError("Orthogonal gains may not alter aliasing of the physical shared BF16 factors")
    return model.eval()


def summarize(plan, arms, timing):
    rng = np.random.default_rng(20261226)
    output = {}
    for d, docs in plan["docs"].items():
        ids = [r["id"] for r in docs]
        B = np.array([r["bytes"] for r in docs])
        actual = {k: a[d] for k, a in arms.items()}
        if any(ids != [r["id"] for r in a] or B.tolist() != [r["bytes"] for r in a] for a in actual.values()):
            raise ValueError("Original-document strict physical-arm pairing changed")
        loss = {k: np.array([r["nll"] for r in a]) for k, a in actual.items()}
        boot = rng.integers(0, len(docs), (10000, len(docs)))
        total = log(2) * B[boot].sum(axis=1)
        pd = {}
        for k in ARMS:
            pd[k] = {}
            for baseline in ROLES:
                if baseline != k:
                    diff = loss[k] - loss[baseline]
                    pd[k][baseline] = {"point_delta_bpb": float(diff.sum() / (log(2) * B.sum())),
                                       "paired_ci95_bpb": np.quantile(diff[boot].sum(axis=1) / total, [.025, .975]).tolist()}
        attribution = {}
        for generic, semantic in zip(scriptwise.TARGET_GROUPS, ("exact", "target_wordstart", "remaining_other", "Han_or_Arabic_tail"), strict=True):
            component = {k: [r["same_id_target_groups"][generic] for r in actual[k]] for k in (*ARMS, "incumbent", "teacher")}
            count = [x["count"] for x in component["teacher"]]
            if any(count != [x["count"] for x in v] for v in component.values()):
                raise ValueError("Native same-token coordinate differs by actual arm")
            attribution[semantic] = {"n": sum(count), "nll": {k: sum(x["nll"] for x in v) for k, v in component.items()}}
        output[d] = {"documents": len(docs), "bytes": int(B.sum()), "paired": pd,
                     "bpb": {k: float(a.sum() / (log(2) * B.sum())) for k, a in loss.items()}, "native_targets": attribution}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": output, "runtime": timing,
              "assessment_forward_calls": len(ROLES) * sum(map(len, plan["docs"].values()))})
    print("Native orthogonal input/readout result", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        built = build(p, device)
        rows = rate.encodings(p)
        source = Path(p["models"]["incumbent"]["path"])
        exact, _, _ = parent.demux(source)
        tags = lex.decode(source)
        labels = np.zeros(V, dtype=np.uint8)
        labels[~exact] = np.where(tags < 5, 1, np.where(tags < 10, 2, 3))
        scores, timing = {}, {}
        for role in ROLES:
            item = built["models"][role] if role in ARMS else p["models"][role]
            path = Path(item["path"])
            torch.cuda.empty_cache()
            if role in ARMS:
                verify(path / "wordstart_override.json", item["manifest_sha256"])
                model = load_orthogonal(path, device)
            elif role == "incumbent":
                verify(path / "lexical_partition.json", item["manifest_sha256"])
                model = lex.load_lexical(path, device)
            else:
                verify(path / "model.safetensors", item["model_sha256"])
                model = load_checkpoint(path, device)
            torch.cuda.synchronize(device)
            idle = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            score_coordinate = role if role in ("native49k", "cross49k") else "teacher"
            scores[role] = scriptwise.score(model, score_coordinate, rows, item.get("boundary_id", 151643), labels, device)
            torch.cuda.synchronize(device)
            timing[role] = {"parameters": sum(x.numel() for x in model.parameters()), "cuda_resident": idle,
                            "cuda_peak_extra": torch.cuda.max_memory_allocated(device) - idle, "eager_score_seconds": monotonic() - start}
            del model
            print("Finished actual word-start input/readout arm", role, flush=True)
    base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "arms": scores})
    summarize(p, scores, timing)


@torch.inference_mode()
def probe(gpu):
    p = base.read(LOCK)
    c = base.read(ROOT / "construction.json")
    device = f"cuda:{gpu}"
    original = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    word_data = ("The corporation negotiated renewable resources for local companies. She offered assistance.",
                 "The journalists discussed documentation, processing, procedures, and public communications.",
                 "The municipality regulated household electricity. 中文测试。 البيانات والملاحظات العلمية.")
    holder = {}
    with parent.lease(gpu):
        for arm in (NEUTRAL, CANDIDATE, READOUT):
            path = Path(c["models"][arm]["path"])
            verify(path / "wordstart_override.json", c["models"][arm]["manifest_sha256"])
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            net = load_orthogonal(path, device)
            prompts = []
            for text in word_data:
                batch = tokenizer(text, add_special_tokens=False, return_tensors="pt")
                ids = batch.input_ids[0].tolist()
                if ids != original(text, add_special_tokens=False).input_ids:
                    raise ValueError("Original full native tokenizer IDs changed")
                x = batch.input_ids.to(device)
                boolean = net.get_input_embeddings().logical[x] - EXACT
                active = int(((boolean >= 0) & (boolean < c["original_word_start_count"])).sum())
                hidden = net.get_input_embeddings()(x)
                initial = net(x, attention_mask=batch.attention_mask.to(device), use_cache=True)
                first = initial.logits[:, -1].argmax(-1, keepdim=True)
                before = int(initial.past_key_values.get_seq_length())
                next_token = net(first, past_key_values=initial.past_key_values, use_cache=True)
                full = net(torch.cat((x, first), dim=1), use_cache=False).logits[:, -1:]
                greedy = net.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=2)[0, before:].tolist()
                comparison = [int(first.item()), int(next_token.logits.argmax(-1).item())]
                if (initial.logits.shape != (1, before, V) or next_token.logits.shape != (1, 1, V)
                        or next_token.logits.dtype != torch.bfloat16 or next_token.past_key_values.get_seq_length() != before + 1
                        or not greedy or greedy != comparison[:len(greedy)]):
                    raise ValueError("Physical native decode shape, cache progression or greedy agreement failed")
                prompts.append({"text": text, "original_native_ids": ids, "touched_word_start_prompt_positions": active,
                                "input_embedding_fingerprint": sha256(hidden.cpu().view(torch.int16).contiguous().numpy().tobytes()).hexdigest(),
                                "greedy": greedy, "prefill_logits_shape": list(initial.logits.shape),
                                "cache_vs_full_top1_equal": bool(next_token.logits.argmax() == full.argmax()),
                                "cache_vs_full_max_abs": float((next_token.logits.float() - full.float()).abs().max())})
            holder[arm] = prompts
            del net
    neutral = [v["input_embedding_fingerprint"] for v in holder[NEUTRAL]]
    if neutral != [v["input_embedding_fingerprint"] for v in holder[READOUT]]:
        raise ValueError("Readout placement changed embedding inputs")
    if neutral == [v["input_embedding_fingerprint"] for v in holder[CANDIDATE]]:
        raise ValueError("Selected independent probes did not exercise the targeted input-only override")
    base.seal(ROOT / "native_probe.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
                                          "native_models": holder, "readout_only_input_bitwise_identical_to_neutral": True})
    print("Independent physical input/output-orthogonality probe", sha(ROOT / "native_probe.json"), flush=True)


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

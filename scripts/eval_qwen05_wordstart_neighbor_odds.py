"""Physically redistribute probability between exact stems and compressed variants."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
import unicodedata

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_corpus_transfer as transfer
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

mix, base, paired, parent = transfer.mix, transfer.base, transfer.paired, transfer.parent
ROOT = transfer.ROOT / "neighbor_odds"
LOCK = ROOT / "protocol.json"
WORK = transfer.WORK / "neighbor_odds"
NEIGHBOR, SHUFFLE = "lexical_neighbor", "stratified_hash_neighbor"
ARMS = (NEIGHBOR, SHUFFLE)
ROLES = ("teacher", "native49k", "same_state_prior", transfer.C4_FIT, SHUFFLE, NEIGHBOR)
MATRIX = "family_odds.safetensors"
MANIFEST = "family_odds.json"
TRAIN = transfer.TRAIN_GZ
VALID = mix.C / "c4-validation.00005-of-00008.json.gz"
ENGLISH = mix.C / "en_ewt-ud-train.conllu"
PINNED = {
    TRAIN: transfer.SOURCE_HASHES[TRAIN],
    VALID: "00b164e59df49df5dc1df170db99bb0d9207a6329cb9272ed8b6ef7a55058359",
    ENGLISH: "6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c",
}
STEMS = ("s", "es", "ed", "ing", "ly", "er", "ers", "est", "ness", "ment", "tion", "ity", "able",
         "al", "ive", "ize", "ism", "ist", "ous", "ful", "less", "en")
RANK = mix.RANK
V = mix.V
DOSE_CAP, DOSE_MIN = .20, .04


def partition(path, arm):
    mask, _, _ = parent.demux(path)
    w = np.zeros(V, dtype=bool)
    w[~mask] = mix.lex.decode(path) < 5
    vocab = base.read(path / "tokenizer.json")["model"]["vocab"]
    forms = {}
    for s, i in vocab.items():
        form = base.payload(s)
        if re.fullmatch(b" [A-Za-z]+", form):
            forms[i] = form
    exact_by_surface = {s: i for i, s in forms.items() if mask[i] and s == s.lower()}
    families = defaultdict(list)
    for i, surface in sorted(forms.items()):
        if not w[i]:
            continue
        lower = surface.lower()
        neighbors = [lower] + [lower[:-len(x)] for x in (s.encode() for s in STEMS)
                               if lower.endswith(x) and len(lower)-len(x) >= 5]
        for near in sorted(set(neighbors), key=lambda z: (-len(z), z)):
            if near in exact_by_surface:
                families[exact_by_surface[near]].append(i)
                break
    anchors = np.array(sorted(families), dtype="<i8")
    leaves = np.array([i for a in anchors for i in families[a]], dtype="<i8")
    owner = np.repeat(np.arange(len(anchors)), [len(families[a]) for a in anchors]).astype("<i8")
    if arm == SHUFFLE:
        strata = defaultdict(list)
        for j, i in enumerate(leaves):
            s = forms[i][1:]
            shape = 0 if s.islower() else 1 if s.isupper() else 2
            strata[(i // 8192, len(s) // 3, shape)].append(j)
        shuffled = leaves.copy()
        for positions in strata.values():
            ordered = sorted(positions, key=lambda k: sha256(f"qwen05-family-hash-v1/{leaves[k]}".encode()).digest())
            shuffled[ordered] = leaves[np.roll(ordered, len(ordered)//2)]
        leaves = shuffled
    if len(np.unique(leaves)) != len(leaves) or set(anchors) & set(leaves):
        raise ValueError("Each supported original ID must be assigned to only one exact-root family")
    return anchors, leaves, owner


def partition_sha(geometry):
    return sha256(b"".join(x.astype("<i8", copy=False).tobytes() for x in geometry)).hexdigest()


def english_rows():
    docs = defaultdict(list)
    key = None
    for line in ENGLISH.read_text().splitlines():
        if line.startswith("# newdoc id = "):
            key = line.removeprefix("# newdoc id = ")
        elif line.startswith("# text = ") and key is not None:
            docs[key].append(line.removeprefix("# text = "))
    return [{"id": f"UD-English-EWT/r2.17/train/{k}", "text": "\n".join(lines)} for k, lines in docs.items()]


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for f, digest in p["source_sha256"].items():
            path = Path(f)
            if sha(path) != digest and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, digest)
        return p
    for f, digest in PINNED.items():
        verify(f, digest)
    previous = transfer.freeze()
    previous_art = base.read(transfer.ROOT / "construction.json")
    verify(transfer.LOCK, previous_art["protocol_sha256"])
    paths = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    previous_rows = [r for f in paths for r in mix.old.prior_rows(base.read(f))]
    previous_rows += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    known_ids = {r["id"] for r in previous_rows}
    known_text = set()
    for row in previous_rows:
        known_text.update(transfer.fingerprints(row["text"]))
    known_lines = {mix.ascii_cal.selection_identity(line) for r in previous_rows for line in r["text"].splitlines() if len(line) >= 48}
    known_hosts = {r["canonical_host"] for r in previous_rows if r.get("canonical_host")}
    known_hosts.update(r["canonical_hostname"] for f in transfer.PROVENANCE for r in base.read(f))
    for folder, section, source in (("compression_cross_domain", "wiki_c4_validation", transfer.C4),
                                    ("query_frontier_confirmation", "wiki_c4_confirmation", transfer.C4_SECOND)):
        h, _ = transfer.previous_hosts(transfer.DATA / folder, section, source)
        known_hosts.update(h)
    n_old_hosts = len(known_hosts)
    tok = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    _, _, _, _, qa, sa = base.vocabularies()
    protected = qa.keys() | sa.keys()

    def fresh(t):
        return (len(t.encode()) >= 128 and t == unicodedata.normalize("NFC", t)
                and not any(s in t for s in protected) and known_text.isdisjoint(transfer.fingerprints(t)))

    train = []
    prefix = transfer.source_rows(TRAIN, 32768)
    candidates = [(sha256(f"qwen05-neighbor-new-train-v1/{i}/{host}".encode()).digest(), i, host, text, url)
                  for i, host, text, url in prefix if i >= 16384 and host and len(text.encode()) >= 3000]
    for _, i, host, raw, url in sorted(candidates):
        if host in known_hosts or not fresh(raw[:8192]):
            continue
        ids = tok(raw[:8192], add_special_tokens=False).input_ids[:512]
        if len(ids) != 512:
            continue
        train.append({"id": f"official-c4-en-train-00000/{i}", "text": tok.decode(ids, clean_up_tokenization_spaces=False),
                      "native_ids": ids, "canonical_host": host, "url": url, "raw_sha256": sha256(raw.encode()).hexdigest()})
        known_hosts.add(host)
        known_text.update(transfer.fingerprints(raw))
        if len(train) == 6:
            break
    if len(train) != 6:
        raise ValueError("Need 4 independent fit and 2 independent train-only dose documents")
    docs = {"c4": []}
    for _, i, host, raw, url in transfer.ranked_rows(VALID, "family-odds-c4-v1"):
        text = raw.encode()[:base.BYTE_CAP].decode(errors="ignore")
        if host in known_hosts or not fresh(text):
            continue
        docs["c4"].append({"id": f"official-c4-en-validation-00005/{i}", "canonical_host": host, "url": url,
                           "text": text, "bytes": len(text.encode())})
        known_hosts.add(host)
        known_text.update(transfer.fingerprints(text))
        if len(docs["c4"]) == 128:
            break
    if len(docs["c4"]) != 128:
        raise ValueError("Need exact fresh C4 host count")
    for locale in ("ewt", "zh", "ar"):
        target = 48 if locale == "ewt" else 24
        source = english_rows() if locale == "ewt" else mix.original_docs(locale, mix.PUD[locale][0])
        docs[locale] = []
        key = lambda row: sha256(f"qwen05-family-odds-v1/{locale}/{row['id']}".encode()).digest()
        for row in sorted(source, key=key):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if row["id"] in known_ids or not fresh(text):
                continue
            if locale in ("zh", "ar") and any(mix.ascii_cal.selection_identity(l) in known_lines for l in text.splitlines() if len(l) >= 48):
                continue
            docs[locale].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            known_text.update(transfer.fingerprints(text))
            if len(docs[locale]) == target:
                break
        if len(docs[locale]) != target:
            raise ValueError(f"Insufficient independent {locale} blocks: {len(docs[locale])}")
    prior = Path(previous["models"]["same_state_prior"]["path"])
    geometry = {a: partition(prior, a) for a in ARMS}
    for a, x in geometry.items():
        if not np.array_equal(np.sort(x[1]), np.sort(geometry[NEIGHBOR][1])) or not np.array_equal(x[0], geometry[NEIGHBOR][0]):
            raise ValueError(f"Unequal lexical and hash union for {a}")
    changed = int(np.sum(geometry[NEIGHBOR][1] != geometry[SHUFFLE][1]))
    files = (Path(__file__), Path(transfer.__file__), Path(mix.__file__), Path(paired.__file__), Path(transfer.scriptwise.__file__),
             transfer.ROOT / "construction.json", *PINNED, *transfer.OLD_C4, *transfer.PROVENANCE,
             *(s[0] for s in mix.PUD.values()), *paths)
    p = {"docs": docs, "train": {"fit": train[:4], "dose": train[4:]}, "previous_text_count": len(previous_rows),
         "previous_hostname_count": n_old_hosts, "source_sha256": {str(f): sha(f) for f in files},
         "baseline_models": previous["models"] | {transfer.C4_FIT: previous_art["models"][transfer.C4_FIT]},
         "roles": ROLES, "comparison_byte_cap": previous["native49k_total_weight_cap"],
         "family_counts": {"exact_anchors": len(geometry[NEIGHBOR][0]), "compressed_leaves": len(geometry[NEIGHBOR][1]),
                           "reassigned_tail_slots": changed, "partition_sha256": {a: partition_sha(x) for a, x in geometry.items()}},
         "design": "Each eligible compressed ASCII word-start leaf maps to longest exact lowercase surface or stripped fixed suffix stem. "
                   "Use common actual family membership support. Hash comparator cyclically relocates the same tails inside original ID "
                   "bin, byte length bin and case shape strata, preserving every anchor and group size. 16-by-16 BF16 matrix applies "
                   "existing h basis and existing row geometry (mean leaf minus exact anchor) to a per-family log odds shift on tail "
                   "members. Preserve each old family total mass; no adjustment to other IDs. No teacher at inference. Same census, "
                   "same objectives, same parameter count, same support, equivalent actual dose.",
         "optimization": "Only 2048 fresh C4 train positions. Use convex fit with .75 original teacher soft binary tail conditional under "
                         "matched student hidden states weighted by teacher family mass and .25 actual next targets. Same .012 ridge "
                         "and normalized box .4. Need at least 16 real tail and 32 total support goals. Match final BF16 actual probability-"
                         "weighted centered RMS across selected union on disjoint 1024 C4 train dose positions. Preset value "
                         "min(.20, unscaled native lexical RMS, unscaled shuffled RMS) with no magnification, 18 bisections and "
                         "2% relative tolerance. Require dose>=.04 nats. Entire family partition and dose law precede evaluation.",
         "gate": "C4 lexical-minus-hash and lexical-minus-old same_state_prior each require paired 95% upper<=0. "
                 "Compare previous C4 equal-dose and physical native49k as references, with native49k closure requiring same <=0. "
                 "EWT and PUD guard require paired upper<=+.01 vs old same_state_prior."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Independent family construction frozen", sha(LOCK), p["family_counts"], {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def group_lse(leaves, belongs, groups):
    indices = belongs.expand(*leaves.shape[:-1], belongs.numel())
    top = leaves.new_full((*leaves.shape[:-1], groups), float("-inf"))
    top.scatter_reduce_(-1, indices, leaves, reduce="amax", include_self=True)
    total = leaves.new_zeros(top.shape)
    total.scatter_add_(-1, indices, (leaves - top.gather(-1, indices)).exp())
    return top + total.log()


def adjust_exact_and_tail(E, T, owner, delta, old=None):
    # Exact anchor and compressed family undergo the same compensation, while only tails get the odds shift.
    rows = group_lse(T, owner, E.size(-1)) if old is None else old
    correction = torch.logaddexp(E, rows + delta) - torch.logaddexp(E, rows)
    return (E - correction).bfloat16(), (T + (delta - correction).index_select(-1, owner)).bfloat16()


def geometry_for_head(prior, coords, device):
    A, B, owner = [torch.from_numpy(x).to(device) for x in coords]
    w_positions = torch.full((V,), -1, dtype=torch.long, device=device)
    w_positions[prior.target_ids] = torch.arange(prior.target_ids.numel(), device=device)
    leaf_row = prior.derived_BF16_projection_of_target_rows[w_positions[B]].float()
    anchored = (prior.weight[prior.logical[A]].double() @ prior.word_readout.double()).float()
    average = leaf_row.new_zeros((A.numel(), RANK)).index_add_(0, owner, leaf_row)
    average /= torch.bincount(owner, minlength=A.numel())[:, None]
    return A, B, owner, (average - anchored).contiguous()


class FamilyHead(nn.Module):
    def __init__(self, prior, geometry, K):
        super().__init__()
        self.prior = prior
        self.family_matrix = nn.Parameter(K, requires_grad=False)
        for name, value in zip(("anchors", "leaves", "owner", "features"), geometry, strict=True):
            self.register_buffer(name, value, persistent=False)

    @property
    def weight(self):
        return self.prior.weight

    def forward(self, hidden):
        source = self.prior(hidden)
        x = F.linear(hidden, self.prior.state_analysis.T).float()
        delta = (x @ self.family_matrix.float()) @ self.features.T
        exact, tail = adjust_exact_and_tail(source.index_select(-1, self.anchors).float(),
                                            source.index_select(-1, self.leaves).float(), self.owner, delta)
        source.index_copy_(-1, self.anchors, exact)
        return source.index_copy_(-1, self.leaves, tail)


def load_family(path, device):
    path = Path(path)
    m = base.read(path / MANIFEST)
    for f, digest in m["files"].items():
        verify(path / f, digest)
    prior = paired.load_adapter(path, device)
    with safe_open(path / MATRIX, framework="pt") as file:
        K = file.get_tensor("K")
        role = {str(i): key for i, key in enumerate(ARMS)}[file.metadata()["mode"]]
    coords = partition(path, role)
    if partition_sha(coords) != m["partition_sha256"] or K.shape != (RANK, RANK) or K.dtype != torch.bfloat16:
        raise ValueError("Portable family loader found changed partition or matrix")
    head = prior.lm_head
    prior.set_output_embeddings(FamilyHead(head, geometry_for_head(head, coords, device), K.to(device)))
    if prior.get_input_embeddings().weight is not prior.get_output_embeddings().weight or sum(x.numel() for x in prior.parameters()) != m["parameters"]:
        raise ValueError("Full native shared embedding or parameter count failed physical recheck")
    return prior.eval()


def training_reads(p, model, common, device):
    rows = [*p["train"]["fit"], *p["train"]["dose"]]
    H = []
    for row in rows:
        ids = torch.tensor([[151643, *row["native_ids"][:-1]]], device=device)
        H.append(model.model(ids, use_cache=False).last_hidden_state[0])
    vectors = torch.cat(H)
    labels = torch.tensor([i for row in rows for i in row["native_ids"]], device=device)
    T = Path(p["baseline_models"]["teacher"]["path"]) / "model.safetensors"
    verify(T, p["baseline_models"]["teacher"]["model_sha256"])
    weight = load_file(T)[base.EMBED].to(device)[common]
    shape_logits = []
    for h in vectors.split(64):
        shape_logits.append(model.lm_head(h).index_select(-1, common).float())
    teacher = torch.cat([F.linear(h, weight).float() for h in vectors[:2048].split(64)])
    if teacher.shape[0] != 2048 or len(H) != 6 or len(vectors) != 3072:
        raise ValueError("Training and dose position budgets changed")
    X = F.linear(vectors, model.lm_head.state_analysis.T).float()
    return torch.cat(shape_logits), teacher, X, labels


def fit_mat(Z, teacher, X, labels, common, geo):
    A, B, owner, R = geo
    E, T = Z[:, :len(A)], Z[:, len(A):]
    order = torch.searchsorted(common[len(A):], B)
    T = T[:, order]
    predict = group_lse(T, owner, len(A)) - E
    ref_exact = teacher[:, :len(A)]
    ref_tail = group_lse(teacher[:, len(A):][:, order], owner, len(A))
    ref_total = torch.logaddexp(ref_exact, ref_tail)
    ref_prob = (ref_tail - ref_total).exp()
    soft = .75 * ref_total.softmax(-1) / len(X)
    target_group = torch.full((V,), -1, device=X.device, dtype=torch.long)
    target_group[A] = torch.arange(len(A), device=X.device)
    target_group[B] = owner
    target_cat = torch.zeros(V, device=X.device)
    target_cat[B] = 1.
    group = target_group[labels]
    category = target_cat[labels]
    hits = group >= 0
    n, tails = int(hits.sum()), int(category.sum())
    if n < 32 or tails < 16:
        raise ValueError(f"Independent training support gate failed: {n} union targets / {tails} tail targets")
    mass = soft.clone()
    successes = soft * ref_prob
    mass[hits, group[hits]] += .25 / n
    successes[hits, group[hits]] += .25 * category[hits] / n
    left = X.square().mean(0).sqrt().clamp_min(.05)
    right = R.square().mean(0).sqrt().clamp_min(.05)
    L = (X / left).double()
    Rn = (R / right).double()
    mass, successes, predict = [f.double() for f in (mass, successes, predict)]

    def loss(flat):
        K = torch.as_tensor(flat, device=L.device).view(RANK, RANK)
        value = predict + (L @ K) @ Rn.T
        obj = (mass * F.softplus(value) - successes * value).sum() + mix.RIDGE * .5 * K.square().sum()
        grad = L.T @ ((mass * value.sigmoid() - successes) @ Rn) + mix.RIDGE * K
        return float(obj), grad.flatten().cpu().numpy()

    result = minimize(loss, np.zeros(RANK**2), jac=True, method="L-BFGS-B",
                      bounds=[(-.4,.4)] * RANK**2, options={"maxiter": 100, "ftol": 1e-10, "gtol": 5e-6})
    if not result.success:
        raise ValueError(f"Convex family solve failed: {result.message}")
    matrix = torch.tensor(result.x, dtype=torch.float32, device=L.device).view(RANK, RANK) / left[:, None] / right[None, :]
    info = {"native_union_targets": n, "native_tail_targets": tails, "teacher_mean_tail_conditional": float((soft * ref_prob).sum()/.75),
            "zero_regularized_training_loss": loss(np.zeros(RANK**2))[0], "optimized_regularized_training_loss": float(result.fun),
            "function_evaluations": result.nfev}
    return matrix, info


def dose_setup(Z, X, common, geo):
    A, B, owner, R = geo
    E = Z[:, :len(A)]
    order = torch.searchsorted(common[len(A):], B)
    T = Z[:, len(A):][:, order]
    allprob = torch.cat((E, T), dim=-1).softmax(-1)
    old_lse = group_lse(T, owner, len(A))
    p_e, p_t = allprob[:, :len(A)], allprob[:, len(A):]

    def actual(matrix):
        delta = (X @ matrix.bfloat16().float()) @ R.T
        exact, tail = adjust_exact_and_tail(E, T, owner, delta, old_lse)
        d_e, d_t = exact.float()-E, tail.float()-T
        mean = (d_e * p_e).sum(-1) + (d_t * p_t).sum(-1)
        variance = (d_e.square() * p_e).sum(-1) + (d_t.square() * p_t).sum(-1) - mean.square()
        return float(variance.mean().clamp_min(0).sqrt())

    return actual


def calibrate(p, device):
    prior_path = Path(p["baseline_models"]["same_state_prior"]["path"])
    model = paired.load_adapter(prior_path, device)
    coords = {arm: partition(prior_path, arm) for arm in ARMS}
    geos = {a: geometry_for_head(model.lm_head, c, device) for a, c in coords.items()}
    common = torch.from_numpy(np.concatenate((coords[NEIGHBOR][0], np.sort(coords[NEIGHBOR][1])))).to(device)
    Z, teacher, X, labels = training_reads(p, model, common, device)
    matrices, routines, stats = {}, {}, {}
    for a in ARMS:
        matrices[a], stats[a] = fit_mat(Z[:2048], teacher, X[:2048], labels[:2048], common, geos[a])
        routines[a] = dose_setup(Z[2048:], X[2048:], common, geos[a])
        stats[a]["unscaled_independent_train_only_dose"] = routines[a](matrices[a])
    target = min(DOSE_CAP, *(x["unscaled_independent_train_only_dose"] for x in stats.values()))
    if target < DOSE_MIN:
        raise ValueError("Predeclared small-training family dose cannot reach 0.04 nats without amplification")
    for a in ARMS:
        lower, upper = 0., 1.
        for _ in range(18):
            mid = (lower + upper) / 2
            if routines[a](mid * matrices[a]) < target:
                lower = mid
            else:
                upper = mid
        scale = min((lower, upper, 1.), key=lambda s: abs(routines[a](s * matrices[a])-target))
        matrices[a] = (scale * matrices[a]).bfloat16()
        actual = routines[a](matrices[a])
        if abs(actual - target) > .02 * target:
            raise ValueError("Matching on independent train-only data failed realized BF16 dose gate")
        stats[a] |= {"scale": scale, "realized_BF16_dose": actual}
        print("Real families constructed", a, stats[a], flush=True)
    base.seal(ROOT / "calibration.json", {"protocol_sha256": sha(LOCK), "fit_positions": 2048,
              "disjoint_train_only_dose_positions": 1024, "student_body_calls": 6, "teacher_body_calls": 0,
              "backward_calls": 0, "target_RMS_and_arms": target, "arms": stats})
    return {a: k.cpu().contiguous() for a, k in matrices.items()}


def build(p, device):
    receipt = ROOT / "construction.json"
    if receipt.exists():
        result = base.read(receipt)
        verify(LOCK, result["protocol_sha256"])
        return result["models"]
    matrices = calibrate(p, device)
    source = p["baseline_models"]["same_state_prior"]
    previous = Path(source["path"])
    files = source["files"] | {"paired_state_adapter.json": source["manifest_sha256"]}
    deployed = {}
    for i, arm in enumerate(ARMS):
        path = WORK / arm
        path.mkdir(parents=True, exist_ok=True)
        for n, digest in files.items():
            verify(previous / n, digest)
            if not (path / n).exists():
                (path / n).hardlink_to(previous / n)
            verify(path / n, digest)
        save_file({"K": matrices[arm]}, path / MATRIX, metadata={"mode": str(i)})
        inc = (path / MATRIX).stat().st_size
        params = source["physical_parameters"] + matrices[arm].numel()
        size = source["physical_weights_and_indices_bytes"] + inc
        if size > p["comparison_byte_cap"] or inc > 2048:
            raise ValueError("Family map + matrix cannot exceed existing physical storage cap")
        name = path / MANIFEST
        contents = {"parameters": params, "bytes": size, "size_delta_including_mode": inc,
                    "partition_sha256": p["family_counts"]["partition_sha256"][arm],
                    "files": files | {MATRIX: sha(path / MATRIX)}}
        base.seal(name, contents)
        deployed[arm] = contents | {"path": str(path), "manifest_sha256": sha(name)}
    if len({m["bytes"] for m in deployed.values()}) != 1:
        raise ValueError("Physical comparison arms differ in byte capacity")
    base.seal(receipt, {"protocol_sha256": sha(LOCK), "calibration_sha256": sha(ROOT / "calibration.json"), "models": deployed})
    return deployed


def summarize(p, observed):
    rng = np.random.default_rng(20261227)
    outcomes = {}
    names = ("exact_stem_anchors", "compressed_family_leaves", "other_wordstart", "outside")
    for domain, docs in p["docs"].items():
        size = np.array([r["bytes"] for r in docs])
        ref = [r["id"] for r in docs]
        losses = {}
        conditions = {}
        for model, by_domain in observed.items():
            actual = by_domain[domain]
            if [r["id"] for r in actual] != ref or [r["bytes"] for r in actual] != size.tolist():
                raise ValueError("Original UTF-8 texts changed between roles")
            losses[model] = np.array([r["nll"] for r in actual])
            if model == "native49k":
                continue
            conditions[model] = {}
            for name, k in zip(names, transfer.scriptwise.TARGET_GROUPS, strict=True):
                groups = [r["same_id_target_groups"][k] for r in actual]
                conditions[model][name] = {"count": sum(r["count"] for r in groups), "nll": sum(r["nll"] for r in groups)}
        for kind in names:
            if len({o[kind]["count"] for o in conditions.values()}) != 1:
                raise ValueError("Common native segmentation or target support failed")
        draw = rng.integers(0, len(size), (10000, len(size)))
        unit = log(2) * size[draw].sum(1)
        summary = {"difference": {}, "bpb": {m: float(l.sum()/(size.sum()*log(2))) for m,l in losses.items()},
                   "documents": len(docs), "same_native_target_groups": conditions}
        for arm in ARMS:
            summary["difference"][arm] = {}
            for other in ROLES:
                if other == arm:
                    continue
                delta = losses[arm] - losses[other]
                summary["difference"][arm][other] = {"delta_bpb": float(delta.sum()/(size.sum()*log(2))),
                                                       "paired_ci95": np.quantile(delta[draw].sum(1)/unit, [.025,.975]).tolist()}
        outcomes[domain] = summary
    base.seal(ROOT/"summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT/"construction.json"),
              "raw_sha256": sha(ROOT/"per_document.json"), "domains": outcomes,
              "real_native_assessment_forwards": len(ROLES) * sum(len(x) for x in p["docs"].values())})
    print("Native odds experiment completed", sha(ROOT/"summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        models = p["baseline_models"] | build(p, device)
        docs = transfer.rate.encodings({"models": models, "docs": p["docs"]})
        coords = partition(Path(models["same_state_prior"]["path"]), NEIGHBOR)
        prior = Path(models["same_state_prior"]["path"])
        exact, _, _ = parent.demux(prior)
        labels = np.full(V, 3, dtype=np.uint8)
        labels[~exact] = np.where(mix.lex.decode(prior) < 5, 2, 3)
        labels[coords[0]], labels[coords[1]] = 0, 1
        actual = {}
        for role in ROLES:
            info = models[role]
            path = Path(info["path"])
            if role in ARMS:
                verify(path / MANIFEST, info["manifest_sha256"])
                model = load_family(path, device)
            elif role == transfer.C4_FIT:
                verify(path / "wordstart_internal_mixing.json", info["manifest_sha256"])
                model = mix.load_head(path, device)
            elif role == "same_state_prior":
                verify(path / "paired_state_adapter.json", info["manifest_sha256"])
                model = paired.load_adapter(path, device)
            else:
                verify(path / "model.safetensors", info["model_sha256"])
                model = load_checkpoint(path, device)
            actual[role] = transfer.scriptwise.score(model, "native49k" if role == "native49k" else "teacher", docs,
                                                      info.get("boundary_id", 151643), labels, device)
            del model
            print("Scored true family trial model", role, flush=True)
        base.seal(ROOT/"per_document.json", {"protocol_sha256": sha(LOCK), "native_models": actual})
        summarize(p, actual)


@torch.inference_mode()
def probe(gpu):
    p = base.read(LOCK)
    result = base.read(ROOT/"construction.json")
    verify(LOCK, result["protocol_sha256"])
    m = result["models"][NEIGHBOR]
    path = Path(m["path"])
    verify(path / MANIFEST, m["manifest_sha256"])
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        model = load_family(path, device)
        stock = paired.load_adapter(Path(p["baseline_models"]["same_state_prior"]["path"]), device)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        root = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
        head = model.lm_head
        outside = torch.ones(V, dtype=torch.bool, device=device)
        outside[head.anchors] = False
        outside[head.leaves] = False
        checked = []
        for corpus, docs in p["docs"].items():
            text = docs[0]["text"][:110]
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            if ids[0].tolist() != root(text, add_special_tokens=False).input_ids:
                raise ValueError("Native ID namespace differs")
            a = model(ids, use_cache=True)
            b = stock(ids, use_cache=False)
            if not torch.equal(a.logits[..., outside], b.logits[..., outside]):
                raise ValueError("Unrelated token logits changed")
            selected = a.logits[:, -1].argmax(-1, keepdim=True)
            incremental = model(selected, past_key_values=a.past_key_values, use_cache=True)
            whole = model(torch.cat((ids, selected), dim=1), use_cache=False).logits[:, -1, :]
            generated = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=2, do_sample=False)[0, ids.size(1):].tolist()
            expected = [int(selected), int(incremental.logits.argmax())]
            if not generated or expected[:len(generated)] != generated or incremental.logits.shape != (1, 1, V):
                raise ValueError("Portable family head failed native greedy full-ID decode")
            x, y = a.logits.float(), b.logits.float()
            new = torch.logaddexp(x[..., head.anchors], group_lse(x[..., head.leaves], head.owner, head.anchors.numel()))
            old = torch.logaddexp(y[..., head.anchors], group_lse(y[..., head.leaves], head.owner, head.anchors.numel()))
            checked.append({"locale": corpus, "old_ids": ids[0].tolist(), "native_greedy_ids": generated,
                            "family_union_unchanged_BF16_outside": True, "family_log_mass_delta_max_BF16": float((new-old).abs().max()),
                            "cached_vs_whole_top1": bool(incremental.logits.argmax() == whole.argmax()),
                            "cached_vs_whole_max_abs": float((incremental.logits[:, 0].float()-whole.float()).abs().max())})
    base.seal(ROOT/"native_probe.json", {"construction_sha256": sha(ROOT/"construction.json"), "checks": checked})
    print("Native ordinary replay verified", sha(ROOT/"native_probe.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "probe"))
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(6)
    {"freeze": freeze, "run": lambda: run(args.gpu), "probe": lambda: probe(args.gpu)}[args.stage]()

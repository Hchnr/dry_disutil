"""Match realized odds-space dose and compare WikiText and C4 calibration domains."""

import argparse
import gzip
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
from time import monotonic
import unicodedata
from urllib.parse import urlparse

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_internal_mixing as mix
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.prepare_c4_host_holdout import C4, C4_SECOND, previous_hosts

base, paired, rate, lex, parent, scriptwise = mix.base, mix.paired, mix.rate, mix.lex, mix.parent, mix.scriptwise
ROOT = mix.ROOT / "corpus_transfer"
LOCK = ROOT / "protocol.json"
WORK = mix.WORK / "corpus_transfer"
TRAIN_GZ = mix.C / "c4-train.00000-of-01024.json.gz"
VALID_GZ = mix.C / "c4-validation.00004-of-00008.json.gz"
EN_DEV = mix.C / "en_ewt-ud-dev.conllu"
SOURCE_HASHES = {
    TRAIN_GZ: "8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9",
    VALID_GZ: "37c2ce46864db0b6f1fe89220ebf4ef811ea10485c8336f1712227bbbdb530e1",
    EN_DEV: "de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12",
}
TRAIN_CAP, DOSE, DOSE_TOL = 16384, .20, .02
C4_FIT, WIKI_FIT, ZERO, UNRESTRICTED = "c4_matched", "wiki_matched", "zero_mix", "wiki_previous_original"
ARMS = (C4_FIT, WIKI_FIT)
ROLES = ("teacher", "native49k", ZERO, UNRESTRICTED, WIKI_FIT, C4_FIT)
DATA = Path("data")
PROVENANCE = tuple(DATA / x / "provenance.json" for x in ("query_c4_host_holdout", "olmo3_reserved_c4_hosts"))
OLD_C4 = tuple(DATA / x for x in (
    "compression_cross_domain/wiki_c4_validation.jsonl",
    "query_frontier_confirmation/wiki_c4_confirmation.jsonl",
    "query_c4_host_holdout/wiki_c4_confirmation.jsonl",
    "olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl",
    "smollm2_joint_vocab_ffn/wiki_c4_fresh.jsonl",
))
EN_PATTERN = re.compile(r"\w+", re.UNICODE)


def canonical_host(url):
    return (urlparse(url).hostname or "").lower().removeprefix("www.").rstrip(".")


def fingerprints(text):
    words = EN_PATTERN.findall(unicodedata.normalize("NFKC", text).casefold())
    return {" ".join(words[i:i+12]) for i in range(len(words)-11)}


def source_rows(path, cap=None):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if cap is not None and index == cap:
                break
            raw = json.loads(line)
            yield index, canonical_host(raw["url"]), raw["text"], raw["url"]


def ranked_rows(path, stage, cap=None):
    items = []
    for i, host, text, url in source_rows(path, cap):
        if host and len(text.encode()) >= 1536:
            key = sha256(f"qwen05-wordstart-corpus-dose-v1/{stage}/{i}/{host}".encode()).digest()
            items.append((key, i, host, text, url))
    return sorted(items)


def english_ewt():
    docs = {}
    current = None
    for line in EN_DEV.read_text().splitlines():
        if line.startswith("# newdoc id = "):
            current = line.removeprefix("# newdoc id = ")
            docs[current] = []
        if line.startswith("# text = "):
            docs[current].append(line.removeprefix("# text = "))
    return [{"id": f"UD-English-EWT/r2.17/dev/{key}", "text": "\n".join(lines)} for key, lines in docs.items()]


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for name, digest in p["sources"].items():
            f = Path(name)
            if sha(f) != digest and f.name == "protocol.json" and f.with_name("nondeterministic_protocol.json").exists():
                f = f.with_name("nondeterministic_protocol.json")
            verify(f, digest)
        return p

    for path, digest in SOURCE_HASHES.items():
        verify(path, digest)
    previous = mix.freeze()
    previous_artifacts = base.read(mix.ROOT / "construction.json")
    verify(mix.LOCK, previous_artifacts["protocol_sha256"])
    paths = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    old_rows = [a for f in paths for a in mix.old.prior_rows(base.read(f))]
    old_rows += [json.loads(line) for f in OLD_C4 for line in f.read_text().splitlines()]
    seen_text = set().union(*(fingerprints(r["text"]) for r in old_rows))
    old_lines = {mix.ascii_cal.selection_identity(line) for r in old_rows for line in r["text"].splitlines() if len(line) >= 48}
    seen_ids = {r["id"] for r in old_rows}
    old_hosts = {r["canonical_hostname"] for f in PROVENANCE for r in base.read(f)}
    hosts_a, _ = previous_hosts(DATA / "compression_cross_domain", "wiki_c4_validation", C4)
    hosts_b, _ = previous_hosts(DATA / "query_frontier_confirmation", "wiki_c4_confirmation", C4_SECOND)
    old_hosts.update(hosts_a | hosts_b)
    seen_hosts = set(old_hosts)
    tok = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    _, _, _, _, qa, sa = base.vocabularies()
    specials = qa.keys() | sa.keys()

    def valid(text):
        return (len(text.encode()) >= 128 and text == unicodedata.normalize("NFC", text)
                and not any(t in text for t in specials) and seen_text.isdisjoint(fingerprints(text)))

    train = []
    for _, i, host, source, url in ranked_rows(TRAIN_GZ, "c4-train", TRAIN_CAP):
        if host in seen_hosts:
            continue
        selected = source[:8192]
        if not valid(selected):
            continue
        ids = tok(selected, add_special_tokens=False).input_ids[:512]
        if len(ids) != 512:
            continue
        train.append({"id": f"official-c4-en-train-00000/{i}", "text": tok.decode(ids, clean_up_tokenization_spaces=False),
                      "native_ids": ids, "canonical_host": host, "url": url, "original_source_sha256": sha256(source.encode()).hexdigest()})
        seen_hosts.add(host)
        seen_text.update(fingerprints(source))
        if len(train) == 4:
            break
    if len(train) != 4:
        raise ValueError("Could not find four new equally sized C4 training cases")

    docs = {"c4": []}
    for _, i, host, source, url in ranked_rows(VALID_GZ, "c4-validation"):
        if host in seen_hosts:
            continue
        text = source.encode()[:base.BYTE_CAP].decode(errors="ignore")
        if not valid(text):
            continue
        docs["c4"].append({"id": f"official-c4-en-validation-00004/{i}", "text": text, "bytes": len(text.encode()),
                           "canonical_host": host, "url": url, "original_source_sha256": sha256(source.encode()).hexdigest()})
        seen_hosts.add(host)
        seen_text.update(fingerprints(text))
        if len(docs["c4"]) == 128:
            break
    if len(docs["c4"]) != 128:
        raise ValueError("Need 128 fresh C4 validation hosts")
    for locale in ("ewt", "zh", "ar"):
        items = english_ewt() if locale == "ewt" else mix.original_docs(locale, mix.PUD[locale][0])
        n = 48 if locale == "ewt" else 32
        docs[locale] = []
        keyed = lambda r: sha256(f"qwen05-wordstart-corpus-dose-v1/{locale}/{r['id']}".encode()).digest()
        for row in sorted(items, key=keyed):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if row["id"] in seen_ids or not valid(text):
                continue
            if locale in ("zh", "ar") and any(mix.ascii_cal.selection_identity(line) in old_lines for line in text.splitlines() if len(line) >= 48):
                continue
            docs[locale].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            seen_text.update(fingerprints(text))
            if len(docs[locale]) == n:
                break
        if len(docs[locale]) != n:
            raise ValueError(f"Insufficient fresh {locale}: {len(docs[locale])}/{n}")

    tracked = (Path(__file__), Path(mix.__file__), Path(paired.__file__), Path(scriptwise.__file__), Path(rate.__file__),
               mix.ROOT / "construction.json", Path(previous["state_path"]), *SOURCE_HASHES, *PROVENANCE, *OLD_C4,
               DATA / "compression_cross_domain/cache" / C4.filename,
               DATA / "query_frontier_confirmation/cache" / C4_SECOND.filename,
               *(p[0] for p in mix.PUD.values()), *paths)
    lock = {"docs": docs, "train": {C4_FIT: train, WIKI_FIT: previous["reused_fit_documents"]},
            "models": previous["models"] | {ZERO: previous_artifacts["models"][mix.ZERO],
                                            UNRESTRICTED: previous_artifacts["models"][mix.FULL]},
            "roles": ROLES, "native49k_total_weight_cap": previous["native49k_total_weight_cap"],
            "wiki_state": previous["state_path"], "wiki_state_sha256": previous["source_SHA_frozen_state_file"],
            "previous_mixing_protocol": sha(mix.LOCK), "source_revision": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
            "sources": {str(f): sha(f) for f in tracked}, "previous_protocols": len(paths),
            "excluded_previous_web_hosts": len(old_hosts), "old_document_rows": len(old_rows),
            "matching": "Both learned corrections receive exactly the same 2048 training positions per domain and same convex objective as "
                        "the earlier full internal mixing. On the shared 2048+2048 training-only states, match old student W-conditional "
                        "probability-weighted RMS of the FINAL deployed BF16 logit log-odds delta after subtracting its weighted "
                        "mean at each position. Find one positive scalar by 18 deterministic bisections in [0,4] on the raw matrix before "
                        "BF16 physical storage. Recheck absolute relative target error against 2%, with zero exempt. Both fits use "
                        "the same metric and 0.20-nat target. Zero and the original unrestricted Wiki are fixed references. Preserve W "
                        "mass and all outside logits through the earlier loader. No assessment material enters matching.",
            "dose_nats": DOSE, "dose_relative_tolerance": DOSE_TOL, "positions_per_arm": 2048,
            "gates": "C4 gain due to calibration domain requires paired upper C4fit-minus-Wikifit <=0. Usable C4 gain additionally "
                     "requires upper C4fit-minus-zero <=0. Full native49k closure retains paired upper <=0; EWT, zh and ar each "
                     "require upper <=+0.01 BPB against zero. Original unrestricted Wiki is descriptive."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, lock)
    print("C4 domain and odds-space dose locked", sha(LOCK), {k: len(v) for k, v in docs.items()}, flush=True)
    return base.read(LOCK)


def training_arrays(model, H, ids, original_weight, device):
    head = model.lm_head
    target_ids = head.target_ids
    T_w = original_weight[target_ids]
    T_ascii = original_weight[head.eligible]
    rows = []
    for h in H.split(64):
        base_w = head(h).index_select(-1, target_ids).float()
        true_w = F.linear(h, T_w).float()
        mass = (torch.logsumexp(true_w, -1) - torch.logsumexp(F.linear(h, T_ascii).float(), -1)).exp()
        rows.append((base_w, true_w.softmax(-1), mass))
    Z, P, masses = (torch.cat(a) for a in zip(*rows, strict=True))
    idx = torch.full((mix.V,), -1, dtype=torch.long, device=device)
    idx[target_ids] = torch.arange(target_ids.numel(), device=device)
    target = idx[ids]
    active = target >= 0
    if int(active.sum()) < 32:
        raise ValueError("The frozen domain lacks identifiable real W goals")
    X = F.linear(H, head.state_analysis.T).float()
    return {"Z": Z, "P": P, "mass": masses, "target": target, "active": active, "X": X}


def solve(training, R, device):
    Z, P, masses, target, active, X = (training[k] for k in ("Z", "P", "mass", "target", "active", "X"))
    left = X.square().mean(0).sqrt().clamp_min(.05)
    right = R.square().mean(0).sqrt().clamp_min(.05)
    L, B = (X / left).contiguous(), (R / right).contiguous()
    sd, gd = .75 * masses / masses.sum(), .25 / active.sum()
    normalization = sd + active * gd
    statistic = L.T @ ((P @ B) * sd[:, None]) + gd * L[active].T @ B[target[active]]
    constant = (sd * (P * Z).sum(-1)).sum() + gd * Z[active, target[active]].sum()

    def update(flat):
        K = torch.as_tensor(flat, dtype=torch.float32, device=device).view(mix.RANK, mix.RANK)
        new = Z + (L @ K) @ B.T
        z = torch.logsumexp(new, -1)
        Q = (new - z[:, None]).exp()
        loss = (z * normalization).sum() - constant - (K * statistic).sum() + .5 * mix.RIDGE * K.square().sum()
        grad = L.T @ ((Q @ B) * normalization[:, None]) - statistic + mix.RIDGE * K
        return float(loss), grad.flatten().double().cpu().numpy()

    result = minimize(update, np.zeros(mix.RANK**2), method="L-BFGS-B", jac=True,
                      bounds=[(-mix.MATRIX_BOUND, mix.MATRIX_BOUND)] * mix.RANK**2,
                      options={"maxiter": 100, "ftol": 5e-8, "gtol": 5e-6, "maxls": 40})
    if not result.success:
        raise ValueError(f"Exact replicated conditional solve did not converge: {result.message}")
    K = torch.tensor(result.x, dtype=torch.float32, device=device).view(mix.RANK, mix.RANK)
    return (K / left[:, None] / right[None, :]).contiguous(), int(result.nfev)


def realized(Z, X, R, matrix):
    proposal = Z + (X @ matrix.bfloat16().float()) @ R.T
    proposal = proposal - (torch.logsumexp(proposal, -1) - torch.logsumexp(Z, -1))[:, None]
    return proposal.bfloat16().float()


def dose_on(training, R, matrix):
    Z = training["Z"]
    native = realized(Z, training["X"], R, matrix)
    difference = native - Z
    probs = Z.softmax(-1)
    center = (probs * difference).sum(-1, keepdim=True)
    return float((probs * (difference - center).square()).sum(-1).mean())


def domain_stats(training, R, matrix):
    Z, X, P, mass, target, active = (training[k] for k in ("Z", "X", "P", "mass", "target", "active"))
    out = realized(Z, X, R, matrix)
    args = torch.logsumexp(out, -1)
    return {"wordstart_true_targets": int(active.sum()), "wordstart_conditional_nll": float((args[active] - out[active, target[active]]).mean()),
            "teacher_conditional_crossentropy": float(((args - (P * out).sum(-1)) * (mass / mass.sum())).sum()),
            "after_BF16_conditional_dose_rms_nats": dose_on(training, R, matrix)**.5,
            "max_abs_W_mass_change_nats": float((args - torch.logsumexp(Z, -1)).abs().max())}


def calibrate(p, device):
    src = p["models"]["same_state_prior"]
    verify(Path(src["path"]) / "paired_state_adapter.json", src["manifest_sha256"])
    model = paired.load_adapter(Path(src["path"]), device)
    verify(Path(p["wiki_state"]), p["wiki_state_sha256"])
    H_wiki = load_file(p["wiki_state"])["incumbent_final"].to(device)
    c4 = []
    for row in p["train"][C4_FIT]:
        x = torch.tensor([[151643, *row["native_ids"][:-1]]], device=device)
        c4.append(model.model(x, use_cache=False).last_hidden_state[0])
    H = {WIKI_FIT: H_wiki, C4_FIT: torch.cat(c4)}
    tf = Path(p["models"]["teacher"]["path"]) / "model.safetensors"
    verify(tf, p["models"]["teacher"]["model_sha256"])
    T = load_file(tf)[base.EMBED].to(device)
    stats = {}
    domains = {}
    R = model.lm_head.derived_BF16_projection_of_target_rows.float()
    for domain in ARMS:
        targets = torch.tensor([i for row in p["train"][domain] for i in row["native_ids"]], device=device)
        if H[domain].shape != (2048, paired.D) or targets.shape != (2048,):
            raise ValueError("Both achieved native calibration data budgets must match 2048")
        domains[domain] = training_arrays(model, H[domain], targets, T, device)
    del model, T
    matrices = {ZERO: torch.zeros((mix.RANK, mix.RANK), device=device)}
    old_file = Path(p["models"][UNRESTRICTED]["path"]) / "wordstart_internal_mixing.safetensors"
    verify(old_file, p["models"][UNRESTRICTED]["files"][old_file.name])
    matrices[UNRESTRICTED] = load_file(old_file)["conditional_mix"].to(device).float()

    def pooled(matrix):
        return (sum(dose_on(d, R, matrix) for d in domains.values()) / len(domains))**.5

    for domain in ARMS:
        matrix, calls = solve(domains[domain], R, device)
        lower, upper = 0., 4.
        if pooled(matrix * upper) < DOSE:
            raise ValueError("Predeclared common-dose interval did not bracket the fixed target")
        for _ in range(18):
            mid = (lower + upper) / 2
            if pooled(matrix * mid) < DOSE:
                lower = mid
            else:
                upper = mid
        scale = min((lower, upper), key=lambda t: abs(pooled(matrix * t) - DOSE))
        matrices[domain] = (matrix * scale).bfloat16().float()
        measured = pooled(matrices[domain])
        if abs(measured - DOSE) > DOSE * DOSE_TOL:
            raise ValueError("Realized BF16 dose failed the preregistered equivalence check")
        stats[domain] = {"undosed_pooled_rms": pooled(matrix), "scale": scale, "achieved_pooled_BF16_rms": measured,
                         "convex_objective_evaluations": calls}
        print("BF16-equivalent dose verified", domain, measured, scale, flush=True)
    cross = {k: {d: domain_stats(x, R, mat) for d, x in domains.items()} for k, mat in matrices.items()}
    base.seal(ROOT / "calibration.json", {"protocol_sha256": sha(LOCK), "actual_student_body_forwards_new_C4": len(c4),
              "actual_teacher_body_forwards": 0, "optimizer_backpropagations": 0, "head_chunks_per_training_domain": 32,
              "optimization_positions_per_arm": 2048, "joint_training_only_dose_reference_positions": 4096,
              "fitting_dose": stats, "cross_domain_training_diagnostics": cross})
    return {d: matrices[d].bfloat16().cpu().contiguous() for d in ARMS}


def build(p, device):
    output = ROOT / "construction.json"
    if output.exists():
        out = base.read(output)
        verify(LOCK, out["protocol_sha256"])
        return out["models"]
    matrices = calibrate(p, device)
    src = p["models"][ZERO]
    results = {}
    for role, tensor in matrices.items():
        folder = WORK / role
        folder.mkdir(parents=True, exist_ok=True)
        previous = Path(src["path"])
        K = "wordstart_internal_mixing.safetensors"
        unchanged = {k: h for k, h in src["files"].items() if k != K}
        for f, digest in unchanged.items():
            verify(previous / f, digest)
            target = folder / f
            if not target.exists():
                target.hardlink_to(previous / f)
            verify(target, digest)
        save_file({"conditional_mix": tensor}, folder / K)
        if (folder / K).stat().st_size != (previous / K).stat().st_size:
            raise ValueError("The candidate must have the identical stored size to the BF16 zero asset")
        if not torch.equal(load_file(folder / K)["conditional_mix"].view(torch.int16), tensor.view(torch.int16)):
            raise ValueError("The actual deployed calibration matrix has changed")
        manifest = {key: src[key] for key in ("parameters", "bytes", "scope", "unchanged_source_adapter_sha256")}
        if manifest["bytes"] > p["native49k_total_weight_cap"]:
            raise ValueError("The actual deployed artifact exceeded the fixed byte budget")
        manifest["files"] = unchanged | {K: sha(folder / K)}
        frozen = folder / "wordstart_internal_mixing.json"
        base.seal(frozen, manifest)
        results[role] = manifest | {"path": str(folder), "manifest_sha256": sha(frozen)}
    base.seal(output, {"protocol_sha256": sha(LOCK), "calibration_sha256": sha(ROOT / "calibration.json"), "models": results})
    return results


def summarize(p, raw, runtime):
    rng = np.random.default_rng(20261231)
    values = {}
    for name, docs in p["docs"].items():
        labels = [d["id"] for d in docs]
        bytes_by_doc = np.array([d["bytes"] for d in docs])
        nll = {}
        for role in ROLES:
            rows = raw[role][name]
            if [x["id"] for x in rows] != labels or [x["bytes"] for x in rows] != bytes_by_doc.tolist():
                raise ValueError("Original raw UTF8 coordinates changed between the actual models")
            nll[role] = np.array([r["nll"] for r in rows])
        draw = rng.integers(0, len(labels), (10000, len(labels)))
        divisor = log(2) * bytes_by_doc[draw].sum(1)
        groups = {}
        for key, typ in zip(scriptwise.TARGET_GROUPS, ("exact", "wordstart", "outside_W_tail", "unused"), strict=True):
            subset = {r: [x["same_id_target_groups"][key] for x in raw[r][name]] for r in nll if r != "native49k"}
            counts = [x["count"] for x in subset["teacher"]]
            if any([x["count"] for x in u] != counts for u in subset.values()):
                raise ValueError("Same-segmentation target labels differ")
            groups[typ] = {"count": sum(counts), "nll": {r: sum(x["nll"] for x in row) for r, row in subset.items()}}
        comparisons = {}
        for arm in (C4_FIT, WIKI_FIT, UNRESTRICTED):
            comparisons[arm] = {}
            for ref in ROLES:
                if arm == ref:
                    continue
                diff = nll[arm] - nll[ref]
                comparisons[arm][ref] = {"delta": float(diff.sum() / (log(2) * bytes_by_doc.sum())),
                                          "ci95": np.quantile(diff[draw].sum(1) / divisor, [.025, .975]).tolist()}
        values[name] = {"docs": len(labels), "bytes": int(bytes_by_doc.sum()),
                        "bpb": {r: float(x.sum() / (log(2) * bytes_by_doc.sum())) for r, x in nll.items()},
                        "paired": comparisons, "native_targets": groups}
    base.seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"),
              "raw_sha256": sha(ROOT / "per_document.json"), "domains": values, "runtime": runtime,
              "new_assessment_forwards": len(ROLES) * sum(len(d) for d in p["docs"].values())})
    print("Completed physical matched-dose word-start trial", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with parent.lease(gpu):
        models = p["models"] | build(p, device)
        prior = Path(p["models"]["same_state_prior"]["path"])
        exact, _, _ = parent.demux(prior)
        group = np.zeros(mix.V, dtype=np.uint8)
        group[~exact] = np.where(lex.decode(prior) < 5, 1, 2)
        docs = rate.encodings(p)
        predictions, runtime = {}, {}
        for role in ROLES:
            a = models[role]
            path = Path(a["path"])
            start = monotonic()
            if role in ("native49k", "teacher"):
                verify(path / "model.safetensors", a["model_sha256"])
                model = load_checkpoint(path, device)
            else:
                verify(path / "wordstart_internal_mixing.json", a["manifest_sha256"])
                model = mix.load_head(path, device)
            predictions[role] = scriptwise.score(model, "native49k" if role == "native49k" else "teacher", docs,
                                                 a.get("boundary_id", 151643), group, device)
            torch.cuda.synchronize(device)
            runtime[role] = {"parameters": sum(t.numel() for t in model.parameters()), "seconds_including_load_and_checks": monotonic() - start}
            del model
            print("Scored actual model", role, flush=True)
        base.seal(ROOT / "per_document.json", {"protocol_sha256": sha(LOCK), "native_arms": predictions})
        summarize(p, predictions, runtime)


@torch.inference_mode()
def probe(gpu):
    p = base.read(LOCK)
    proof = base.read(ROOT / "construction.json")
    verify(LOCK, proof["protocol_sha256"])
    device = f"cuda:{gpu}"
    refs = [r for d in p["docs"].values() for r in d[:1]]
    with parent.lease(gpu):
        info = proof["models"][C4_FIT]
        path = Path(info["path"])
        verify(path / "wordstart_internal_mixing.json", info["manifest_sha256"])
        model = mix.load_head(path, device)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        source = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
        zero = mix.load_head(Path(p["models"][ZERO]["path"]), device)
        w = model.lm_head.prior.target_ids
        outside = torch.ones(mix.V, dtype=torch.bool, device=device)
        outside[w] = False
        checks = []
        for sample in refs:
            text = sample["text"][:110]
            x = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            if x[0].tolist() != source(text, add_special_tokens=False).input_ids:
                raise ValueError("Native tokenizer changed")
            d = model(x, use_cache=True)
            z = zero(x, use_cache=True)
            assert torch.equal(d.logits[..., outside], z.logits[..., outside])
            chosen = d.logits[:, -1].argmax(-1, keepdim=True)
            cached = model(chosen, past_key_values=d.past_key_values, use_cache=True)
            dense = model(torch.cat((x, chosen), dim=1), use_cache=False).logits[:, -1]
            completion = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=2, do_sample=False)[0, x.size(1):].tolist()
            expect = [int(chosen.item()), int(cached.logits.argmax(-1).item())]
            if completion != expect[:len(completion)] or not completion or cached.logits.shape != (1, 1, mix.V):
                raise ValueError("Physical cached greedy failed")
            checks.append({"document": sample["id"], "identical_outside_W_BF16": True, "input_IDs": x[0].tolist(),
                           "greedy_IDs": completion, "cached_old_token_count": cached.past_key_values.get_seq_length(),
                           "cached_vs_full_top1": bool(cached.logits.argmax() == dense.argmax()),
                           "cached_vs_full_max_logit_delta": float((cached.logits[:, 0].float() - dense.float()).abs().max())})
    base.seal(ROOT / "native_probe.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT / "construction.json"), "checks": checks})
    print("Matched-dose C4 independent native load checked", sha(ROOT / "native_probe.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "probe"))
    cli.add_argument("--gpu", type=int, default=5)
    opt = cli.parse_args()
    torch.set_num_threads(6)
    {"freeze": freeze, "run": lambda: run(opt.gpu), "probe": lambda: probe(opt.gpu)}[opt.stage]()

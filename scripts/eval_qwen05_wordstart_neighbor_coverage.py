"""A nested 2,048/8,192-token training-coverage contrast for fixed lexical families."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
import unicodedata

import numpy as np
from safetensors.torch import save_file, load_file
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_neighbor_odds as odds
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

base, mix, transfer = odds.base, odds.mix, odds.transfer
ROOT = odds.ROOT / "coverage"
LOCK = ROOT / "protocol.json"
WORK = odds.WORK / "coverage"
VALID = mix.C / "c4-validation.00006-of-00008.json.gz"
VALID_SHA = "86896a9baffe0ab9df39a2901f0e515009989ca1fec9a42583d718ce16166b5a"
SMALL, LARGE, NULL = "lexical_2048_matched", "lexical_8192_matched", "lexical_zero"
ARMS = (NULL, SMALL, LARGE)
ORIGINAL, PREV_W = "lexical_previous_2048", transfer.C4_FIT
ROLES = ("teacher", "native49k", NULL, ORIGINAL, PREV_W, SMALL, LARGE)


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        for name, digest in p["source_sha256"].items():
            path = Path(name)
            if sha(path) != digest and path.name == "protocol.json" and path.with_name("nondeterministic_protocol.json").exists():
                path = path.with_name("nondeterministic_protocol.json")
            verify(path, digest)
        return p
    first = odds.freeze()
    receipt = base.read(odds.ROOT / "construction.json")
    previous_cal = base.read(odds.ROOT / "calibration.json")
    verify(odds.LOCK, receipt["protocol_sha256"])
    verify(odds.ROOT / "calibration.json", receipt["calibration_sha256"])
    verify(VALID, VALID_SHA)
    prior = Path(first["baseline_models"]["same_state_prior"]["path"])
    geometry = odds.partition(prior, odds.NEIGHBOR)
    assert odds.partition_sha(geometry) == first["family_counts"]["partition_sha256"][odds.NEIGHBOR]
    a, b, owner = geometry
    support = set(b)
    previous = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    records = [r for f in previous for r in mix.old.prior_rows(base.read(f))]
    records += [json.loads(line) for f in transfer.OLD_C4 for line in f.read_text().splitlines()]
    known_markers = set()
    for row in records:
        known_markers.update(transfer.fingerprints(row["text"]))
    previous_ids = {r["id"] for r in records}
    old_lines = {mix.ascii_cal.selection_identity(l) for r in records for l in r["text"].splitlines() if len(l) >= 48}
    hosts = {r["canonical_host"] for r in records if r.get("canonical_host")}
    hosts.update(r["canonical_hostname"] for f in transfer.PROVENANCE for r in base.read(f))
    for folder, section, source in (("compression_cross_domain", "wiki_c4_validation", transfer.C4),
                                    ("query_frontier_confirmation", "wiki_c4_confirmation", transfer.C4_SECOND)):
        h, _ = transfer.previous_hosts(transfer.DATA / folder, section, source)
        hosts.update(h)
    n_prior_host = len(hosts)
    tokenizer = AutoTokenizer.from_pretrained(base.SOURCE, local_files_only=True)
    _, _, _, _, q, s = base.vocabularies()
    specials = q.keys() | s.keys()

    def fresh(text):
        return (len(text.encode()) >= 128 and unicodedata.normalize("NFC", text) == text
                and not any(k in text for k in specials) and known_markers.isdisjoint(transfer.fingerprints(text)))

    additional = []
    candidates = []
    for idx, host, raw, url in transfer.source_rows(odds.TRAIN, 49152):
        if idx >= 32768 and host and len(raw) >= 3000:
            key = sha256(f"qwen05-family-coverage-training-v1/{idx}/{host}".encode()).digest()
            candidates.append((key, idx, host, raw, url))
    for _, idx, host, raw, url in sorted(candidates):
        if host in hosts or not fresh(raw[:8192]):
            continue
        ids = tokenizer(raw[:8192], add_special_tokens=False).input_ids[:512]
        if len(ids) != 512:
            continue
        additional.append({"id": f"official-c4-en-train-00000/{idx}", "canonical_host": host,
                           "url": url, "source_sha256": sha256(raw.encode()).hexdigest(), "native_ids": ids,
                           "text": tokenizer.decode(ids, clean_up_tokenization_spaces=False)})
        known_markers.update(transfer.fingerprints(raw))
        hosts.add(host)
        if len(additional) == 14:
            break
    if len(additional) != 14:
        raise ValueError("Expected 12 appended fit hosts and 2 separate dose hosts")
    original = first["train"]["fit"]
    extended = [*original, *additional[:12]]
    lower = [i for row in original for i in row["native_ids"] if i in support]
    higher = [i for row in extended for i in row["native_ids"] if i in support]
    a_by_tail = dict(zip(b.tolist(), a[owner].tolist(), strict=True))
    coverage = {"old_real_tails": len(lower), "extended_real_tails": len(higher),
                "old_distinct_tails": len(set(lower)), "extended_distinct_tails": len(set(higher)),
                "old_distinct_tail_families": len({a_by_tail[i] for i in lower}),
                "extended_distinct_tail_families": len({a_by_tail[i] for i in higher})}
    if len(higher) < 3 * len(lower) or len(set(higher)) < 2 * len(set(lower)):
        raise ValueError(f"Frozen sampling rule insufficiently changes observed tail coverage: {coverage}")

    docs = {"c4": []}
    for _, i, host, raw, url in transfer.ranked_rows(VALID, "family-coverage-new-c4-v1"):
        text = raw.encode()[:base.BYTE_CAP].decode(errors="ignore")
        if host in hosts or not fresh(text):
            continue
        docs["c4"].append({"id": f"official-c4-en-validation-00006/{i}", "canonical_host": host, "url": url,
                           "text": text, "bytes": len(text.encode())})
        hosts.add(host)
        known_markers.update(transfer.fingerprints(text))
        if len(docs["c4"]) == 128:
            break
    if len(docs["c4"]) != 128:
        raise ValueError("C4 independent hostname target not reached")
    for locale, n in (("ewt", 48), ("zh", 20), ("ar", 20)):
        items = odds.english_rows() if locale == "ewt" else mix.original_docs(locale, mix.PUD[locale][0])
        docs[locale] = []
        key = lambda r: sha256(f"qwen05-family-coverage-v1/{locale}/{r['id']}".encode()).digest()
        for row in sorted(items, key=key):
            text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
            if row["id"] in previous_ids or not fresh(text):
                continue
            if locale in ("zh", "ar") and any(mix.ascii_cal.selection_identity(l) in old_lines for l in text.splitlines() if len(l) >= 48):
                continue
            docs[locale].append({"id": row["id"], "text": text, "bytes": len(text.encode())})
            known_markers.update(transfer.fingerprints(text))
            if len(docs[locale]) == n:
                break
        if len(docs[locale]) != n:
            raise ValueError(f"Unable to freeze {n} completely fresh {locale} items")

    files = (Path(__file__), Path(odds.__file__), Path(transfer.__file__), Path(mix.__file__), Path(odds.paired.__file__),
             Path(transfer.scriptwise.__file__), odds.ROOT/"construction.json", odds.ROOT/"calibration.json", VALID, odds.TRAIN,
             odds.ENGLISH, *(x[0] for x in mix.PUD.values()), *transfer.PROVENANCE, *transfer.OLD_C4, *previous)
    p = {"source_sha256": {str(f): sha(f) for f in files}, "docs": docs, "role_order": ROLES,
         "train": {"fit_original_count": len(original), "fit_extended": extended, "dose": additional[12:]},
         "excluded_prior_hosts": n_prior_host, "excluded_earlier_text_rows": len(records), "static_real_target_coverage": coverage,
         "shared_partition_sha256": odds.partition_sha(geometry), "physical_weight_byte_cap": first["comparison_byte_cap"],
         "baseline_models": first["baseline_models"] | {ORIGINAL: receipt["models"][odds.NEIGHBOR]},
         "previous_paired_BF16_dose": previous_cal["target_RMS_and_arms"],
         "protocol_rule": "Random fixed hostname/position hash order, no tail-enriched ranking or validation logits. The 4 original "
                          "512-token docs are nested in the 16-doc expanded train set. Append 12 preselected unused C4 train hosts "
                          "plus two fresh non-fit C4 hosts for common actual BF16 dose. Same lexical partition, same 16-by-16 tensor, "
                          "same convex fit and targets. Bisection without amplification targets min(previous native ~.091 dose, "
                          "new realized unscaled small-model dose, new realized unscaled large-model dose). require >=.04 and 2% "
                          "tolerance. Equal-storage all-zero, original frozen lexical/W-C4, native49k, full teacher use exact same bytes. "
                          "Primary larger coverage requires 2K-vs-8K and zero-vs-8K C4 paired upper <=0, as well as negative point change "
                          "on actual compressed family tails. Other gates unchanged. New C4 validation shard 6, EWT and PUD disjoint."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Coverage enlargement independently frozen", sha(LOCK), coverage, {d: len(x) for d, x in docs.items()}, flush=True)
    return base.read(LOCK)


def fit(p, device):
    prior = Path(p["baseline_models"]["same_state_prior"]["path"])
    checked = odds.partition(prior, odds.NEIGHBOR)
    if odds.partition_sha(checked) != p["shared_partition_sha256"]:
        raise ValueError("Fixed lexical partition identity changed")
    model = odds.paired.load_adapter(prior, device)
    geos = odds.geometry_for_head(model.lm_head, checked, device)
    common = torch.from_numpy(np.concatenate((checked[0], np.sort(checked[1])))).to(device)
    items = p["train"]["fit_extended"] + p["train"]["dose"]
    ids = torch.tensor([i for row in items for i in row["native_ids"]], device=device)
    H = []
    for row in items:
        x = torch.tensor([[151643, *row["native_ids"][:-1]]], device=device)
        H.append(model.model(x, use_cache=False).last_hidden_state[0])
    H = torch.cat(H)
    if H.shape != (9216, odds.paired.D) or ids.shape != (9216,):
        raise ValueError("Native size 8192+1024 must be honored exactly")
    tf = Path(p["baseline_models"]["teacher"]["path"]) / "model.safetensors"
    verify(tf, p["baseline_models"]["teacher"]["model_sha256"])
    T = load_file(tf)[base.EMBED].to(device)[common]
    logits = torch.cat([model.lm_head(h).index_select(-1, common).float() for h in H.split(64)])
    teacher = torch.cat([F.linear(h, T).float() for h in H[:8192].split(64)])
    X = F.linear(H, model.lm_head.state_analysis.T).float()
    original = {"native_baseline_files_unchanged": True}
    matrices = {NULL: torch.zeros((odds.RANK, odds.RANK), device=device)}
    stats = {}
    for role, n in ((SMALL, 2048), (LARGE, 8192)):
        matrices[role], stats[role] = odds.fit_mat(logits[:n], teacher[:n], X[:n], ids[:n], common, geos)
    dose = odds.dose_setup(logits[8192:], X[8192:], common, geos)
    unconstrained = {name: dose(matrices[name]) for name in (SMALL, LARGE)}
    target = min(p["previous_paired_BF16_dose"], *unconstrained.values())
    if target < .04:
        raise ValueError("Both lexical fits must naturally exceed the predeclared minimum dose (.04 nats)")
    for role in (SMALL, LARGE):
        lower, upper = 0., 1.
        for _ in range(18):
            point = (lower+upper)/2
            if dose(matrices[role] * point) < target:
                lower = point
            else:
                upper = point
        scale = min((lower, upper, 1.), key=lambda t: abs(dose(matrices[role]*t)-target))
        matrices[role] = (matrices[role]*scale).bfloat16()
        measured = dose(matrices[role])
        if abs(measured-target) > .02*target:
            raise ValueError("The actual deployed BF16 doses differ beyond tolerance")
        stats[role] |= {"actual_dose_rms": measured, "scale": scale, "unscaled_rms": unconstrained[role]}
        print("Actual normalized lexical coverage model", role, stats[role], flush=True)
    base.seal(ROOT/"calibration.json", {"protocol_sha256": sha(LOCK), "pooled_target": target, "calibration": stats,
              "reported_input_counts": {"native_fitting_small": 2048, "native_fitting_large": 8192,
                                          "dose_context_positions_disjoint": 1024, "student_body_calls": len(items),
                                          "teacher_body_calls": 0, "gradient_model_passes": 0}})
    return {name: K.bfloat16().cpu().contiguous() for name,K in matrices.items()}


def build(p, device):
    out = ROOT/"construction.json"
    if out.exists():
        x = base.read(out)
        verify(LOCK, x["protocol_sha256"])
        return x["models"]
    matrices = fit(p, device)
    src = p["baseline_models"][ORIGINAL]
    directory = Path(src["path"])
    files = {f: h for f, h in src["files"].items() if f != odds.MATRIX}
    models = {}
    for role, K in matrices.items():
        device_path = WORK/role
        device_path.mkdir(parents=True, exist_ok=True)
        for f, h in files.items():
            if not (device_path/f).exists():
                (device_path/f).hardlink_to(directory/f)
            verify(device_path/f, h)
        save_file({"K": K}, device_path/odds.MATRIX, metadata={"mode": "0"})
        size = (device_path/odds.MATRIX).stat().st_size
        if size != (directory/odds.MATRIX).stat().st_size or src["bytes"] > p["physical_weight_byte_cap"]:
            raise ValueError("Actual new resource budget drifted from archived lexical reference")
        if not torch.equal(K.view(torch.int16), load_file(device_path/odds.MATRIX)["K"].view(torch.int16)):
            raise ValueError("Actual stored BF16 coverage model changed")
        m = {k: src[k] for k in ("parameters","bytes","size_delta_including_mode","partition_sha256")}
        m["files"] = files | {odds.MATRIX: sha(device_path/odds.MATRIX)}
        base.seal(device_path/odds.MANIFEST, m)
        models[role] = m | {"path": str(device_path), "manifest_sha256": sha(device_path/odds.MANIFEST)}
    base.seal(out, {"protocol_sha256": sha(LOCK), "calibration_sha256": sha(ROOT/"calibration.json"), "models": models})
    return models


def summarize(p, raw):
    rng = np.random.default_rng(20261228)
    out = {}
    groups = ("exact_stem_anchors","compressed_family_leaves","other_wordstart","outside")
    for domain, docs in p["docs"].items():
        ids = [r["id"] for r in docs]
        n = np.array([r["bytes"] for r in docs])
        agg = {}
        attribution = {}
        for role in ROLES:
            source = raw[role][domain]
            if [r["id"] for r in source] != ids or [r["bytes"] for r in source] != n.tolist():
                raise ValueError("Paired source UTF-8 coordinate mismatch")
            agg[role] = np.array([r["nll"] for r in source])
            if role == "native49k":
                continue
            attribution[role] = {}
            for group, key in zip(groups, transfer.scriptwise.TARGET_GROUPS, strict=True):
                local = [r["same_id_target_groups"][key] for r in source]
                attribution[role][group] = {"count": sum(s["count"] for s in local), "nll": sum(s["nll"] for s in local)}
        for g in groups:
            if len({x[g]["count"] for x in attribution.values()}) != 1:
                raise ValueError("Same tokenizer attribution failed alignment")
        sample = rng.integers(0, len(n), (10000,len(n)))
        denom = log(2)*n[sample].sum(1)
        comparison = {}
        for arm in (SMALL,LARGE):
            comparison[arm] = {}
            for ref in ROLES:
                if ref == arm:
                    continue
                delta = agg[arm]-agg[ref]
                comparison[arm][ref] = {"delta_bpb": float(delta.sum()/(log(2)*n.sum())),
                                         "ci95": np.quantile(delta[sample].sum(1)/denom,[.025,.975]).tolist()}
        out[domain] = {"n_docs": len(docs), "old_source_bytes": int(n.sum()), "native_targets": attribution,
                       "bpb": {a: float(s.sum()/(log(2)*n.sum())) for a,s in agg.items()}, "paired": comparison}
    base.seal(ROOT/"summary.json", {"protocol_sha256": sha(LOCK), "construction_sha256": sha(ROOT/"construction.json"),
              "per_document_sha256": sha(ROOT/"per_document.json"), "domains": out,
              "native_assessment_forwards": len(ROLES)*sum(map(len, p["docs"].values()))})
    print("7-arm lexical support nested coverage outcome", sha(ROOT/"summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        models = p["baseline_models"] | build(p, device)
        docs = transfer.rate.encodings({"models": models, "docs": p["docs"]})
        prior = Path(models["same_state_prior"]["path"])
        A,B,_ = odds.partition(prior, odds.NEIGHBOR)
        exact,_,_ = odds.parent.demux(prior)
        labels = np.full(odds.V, 3, dtype=np.uint8)
        labels[~exact] = np.where(mix.lex.decode(prior)<5, 2, 3)
        labels[A], labels[B] = 0, 1
        raw = {}
        for role in ROLES:
            item = models[role]
            path = Path(item["path"])
            if role in (*ARMS, ORIGINAL):
                verify(path/odds.MANIFEST, item["manifest_sha256"])
                model = odds.load_family(path, device)
            elif role == PREV_W:
                verify(path/"wordstart_internal_mixing.json", item["manifest_sha256"])
                model = mix.load_head(path, device)
            else:
                verify(path/"model.safetensors", item["model_sha256"])
                model = load_checkpoint(path, device)
            native = "native49k" if role == "native49k" else "teacher"
            raw[role] = transfer.scriptwise.score(model, native, docs, item.get("boundary_id",151643), labels, device)
            del model
            print("Genuine held cohort scored", role, flush=True)
        base.seal(ROOT/"per_document.json", {"protocol_sha256": sha(LOCK), "native_models": raw})
        summarize(p, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--gpu",type=int,default=5)
    args = parser.parse_args()
    torch.set_num_threads(6)
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu)

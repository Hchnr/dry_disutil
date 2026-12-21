"""Frozen moment-bias confirmation on public UD test sentences and fresh C4."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import log
from pathlib import Path
from time import monotonic
import unicodedata

import numpy as np
import torch

from scripts import eval_qwen05_vocab_moment_bias as moment
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

rate, scriptwise, parent, old, base = moment.rate, moment.scriptwise, moment.parent, moment.old, moment.base
ROOT = moment.ROOT / "independent_ud"
LOCK = ROOT / "protocol.json"
CORPUS = Path("/tmp/dry_disutil_20261218/qwen05_moment_confirmation_corpora")
UDFILES = {
    "zh": ("UD_Chinese-GSDSimp", "7b61ed473f963e911788efdf1f478154bc1053e4", "zh_gsdsimp-ud-test.conllu",
           "3af8046a6f32477b4d5cf3dd06bbf38682a380fe77aade3f68de97e51ab94900", 500),
    "ar": ("UD_Arabic-PADT", "e9744f8efb593ce746c46df3edfbfb102957b38a", "ar_padt-ud-test.conllu",
           "793c87bf173d491af2092ef7f87b04a2cf6c596490e7347a2065058a053a6389", 680),
}
ENGLISH = old.CORPORA["c4"]
CANDIDATE = moment.CANDIDATE
ROLES = moment.ROLES


def normalized(text):
    return ''.join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def old_prefix(text):
    return normalized(text.encode()[:128].decode(errors="ignore"))


def get_ud(domain):
    repo, revision, name, digest, expected = UDFILES[domain]
    path = CORPUS / name
    verify(path, digest)
    rows = []
    current_id, article = "", ""
    for item in path.read_text(encoding="utf-8").splitlines():
        if item.startswith("# newdoc id = "):
            article = item.removeprefix("# newdoc id = ")
        if item.startswith("# sent_id = "):
            current_id = item.removeprefix("# sent_id = ")
        if item.startswith("# text = "):
            cluster = article if domain == "ar" else f"consecutive-block-{len(rows) // 8:03d}"
            if not current_id or not cluster:
                raise ValueError("Missing official universal-dependency sentence or article coordinate")
            rows.append({"id": f"{repo}/test/{current_id}", "source_id": current_id,
                         "cluster": cluster, "text": item.removeprefix("# text = ")})
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError("Official source sentence cardinality or uniqueness is unexpected")
    return rows, {"repo": repo, "revision": revision, "official_release": "r2.17", "split": "test",
                  "path": str(path), "sha256": digest, "source_sentences": len(rows),
                  "source_clusters": len({r["cluster"] for r in rows}),
                  "raw_source_url": f"https://raw.githubusercontent.com/UniversalDependencies/{repo}/{revision}/{name}"}


def freeze():
    if LOCK.exists():
        protocol = base.read(LOCK)
        for path, h in protocol["source_files"].items():
            verify(Path(path), h)
        return protocol
    previous = base.read(moment.LOCK)
    old_checkpoint = moment.ROOT / "construction.json"
    provenance = base.read(old_checkpoint)
    verify(moment.LOCK, provenance["protocol_sha256"])
    earlier = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    retained_rows = [r for f in earlier for r in old.prior_rows(base.read(f))]
    seen_ids = {r["id"] for r in retained_rows}
    seen_opening = {old_prefix(r["text"]) for r in retained_rows}
    unique_old = {normalized(r["text"]) for r in retained_rows}
    unique_old.discard("")
    prior_canonical_sentences = {normalized(line) for r in retained_rows for line in r["text"].splitlines()}
    _, _, _, _, qa, sa = base.vocabularies()
    special = qa.keys() | sa.keys()
    docs = {}
    src = {}
    exclusions = {}
    for d in ("zh", "ar"):
        candidates, src[d] = get_ud(d)
        docs[d] = []
        rejected = Counter()
        duplicate = set()
        for row in candidates:
            text = row["text"]
            key = normalized(text)
            if len(text.encode()) < 24 or (d == "zh" and sum(old.han.calibration.han(c) for c in text) < 8) \
                    or (d == "ar" and sum(old.parent.depth.arabic(c) for c in text) < 8):
                rejected["insufficient_language_material"] += 1
                continue
            if text != unicodedata.normalize("NFC", text) or any(x in text for x in special):
                rejected["NFC_or_control_literal"] += 1
                continue
            if row["id"] in seen_ids or row["source_id"] in seen_ids or key in prior_canonical_sentences or key in seen_opening \
                    or (len(key) >= 12 and any(key in old_text for old_text in unique_old)):
                rejected["old_normalized_sentence_or_source_id"] += 1
                continue
            if key in duplicate:
                rejected["within_source_exact_duplicate"] += 1
                continue
            length = len(text.encode())
            if length > base.BYTE_CAP:
                rejected["too_long_for_native_byte_cap"] += 1
                continue
            duplicate.add(key)
            docs[d].append(row | {"bytes": length})
        exclusions[d] = dict(rejected)
        if len(docs[d]) < 400 or len({r["cluster"] for r in docs[d]}) < 55:
            raise ValueError(f"Independent test must keep enough {d} sentences and source clusters")
    candidates = [json.loads(line) for line in ENGLISH.read_text().splitlines()]
    docs["c4"] = []
    for row in sorted(candidates, key=lambda x: sha256(f"qwen05-ud-confirmatory-c4-v1/{x['id']}".encode()).digest()):
        text = row["text"].encode()[:base.BYTE_CAP].decode(errors="ignore")
        if (len(text.encode()) < 128 or text != unicodedata.normalize("NFC", text) or any(x in text for x in special)
                or row["id"] in seen_ids or old_prefix(text) in seen_opening or normalized(text) in unique_old):
            continue
        seen_ids.add(row["id"])
        seen_opening.add(old_prefix(text))
        docs["c4"].append({"id": row["id"], "cluster": row["id"], "text": text, "bytes": len(text.encode())})
        if len(docs["c4"]) == 64:
            break
    if len(docs["c4"]) != 64:
        raise ValueError("Expected 64 fresh C4 document samples")
    src["c4"] = {"path": str(ENGLISH), "sha256": sha(ENGLISH), "url_field_available": False}
    files = (Path(__file__), Path(moment.__file__), Path(rate.__file__), Path(scriptwise.__file__), Path(parent.__file__),
             Path(old.__file__), Path(base.__file__), old_checkpoint, moment.ROOT / "summary.json", *earlier,
             *(Path(r["path"]) for r in src.values()))
    frozen = {"roles": list(ROLES), "models": previous["models"] | provenance["models"], "docs": docs,
              "source_files": {str(f): sha(f) for f in files}, "dataset_receipts": src,
              "earlier_protocol_count": len(earlier), "old_rows_examined": len(retained_rows), "exclusions": exclusions,
              "immutable_moment_build_sha256": sha(old_checkpoint), "original_bias_cap_nats": previous["abs_logit_bias_cap_nats_before_rounding"],
              "confirmation_rules": "No model construction, editing, threshold changes or candidate selection. UD sentences are "
                  "scored natively one at a time with document-start boundary, C4 uses native full locked documents. "
                  "Bootstrap 10000 paired draws by original Arabic article, consecutive pre-filtered Chinese eight-line blocks, "
                  "and whole C4 document. Arabic and Chinese confirm the matched native49k win only if their separate 95% paired "
                  "upper endpoint is negative. A token-specific geometry benefit requires the candidate vs equal-dose shuffled "
                  "negative paired upper endpoint; candidate vs zero tests correction as a whole.",
              "official_distribution": "UD includes test sentences as annotated; only source # text and sentence/article IDs "
                  "enter scoring. Earlier exclusions compare source IDs plus NFKC/casefold alphanumeric normalized text and "
                  "substrings of at least 12 characters against previous Qwen vocab records. C4 bounds permit document and "
                  "content exclusion, corpus material has no host field. Official evaluation datasets may have unknown model "
                  "pretraining exposure, and no training or fitting uses them in this work."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, frozen)
    print("Frozen UD confirmation", sha(LOCK), {d: (len(v), len({x['cluster'] for x in v})) for d, v in docs.items()}, exclusions, flush=True)
    return base.read(LOCK)


def compare(plan, arms, timing):
    output = {}
    rng = np.random.default_rng(20261222)
    for d, docs in plan["docs"].items():
        expected = [x["id"] for x in docs]
        bytecount = np.array([r["bytes"] for r in docs])
        _, clusters = np.unique([r["cluster"] for r in docs], return_inverse=True)
        sizes = np.bincount(clusters, weights=bytecount)
        if any(expected != [r["id"] for r in group[d]] or bytecount.tolist() != [r["bytes"] for r in group[d]] for group in arms.values()):
            raise ValueError("Native same-sentence or same-document arms differ in locked coordinates")
        likelihood = {k: np.array([r["nll"] for r in v[d]]) for k, v in arms.items()}
        draw = rng.integers(0, len(sizes), (10000, len(sizes)))
        denominator = log(2) * sizes[draw].sum(axis=1)
        pairs = {}
        for active in (CANDIDATE, "shuffled_bias", "zero_bias"):
            pairs[active] = {}
            for control in ROLES:
                if control == active:
                    continue
                delta = likelihood[active] - likelihood[control]
                group_delta = np.bincount(clusters, weights=delta)
                pairs[active][control] = {"delta_bpb": float(delta.sum() / (log(2) * bytecount.sum())),
                                          "ci95_bpb": np.quantile(group_delta[draw].sum(axis=1) / denominator, [.025, .975]).tolist()}
        output[d] = {"items": len(docs), "inference_bytes": int(bytecount.sum()), "bootstrap_clusters": len(sizes),
                     "bpb": {k: float(v.sum() / (log(2) * bytecount.sum())) for k, v in likelihood.items()}, "pairs": pairs,
                     "predeclared_native49k_win": pairs[CANDIDATE]["native49k"]["ci95_bpb"][1] < 0,
                     "predeclared_individualized_gain_over_shuffled": pairs[CANDIDATE]["shuffled_bias"]["ci95_bpb"][1] < 0}
    result = {"protocol_sha256": sha(LOCK), "per_item_sha256": sha(ROOT / "per_item.json"),
              "source_checkpoint_construction_sha256": plan["immutable_moment_build_sha256"],
              "native_forwards": sum(len(rows) for rows in plan["docs"].values()) * len(ROLES),
              "domains": output, "runtime": timing}
    base.seal(ROOT / "summary.json", result)
    print("Independent UD confirmation scored", sha(ROOT / "summary.json"), flush=True)


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    device = f"cuda:{gpu}"
    path_before = Path(plan["models"]["scriptwise118"]["path"])
    retained, _, _ = parent.demux(path_before)
    label = np.zeros(V, dtype=np.uint8)
    label[~retained] = scriptwise.decoded_scripts(path_before) + 1
    rows = rate.encodings(plan)
    results, run_stats = {}, {}
    with parent.lease(gpu):
        for arm in ROLES:
            local = plan["models"][arm]
            path = Path(local["path"])
            t = monotonic()
            if arm in moment.ARMS:
                verify(path / "moment_vocabulary.json", local["storage_manifest_sha256"])
                model = moment.load_moment_model(path, device)
            elif arm == "scriptwise118":
                verify(path / "scriptwise_vocabulary.json", local["manifest_sha256"])
                model = scriptwise.load_scriptwise(path, device)
            elif arm == "variable_rank":
                verify(path / "rate_vocabulary.json", local["manifest_sha256"])
                model = rate.load_rate_model(path, device)
            else:
                verify(path / "model.safetensors", local["model_sha256"])
                model = load_checkpoint(path, device)
            role = arm if arm in ("native49k", "cross49k") else "teacher"
            results[arm] = scriptwise.score(model, role, rows, local.get("boundary_id", 151643), label, device)
            del model
            run_stats[arm] = {"elapsed_seconds": monotonic() - t}
            print("Completed official UD and C4 confirmation arm", arm, flush=True)
    receipt = {"protocol_sha256": sha(LOCK), "arms": results}
    base.seal(ROOT / "per_item.json", receipt)
    compare(plan, results, run_stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(6)
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu)

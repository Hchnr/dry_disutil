"""Isolate cross-tokenizer input, byte boundaries, and static probability transport."""

import argparse
from collections import Counter
from hashlib import sha256
from math import log
from pathlib import Path
import fcntl
import json
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from scripts import eval_qwen05_smollm2_tokenizer_mapping as prev
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen

ROOT = prev.ROOT / "static_readout"
WORK = prev.WORK / "static_readout"
LOCK = ROOT / "protocol.json"
CORPORA = {"pg19": prev.CORPORA["pg19"], "c4": Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),
           "zh": prev.CORPORA["zh"]}
LIMITS = {"pg19": 48, "c4": 40, "zh": 40}
ARMS = ("teacher", "visible", "mean_mean", "mean_last", "last_mean", "last_last", "length_only", "product")
SEED = 20261219
read, seal = prev.read, prev.seal


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    before = read(prev.LOCK)
    artifacts = read(prev.ROOT / "artifacts.json")
    verify(prev.LOCK, artifacts["plan_sha256"])
    _, _, _, _, q_controls, s_controls = prev.vocabularies()
    literals = q_controls.keys() | s_controls.keys()
    old_ids = {row["id"] for docs in before["docs"].values() for row in docs}
    old_text = {normalize(row["text"]) for docs in before["docs"].values() for row in docs}
    selected, removed, seen = {}, {}, set(old_text)
    for domain, corpus in CORPORA.items():
        rows = [json.loads(line) for line in corpus.read_text().splitlines()]
        picked, why = [], Counter()
        for q in sorted(rows, key=lambda row: sha256(f"qwen-smol-readout-v1/{domain}/{row['id']}".encode()).digest()):
            text = q["text"].encode("utf-8")[:prev.BYTE_CAP].decode("utf-8", errors="ignore")
            size = len(text.encode("utf-8"))
            key = normalize(text)
            if q["id"] in old_ids or key in seen:
                why["old_or_exact_normalized_duplicate"] += 1
                continue
            if size < 128 or unicodedata.normalize("NFC", text) != text or any(s in text for s in literals):
                why["too_short_nfc_change_or_literal_control"] += 1
                continue
            if len(picked) < LIMITS[domain]:
                picked.append({"id": q["id"], "text": text, "bytes": size})
                seen.add(key)
        if len(picked) != LIMITS[domain]:
            raise ValueError(f"Too few independent documents: {domain}, {len(picked)}")
        selected[domain], removed[domain] = picked, dict(why)
    sources = (Path(__file__), Path(prev.__file__), Path(load_visible_qwen.__code__.co_filename),
               prev.LOCK, prev.ROOT / "artifacts.json", prev.ROOT / "mapping_summary.json",
               prev.SOURCE / "tokenizer.json", prev.TARGET / "tokenizer.json",
               Path("data/query_c4_host_holdout/manifest.json"), *CORPORA.values())
    p = {"sources": {str(x): sha(x) for x in sources}, "docs": selected, "removed": removed, "artifacts": artifacts["models"],
         "arms": ARMS, "seed": SEED, "training_documents": 0, "old_scores_accessed_by_runner": False,
         "scoring": "One real source end-of-text embedding prepended as unscored context in each model ID space. "
                    "Raw bytes matched and validated by exact lexical decoding. BF16 stock Qwen2, FP32 log-softmax. "
                    "Each of the four base models performs one full body forward per document. Mean/last crossed "
                    "readout heads are only a diagnostic on identical Smol target IDs.",
         "correction": "On the unchanged BF16 tied mean student, define Z as logsumexp of its exact inherited rows. "
                       "For each target arity m, primary product logits are m*l-(m-1)*Z. Comparison length-only "
                       "uses l-(m-1)*Z to isolate the normalizer subtraction. Both leave exact inherited rows "
                       "unchanged before renormalizing. Arity comes only from the original Qwen Rust BPE mapping. "
                       "There is no learned matrix, bias or extra teacher at inference; a 49,152-byte metadata array plus "
                       "fixed arithmetic suffice to compute both diagnostics. Product is the sole predeclared candidate.",
         "pure_boundary": "Use only byte windows 32–96 bytes long, starting and ending at Qwen/Smol common split "
                          "boundaries followed by the same exact shared token. Both histories must consist entirely of "
                          "the exact inherited lexical rows and must use different segmentations. Feed two histories into "
                          "the same physical mean model and same readout with the same document-boundary token. "
                          "Take at most two qualifying byte-endpoints per document by fixed digest; no target scores select them.",
         "success": "Product beats unchanged mean in every domain by paired 95% BPB upper bound <0. "
                    "The separate comparison to the equally sized original graph is reported without changing the rule."}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("zero-text output repair protocol", sha(LOCK), {k: len(v) for k, v in selected.items()}, flush=True)
    return read(LOCK)


def mapping_metadata(qtok):
    q, s, qv, sv, qa, sa = prev.vocabularies()
    src = {prev.payload(x): i for x, i in qv.items()}
    exact, arity = {}, np.zeros(prev.SIZE, dtype=np.uint8)
    for text, i in sv.items():
        if text in sa:
            literal = text.encode("utf-8")
            if text in qa and qa[text]["special"] == sa[text]["special"]:
                exact[i], arity[i] = qa[text]["id"], 1
                continue
        else:
            literal = prev.payload(text)
            if literal in src:
                exact[i], arity[i] = src[literal], 1
                continue
        surface = "".join(prev.BYTE_TO_SURFACE[b] for b in literal)
        decomposed = qtok.model.tokenize(surface)
        if not decomposed or "".join(t.value for t in decomposed) != surface:
            raise ValueError(f"Lossy original Rust arity for target {i}")
        arity[i] = len(decomposed)
        if arity[i] <= 1:
            raise ValueError("Unexpected non-exact one-piece target row")
    previous = read(prev.ROOT / "mapping_summary.json")
    if len(exact) != previous["shared_lexical_rows"] + previous["shared_added_rows"] or (arity == 0).any():
        raise ValueError("Mapping metadata does not recover the exact physical earlier mapping")
    if dict(Counter(arity[arity > 1].astype(int).tolist())) != {int(k): v for k,v in previous["decomposition_lengths"].items()}:
        raise ValueError("Original mapping decomposition counts changed")
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "row_arity.u8"
    if path.exists() and path.read_bytes() != arity.tobytes():
        raise ValueError("Frozen arity differs")
    if not path.exists():
        path.write_bytes(arity.tobytes())
    seal(ROOT / "readout_metadata.json", {"protocol_sha256": sha(LOCK), "metadata_path": str(path),
         "arity_sha256": sha(path), "metadata_storage_bytes": path.stat().st_size, "trainable_parameters_added": 0,
         "source_common_rows": len(exact), "source_composed_rows": int((arity > 1).sum())})
    qbytes = {v: prev.payload(k) for k, v in qv.items()}
    sbytes = {v: prev.payload(k) for k, v in sv.items() if k not in sa}
    return qbytes, sbytes, exact, arity


def boundary_samples(qi, qb, si, sb, exact, name):
    qb, sb = [0] + qb, [0] + sb
    q_at, s_at = ({edge: n for n, edge in enumerate(b)} for b in (qb, sb))
    edges = sorted(q_at.keys() & s_at.keys())
    samples = []
    inverse = {j: i for i,j in exact.items()}
    for end in edges[1:-1]:
        j, k = q_at[end], s_at[end]
        if exact.get(si[k]) != qi[j]:
            continue
        options = [e for e in edges if 32 <= end - e <= 96]
        for start in sorted(options, key=lambda e: (abs(end-e-56), e)):
            a, b = q_at[start], s_at[start]
            q0, s0 = qi[a:j], si[b:k]
            if not all(t in inverse for t in q0) or not all(t in exact for t in s0):
                continue
            visible_q = [inverse[t] for t in q0]
            if visible_q == s0:
                continue
            samples.append({"offset": end, "prefix_bytes": end-start, "qwen_segmentation": visible_q,
                            "smol_segmentation": s0, "next": si[k]})
            break
    return sorted(samples, key=lambda q: sha256(f"boundary-v1/{name}/{q['offset']}".encode()).digest())[:2]


def inputs(p, qtok):
    pmean, pvis = [Path(p["artifacts"][k]["path"]) for k in ("smol_mean", "qwen_visible")]
    stok = Tokenizer.from_file(str(pmean / "tokenizer.json"))
    vtok, rawq = load_visible_qwen(pvis)
    qbytes, sbytes, exact, arity = mapping_metadata(qtok)
    vbytes = {i: qbytes[j] for i,j in enumerate(vtok.student_to_graph_ids) if j in qbytes}
    out, counts = {}, {}
    for domain, docs in p["docs"].items():
        out[domain] = []
        for row in docs:
            text = row["text"]
            qids, qe = prev.segment(text, lambda t: qtok.encode(t, add_special_tokens=False).ids, qbytes)
            sids, se = prev.segment(text, lambda t: stok.encode(t, add_special_tokens=False).ids, sbytes)
            vids, _ = prev.segment(text, lambda t: vtok.encode(t, add_special_tokens=False).ids, vbytes)
            if rawq.encode(text, add_special_tokens=False).ids != qids or vtok.graph_ids(text) != qids:
                raise ValueError("Source and saved original graph encodings differ")
            samples = boundary_samples(qids, qe, sids, se, exact, row["id"])
            out[domain].append({"id": row["id"], "bytes": row["bytes"], "teacher": qids, "visible": vids, "smol": sids,
                                "boundary_samples": samples})
        counts[domain] = {"eligible_selected_contexts": sum(len(r["boundary_samples"]) for r in out[domain]),
                          "documents": sum(bool(r["boundary_samples"]) for r in out[domain])}
    seal(ROOT / "boundary_design.json", {"protocol_sha256": sha(LOCK), "counts": counts,
         "cases": {d: {r["id"]: r["boundary_samples"] for r in v if r["boundary_samples"]} for d,v in out.items()}})
    print("body and boundary inputs frozen", counts, flush=True)
    return out, arity


def product_logits(logits, arity, *, partition_only=False):
    """Static composition applied to the unchanged trained Qwen logits."""
    scores = logits.float()
    base = scores[..., arity == 1].logsumexp(-1, keepdim=True)
    penalty = (arity - 1) * base
    if partition_only:
        return scores - penalty
    return arity * scores - penalty


def get_hidden(model, ids, bos, device):
    seq = torch.tensor([[bos, *ids[:-1]]], device=device)
    return model.model(seq, use_cache=False).last_hidden_state[0]


def score_head(hidden, weight, targets, arity=None):
    out = {"raw": []}
    if arity is not None:
        out.update(product=[], length_only=[])
    for h, y in zip(hidden.split(128), targets.split(128), strict=True):
        logits = F.linear(h, weight)
        out["raw"].append(F.cross_entropy(logits.float(), y, reduction="none"))
        if arity is not None:
            out["product"].append(F.cross_entropy(product_logits(logits, arity), y, reduction="none"))
            out["length_only"].append(F.cross_entropy(product_logits(logits, arity, partition_only=True), y, reduction="none"))
    return {k: torch.cat(v).double().cpu().numpy() for k,v in out.items()}


def trial_boundary(model, q, device):
    results = []
    for sample in q["boundary_samples"]:
        vals = {}
        for role in ("qwen_segmentation", "smol_segmentation"):
            ids = [0, *sample[role]]
            x = torch.tensor([ids], device=device)
            logits = model(x, logits_to_keep=1, use_cache=False).logits[0, 0].float()
            vals[role] = {"target_nll": float(-logits.log_softmax(-1)[sample["next"]]),
                          "argmax": int(logits.argmax())}
        results.append({"offset": sample["offset"], "target": sample["next"], "nll": vals})
    return results


def fit_assessment(models, docs, arity, receipts, device):
    scores, boundaries = {}, {}
    count = {"main_body_forwards": 0, "main_hidden_input_tokens": 0, "boundary_body_forwards": 0, "boundary_hidden_input_tokens": 0}
    raw_arity = arity.cpu().numpy()
    for domain, rows in docs.items():
        scores[domain], boundaries[domain] = [], []
        for row in rows:
            record = {"id": row["id"], "bytes": row["bytes"], "results": {}}
            for role in ("teacher", "visible"):
                ids = row[role]
                net = models[role]
                h = get_hidden(net, ids, receipts[role]["boundary_id"], device)
                y = torch.tensor(ids, device=device)
                logs = score_head(h, net.lm_head.weight, y)["raw"]
                record["results"][role] = {"nll": float(logs.sum()), "tokens": len(ids)}
                count["main_body_forwards"] += 1
                count["main_hidden_input_tokens"] += len(ids)
            ys = torch.tensor(row["smol"], device=device)
            exact = raw_arity[row["smol"]] == 1
            for inward in ("mean", "last"):
                h = get_hidden(models[inward], row["smol"], receipts[inward]["boundary_id"], device)
                count["main_body_forwards"] += 1
                count["main_hidden_input_tokens"] += len(row["smol"])
                for outward in ("mean", "last"):
                    tag = f"{inward}_{outward}"
                    lengths = arity if tag == "mean_mean" else None
                    logs = score_head(h, models[outward].lm_head.weight, ys, lengths)
                    for name, vec in logs.items():
                        record["results"][tag if name == "raw" else name] = {"nll": float(vec.sum()),
                            "tokens": len(row["smol"]), "exact_token_count": int(exact.sum()),
                            "exact_token_nll": float(vec[exact].sum()), "composed_token_nll": float(vec[~exact].sum())}
            if not all(np.isfinite(h["nll"]) for h in record["results"].values()):
                raise ValueError("Nonfinite cross-tokenizer raw byte score")
            scores[domain].append(record)
            if row["boundary_samples"]:
                witness = trial_boundary(models["mean"], row, device)
                boundaries[domain].append({"id": row["id"], "samples": witness})
                count["boundary_body_forwards"] += 2 * len(witness)
                for item in row["boundary_samples"]:
                    count["boundary_hidden_input_tokens"] += len(item["qwen_segmentation"]) + len(item["smol_segmentation"]) + 2
            if len(scores[domain]) % 8 == 0:
                print("scored new cohort", domain, len(scores[domain]), "/", len(rows), flush=True)
    return scores, boundaries, count


def summarize(scores, boundaries, count):
    rng = np.random.default_rng(SEED)
    def estimate(a, n, factor, ix):
        return {"point": float(a.sum()/(n.sum()*factor)),
                "ci95": np.quantile(a[ix].sum(1)/(n[ix].sum(1)*factor), [.025,.975]).tolist()}
    out, isolated = {}, {}
    for domain, rows in scores.items():
        sizes = np.array([r["bytes"] for r in rows])
        x = {role: np.array([r["results"][role]["nll"] for r in rows]) for role in ARMS}
        ix = rng.integers(0, len(rows), size=(10000, len(rows)))
        mean = x["mean_mean"]
        out[domain] = {"n": len(rows), "bytes": int(sizes.sum()),
            "bpb": {role: float(x[role].sum()/(log(2)*sizes.sum())) for role in ARMS},
            "with_mean_input_change_to_last_output": estimate(x["mean_last"]-mean, sizes, log(2), ix),
            "with_mean_output_change_to_last_input": estimate(x["last_mean"]-mean, sizes, log(2), ix),
            "input_output_interaction": estimate(x["last_last"]-x["mean_last"]-x["last_mean"]+mean, sizes, log(2), ix),
            "product_minus_mean": estimate(x["product"]-mean, sizes, log(2), ix),
            "length_only_minus_mean": estimate(x["length_only"]-mean, sizes, log(2), ix),
            "product_minus_visible": estimate(x["product"]-x["visible"], sizes, log(2), ix),
            "exact_vs_composed_nll_by_role": {role: {
                "exact_tokens": sum(r["results"][role]["exact_token_count"] for r in rows),
                "composed_tokens": sum(r["results"][role]["tokens"]-r["results"][role]["exact_token_count"] for r in rows),
                "exact_nll": sum(r["results"][role]["exact_token_nll"] for r in rows),
                "composed_nll": sum(r["results"][role]["composed_token_nll"] for r in rows)}
                for role in ("mean_mean", "product", "length_only")}}
        w = boundaries[domain]
        if w:
            d = np.array([sum(s["nll"]["smol_segmentation"]["target_nll"]-s["nll"]["qwen_segmentation"]["target_nll"]
                              for s in row["samples"]) for row in w])
            n = np.array([len(row["samples"]) for row in w])
            j = rng.integers(0, len(w), size=(10000, len(w)))
            isolated[domain] = {"docs": len(w), "windows": int(n.sum()), "smol_minus_qwen_nats_per_fixed_target": estimate(d,n,1,j)}
        else:
            isolated[domain] = {"docs": 0, "windows": 0}
    seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "raw_sha256": sha(ROOT / "per_document.json"),
         "boundary_sha256": sha(ROOT / "boundary_scores.json"), "metrics": out, "pure_boundary": isolated,
         "construction_real_text_tokens": 0, "forward_counts": count, "backward_calls": 0,
         "product_passed": all(v["product_minus_mean"]["ci95"][1] < 0 for v in out.values())})


@torch.inference_mode()
def run(gpu):
    p = freeze()
    qt = Tokenizer.from_file(str(prev.SOURCE / "tokenizer.json"))
    docs, arity = inputs(p, qt)
    device = f"cuda:{gpu}"
    aliases = {"teacher":"qwen_teacher", "visible":"qwen_visible", "mean":"smol_mean", "last":"smol_last"}
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        models, receipts = {}, {}
        for runtime, artifact in aliases.items():
            receipt = p["artifacts"][artifact]
            directory = Path(receipt["path"])
            verify(directory/"model.safetensors", receipt["model_sha256"])
            model = load_checkpoint(directory, device)
            a,b = model.get_input_embeddings().weight, model.get_output_embeddings().weight
            if a is not b or a.dtype != torch.bfloat16 or sum(q.numel() for q in model.parameters()) != receipt["parameters"]:
                raise ValueError("Physical source and target remain native tied BF16 checkpoints")
            models[runtime], receipts[runtime] = model, receipt
        results, boundaries, counting = fit_assessment(models, docs, torch.tensor(arity, device=device), receipts, device)
        seal(ROOT/"per_document.json", {"protocol_sha256": sha(LOCK), "docs": results})
        seal(ROOT/"boundary_scores.json", {"protocol_sha256": sha(LOCK), "cases": boundaries})
        summarize(results, boundaries, counting)
        print("readout audit complete", sha(ROOT/"summary.json"), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("freeze","run"))
    args.add_argument("--gpu", type=int, default=5)
    cfg = args.parse_args()
    torch.set_num_threads(4)
    freeze() if cfg.stage == "freeze" else run(cfg.gpu)

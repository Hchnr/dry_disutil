"""Map tied Qwen embeddings into the SmolLM2 BPE vocabulary without calibration."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log
from pathlib import Path
import shutil
from time import monotonic
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from drydistill.bpe_visibility import VisibleBPE
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json
from scripts.prepare_olmo_bpe_visibility import map_controls

SOURCE = Path("data/models/qwen")
TARGET = Path("data/models/smollm2-360m")
ROOT = Path("reports/query_compact/qwen05_smollm2_tokenizer_mapping")
WORK = Path("/tmp/dry_disutil_20261218/qwen05_smollm2_tokenizer_mapping")
LOCK = ROOT / "protocol.json"
EMBED = "model.embed_tokens.weight"
SIZE, BYTE_CAP, LIMIT = 49152, 1536, 16
ROLES = ("qwen_teacher", "smol_mean", "smol_last", "qwen_visible")
CORPORA = {"pg19": Path("data/pg19/wiki_pg19_test.jsonl"),
           "c4": Path("data/query_frontier_confirmation/wiki_c4_confirmation.jsonl"),
           "zh": Path("data/opus100_context_rebalanced_fresh/zh.jsonl")}
TOKEN_FILES = ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "special_tokens_map.json")
SEED = 20261219


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seal(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Immutable artifact differs: {path}")
    if not path.exists():
        write_json(path, value)


def byte_alphabet():
    units = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [i for i in range(256) if i not in units]
    return {chr(c): i for c, i in zip(units + list(range(256, 256 + len(extra))), units + extra, strict=True)}


BYTE = byte_alphabet()
BYTE_TO_SURFACE = {value: char for char, value in BYTE.items()}


def payload(surface):
    return bytes(BYTE[c] for c in surface)


def assert_contiguous(vocab, num):
    if set(vocab.values()) != set(range(num)) or len(vocab) != num:
        raise ValueError("Tokenizer IDs must densely cover the intended vocabulary")


def vocabularies():
    q, s = [read(p / "tokenizer.json") for p in (SOURCE, TARGET)]
    q_base, s_base = (g["model"]["vocab"] for g in (q, s))
    q_add, s_add = ({x["content"]: x for x in g["added_tokens"]} for g in (q, s))
    assert_contiguous(q_base, 151643)
    assert_contiguous(s_base, SIZE)
    q_ids = q_base | {k: v["id"] for k, v in q_add.items()}
    assert_contiguous(q_ids, 151665)
    if any(s_base[k] != v["id"] for k, v in s_add.items()):
        raise ValueError("SmolLM2 added IDs are outside their original vocabulary coordinates")
    if (q["normalizer"] != {"type": "NFC"} or s["normalizer"] is not None
            or q["post_processor"]["type"] != "ByteLevel" or s["post_processor"] is not None):
        raise ValueError("Tokenizer normalization/offset pipeline changed")
    if any(g["model"]["type"] != "BPE" or g["model"].get("unk_token") is not None
           or g["model"].get("continuing_subword_prefix") or g["model"].get("end_of_word_suffix")
           or g["decoder"]["type"] != "ByteLevel" for g in (q, s)):
        raise ValueError("Unsupported ByteLevel BPE pipeline")
    return q, s, q_base, s_base, q_add, s_add


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    _, _, _, _, q_add, s_add = vocabularies()
    control_strings = set(q_add) | set(s_add)
    documents, exclusions = {}, {}
    for corpus, path in CORPORA.items():
        all_rows = [json.loads(line) for line in path.read_text().splitlines()]
        documents[corpus], counts = [], Counter()
        for row in sorted(all_rows, key=lambda x: sha256(f"qwen-smol-v1/{corpus}/{x['id']}".encode()).digest()):
            text = row["text"].encode("utf-8")[:BYTE_CAP].decode("utf-8", errors="ignore")
            if len(text.encode("utf-8")) < 128:
                counts["too_short"] += 1
                continue
            if unicodedata.normalize("NFC", text) != text:
                counts["nfc_changed"] += 1
                continue
            if any(x in text for x in control_strings):
                counts["literal_added_token"] += 1
                continue
            if len(documents[corpus]) < LIMIT:
                documents[corpus].append({"id": row["id"], "text": text, "utf8_bytes": len(text.encode("utf-8"))})
        if len(documents[corpus]) != LIMIT or len({x["id"] for x in documents[corpus]}) != LIMIT:
            raise ValueError("Missing unique preregistered corpus records")
        exclusions[corpus] = dict(counts)
    refs = {m.name: {"repo": read(m / "source.json")["repo"], "revision": read(m / "source.json")["revision"]}
            for m in (SOURCE, TARGET)}
    file = next(x for x in read(SOURCE / "source.json")["entries"] if x["path"] == "model.safetensors")
    verify(SOURCE / "model.safetensors", file["lfs"]["oid"])
    paths = (Path(__file__), Path("scripts/compression_nll.py"), Path("src/drydistill/bpe_visibility.py"),
             Path("scripts/prepare_olmo_bpe_visibility.py"), *CORPORA.values(),
             *(d / k for d in (SOURCE, TARGET) for k in ("source.json", "config.json", "generation_config.json", *TOKEN_FILES)
               if (d / k).exists()))
    p = {"sources": {str(x): sha(x) for x in paths}, "published": refs, "teacher_sha256": file["lfs"]["oid"],
         "docs": documents, "full_inventory_exclusions": exclusions, "max_bytes": BYTE_CAP, "count_per_corpus": LIMIT,
         "roles": ROLES, "seed": SEED, "student_rows": SIZE, "construction_texts": 0,
         "mapping": "Match nonspecial lexical rows by exact byte values, and exactly shared added tokens by literal "
                    "surface plus the same special flag. For unmatched lexical target rows, decompose the original byte "
                    "sequence using the source Rust BPE model alone, without pretokenizer, normalization or UTF-8 decoding. "
                    "For unmatched controls use the UTF-8 bytes of their literal spelling, with no presumed source alias. "
                    "Map unmatched via arithmetic mean in FP32 rounded once to BF16 or via exact last source subtoken row. "
                    "The equal-row graph control keeps all exact shared source lexical IDs, all 22 source added IDs, and "
                    "fills by source ID order. Original Qwen graph encoding followed by shortest valid graph expansion.",
         "scoring": "Native Qwen2 BF16 SDPA logits, FP32 cross entropy. Prepend one corresponding physical endoftext "
                    "boundary token as unscored context, then score all bytes on the identical NFC-stable raw text. "
                    "UTF-8 safely clipped before tokenization. No per-model token truncation. No text used for mapping."}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("frozen tokenizer transfer", sha(LOCK), {k: len(v) for k, v in documents.items()}, exclusions, flush=True)
    return read(LOCK)


def mappings(p):
    q, s, qv, sv, qa, sa = vocabularies()
    native = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    q_by_bytes = {payload(surface): row for surface, row in qv.items()}
    if len(q_by_bytes) != len(qv):
        raise ValueError("Qwen byte decoding must be unique")
    matches, decompositions, controls = {}, {}, {}
    for surface, target_id in sv.items():
        control = sa.get(surface)
        if control is not None and surface in qa and qa[surface]["special"] == control["special"]:
            matches[target_id] = qa[surface]["id"]
            controls[surface] = {"target_id": target_id, "source_id": matches[target_id], "mode": "same_added_semantics"}
            continue
        raw = surface.encode("utf-8") if control is not None else payload(surface)
        if control is None and raw in q_by_bytes:
            matches[target_id] = q_by_bytes[raw]
            continue
        encoded = "".join(BYTE_TO_SURFACE[b] for b in raw)
        pieces = native.model.tokenize(encoded)
        if not pieces or "".join(t.value for t in pieces) != encoded or any(t.id >= len(qv) for t in pieces):
            raise ValueError(f"Source Rust BPE cannot reproduce every byte in target ID {target_id}")
        ids = [t.id for t in pieces]
        decompositions[target_id] = ids
        if control is not None:
            controls[surface] = {"target_id": target_id, "source_ids": ids, "mode": "literal_spelling_only"}
    exact_lexical = set(matches.values()) - {a["id"] for a in qa.values()}
    keep = set(exact_lexical) | {x["id"] for x in qa.values()}
    if len(keep) > SIZE:
        raise ValueError("Exact common lexical and added rows exceed the visible arm budget")
    for candidate in range(len(qv)):
        if len(keep) == SIZE:
            break
        keep.add(candidate)
    if len(keep) != SIZE or any(q_by_bytes[bytes([b])] not in keep for b in range(256)):
        raise ValueError("Equal-row visible arm budget or base-byte vocabulary changed after its fixed fill")
    assert_contiguous(sv, SIZE)
    if set(matches) & set(decompositions) or len(matches) + len(decompositions) != SIZE:
        raise ValueError("Target vocabulary has missing or duplicate row construction")
    lengths = Counter(len(x) for x in decompositions.values())
    by_index = {i: surface for surface, i in sv.items()}
    invalid_lex = 0
    for i in decompositions:
        surf = by_index[i]
        if surf in sa:
            continue
        try:
            payload(surf).decode("utf-8")
        except UnicodeDecodeError:
            invalid_lex += 1
    seal(ROOT / "mapping_summary.json", {"plan_sha256": sha(LOCK), "qwen_physical_rows": 151936,
         "qwen_reachable_rows": native.get_vocab_size(), "smol_normalizer": s["normalizer"], "qwen_normalizer": q["normalizer"],
         "shared_lexical_rows": len(exact_lexical), "shared_added_rows": sum(x["mode"] == "same_added_semantics" for x in controls.values()),
         "decomposed_rows": len(decompositions), "unmatched_lexical_invalid_standalone_utf8": invalid_lex,
         "decomposition_lengths": {str(k): v for k, v in sorted(lengths.items())}, "controls": controls,
         "visible_shared_qwen_lexical_rows": len(exact_lexical), "visible_qwen_added_rows": len(qa),
         "visible_fill_qwen_lexical_rows": SIZE - len(exact_lexical) - len(qa)})
    if native.get_vocab_size() != 151665:
        raise ValueError("Source Rust reachable vocabulary changed")
    return matches, decompositions, sorted(keep)


def make_rows(source, exact, decomposed, mode):
    mapping = [None] * SIZE
    for i, j in exact.items():
        mapping[i] = [j]
    for i, ids in decomposed.items():
        mapping[i] = ids if mode == "smol_mean" else ids[-1:]
    order = [i for ids in mapping for i in ids]
    if any(x is None for x in mapping):
        raise ValueError("No missing rows")
    lengths = torch.tensor([len(ids) for ids in mapping])
    if mode == "smol_last":
        rows = source[torch.tensor(order)]
    else:
        rows = torch.segment_reduce(source[torch.tensor(order)].float(), "mean", lengths=lengths).bfloat16()
    exact_dst = torch.tensor(sorted(exact))
    exact_source = torch.tensor([exact[int(i)] for i in exact_dst])
    rows[exact_dst] = source[exact_source]
    if not torch.equal(rows[exact_dst].view(torch.int16), source[exact_source].view(torch.int16)):
        raise ValueError("An exact common row was changed")
    return rows


def export(p, exact, decomposed, keep):
    source = load_file(SOURCE / "model.safetensors")
    emb = source[EMBED]
    if tuple(emb.shape) != (151936, 896) or emb.dtype != torch.bfloat16 or "lm_head.weight" in source:
        raise ValueError("Expected native tied Qwen physical storage on disk")
    params = sum(w.numel() for w in source.values()) - (emb.shape[0] - SIZE) * emb.shape[1]
    results = {}
    for role in ROLES[1:]:
        out = WORK / role
        config, gen = (read(SOURCE / k) for k in ("config.json", "generation_config.json"))
        if role == "qwen_visible":
            control = {old: new for new, old in enumerate(keep)}
            rows = emb[torch.tensor(keep)]
        else:
            control = {old: new for new, old in exact.items() if old == 151643}
            rows = make_rows(emb, exact, decomposed, role)
        if sorted(control.values()).count(control[151643]) != 1:
            raise ValueError("Document boundary does not map to exactly one target ID")
        cfg = map_controls(config, control.__getitem__) | {"vocab_size": SIZE}
        generation = map_controls(gen, control.__getitem__)
        out.mkdir(parents=True, exist_ok=True)
        seal(out / "config.json", cfg)
        seal(out / "generation_config.json", generation)
        if role == "qwen_visible":
            shutil.copyfile(SOURCE / "tokenizer.json", out / "merge_graph.json")
            seal(out / "visibility.json", {"student_to_graph_ids": keep})
        else:
            for name in TOKEN_FILES:
                shutil.copyfile(TARGET / name, out / name)
        path = out / "model.safetensors"
        if not path.exists():
            save_file(source | {EMBED: rows}, path, metadata={"format": "pt"})
        check = load_file(path)
        if (check.keys() != source.keys() or sum(w.numel() for w in check.values()) != params
                or not torch.equal(check[EMBED].view(torch.int16), rows.view(torch.int16))
                or any(not torch.equal(check[k].view(torch.int16), source[k].view(torch.int16)) for k in check if k != EMBED)):
            raise ValueError("On-disk tied table or untouched body tensors differ")
        del check
        results[role] = {"path": str(out), "model_sha256": sha(path), "parameters": params, "vocab_rows": SIZE,
                         "bitwise_body_weights": len(source) - 1, "boundary_id": control[151643],
                         "tokenizer_file_sha256": sha(out / ("merge_graph.json" if role == "qwen_visible" else "tokenizer.json"))}
        print("written", role, params, results[role]["model_sha256"][:12], flush=True)
    results["qwen_teacher"] = {"path": str(SOURCE), "model_sha256": p["teacher_sha256"],
                               "parameters": sum(w.numel() for w in source.values()),
                               "vocab_rows": emb.shape[0], "boundary_id": 151643,
                               "tokenizer_file_sha256": sha(SOURCE / "tokenizer.json")}
    seal(ROOT / "artifacts.json", {"plan_sha256": sha(LOCK), "models": results})
    return results


def segment(text, encoder, decode_bytes):
    ids = encoder(text)
    chunks = [decode_bytes[i] for i in ids]
    raw = text.encode("utf-8")
    if not ids or b"".join(chunks) != raw:
        raise ValueError("Raw-content byte sequence is not reconcilable across encoder segments")
    return ids, np.cumsum([len(x) for x in chunks]).tolist()


def prepare(p, keep):
    q, s, qv, sv, qa, sa = vocabularies()
    qt = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    sm = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    wrapped = q.copy()
    wrapped["model"] = q["model"] | {"vocab": qv | {k: x["id"] for k, x in qa.items()}}
    wrapped["post_processor"] = None
    graph = VisibleBPE(wrapped, keep)
    qbytes = {i: payload(surface) for surface, i in qv.items()}
    sbytes = {i: payload(surface) for surface, i in sv.items() if surface not in sa}
    vbytes = {j: qbytes[i] for j, i in enumerate(keep) if i in qbytes}
    out, diagnostics = {}, {}
    for domain, rows in p["docs"].items():
        out[domain], diagnostics[domain] = [], []
        for row in rows:
            x = row["text"]
            qi, qb = segment(x, lambda text: qt.encode(text, add_special_tokens=False).ids, qbytes)
            si, sb = segment(x, lambda text: sm.encode(text, add_special_tokens=False).ids, sbytes)
            vi, vb = segment(x, lambda text: graph.encode(text, add_special_tokens=False).ids, vbytes)
            if graph.graph_ids(x) != qi:
                raise ValueError("Visible wrapper changed the native original final graph encodings")
            if max(len(qi), len(si), len(vi)) > BYTE_CAP:
                raise ValueError("ByteLevel emitted more tokens than input bytes")
            b, c = set(qb[:-1]), set(sb[:-1])
            diagnostics[domain].append({"id": row["id"], "qwen_tokens": len(qi), "smol_tokens": len(si),
                "visible_tokens": len(vi), "shared_internal_boundaries": len(b & c), "union_internal_boundaries": len(b | c),
                "all_internal_boundaries_identical": qb == sb})
            out[domain].append({"id": row["id"], "bytes": row["utf8_bytes"], "qwen_teacher": qi,
                                "smol_mean": si, "smol_last": si, "qwen_visible": vi})
    probe = "cafe\u0301"
    seal(ROOT / "segmentation.json", {"plan_sha256": sha(LOCK), "docs": diagnostics,
         "nfc_probe": {"raw_bytes_hex": probe.encode().hex(),
                       "qwen_decoded_bytes_hex": qt.decode(qt.encode(probe).ids).encode().hex(),
                       "smol_decoded_bytes_hex": sm.decode(sm.encode(probe).ids).encode().hex()}})
    return out


@torch.inference_mode()
def evaluate(net, items, boundary, role, device):
    rows = {}
    input_weight, output_weight = net.get_input_embeddings().weight, net.get_output_embeddings().weight
    if input_weight is not output_weight or input_weight.data_ptr() != output_weight.data_ptr():
        raise ValueError("Runtime Qwen input/output weights are not one tied parameter")
    for domain, cases in items.items():
        results = []
        for row in cases:
            ids = row[role]
            shifted = torch.tensor([[boundary] + ids[:-1]], device=device)
            targets = torch.tensor(ids, device=device)
            hidden = net.model(shifted, use_cache=False).last_hidden_state[0]
            losses = [F.cross_entropy(net.lm_head(x).float(), y, reduction="none") for x, y in
                      zip(hidden.split(128), targets.split(128), strict=True)]
            nll = float(torch.cat(losses).sum(dtype=torch.float64))
            if not np.isfinite(nll):
                raise ValueError("Nonfinite native token losses")
            results.append({"id": row["id"], "bytes": row["bytes"], "tokens": len(ids), "nll": nll})
        rows[domain] = results
    return rows


def score(rows):
    rng = np.random.default_rng(SEED)
    metrics = {}
    for domain in CORPORA:
        ids = [r["id"] for r in rows["qwen_teacher"][domain]]
        byte = np.array([r["bytes"] for r in rows["qwen_teacher"][domain]], dtype=np.int64)
        subs = rng.integers(0, len(ids), (10000, len(ids)))
        metrics[domain] = {}
        ref = np.array([r["nll"] for r in rows["qwen_teacher"][domain]])
        visible = np.array([r["nll"] for r in rows["qwen_visible"][domain]])
        for role in ROLES:
            selected = rows[role][domain]
            if [r["id"] for r in selected] != ids or [r["bytes"] for r in selected] != byte.tolist():
                raise ValueError("Raw-byte pairing broken")
            nll = np.array([q["nll"] for q in selected])
            tokens = sum(r["tokens"] for r in selected)
            ci = lambda other: np.quantile((nll-other)[subs].sum(1) / (log(2)*byte[subs].sum(1)), [.025,.975]).tolist()
            metrics[domain][role] = {"docs": len(ids), "utf8_bytes": int(byte.sum()), "tokens": tokens,
                 "bpb": float(nll.sum() / (log(2)*byte.sum())), "delta_bpb_vs_teacher": float((nll-ref).sum()/(log(2)*byte.sum())),
                 "delta95_vs_teacher": ci(ref), "delta_bpb_vs_visible": float((nll-visible).sum()/(log(2)*byte.sum())),
                 "delta95_vs_visible": ci(visible)}
    seal(ROOT/"summary.json", {"protocol_sha256": sha(LOCK), "mapping_sha256": sha(ROOT/"mapping_summary.json"),
                              "segmentation_sha256": sha(ROOT/"segmentation.json"), "artifacts_sha256": sha(ROOT/"artifacts.json"),
                              "raw_sha256": {r: sha(ROOT/f"{r}_scores.json") for r in ROLES}, "metrics": metrics})
    print("completed raw byte results", sha(ROOT/"summary.json"), flush=True)


def run(index):
    p = freeze()
    start = monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    exact, decomposed, keep = mappings(p)
    artifacts = export(p, exact, decomposed, keep)
    inputs = prepare(p, keep)
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = f"cuda:{index}"
        torch.cuda.set_device(index)
        rows = {}
        for role, receipt in ((name, artifacts[name]) for name in ROLES):
            model_dir = Path(receipt["path"])
            verify(model_dir / "model.safetensors", receipt["model_sha256"])
            net = load_checkpoint(model_dir, device)
            if sum(w.numel() for w in net.parameters()) != receipt["parameters"] or net.config.vocab_size != receipt["vocab_rows"]:
                raise ValueError("Native Qwen physical reload has different tensor shape")
            if role.startswith("smol"):
                token = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                x = p["docs"]["pg19"][0]["text"]
                if token(x, add_special_tokens=False).input_ids != inputs["pg19"][0][role]:
                    raise ValueError("Standard HF tokenizer reload differs from raw Smol Rust IDs")
            rows[role] = evaluate(net, inputs, receipt["boundary_id"], role, device)
            seal(ROOT / f"{role}_scores.json", {"plan_sha256": sha(LOCK), "model": receipt, "rows": rows[role]})
            del net
            torch.cuda.empty_cache()
            print("scored", role, sum(len(x) for x in rows[role].values()), flush=True)
    score(rows)
    print("wall seconds", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(4)
    freeze() if args.stage == "freeze" else run(args.gpu)

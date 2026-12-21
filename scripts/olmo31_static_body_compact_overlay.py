"""Put the frozen static body's exact BF16 readout on the qualified compact body."""

import argparse
import fcntl
import json
import subprocess
from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import audit_olmo31_static_body_public as public
from scripts import eval_olmo31_static_body_holdout as author
from scripts import export_olmo31_sparse_body_transport as sparse
from scripts import olmo31_math_forward_length_aligned_qk as compact
from scripts.export_olmo31_entry_readout_physical import CHUNK, INDEX, header
from scripts.ifeval_run import sha, verify, write_json

READ = compact.READ
REPORT = compact.REPORT / "static_body_overlay"
WORK = compact.WORK / REPORT.name
DEST, LOCK = WORK / "math_forward_static_body_compact", REPORT / "protocol.json"
PUBLIC_LOCK, PUB_REF = public.LOCK, public.REPORT
KEY, MODEL = sparse.KEY, "model.safetensors"
FORMATS = ("artifact", "standalone", "empty", "neutral_control")
OUTCOMES = ("correct", "strict", "requested_opening")


def freeze():
    if LOCK.exists():
        saved = READ(LOCK)
        for f, h in saved["pins"].items():
            location = Path(f)
            if location.resolve() == Path(__file__).resolve() and sha(location) != h:
                location = REPORT / "frozen_build_source.py.txt"
            verify(location, h)
        return saved
    math, public_plan, _archive = public.freeze()
    base, author_lock = author.freeze()
    try:
        winner = READ(sparse.RECEIPT)["models"]["forward"]
    except KeyError as e:
        raise ValueError("The exact frozen positive body is missing") from e
    fit = READ(sparse.fit.RESULT)
    verify(sparse.fit.RESULT, winner["construction_sha256"])
    verify(sparse.fit.LOCK, winner["protocol_sha256"])
    verify(fit["tensor_bundle"], winner["tensor_bundle_sha256"])
    code = READ(PUB_REF / "code.json")
    verify(PUBLIC_LOCK, code["protocol_sha256"])
    verify(code["raw"], code["sha256"])
    if code["model"] != winner["shards"]:
        raise ValueError("Static source dense code receipt uses other weights")
    previous = READ(compact.REPORT / "package_inventory.json")
    admitted = READ(compact.REPORT / "public_quality.json")
    if not admitted["qualified_public"] or admitted["model_sha256"] != previous["model_sha256"]:
        raise ValueError("The original compact body must have passed its independent public gate")
    indices = fit["geometry"]["rows"]
    if (len(indices) != 25 or indices != winner["changed_rows"] or indices != winner["registered_rows"] or
            sorted(set(indices)) != indices or winner["changed_keys"] != [KEY]):
        raise ValueError("Expected the same preregistered 25 changed output rows")
    left = Path(previous["checkpoint"])
    tok_hash = previous["files"]["tokenizer.json"]["sha256"]
    if tok_hash != winner["sidecars"]["tokenizer.json"] or sha(left / "tokenizer.json") != tok_hash:
        raise ValueError("The common tokenizer coordinate contract changed")
    files = [Path(__file__), sparse.RECEIPT, sparse.fit.RESULT, sparse.fit.LOCK, PUBLIC_LOCK,
             PUB_REF / "code.json", author.LOCK, author.ROWS, compact.LOCK,
             compact.REPORT / "package_inventory.json", compact.REPORT / "public_quality.json",
             Path(public_plan["math_cases"]), Path(public_plan["code_cases"]),
             Path("scripts/export_olmo31_sparse_body_transport.py"),
             Path("src/drydistill/width_search.py"), Path("src/drydistill/olmo_fixed_shape_decode.py")]
    plan = {"pins": {str(f): sha(f) for f in files}, "row_ids": indices, "old_compact": previous,
            "dense_static": winner, "physical_parameter_delta_from_compact": 0, "tokenizer_sha256": tok_hash,
            "author_order": list(FORMATS), "author_original_primary": author_lock["primary"],
            "public_batch": math["batch"], "public_shapes": public_plan["math_shapes"] | {"code": public_plan["code_shape"]},
            "author_shapes": base["shape"], "public_gate_lower_pp": public_plan["public_domain_lower_pp"],
            "public_max_lost_code_openings": public_plan["maximum_lost_code_openings"],
            "bootstraps": 30000, "seed": 87201,
            "text_scope": "Repeat the frozen compact body's ordinary independent PG19/C4 windows with the dense "
                          "static and compact static models, with full raw receipts and no selection.",
            "scope": "Copy the 25 exact BF16 rows from registered standalone dense static output head. First prove "
                     "the original compact head equals the unchanged dense Math-forward head byte for byte. "
                     "Single-file compact native safetensors bytes outside the 25 intervals must be identical. "
                     "No optimization, new fitting, new architecture, or alternative row support. Score original "
                     "official Code and Math, and independently authored formats on the same native decoder."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def head_extent(path):
    base, entries = header(path)
    entry = entries[KEY]
    start, stop = entry["data_offsets"]
    shape = tuple(entry["shape"])
    if entry["dtype"] != "BF16" or stop - start != 2 * prod(shape) or shape != (100278, 4096):
        raise ValueError("Unexpected compact or parent BF16 output head")
    return base + start, base + stop, shape, entries


def verify_heads(a, off_a, b, off_b, n):
    h = sha256()
    with a.open("rb") as x, b.open("rb") as y:
        x.seek(off_a)
        y.seek(off_b)
        for at in range(0, n, CHUNK):
            length = min(CHUNK, n - at)
            q, r = x.read(length), y.read(length)
            if len(q) != length or q != r:
                raise ValueError("Old compact output head differs from dense sparse-candidate parent")
            h.update(q)
    return h.hexdigest()


def materialize(plan):
    previous = plan["old_compact"]
    root = Path(previous["checkpoint"])
    source = plan["dense_static"]
    dense, dense_head = (Path(source[k]) / source["rewritten_shard"] for k in ("path", "source_path"))
    verify(dense, source["shards"][dense.name])
    verify(dense_head, source["source_shards_and_sidecars"][dense_head.name])
    verify(Path(source["path"]) / INDEX, source["sidecars"][INDEX])
    packed = root / MODEL
    at, stop, shape, tensors = head_extent(packed)
    start_source, end_source, _, _ = head_extent(dense_head)
    if stop - at != end_source - start_source:
        raise ValueError("Original candidate parent's head size did not match")
    old_digest = verify_heads(packed, at, dense_head, start_source, stop - at)
    params = sum(prod(t["shape"]) for t in tensors.values())
    if params != previous["physical_parameters"] or any(t["dtype"] != "BF16" for t in tensors.values()):
        raise ValueError("The old compact safetensors inventory changed")
    windows = []
    with safe_open(dense, framework="pt", device="cpu") as reader:
        h = reader.get_slice(KEY)
        if tuple(h.get_shape()) != shape:
            raise ValueError("Unexpected static dense output head")
        for r in source["row_round_trip"]:
            i = r["row"]
            value = h[i].contiguous()
            bits = value.view(torch.int16).numpy().tobytes()
            if value.dtype != torch.bfloat16 or sha256(bits).hexdigest() != r["written_bf16_sha256"]:
                raise ValueError(f"Row {i} differs from the admitted physical positive candidate")
            windows.append((at + 2 * shape[1] * i, i, bits))
    if [w[1] for w in windows] != plan["row_ids"]:
        raise ValueError("Export will touch an undeclared output row")

    def audit(folder):
        hashed, same, changed = sparse._audit_shard(packed, folder / MODEL, windows, previous["model_sha256"])
        for e, witness in zip(changed, source["row_round_trip"], strict=True):
            if e != witness:
                raise ValueError(f"Dense vs compact physical row harness differs at {e['row']}")
        with safe_open(folder / MODEL, framework="pt", device="cpu") as w:
            s = w.get_slice(KEY)
            if tuple(s.get_shape()) != shape:
                raise ValueError("Native compact reader does not see the old head shape")
            for _, k, b in windows:
                if s[k].view(torch.int16).numpy().tobytes() != b:
                    raise ValueError(f"Physical native readback differs at output row {k}")
        return hashed, same, changed

    with (WORK / ".publish.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not DEST.exists():
            with TemporaryDirectory(prefix=".static-overlay-", dir=WORK) as temporary:
                transient = Path(temporary) / "checkpoint"
                transient.mkdir()
                for n in previous["files"]:
                    if n != "mapping.json":
                        subprocess.run(["cp", "--dereference", "--reflink=auto", str(root / n), str(transient / n)], check=True)
                with (transient / MODEL).open("r+b") as stream:
                    for start, i, payload in windows:
                        stream.seek(start)
                        if stream.write(payload) != len(payload):
                            raise OSError(f"Short frozen readout write at token {i}")
                hashed, same, changed = audit(transient)
                mapping = READ(root / "mapping.json") | {"checkpoint": ".", "model_sha256": hashed,
                    "original_compact_model_sha256": previous["model_sha256"], "static_body_overlay_rows": plan["row_ids"],
                    "static_body_overlay_protocol_sha256": sha(LOCK)}
                write_json(transient / "mapping.json", mapping)
                transient.rename(DEST)
        else:
            hashed, same, changed = audit(DEST)
    if {f.name for f in DEST.iterdir()} != set(previous["files"]):
        raise ValueError("Independent compact directory contents differ")
    file_report = {}
    for p in DEST.iterdir():
        if not p.is_file() or p.is_symlink() or p.stat().st_nlink != 1:
            raise ValueError("Portable artifact includes a linked file")
        h = hashed if p.name == MODEL else sha(p)
        if p.name not in (MODEL, "mapping.json") and h != previous["files"][p.name]["sha256"]:
            raise ValueError(f"The copied {p.name} changed")
        file_report[p.name] = {"sha256": h, "bytes": p.stat().st_size}
    receipt = {"protocol_sha256": sha(LOCK), "checkpoint": str(DEST), "physical_parameters": params,
               "changed_tensor": KEY, "exact_changed_rows": changed, "model_sha256": hashed,
               "same_bytes_outside_25_rows": same, "patched_weight_bytes": sum(len(v) for _, _, v in windows),
               "matched_full_pre_overlay_head_sha256": old_digest, "matched_full_pre_overlay_head_bytes": stop - at,
               "model_and_tokenizer_files": file_report, "standalone": True,
               "directory_bytes": sum(v["bytes"] for v in file_report.values()),
               "physical_parameters_removed": source["parameters"] - params}
    write_json(REPORT / "physical_audit.json", receipt)
    print("Compact static overlay", params, hashed, "verified unaffected bytes", same, flush=True)


def load_compact(plan, device):
    a = READ(REPORT / "physical_audit.json")
    verify(LOCK, a["protocol_sha256"])
    verify(DEST / MODEL, a["model_sha256"])
    verify(DEST / "tokenizer.json", plan["tokenizer_sha256"])
    net = load_variable(DEST, device)
    if sum(x.numel() for x in net.parameters()) != a["physical_parameters"]:
        raise ValueError("Native replay did not load the expected compact parameter count")
    return net, Tokenizer.from_file(str(DEST / "tokenizer.json")), a


def write_raw(plan, name, data, artifact, groups):
    raw = WORK / f"{name}.json"
    author.phase.SAVE(raw, data)
    write_json(REPORT / f"{name}.json", {"protocol_sha256": sha(LOCK), "model_sha256": artifact["model_sha256"],
               "raw": str(raw), "raw_sha256": sha(raw), "counts": groups})


@torch.inference_mode()
def official(plan, device, part):
    base, qk, archive = public.freeze()
    net, tok, artifact = load_compact(plan, device)
    data, counts = {}, {}
    for group, (items, shape, judge, ref, criterion) in public.cases(qk, archive, part).items():
        if any(tok.encode(r["prompt"], add_special_tokens=False).ids != r["input_ids"] for r in items):
            raise ValueError("The portable artifact changed a frozen public prompt")
        local = base | {"shape": {judge: shape}}
        batch = plan["public_batch"]
        data[group] = []
        for i in range(0, len(items), batch):
            scores = public.public_math.evaluation.native.packet(net, tok, items[i:i + batch], local, judge)
            data[group].extend(scores)
            print(part, group, i, len(scores), flush=True)
        if {r["id"] for r in data[group]} != set(ref):
            raise ValueError("Public compact and reference question identities differ")
        counts[group] = sum(r[criterion] for r in data[group])
    write_raw(plan, f"public_{part}", data, artifact, counts)


@torch.inference_mode()
def authored(plan, device):
    base, frozen = author.freeze()
    net, tok, artifact = load_compact(plan, device)
    rows = READ(author.ROWS)
    with decoder_layer_rope():
        decoder = author.study.native_decoder(net, base, "fresh")
        for view in plan["author_order"]:
            batch = base["batch"]
            cases = rows[view]
            if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in cases):
                raise ValueError("The portable artifact changed an author holdout prompt")
            result = [w for at in range(0, len(cases), batch)
                      for w in author.study.packet(decoder, tok, cases[at:at + batch], base, "fresh")]
            for q in result:
                text = tok.decode(q["tokens"], skip_special_tokens=False)
                q["strict_format"] = author.phase.strict.matching_format("fenced", text)
                q["joint"] = q["strict"] and q["strict_format"]
            if len(result) != frozen["width"]:
                raise ValueError("Incomplete author holdout")
            counts = {m: sum(r[m] for r in result) for m in (*OUTCOMES, "joint")}
            write_raw(plan, f"author_{view}", result, artifact, counts)
            print(view, counts, flush=True)


@torch.inference_mode()
def text_check(plan, device):
    import gzip

    old = compact.old
    source = plan["dense_static"]
    for f, h in source["shards"].items():
        verify(Path(source["path"]) / f, h)
    dense = compact.prior.compression_nll.load_checkpoint(Path(source["path"]), device)
    net, tok, artifact = load_compact(plan, device)
    old_text = compact.freeze()
    corpus = READ(compact.REPORT / "corpus.json")
    archive = compact.sided.prior.train.inherited.prior.TRAIN_C4
    verify(archive, corpus["official_c4_shard_sha256"])
    c4_rows = {int(r["id"].split("/")[-1]): r for r in old_text["check"] if r["domain"] == "c4_train"}
    checked = []
    with gzip.open(archive, "rt", encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            if i > max(c4_rows):
                break
            if i in c4_rows:
                q = c4_rows[i]
                record = json.loads(line)
                ids = tok.encode(record["text"][:32768], add_special_tokens=False).ids
                start = q["token_offset"]
                if ids[start:start + len(q["ids"])] != q["ids"]:
                    raise ValueError("C4 gzip replay and frozen token IDs differ")
                checked.append(q["id"])
    if len(checked) != len(c4_rows):
        raise ValueError("Missing frozen ordinary C4 from gzipped archive")
    with old.olmo_layer_rope(dense), old.olmo_layer_rope(net):
        ref, _ = old.baseline(dense, old_text["check"], False)
        docs = old.measure(net, old_text["check"], ref, {}, {}, {})
    summary = old.summaries({"compact_overlay": docs}, old_text["independent_bounds"])["compact_overlay"]
    write_json(REPORT / "ordinary_text.json", summary | {"protocol_sha256": sha(LOCK),
               "model_sha256": artifact["model_sha256"], "c4_gzip_archive_sha256": corpus["official_c4_shard_sha256"],
               "c4_gzip_replayed_documents": checked, "compared_against": source["shards"]})
    print("ordinary", summary["passed"], summary["domains"], flush=True)


def checked(receipt, path, key, expected):
    r = READ(path)
    verify(Path(receipt), r["protocol_sha256"])
    verify(Path(r["raw"]), r[key])
    if any(r[k] != v for k, v in expected.items()):
        raise ValueError(f"The scored physical identity differs at {path}")
    return READ(r["raw"])


def pair(plan, results, reference, judge, seeds):
    first = {q["id"]: q for q in results}
    second = {q["id"]: q for q in reference}
    if first.keys() != second.keys():
        raise ValueError("Paired model cases differ")
    ids = sorted(first)
    delta = np.array([int(first[i][judge]) - int(second[i][judge]) for i in ids])
    draws = np.random.default_rng(seeds).integers(len(ids), size=(plan["bootstraps"], len(ids)))
    interval = np.quantile(100 * delta[draws].mean(1), [0.025, 0.975]).tolist()
    return {"cases": len(ids), "reference": sum(second[i][judge] for i in ids),
            "overlay": sum(first[i][judge] for i in ids), "paired_pp": 100 * float(delta.mean()), "ci95_pp": interval,
            "gains": [i for i, d in zip(ids, delta, strict=True) if d > 0],
            "losses": [i for i, d in zip(ids, delta, strict=True) if d < 0],
            "same_tokens_and_stop": sum((first[i]["tokens"], first[i]["finish"]) ==
                                        (second[i]["tokens"], second[i]["finish"]) for i in ids)}, ids, delta


def report(plan):
    artifact = READ(REPORT / "physical_audit.json")
    outcome = {}
    pins = {}
    _base, qk, archive = public.freeze()
    for part in ("math", "code"):
        our, theirs = REPORT / f"public_{part}.json", PUB_REF / f"{part}.json"
        if not our.exists() or not theirs.exists():
            continue
        pins.update({str(p): sha(p) for p in (our, theirs)})
        a = checked(LOCK, our, "raw_sha256", {"model_sha256": artifact["model_sha256"]})
        b = checked(PUBLIC_LOCK, theirs, "sha256", {"model": plan["dense_static"]["shards"]})
        reference = public.cases(qk, archive, part)
        stats, delta = {}, []
        opening_losses = 0
        for g in a:
            dense, ids, values = pair(plan, a[g], b[g], "strict", plan["seed"])
            unedited, _, gains = pair(plan, a[g], list(reference[g][3].values()), "strict", plan["seed"])
            case_open_first = {q["id"] for q in a[g] if q["tokens"] and q["tokens"][0] == qk["corrected_row"]}
            case_open_before = {q["id"] for q in b[g] if q["tokens"] and q["tokens"][0] == qk["corrected_row"]}
            if part == "code":
                opening_losses += len(case_open_before - case_open_first)
            stats[g] = {"vs_dense_static": dense, "vs_dense_single_row": unedited,
                        "dense_opening_count": len(case_open_before), "overlay_opening_count": len(case_open_first)}
            if delta and ids != delta[0][0]:
                raise ValueError("The two wordings no longer share public question identities")
            delta.append((ids, values, gains))
        bootstrap = np.random.default_rng(plan["seed"]).integers(len(delta[0][0]),
                                      size=(plan["bootstraps"], len(delta[0][0])))
        aggregate = {}
        for j, name in ((1, "vs_dense_static"), (2, "vs_dense_single_row")):
            averages = np.stack([r[j] for r in delta]).mean(0) * 100
            aggregate[name] = {"strict_change_pp": float(averages.mean()),
                               "ci95_pp": np.quantile(averages[bootstrap].mean(1), [.025, .975]).tolist()}
        admit = aggregate["vs_dense_static"]["ci95_pp"][0] >= plan["public_gate_lower_pp"] and (
            part != "code" or opening_losses <= plan["public_max_lost_code_openings"])
        outcome[part] = {"grouped": stats, "aggregate": aggregate, "passes_dense_static_retention": admit,
                         "lost_opening_from_dense_static": opening_losses if part == "code" else None}
    family = {}
    for fmt in plan["author_order"]:
        new = REPORT / f"author_{fmt}.json"
        old = author.REPORT / f"forward_{fmt}.json"
        initial = author.REPORT / f"math_forward_{fmt}.json"
        if not all(p.exists() for p in (new, old, initial)):
            continue
        pins.update({str(p): sha(p) for p in (new, old, initial)})
        a = checked(LOCK, new, "raw_sha256", {"model_sha256": artifact["model_sha256"]})
        others = (("vs_dense_static", old, plan["dense_static"]["shards"]),
                  ("vs_dense_single_row", initial, plan["dense_static"]["source_shards_and_sidecars"]))
        family[fmt] = {}
        for label, p, identity in others:
            b = checked(author.LOCK, p, "sha256", {"shards": {k: h for k, h in identity.items() if k.endswith(".safetensors")}})
            for r in b:
                r["joint"] = r["strict"] and r["strict_format"]
            family[fmt][label] = {k: pair(plan, a, b, k, plan["seed"])[0] for k in (*OUTCOMES, "joint")}
    write_json(REPORT / "quality_pairing.json", {"protocol_sha256": sha(LOCK), "model_sha256": artifact["model_sha256"],
               "public": outcome, "author": family, "pins": pins})
    print({k: q["aggregate"] for k, q in outcome.items()}, {f: m["vs_dense_static"]["joint"] for f, m in family.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "build", "math", "code", "signature", "author", "ordinary", "report"))
    cli.add_argument("--device", type=int, choices=(6, 7), default=6)
    args = cli.parse_args()
    p = freeze()
    torch.set_num_threads(4)
    if args.stage == "build":
        materialize(p)
    elif args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage == "report":
        report(p)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        lease = author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.device}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "ordinary":
                text_check(p, device)
            elif args.stage == "author":
                authored(p, device)
            else:
                official(p, device, args.stage)

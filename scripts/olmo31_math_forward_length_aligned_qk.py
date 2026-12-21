"""Select sided Q/K cuts on exact scoring lengths with a new independent corpus."""

import argparse
from contextlib import nullcontext
import fcntl
import gc
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import torch
from tokenizers import Tokenizer

from scripts import olmo31_math_forward_sided_qk as sided
from scripts.ifeval_run import sha, verify, write_json


REPORT = sided.REPORT.with_name("length_aligned_sided_qk")
WORK = sided.WORK.with_name(REPORT.name)
ROLE = "math_forward_length_aligned_qk"
OUT, LOCK, CORPUS = WORK / ROLE, REPORT / "protocol.json", REPORT / "corpus.json"
READ, old, prior = sided.READ, sided.old, sided.prior
SALT = "math31-forward-score-lengths-sides-v3"
WIDTHS = (32, 64, 96, 128)
LENGTHS = {"guide": (129,) * 4, "fit": (33, 33, 65, 65, 97, 129),
           "check": (33, 33, 33, 33, 65, 65, 65, 65, 97, 97, 97, 97, 129, 129, 129, 129)}


def prepare(parent):
    if CORPUS.exists():
        return READ(CORPUS)
    prep = sided.prior.train
    sources = {f: READ(f) for f in (sided.LOCK, sided.CORPUS, sided.anchor.LOCK,
                                   sided.prior.REPORT / "qualification_corpus.json")}
    fields = ("id", "host", "author", "source_sha256")
    excluded = {k: {r[k] for x in sources.values() for s in ("calibration", "guide", "fit", "check")
                    for r in x.get(s, []) if r.get(k)} for k in fields}
    tokenizer = Tokenizer.from_file(str(Path(parent["source"]["path"]) / "tokenizer.json"))
    widths = [n for values in LENGTHS.values() for n in values]
    with patch.multiple(prep.pg, SALT=SALT, PG_FIT=0, PG_CHECK=36, PG_PREFIX=129):
        books, index, nbooks = prep.pg.pg_documents(tokenizer)
    novel = [r for r in books["check"] if all(r.get(k) not in excluded[k] for k in fields)]
    if len(novel) < len(widths):
        raise ValueError("New guide, FIT and check need more disjoint books")
    pg = [{**r, "ids": r["ids"][:n]} for r, n in zip(novel[:len(widths)], widths, strict=True)]
    c4 = []
    official = prep.inherited.prior
    verify(official.TRAIN_C4, official.TRAIN_C4_SHA256)
    with gzip.open(official.TRAIN_C4, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 65536 or len(c4) == len(widths):
                break
            key = f"official-c4-en-train-00000/{i}"
            h = hashlib.sha256(f"{SALT}/{key}".encode()).digest()
            if h[0] > 5 or key in excluded["id"]:
                continue
            v = json.loads(line)
            host = (urlsplit(v["url"]).hostname or "").lower().rstrip(".")
            stamp = hashlib.sha256(official.canonical(v["text"]).encode()).hexdigest()
            if not host or host in excluded["host"] or stamp in excluded["source_sha256"]:
                continue
            n = widths[len(c4)]
            ids = tokenizer.encode(v["text"][:32768], add_special_tokens=False).ids
            if len(ids) < n:
                continue
            offset = int.from_bytes(h[1:5], "big") % (len(ids) - n + 1)
            c4.append({"id": key, "domain": "c4_train", "host": host, "source_sha256": stamp,
                       "token_offset": offset, "ids": ids[offset:offset + n]})
            excluded["host"].add(host)
            excluded["source_sha256"].add(stamp)
    if len(c4) != len(widths):
        raise ValueError("New guide, FIT and check need more disjoint C4 hosts")
    a = 0
    data = {"existing_corpora_sha256": {str(k): sha(k) for k in sources}, "official_pg19_index_sha256": index,
            "official_pg19_index_books": nbooks, "official_c4_shard_sha256": official.TRAIN_C4_SHA256}
    for s, seq in LENGTHS.items():
        b = a + len(seq)
        data[s] = pg[a:b] + c4[a:b]
        a = b
    for col in fields:
        parts = [{r[col] for r in data[s] if r.get(col)} for s in LENGTHS]
        if any(x & y for i, x in enumerate(parts) for y in parts[i + 1:]):
            raise ValueError(f"New split overlaps on {col}")
    write_json(CORPUS, data)
    return data


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for key, digest in p["pins"].items():
            verify(Path(key), digest)
        return p
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    first = sided.freeze()
    failed = READ(sided.REPORT / "admission.json")
    if failed["independent_pass"] or (sided.REPORT / "public_quality.json").exists():
        raise ValueError("Expected an independent text miss with official data still unopened")
    second = prepare(first)
    paths = (Path(__file__), CORPUS, sided.LOCK, sided.REPORT / "admission.json")
    d = first | {"pins": first["pins"] | {str(p): sha(p) for p in paths},
                 **{s: second[s] for s in LENGTHS}, "score_gemm_widths": list(WIDTHS),
                 "design": "Preserve the original qualified anchor. Independent of revealed data, build new native "
                           "guide/FIT/independent sources, excluding old source hashes/authors/hosts/IDs. Evaluate "
                           "all original sided candidate supports and two RMS budgets on genuine B1 hidden states "
                           "at each exact teacher-forced scoring width 32,64,96,128. Each width has each guide document's "
                           "actual causal prefix and excludes the target. Also evaluate original B1 last-token and "
                           "B8 prefill/decode shapes. Same archived selector and per-arm gates. Check only one artifact."}
    write_json(LOCK, d)
    return d


def aligned_material(original, model, rows):
    serving = original(model, [{**r, "ids": r["ids"][:-1]} for r in rows])
    for n in WIDTHS[:-1]:
        cold = sided.anchor.activations(model, [{**r, "ids": r["ids"][:n]} for r in rows])
        for i, states in cold.items():
            serving[i].extend((v.to(model.device), None, f"b1_score_m{n}") for v in states)
    return serving


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "build", "math", "code", "report"))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    else:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        device = torch.device("cuda", args.device)
        if args.stage != "report":
            torch.cuda.set_device(device)
        lease = old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
        with (lease.open("a") if args.stage != "report" else nullcontext()) as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            material = sided.material
            with patch.multiple(sided, REPORT=REPORT, WORK=WORK, OUT=OUT, LOCK=LOCK, ROLE=ROLE,
                                material=lambda model, rows: aligned_material(material, model, rows)), patch.multiple(
                prior, REPORT=REPORT, WORK=WORK, OUT=OUT, LOCK=LOCK, ROLE=ROLE,
            ), patch.object(prior, "Tokenizer", Tokenizer, create=True):
                if args.stage == "build":
                    candidate, bank = sided.qualify(plan, device)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if bank:
                        proof = sided.export(plan, bank)
                        eligible = prior.independent(plan, candidate, proof, device)
                        write_json(REPORT / "admission.json", {"model_sha256": proof["model_sha256"],
                            "qualification_pass": True, "independent_pass": eligible,
                            "physical_parameters": proof["physical_parameters"], "selected_role": candidate["selected_role"]})
                    else:
                        write_json(REPORT / "admission.json", {"qualification_pass": False, "independent_pass": False})
                elif args.stage == "report":
                    prior.final(plan)
                else:
                    prior.suite(plan, args.stage, device)

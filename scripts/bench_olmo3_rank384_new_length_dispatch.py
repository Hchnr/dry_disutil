"""Qualify original split-K execution on two held B1 lengths per domain."""

import argparse
import hashlib
import json
from pathlib import Path

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_rank384_direct_fold_queue as earlier_run
import bench_olmo3_rank384_short_projection_queue as benchmark
import bench_olmo3_rank384_unique_prefill as reference
import bench_olmo_paired_parent_real_attention as matched
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save


SOURCE = Path("reports/query_compact/olmo3_rank384_paired_diagonal")
SHORT_SOURCE = SOURCE.with_name("olmo3_rank384_short_projection_queue")
LENGTHS = {"pg19": (611, 947, 429), "c4": (659, 991, 443)}


def archived_documents(blob):
    if isinstance(blob, dict):
        identity = next((blob[k] for k in ("id", "doc_id", "text_id") if isinstance(blob.get(k), str)), None)
        tokens = next((blob[k] for k in ("prompt", "ids", "token_ids", "input_ids")
                       if isinstance(blob.get(k), list) and all(type(t) is int for t in blob[k])), None)
        if identity is not None and tokens is not None:
            continuation = blob.get("continuation", [])
            if isinstance(continuation, list) and all(type(t) is int for t in continuation):
                tokens = tokens + continuation
            yield identity, tokens
        for value in blob.values():
            if isinstance(value, (dict, list)):
                yield from archived_documents(value)
    elif isinstance(blob, list):
        for value in blob:
            if isinstance(value, (dict, list)):
                yield from archived_documents(value)


def freeze(args):
    if (args.output / "protocol.json").exists():
        return benchmark.freeze(args)
    source = SOURCE / args.domain
    earlier_run.admitted(source)
    parent = reference.read(source / "protocol.json")
    ranked = SHORT_SOURCE / args.domain
    earlier_run.admitted(ranked)
    older = reference.read(ranked / "protocol.json")
    registered = {int(n) for n in parent["qualified_projection"]}
    medium, long, fallback = LENGTHS[args.domain]
    if ({medium, long, fallback} & registered or parent["quality"]["qualification"] != "pass"
            or parent["models"] != older["models"]):
        raise ValueError("Expected three lengths outside the original registry and the same admitted model")
    seen, prefixes, history = matched.known_runtime_inputs()
    used = list(older["queue"]) + list(older["calibration"].values())
    for case in parent["shapes"].values():
        used.extend([case["qualification"], *case["held"]])
    seen.update(r["id"] for r in used)
    windows = {win for r in used for win in bounded.windows(r["prompt"] + r.get("continuation", []))}
    archive_root = SOURCE.parent
    archives = {p for p in archive_root.glob("olmo3*/**/protocol.json")
                if args.output not in p.parents}
    archives.update(args.exclude_archive)
    archive_pins = {}
    for path in sorted(archives):
        documents = set((identity, tuple(tokens)) for identity, tokens in archived_documents(reference.read(path))
                        if identity.startswith(args.domain))
        if documents:
            archive_pins[str(path)] = sha256(path)
            seen.update(identity for identity, _ in documents)
            windows.update(win for _, tokens in documents for win in bounded.windows(tokens))
    source_path = reference.cold.earlier.DATA[args.domain]
    provenance = reference.cold.earlier.C4_PROVENANCE if args.domain == "c4" else ()
    hosts = {r["id"]: r["canonical_hostname"] for f in provenance for r in reference.read(f)}
    used_hosts = {hosts[i] for i in seen if i in hosts}
    extra_fallback = Path("data/pg19_long/wiki_pg19_validation.jsonl") if args.domain == "pg19" else source_path

    def pool(path):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        return sorted(rows, key=lambda r: hashlib.sha256(
            f"rank384-native-new-length-v1/{args.domain}/{r['id']}".encode()).digest())

    candidates = pool(source_path)
    tokenizer_path = Path(parent["models"]["teacher"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tail_path = reference.ROOT.parent / "plan.json"
    tail = set(reference.read(tail_path)["selected_ids"])

    def choose(n, *, is_fallback=False):
        rows = candidates + pool(extra_fallback) if is_fallback and extra_fallback != source_path else candidates
        for row in rows:
            key, host = row["id"], hosts.get(row["id"])
            if key in seen or host in used_hosts:
                continue
            raw = tokenizer.encode(row["text"], add_special_tokens=False).ids
            for offset in (0, 64, 128, 192):
                ids = raw[offset:offset + n + reference.STEPS - 1]
                if (len(ids) != n + reference.STEPS - 1 or tuple(ids[:64]) in prefixes
                        or (not is_fallback and not any(t in tail for t in ids[:n]))):
                    continue
                current = set(bounded.windows(ids))
                if windows.isdisjoint(current):
                    seen.add(key)
                    if host is not None:
                        used_hosts.add(host)
                    windows.update(current)
                    return {"id": key, "host": host, "offset": offset, "prompt": ids[:n], "continuation": ids[n:]}
        raise ValueError(f"The natural fixture pool lacks another independent {n}-token document")

    restricted = {str(long): choose(long), str(medium): choose(medium)}
    a, b, c, d = choose(long), choose(long), choose(medium), choose(medium)
    queue = [c, a, choose(fallback, is_fallback=True), b, d]
    inputs = [Path(__file__), Path(benchmark.__file__), Path(benchmark.registry.__file__),
              Path(benchmark.transfer.__file__), Path(reference.__file__), tokenizer_path, source_path, extra_fallback,
              tail_path,
              args.binary, args.rms_binary, args.serial_binary, *provenance,
              *(p / f for p in (source, ranked) for f in ("protocol.json", "outcome.json"))]
    arms = benchmark.ARMS
    plan = {"domain": args.domain, "gpu": args.gpu, "models": parent["models"], "quality": parent["quality"],
            "previous_registered_lengths": sorted(registered), "registered_lengths": [medium, long],
            "fallback_length": fallback, "calibration": restricted, "queue": queue, "steps": reference.STEPS,
            "timing_orders": [list(arms[i % 4:] + arms[:i % 4]) for i in range(args.rounds)],
            "pins": history | archive_pins | {str(f): sha256(f) for f in inputs},
            "scope": "Transfer original native split-K execution to previously unregistered medium and long B1 "
                     "prefills, with independent source documents for local registry qualification and actual "
                     "first-token delivery. Run the identical dense CTA and original SDPA teacher and retain a "
                     "third length as a real native fallback. Capture no patch on the teacher. The paired "
                     "diagonal experiment's kernel is excluded because its local savings did not reliably "
                     "improve first-token delivery."}
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(LENGTHS), required=True)
    parser.add_argument("--gpu", type=int, choices=(6, 7), required=True)
    parser.add_argument("--rounds", type=int, default=8)
    for key in ("output", "binary", "serial-binary", "rms-binary"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--exclude-archive", type=Path, action="append", default=[])
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    plan = freeze(args)
    if not args.plan_only:
        out = args.output / "qualification.json"
        args.qualify = not out.exists() or set(reference.read(out)["lengths"]) != set(plan["calibration"])
        if args.qualify:
            benchmark.run(args)
        args.qualify = False
        benchmark.run(args)

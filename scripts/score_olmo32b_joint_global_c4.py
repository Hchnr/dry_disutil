"""Score fixed 32B anchor variants on C4 after project-wide recursive de-duplication."""

import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

import olmo32b_vocab_joint_anchors as joint
import olmo32b_vocab_multi_anchors as multi
import torch
from open_olmo32b_vocab_branch import MANIFEST, load_bundle
from tokenizers import Tokenizer

work, shared, base = joint.work, joint.shared, joint.base
REPORT = work.REPORT / "global_c4_anchor_confirmation"
SHARDS = (
    Path("/tmp/dry_disutil_20261218/qwen15b_anchor_ffn/c4_validation_shard04.gz"),
    Path("/tmp/dry_disutil_20261218/qwen15b_fold_ffn/c4_validation_shard05.gz"),
)
PER_SOURCE = 48


def collect_registry():
    hosts, fingerprints, files = set(), set(), {}
    reports, data = Path("reports"), Path("data")
    inputs = {*reports.rglob("plan.json"), *reports.rglob("protocol.json"),
              *data.rglob("manifest.json"), *data.rglob("provenance.json")}
    for path in sorted(inputs):
        if path.is_relative_to(REPORT):
            continue
        before = len(hosts), len(fingerprints)
        stack = [base.read(path)]
        while stack:
            row = stack.pop()
            if isinstance(row, list):
                stack.extend(x for x in row if isinstance(x, (dict, list)))
                continue
            if not isinstance(row, dict):
                continue
            host, url = row.get("host"), row.get("url")
            if isinstance(host, str) and host:
                hosts.add(host)
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                if name := urlsplit(url).hostname:
                    hosts.add(name.lower().removeprefix("www."))
            for key in ("text_sha256", "source_text_sha256"):
                if isinstance(row.get(key), str):
                    fingerprints.add(row[key])
            stack.extend(x for x in row.values() if isinstance(x, (dict, list)))
        if before != (len(hosts), len(fingerprints)):
            files[str(path)] = shared.sha256(path)
    return hosts, fingerprints, files


def freeze():
    from eval_olmo_vocab_tail_sides import host

    target = REPORT / "protocol.json"
    if target.exists():
        plan = base.read(target)
        for path, expected in plan["source_sha256"].items():
            if shared.sha256(Path(path)) != expected:
                raise ValueError(f"A locked corpus or construction source changed: {path}")
        return plan
    tok = Tokenizer.from_file(str(work.PARENT / "tokenizer.json"))
    hosts, texts, registry = collect_registry()
    before = len(hosts), len(texts)
    records = []
    for source in SHARDS:
        with gzip.open(source, "rt", encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"global-C4-32B-anchored/{source.name}/{i}".encode()).digest())
        count = 0
        for i in order:
            row = rows[i]
            domain = host(row)
            mark = hashlib.sha256(row["text"].strip().encode()).hexdigest()
            if not domain or domain in hosts or mark in texts:
                continue
            ids = tok.encode(row["text"], add_special_tokens=False).ids[:1536]
            if len(ids) < 1024:
                continue
            records.append({"id": f"32b-global-{source.name[-5:-3]}-{i:06d}", "ids": ids,
                            "host": domain, "text_sha256": mark, "source": source.name})
            hosts.add(domain)
            texts.add(mark)
            count += 1
            if count == PER_SOURCE:
                break
        if count != PER_SOURCE:
            raise ValueError(f"Not enough unseen domains in {source}: {count}")
    files = (Path(__file__), *SHARDS, joint.BODY / MANIFEST, joint.OUT / MANIFEST, multi.OUT / MANIFEST,
             work.PARENT / "tokenizer.json", joint.REPORT / "language_comparison.json")
    plan = {"fresh": {"records": records, "per_source": PER_SOURCE}, "preexisting_registry_host_count": before[0],
            "preexisting_registry_text_count": before[1], "registry_source_sha256": registry,
            "source_sha256": {str(p): shared.sha256(p) for p in files},
            "scope": "Fixed out-of-registry C4 corroboration after the same-host overlap audit. Both anchor "
                     "models and the prior shared baseline are immutable. The original C4 and PG-19 gates and "
                     "their decisions remain independently recorded."}
    shared.save(target, plan)
    print("Global C4 excluded registry", before, "kept", len(records), flush=True)
    return plan


@torch.inference_mode()
def score(plan, role, devices):
    if role == "teacher":
        model = work.load_sharded(base.SOURCE, list(map(str, devices)), 32)
    elif role == "shared_metric":
        model = load_bundle(joint.BODY, devices)
    elif role == joint.ROLE:
        model = joint.load_joint(joint.OUT, devices)
    else:
        model = multi.load_multi(multi.OUT, devices)
    with shared.olmo_layer_rope(model), patch.object(work, "REPORT", REPORT):
        work.fresh_results(model, plan, role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", "teacher", "shared_metric", joint.ROLE, multi.ROLE))
    parser.add_argument("--devices", nargs=2, default=("cuda:0", "cuda:5"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / f"{args.role}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze()
        if args.role != "freeze":
            torch.cuda.set_device(args.devices[0])
            torch.set_float32_matmul_precision("highest")
            score(plan, args.role, args.devices)

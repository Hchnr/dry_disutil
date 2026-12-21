"""Run the preselected longer-cap Code3.1 and original Math author-train diagnostic."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo31_older_math_teacher_train as short
from scripts.ifeval_run import sha, verify, write_json

REPORT = short.REPORT / "long_cap"
WORK = short.WORK / "long_cap"
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
LIMIT, N = 1536, 24
SALT = "drydistill/olmo31/older-math-teacher-original-train-long/20261219/v1"
read = short.read
ROLES = short.ROLES


def checked():
    p = read(LOCK)
    for filename, digest in p["sources"].items():
        verify(Path(filename), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if short.RAW.exists() or WORK.exists():
        raise ValueError("Expected long-cap comparison to be fixed before original teacher outcomes")
    p = short.checked()
    cases = short.seed_cases()[0]["cohort"]["pool"]
    rows = sorted(cases, key=lambda c: sha256(f"{SALT}/{c['row']['id']}".encode()).digest())[:N]
    by_id = {c["row"]["id"] for c in rows}
    chosen = [c | {"limit": LIMIT} for c in cases if c["row"]["id"] in by_id]
    needed = max(len(c["input"]) + LIMIT for c in chosen)
    code_receipt = short.seed.receipt(short.seed.CODE)
    source = read(code_receipt)
    code = {
        "repo": source["repo"],
        "revision": source["revision"],
        "path": str(code_receipt.parent),
        "shards": {
            e["path"]: e["lfs"]["oid"]
            for e in source["entries"]
            if e["path"].endswith(".safetensors") and e.get("lfs")
        },
    }
    if len(code["shards"]) != 3 or code["revision"] != short.CODE_REV or p["settings"]["batch_size"] != N:
        raise ValueError("Expected two full native teachers and one B24 author train batch")
    files = (Path(__file__), Path(short.__file__), short.LOCK, short.seed.LOCK, code_receipt)
    lock = {
        "sources": {str(f): sha(f) for f in files},
        "short_protocol_sha256": sha(short.LOCK),
        "salt": SALT,
        "cases": chosen,
        "models": {"code31": code, "old_math": p["teacher"]},
        "settings": p["settings"],
        "runtime_context": ((needed + 63) // 64) * 64,
        "scope": "Same author-train pool subset frozen before old Math outputs. Both common prompts emitted at cap 1536. "
        "Batch shape, native scorer and original stop handler as shared short protocol. Separate long-cap pairing, "
        "no selection based on the original 72 outcomes, no pooling across caps, no fitting.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    print("long teacher check locked", sha(LOCK), len(chosen), lock["runtime_context"], flush=True)


@torch.inference_mode()
def run(role):
    p = checked()
    path = WORK / f"{role}.json"
    if path.exists():
        verify(LOCK, read(path)["protocol_sha256"])
        return
    spec = p["models"][role]
    folder = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(folder / name, digest)
    torch.cuda.set_device(short.DEVICE)
    torch.manual_seed(p["settings"]["seed"])
    torch.set_num_threads(4)
    start = monotonic()
    print("long cap native", role, len(p["cases"]), flush=True)
    model = short.load_model(folder, short.DEVICE)
    if sum(w.numel() for w in model.parameters()) != short.independent.PARAMETERS:
        raise ValueError("Wrong full teacher parameter count")
    tok = Tokenizer.from_file(p["settings"]["tokenizer"])
    rows, check = short.counter.generate(model, p["cases"], tok, p["settings"])
    if not all(check["top1"]) or Counter(r["id"] for r in rows) != Counter(
        c["row"]["id"] for c in p["cases"]
    ):
        raise ValueError("Failed native preflight or coverage")
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "model": spec,
            "preflight": check,
            "rows": rows,
            "seconds_with_load": monotonic() - start,
        },
    )
    print("long native sealed", role, sha(path), flush=True)


def report():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    arms = {}
    requested = [c["row"]["id"] for c in p["cases"]]
    cases = {c["row"]["id"]: c["row"] for c in p["cases"]}
    for role in ROLES:
        raw = read(WORK / f"{role}.json")
        verify(LOCK, raw["protocol_sha256"])
        if (
            raw["model"] != p["models"][role]
            or not all(raw["preflight"]["top1"])
            or Counter(r["id"] for r in raw["rows"]) != Counter(requested)
        ):
            raise ValueError("Changed long-native pairing")
        arms[role] = {r["id"]: short.score(r, cases[r["id"]]) for r in raw["rows"]}
    tables = {
        key: short.compare(*([arms[role][uid] for uid in requested] for role in ROLES), key)
        for key in ("exact", "strict", "archived_number", "original_marker_correct")
    }
    counts = {
        role: {
            "finish": dict(Counter(r["finish"] for r in arm.values())),
            "generated_tokens": sum(r["tokens"] for r in arm.values()),
        }
        for role, arm in arms.items()
    }
    write_json(
        OUT,
        {
            "protocol_sha256": sha(LOCK),
            "comparison": tables,
            "raw_sha256": {role: sha(WORK / f"{role}.json") for role in ROLES},
            "prompt_tokens_per_arm": sum(len(c["input"]) for c in p["cases"]),
            "arm_counts": counts,
            "per_item": arms,
        },
    )
    print("long pair sealed", sha(OUT), tables, counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=ROLES)
    args = cli.parse_args()
    if args.stage == "run":
        if args.role is None:
            cli.error("run requires --role")
        run(args.role)
    else:
        (freeze if args.stage == "freeze" else report)()

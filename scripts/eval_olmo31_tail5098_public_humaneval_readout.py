"""Evaluate one prespecified causal-readout checkpoint on the original public HumanEval packets."""

import argparse
import hashlib
import re
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_tail5098_public_humaneval as base
from scripts import fit_olmo31_action_readout_repair as fitter
from scripts.ifeval_run import sha, verify

REPORT, WORK = base.REPORT / "causal_readout", base.WORK / "causal_readout"
LOCK = REPORT / "protocol.json"
ROLE = fitter.ROLE
ARTIFACT_SHA = "7ed1ee8277aa09bef76f308f342448b16f9a0dd4fe298e4eddc2bffe4df97cfa"
TENSOR_SHA = "cb0691064ecdae766b72b4684a24f9da1e9f559e74fa73ba1b24b1b8253fa467"
PRIMARY_ACTION, PRIMARY_PATH, PRIMARY_READ, PRIMARY_LOCK = (
    base.ACTION, base.packet_path, base.read_packet, base.LOCK
)


def head_digest(path):
    start, end, _, _ = base.head_extent(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(start)
        while stream.tell() < end:
            chunk = stream.read(min(end - stream.tell(), 4 * 1024 * 1024))
            if not chunk:
                raise ValueError("Truncated BF16 output head")
            digest.update(chunk)
    return digest.hexdigest()


def freeze(plan):
    if LOCK.exists():
        proof = base.READ(LOCK)
        for path, digest in proof["pins"].items():
            verify(path, digest)
        return proof
    verify(fitter.RECEIPT, ARTIFACT_SHA)
    receipt, fit, scope = map(base.READ, (fitter.RECEIPT, fitter.FIT, fitter.c.LOCK))
    verify(fitter.LOCK, receipt["protocol_sha256"])
    verify(fitter.FIT, receipt["construction_sha256"])
    verify(fitter.c.LOCK, base.READ(fitter.LOCK)["pins"][str(fitter.c.LOCK)])
    parent, candidate = plan["models"][PRIMARY_ACTION], receipt["models"][ROLE]
    if (not fit["admitted"] or not receipt["body_bitwise_equal"]
            or any(scope["source"].get(key) != value for key, value in parent.items())
            or candidate["metadata"] != parent["metadata"] or candidate["parameters"] != parent["parameters"]
            or candidate["shards"]["model.safetensors"] != TENSOR_SHA):
        raise ValueError("Causal readout identity, shared action body, and development admission must match")

    cases = Path(scope["code_rows"])
    verify(cases, scope["pins"][str(cases)])
    old = [row for cohort in base.READ(cases).values() for row in cohort]
    ids = {i for packet in plan["packets"].values() for i in packet}
    selected = [row for row in base.generation.load_rows("humaneval") if row["id"] in ids]
    tok = base.tokenizer(parent)
    prompts = {tuple(base.prompt_ids(tok, row)) for row in selected}
    names = {name for row in old for name in re.findall(r"\bdef\s+(\w+)\s*\(", row["prompt"])}
    overlaps = {
        "official_ids": len(ids.intersection(row["id"] for row in old)),
        "entry_names": len({row["entry"] for row in selected}.intersection(names)),
        "official_prompt_ids": sum(tuple(row["input_ids"]) in prompts for row in old),
    }
    if any(overlaps.values()):
        raise ValueError("Causal readout code development overlaps the fixed HumanEval cases")

    origin, target = [Path(m["path"]) / "model.safetensors" for m in (parent, candidate)]
    verify(origin, parent["shards"][origin.name])
    verify(target, TENSOR_SHA)
    start, end, (rows, columns), _ = base.head_extent(origin)
    if base.head_extent(origin) != base.head_extent(target) or origin.stat().st_size != target.stat().st_size:
        raise ValueError("Physical parameter layout changed")
    base.verify_heads(origin, 0, target, 0, start)
    base.verify_heads(origin, end, target, end, origin.stat().st_size - end)
    size = columns * 2
    with origin.open("rb") as before, target.open("rb") as after:
        before.seek(start)
        after.seek(start)
        changed = [i for i in range(rows) if before.read(size) != after.read(size)]
    if not changed or set(changed) - set(fit["mutable_rows"]):
        raise ValueError("Actual changed BF16 rows exceed admitted fit support")
    pins = (Path(__file__), base.LOCK, fitter.RECEIPT, fitter.LOCK, fitter.FIT, fitter.c.LOCK, cases)
    record = plan | {
        "role": ROLE, "pins": {str(p): sha(p) for p in pins}, "models": plan["models"] | {ROLE: candidate},
        "head_sha256_required": head_digest(target), "body_bitwise_equal": True,
        "actual_changed_bf16_output_rows": len(changed), "code_development_overlap": overlaps,
        "scope": "Additional role only; identical official packet schedule, decoding and execution scorer.",
    }
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    base.WRITE(LOCK, record)
    print(ROLE, "frozen", sha(LOCK), len(changed), overlaps, flush=True)
    return record


def verify_head(model, _baseline, digest):
    if head_digest(Path(model["path"]) / "model.safetensors") != digest:
        raise ValueError("Cold readout checkpoint changed the admitted BF16 output head")


def compare(primary, plan):
    def location(role, start):
        return WORK / f"{role}_{start}.json" if role == ROLE else PRIMARY_PATH(role, start)

    def load_packet(role, start, _unused):
        if role != ROLE:
            with patch.object(base, "LOCK", PRIMARY_LOCK):
                return PRIMARY_READ(role, start, primary)
        with patch.multiple(base, LOCK=LOCK, WORK=WORK):
            return PRIMARY_READ(role, start, plan)

    with patch.multiple(base, LOCK=LOCK, REPORT=REPORT, SUMMARY=REPORT / "comparison.json",
                        ACTION=ROLE, ROLES=(ROLE, *base.ROLES), packet_path=location, read_packet=load_packet):
        base.compare(plan)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    primary = base.freeze()
    plan = freeze(primary)
    if args.stage == "run":
        with patch.multiple(base, LOCK=LOCK, WORK=WORK, check_head=verify_head):
            base.run(plan, (ROLE,), args.gpu)
    elif args.stage == "compare":
        compare(primary, plan)


if __name__ == "__main__":
    main()

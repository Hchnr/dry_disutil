"""Score the original-tokenizer OLMo vocabulary artifacts on six native Wiki-40B splits."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_olmo_wmt_bpe as scorer
from eval_olmo_vocab_tail_radius import digest, table, verify
from eval_olmo_vocab_tail_sides import ROOT as PRIOR
from eval_olmo_vocab_tail_sides import TEACHER, read, seal
from eval_olmo_vocab_tail_sides import WORK as MODELS
from olmo_bpe_weight_trim import compare
from report_query_frontier import relative

from drydistill.eval_run import save
from drydistill.olmo_vocab_tail import load_vocab_tail

ROOT = PRIOR.with_name("olmo3_vocab_tail_multilingual")
SOURCE = Path("data/wiki40b_body_exchange_native_utf8")
PRIOR_EVAL = PRIOR.with_name("olmo3_bpe_vocab_body_channel_swaps") / "wiki40b_mask_only/restored_utf8"
LOCK = ROOT / "plan.json"
ROLES = ("input", "head")
FILES = ("config.json", "tokenizer.json", "mapping.json", "model.safetensors")


def freeze():
    ROOT.mkdir(exist_ok=True, parents=True)
    previous = read(PRIOR_EVAL / "plan.json")
    manifest = read(SOURCE / "manifest.json")
    corpora = {}
    for name in ("en", "ar", "hi", "ja", "ru", "zh"):
        file = SOURCE / f"{name}.jsonl"
        corpora[name] = {"path": str(file), "documents": 128}
    if manifest["byte_limit"] != previous["byte_limit"] or previous["context"] != 4096:
        raise ValueError("Unexpected native Wiki-40B byte clipping")
    if Path(previous["models"]["teacher"]["path"]) != TEACHER:
        raise ValueError("Unexpected historical teacher")
    arms = {"teacher": previous["models"]["teacher"]}
    for role in ROLES:
        model = MODELS / role
        proof = read(PRIOR / f"{role}.json")
        fingerprint = {n: digest(model / n) for n in FILES}
        if (fingerprint["model.safetensors"] != proof["weight_sha256"]
                or fingerprint["mapping.json"] != proof["mapping_sha256"]
                or fingerprint["tokenizer.json"] != previous["models"]["teacher"]["files"]["tokenizer.json"]):
            raise ValueError("The retained full-tokenizer artifact changed")
        arms[role] = {"path": str(model), "files": fingerprint, "encoding": "native", "reindexed": False,
                       "parameters": proof["parameters"]}
    files = [PRIOR / "input.json", PRIOR / "head.json", PRIOR / "layout_audit.json", PRIOR / "teacher_source_audit.json",
             PRIOR_EVAL / "plan.json", PRIOR_EVAL / "per_document.csv", SOURCE / "manifest.json",
             Path(__file__), Path(scorer.__file__), Path("src/drydistill/eval_score.py"),
             Path("src/drydistill/olmo_rope.py"), *(Path(c["path"]) for c in corpora.values())]
    return seal(LOCK, {"models": arms, "corpora": corpora, "context": previous["context"],
                        "byte_limit": previous["byte_limit"], "tokens_per_batch": previous["tokens_per_batch"],
                        "source": "Same official native Wiki-40B articles as the verified cross-tokenizer frontier. "
                                  "Reuse its teacher, with the same native tokenizer and per-document bytes/IDs/counts.",
                        "checksums": {str(path): digest(path) for path in files}})


def protocol():
    plan = read(LOCK)
    for path, value in plan["checksums"].items():
        verify(path, value)
    return plan


def evaluate(role, device):
    plan = protocol()
    with patch.multiple(scorer, sha256=digest, load_checkpoint=load_vocab_tail):
        scorer.evaluate(SimpleNamespace(arm=role, device=device, plan=LOCK), plan)


def report():
    plan = protocol()
    archive = defaultdict(list)
    with (PRIOR_EVAL / "per_document.csv").open() as stream:
        for raw in csv.DictReader(stream):
            if raw["arm"] == "teacher":
                name = raw["cohort"]
                archive[name].append({"id": raw["id"], "tokens": int(raw["tokens"]),
                                      "nll": float(raw["nll"]), "bytes": int(raw["bytes"])})
    roles = {"teacher": dict(archive)}
    for role in ROLES:
        scored = read(ROOT / f"{role}.json")
        verify(LOCK, scored["plan_sha256"])
        roles[role] = scored["corpora"]
    rows, records = [], []
    for name, conf in plan["corpora"].items():
        ref = sorted(roles["teacher"][name], key=lambda row: row["id"])
        for role, corpora in roles.items():
            scored = sorted(corpora[name], key=lambda row: row["id"])
            if len(scored) != conf["documents"] or len(ref) != len(scored) or any(
                tuple(a[k] for k in ("id", "tokens", "bytes")) != tuple(b[k] for k in ("id", "tokens", "bytes"))
                for a,b in zip(ref, scored, strict=True)
            ) or any(row.get("changed", False) for row in scored):
                raise ValueError("Full tokenizer, IDs, bytes or target counts are not paired")
            roles[role][name] = scored
            records.extend({"locale": name, "name": role, "id": row["id"], "tokens": row["tokens"],
                            "nll": row["nll"], "bytes": row["bytes"]} for row in scored)
        for arm, baseline in (("input", "teacher"), ("head", "teacher"), ("input", "head")):
            a, b = (roles[r][name] for r in (arm, baseline))
            bpb, bc, bl, bh = compare(a, b)
            ppl, pc, pl, ph = relative(a, b)
            for metric, val, delta, lo, hi in (("bpb", bpb, bc, bl, bh), ("ppl", ppl, pc, pl, ph)):
                rows.append({"locale": name, "role": arm, "reference": baseline, "metric": metric,
                             "value": val, "relative_percent": delta, "lower": lo, "upper": hi,
                             "documents": len(a), "target_tokens": sum(row["tokens"] for row in a)})
    table(ROOT / "summary.csv", rows)
    table(ROOT / "paired.csv", records)
    save(ROOT / "receipt.json", {"protocol_sha256": digest(LOCK), "raw_sha256": {
        role: digest(ROOT / f"{role}.json") for role in ROLES}})
    print("Six languages, each 128 documents and identical tokenizer and bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "report"))
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--device", default="cuda:1")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    elif args.role:
        evaluate(args.role, args.device)
    else:
        p.error("Select a model role")

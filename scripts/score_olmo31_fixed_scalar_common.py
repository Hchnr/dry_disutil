"""Run unchanged public-base utility checks on the two fixed-scalar mergers."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_fixed_late_merge as fixed
from scripts import score_olmo31_reciprocal_utility as scorer
from scripts.ifeval_run import sha, verify, write_json

PARENT = fixed.REPORT / "common"
ORIGINAL = scorer.LOCK


def freeze(role, output):
    protocol = output / "protocol.json"
    if protocol.is_file():
        plan = fixed.prior.read(protocol)
        fixed.sources(plan["sources"] | plan["reference_outputs"])
        return plan
    study = fixed.freeze_formal()
    baseline = fixed.prior.read(ORIGINAL)
    receipt = fixed.REPORT / f"{role}.json"
    info = fixed.prior.read(receipt)
    registered = study["candidates"][role]
    verify(receipt, registered["receipt_sha256"])
    model = Path(info["path"])
    if (info["weights_sha256"] != registered["weights_sha256"] or info["parameters"] != baseline["count"]
            or info["parameters"] != study["parameters"] or info["native_tensor_count"] != 355):
        raise ValueError("Different physical candidate or original public utility budget")
    verify(model / "model.safetensors", info["weights_sha256"])
    files = {}
    for filename, key in (("tokenizer.json", "tokenizer_sha256"), ("config.json", "config_sha256")):
        verify(model / filename, info[key])
        files[filename] = {"path": str(model / filename), "sha256": info[key]}
    dependencies = baseline["sources"] | study["sources"] | {
        str(file): sha(file) for file in (Path(__file__), ORIGINAL, fixed.FORMAL, receipt, Path(scorer.__file__))}
    fixed.sources(dependencies | baseline["reference_outputs"])
    output.mkdir(parents=True, exist_ok=True)
    plan = {**{key: baseline[key] for key in ("datasets", "scorer", "settings", "gate", "reference_outputs")},
            "model_paths": {role: str(model)}, "frozen_files": {role: files}, "count": info["parameters"],
            "sources": dependencies, "checkpoint_sha256": info["weights_sha256"],
            "scope": "Paired original 14,256 full public-base utility records. Both fixed-scalar specialty checkpoints "
                     "receive the same independent common evaluation; no fitting, reranking or changed utility rules."}
    write_json(protocol, plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--role", required=True, choices=fixed.ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    output = PARENT / args.role
    results = fixed.ART / "common" / args.role
    with patch.multiple(scorer, freeze=lambda: freeze(args.role, output), ROLE=args.role, RESULT=results,
                        REPORT=output, LOCK=output / "protocol.json"):
        if args.action == "run":
            scorer.evaluate(scorer.TASKS, args.device)
        else:
            {"freeze": scorer.freeze, "report": scorer.report}[args.action]()

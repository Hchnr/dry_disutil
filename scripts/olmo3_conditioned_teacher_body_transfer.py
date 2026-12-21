"""Rebase verified source function bodies onto unassisted student cache states."""

import argparse
import fcntl
from pathlib import Path
import re
from shutil import copyfile
from unittest.mock import patch

import torch

from scripts import eval_olmo3_reciprocal_closed_body as conditioned
from scripts import eval_olmo3_reciprocal_teacher_readout as evaluation
from scripts import fit_olmo3_reciprocal_teacher_readout as fitting
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts import search_olmo3_reciprocal_teacher_paths as search
from scripts.ifeval_run import sha, verify, write_json


PARENT_REPORT, PARENT_WORK = panel.REPORT, panel.WORK
REPORT, WORK = PARENT_REPORT / "conditioned_body_transfer", PARENT_WORK / "conditioned_body_transfer"
LOCK = REPORT / "search_protocol.json"
GPUS = (0, 4)


def rebase_body(case, tokenizer, natural, teacher):
    definition = re.compile(rf"(?m)^def\s+{re.escape(case['function'])}\s*\(")
    natural_text, teacher_text = (tokenizer.decode(ids, skip_special_tokens=False) for ids in (natural, teacher))
    natural_defs = list(definition.finditer(natural_text))
    teacher_defs = list(definition.finditer(teacher_text))
    if len(natural_defs) != 1 or len(teacher_defs) != 1:
        return None
    header = natural_text[:natural_defs[0].start()]
    tail = teacher_text[teacher_defs[0].start():]
    for cut in range(len(natural), -1, -1):
        retained = tokenizer.decode(natural[:cut], skip_special_tokens=False)
        if header.startswith(retained):
            encoded = tokenizer.encode(header[len(retained):] + tail, add_special_tokens=False).ids
            joined = natural[:cut] + encoded
            if tokenizer.decode(joined, skip_special_tokens=False) == header + tail:
                return joined
    return None


def freeze(plan):
    if LOCK.exists():
        result = panel.prior.READ(LOCK)
        for path, digest in result["pins"].items():
            verify(Path(path), digest)
        return result
    supplement = conditioned.freeze(plan)
    sources = {role: PARENT_WORK / f"{role}_closed_body.json" for role in panel.ROLES}
    paths = [panel.LOCK, conditioned.LOCK, Path(__file__), Path(search.__file__), Path(search.prefill.__file__)]
    results = {}
    for role, path in sources.items():
        receipt = PARENT_REPORT / path.name
        verify(path, panel.prior.READ(receipt)["raw_sha256"])
        rows = panel.prior.READ(path)
        verify(conditioned.LOCK, rows["protocol_sha256"])
        if rows["role"] != role or [r["id"] for r in rows["rows"]] != [q["id"] for q in supplement["cases"]]:
            raise ValueError(f"Wrong conditioned source {role}")
        results[role] = {x["id"]: x for x in rows["rows"]}
        paths.extend((path, receipt))
    student_path = PARENT_WORK / "student_adapt.json"
    baseline_receipt = PARENT_REPORT / student_path.name
    verify(student_path, panel.prior.READ(baseline_receipt)["raw_sha256"])
    natural = panel.prior.READ(student_path)
    verify(panel.LOCK, natural["protocol_sha256"])
    paths.extend((student_path, baseline_receipt))
    eligible, all_passing = {}, {}
    for row in natural["rows"]:
        key = row["id"]
        passing = [role for role in panel.DONORS if results[role][key]["strict"]]
        all_passing[key] = {"source_passes": passing, "student_conditioned_pass": results[panel.BASE][key]["strict"]}
        if not row["strict"] and passing:
            eligible[key] = passing
    shards = {str(gpu): list(eligible)[i::len(GPUS)] for i, gpu in enumerate(GPUS)}
    config = {"pins": {str(p): sha(p) for p in paths}, "eligible": eligible, "shards": shards,
              "all_passing": all_passing, "screen_cap": 256, "max_screened": 6,
              "scope": "Teacher functions sampled with an identical signature prefill are rebased after the "
                       "student's original framing. Retain its actual token IDs up to the function boundary. "
                       "Only encode the replacement tail and require exact decoded byte continuity. Keep only "
                       "complete programs released from an exact native cache replay."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, config)
    print("eligible after common function prefill", eligible, flush=True)
    return config


@torch.inference_mode()
def screen(plan, config, gpu):
    net, tok = panel.open_role(plan, panel.BASE, torch.device(f"cuda:{gpu}"))
    cases = {q["id"]: q for q in plan["cases"]["adapt"]}
    sources = {role: {r["id"]: r for r in panel.prior.READ(PARENT_WORK / f"{role}_closed_body.json")["rows"]}
               for role in panel.DONORS}
    outcomes = {}
    path = WORK / f"oracle_gpu{gpu}.json"
    if path.exists():
        archive = panel.prior.READ(path)
        verify(LOCK, archive["search_protocol_sha256"])
        outcomes = archive["outcomes"]
    for key in config["shards"][str(gpu)]:
        if key in outcomes:
            continue
        case = cases[key]
        native = panel.oracle.generate(net, tok, case, plan)[0]
        item = {"native_single": native, "gpu": gpu, "attempts": [], "screened": 0}
        donors = config["eligible"][key]
        if not native["strict"]:
            candidates = {}
            rebased = {d: rebase_body(case, tok, native["tokens"], sources[d][key]["tokens"]) for d in donors}
            for dose in plan["doses"]:
                for donor, words in rebased.items():
                    if words is None:
                        continue
                    pivot = panel.oracle.common_prefix(native["tokens"], words)
                    if pivot >= len(native["tokens"]) or pivot+dose > len(words):
                        continue
                    tokens = tuple(words[:pivot+dose])
                    if any(i >= search.STUDENT_ALIAS_LIMIT for i in tokens[pivot:]):
                        continue
                    proposal = candidates.setdefault(tokens, {"branch_words": list(tokens), "first_different": pivot,
                                                               "forced_count": dose, "donors": [], "mode": "function_body"})
                    if donor not in proposal["donors"]:
                        proposal["donors"].append(donor)
            options = list(candidates.values())
            passing = search.prefill.screen(net, tok, case, options, plan, config)
            item["screened"] = len(passing)
            for candidate in [p for p in options if p in passing or p["forced_count"] == 1]:
                patcher = panel.oracle.BranchPatch(case["input_ids"], native["tokens"], candidate["branch_words"],
                                                   candidate["first_different"], candidate["forced_count"])
                generated = panel.oracle.generate(net, tok, case, plan, branch=patcher)[0]
                hit = candidate | {"generated": generated, "competitive_steps": patcher.steps}
                item["attempts"].append(hit)
                if generated["strict"] and 0 < len(patcher.steps) <= 8:
                    item["winning"] = hit
                    break
        outcomes[key] = item
        write_json(path, {"search_protocol_sha256": sha(LOCK), "outcomes": outcomes})
        print(key, item["screened"], item.get("winning", {}).get("donors"), flush=True)


def nested_operation(plan, config, name, gpu):
    def path_for(role, split, suffix=""):
        root = PARENT_WORK if split == "adapt" and role in panel.ROLES else WORK
        return root / f"{role}_{split}{suffix}.json"

    with patch.multiple(panel, REPORT=REPORT, WORK=WORK, output_path=path_for), patch.multiple(
        search, LOCK=LOCK, ORACLE=WORK/"native_oracles.json", RECEIPT=REPORT/"native_oracles.json"
    ), patch.multiple(fitting, LOCK=REPORT/"fit_protocol.json", RECERTIFIED=WORK/"recertified_witnesses.json",
                      FIT=REPORT/"joint_fit.json", CONTROLS=WORK/"control_rows.safetensors"), patch.object(
        evaluation, "LOCK", REPORT/"evaluation_protocol.json"
    ):
        if name == "collect":
            search.collect(config)
        elif name == "fit":
            fitting.fit(plan, fitting.freeze(plan), torch.device(f"cuda:{gpu}"))
        elif name == "adapt":
            evaluation.freeze()
            for role in panel.ROLES:
                receipt = f"{role}_adapt.json"
                copyfile(PARENT_REPORT/receipt, REPORT/receipt)
            panel.evaluate(plan, panel.JOINT, "adapt", gpu)
            evaluation.controls(plan, torch.device(f"cuda:{gpu}"))
            evaluation.native_witnesses(plan, torch.device(f"cuda:{gpu}"))
        elif name == "check":
            evaluation.freeze()
            for role in (*panel.ROLES, panel.JOINT):
                panel.evaluate(plan, role, "check", gpu, "_paired")
        elif name == "compare":
            evaluation.compare(plan, evaluation.freeze())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("freeze", "screen", "collect", "fit", "adapt", "check", "compare"))
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    plan = panel.freeze()
    config = freeze(plan)
    gpu = (args.gpu if args.gpu is not None else 2 if args.command == "check" else 0)
    if args.command in ("collect", "compare"):
        nested_operation(plan, config, args.command, gpu)
    elif args.command != "freeze" and (args.command != "screen" or config["shards"][str(gpu)]):
        with (panel.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            if args.command == "screen":
                screen(plan, config, gpu)
            else:
                nested_operation(plan, config, args.command, gpu)

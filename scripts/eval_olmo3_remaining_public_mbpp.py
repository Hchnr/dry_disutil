"""Score the 23 unused official MBPP tasks only after freezing the physical arms."""

import argparse
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_cross_shape_public_mbpp as existing
from scripts import olmo3_batch_active_ulp as active
from scripts import olmo3_batch_transport_fit as transport
from scripts.ifeval_run import sha, verify, write_json


prior = existing.prior
source = existing.source
REPORT = existing.CROSS / "remaining_public_mbpp"
WORK = existing.WORK.parent / REPORT.name
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
JOINT, COUNTS = REPORT / "joint_registration.json", REPORT / "paired.json"
EXPECTED = {58, 64, 68, 76, 82, 186, 190, 191, 233, 234, 270, 271, 340, 349, 352, 355,
            365, 379, 384, 434, 435, 455, 488}
TEACHER = "code31"
MODEL_RECEIPT = existing.CROSS / f"{active.ROLE}.json"


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(CASES, plan["cases_sha256"])
        return plan
    original = prior.pinned(existing.LOCK)
    verify(source.mbpp.CORPUS, source.mbpp.DATA_SHA256)
    official = [item for item in source.apps.jsonl(source.mbpp.CORPUS) if 11 <= item["task_id"] <= 510]
    excluded_ids, aliases, history = existing.previous_texts_and_ids(official)
    first = {int(item.rsplit("-", 1)[-1]) for item in original["cases"]}
    if len(first) != 32 or first & excluded_ids:
        raise ValueError("Initial MBPP registration no longer matches its historical exclusions")
    excluded_ids.update(first)
    for item in official:
        if item["task_id"] in first:
            aliases.update(source.aliases(item["text"]))
    teacher_lock = prior.OLD.LOCK
    teacher = prior.pinned(teacher_lock)["models"][TEACHER]
    models = original["models"] | {TEACHER: teacher}
    vocab = [Path(spec["path"]) / "tokenizer.json" for spec in models.values()]
    if len({sha(path) for path in vocab}) != 1:
        raise ValueError("Code3.1 and compact controls require byte-identical tokenizers")
    tok = Tokenizer.from_file(str(vocab[0]))
    rows = []
    for item in sorted(official, key=existing.rank):
        words = source.aliases(item["text"])
        if item["task_id"] in excluded_ids or words & aliases:
            continue
        row, _ = source.author_case(item)
        if row is None:
            continue
        ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        if len(ids) > 192:
            continue
        rows.append(row | {"id": f"mbpp-test-{item['task_id']}", "input_ids": ids})
        aliases.update(words)
    if {row["source_id"] for row in rows} != EXPECTED or len(rows) != len(EXPECTED):
        raise ValueError("The CPU-audited residual MBPP cohort changed")
    filler = {"id": "b4-layout-filler", "question": "Implement a function returning an empty tuple.",
              "heading": "def empty_panel_filler():", "function": "empty_panel_filler",
              "tests": ["assert empty_panel_filler() == ()"]}
    prompt = prior.OLD.prior.code_prompt(filler)
    filler.update(prompt=prompt, input_ids=tok.encode(prompt, add_special_tokens=False).ids)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    source.fixed.reserved.write_private(CASES, rows)
    pins = (Path(__file__), Path(existing.__file__), prior.OLD.LOCK, existing.LOCK, source.mbpp.CORPUS, *vocab)
    data = {"pins": {str(path): sha(path) for path in pins}, "cases": [row["id"] for row in rows],
            "cases_sha256": sha(CASES), "assertions": sum(row["tests_n"] for row in rows), "models": models,
            "historical_file_fingerprints": history, "excluded_first_mbpp_ids": sorted(first),
            "source_revision": source.mbpp.REVISION, "source_sha256": source.mbpp.DATA_SHA256,
            "source_split": [11, 510], "filler": filler, "seed": existing.SEED, "parameters": existing.PARAMETERS,
            "stops": original["stops"], "cap": existing.CAP, "shapes": list(existing.SHAPES), "gpu": existing.GPU,
            "scope": "Complete audited residual from the official MBPP test split. The sole filler makes the final B4 call genuinely four lanes and is excluded from correctness. Full Code3.1 is the larger reference. We require the independently sealed active-discrete archive gates before exposing any result for fitting or model selection."}
    write_json(LOCK, data)
    return data


def admit_joint(plan):
    fit, reload, free = (prior.pinned(path) for path in (active.FIT, active.VERIFIED, active.FREE))
    verify(MODEL_RECEIPT, fit["pins"][str(MODEL_RECEIPT)])
    verify(active.FIT, reload["pins"][str(active.FIT)])
    verify(active.VERIFIED, free["pins"][str(active.VERIFIED)])
    required = prior.pinned(transport.REQUIREMENTS)["positions"]
    if (not fit["published"] or not reload["reload_pass"] or not free["ready_for_public"] or
            reload["positions"] != len(required) or reload["failures"] or reload["immutable_conflicts"] or
            free["B1"]["missed_required"] or free["B4"]["missed_required"]):
        raise ValueError("The archive did not independently qualify the active-discrete candidate")
    with patch.multiple(existing, LOCK=LOCK, REPORT=REPORT, JOINT=JOINT):
        registration = existing.register_joint(plan, MODEL_RECEIPT)
    proofs = {str(path): sha(path) for path in (active.FIT, active.VERIFIED, active.FREE, transport.REQUIREMENTS)}
    if not proofs.items() <= registration["pins"].items():
        if any(paths(existing.JOINT_ROLE, shape)[1].exists() for shape in existing.SHAPES):
            raise ValueError("Candidate qualification changed after scoring began")
        registration["pins"].update(proofs)
        write_json(JOINT, registration)
    return registration["model"]


def paths(role, shape):
    return WORK / f"{role}_b{shape}.json", REPORT / f"{role}_b{shape}.json"


def score(plan, models):
    verify(CASES, plan["cases_sha256"])
    scored = prior.READ(CASES)
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role, model in models.items():
            registration = JOINT if role == existing.JOINT_ROLE else LOCK
            if role == TEACHER:
                net, tok = prior.OLD.open_role(plan, role, device)
            else:
                net, tok = prior.model({"models": models}, role, device)
            if sum(p.numel() for p in net.parameters()) != model["parameters"]:
                raise ValueError("Checkpoint parameter count changed")
            for shape in plan["shapes"]:
                raw, receipt = paths(role, shape)
                if receipt.exists():
                    existing_receipt = prior.READ(receipt)
                    verify(raw, existing_receipt["raw_sha256"])
                    verify(registration, existing_receipt["registration_sha256"])
                    continue
                prompts = scored if shape == 1 else [*scored, plan["filler"]]
                if len(prompts) % shape:
                    raise ValueError("B4 may never use a partial batch")
                since = monotonic()
                print(f"Started sealed residual MBPP {role} B{shape}", flush=True)
                rows = prior.OLD.generate(net, tok, prompts, plan | {"batch": shape})
                if any(r["id"] != q["id"] or (r["finish"] == "eos") != (r["terminal"] in plan["stops"])
                       or (r["finish"] != "eos" and len(r["tokens"]) != plan["cap"])
                       for r, q in zip(rows, prompts, strict=True)):
                    raise ValueError("Native generation changed case order or true EOS status")
                torch.cuda.synchronize(device)
                metadata = {"shape": shape, "role": role, "gpu": plan["gpu"], "registration_sha256": sha(registration),
                            "n": len(scored), "physically_generated": len(prompts),
                            "inference_wall_seconds": monotonic() - since}
                payload = metadata | {"rows": rows[:len(scored)], "filler": rows[len(scored):]}
                source.fixed.reserved.write_private(raw, payload)
                write_json(receipt, metadata | {"raw_sha256": sha(raw)})
                print(f"Sealed {role} B{shape} in {metadata['inference_wall_seconds']:.1f}s", flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()


def summarize(plan, no_joint):
    with patch.multiple(existing, LOCK=LOCK, REPORT=REPORT, WORK=WORK, CASES=CASES, JOINT=JOINT, COUNTS=COUNTS,
                        SIZE=len(EXPECTED), CONTROLS=tuple(plan["models"])):
        result = existing.summarize(plan, no_joint)
    data = prior.READ(result)
    data["physical_parameters"] = {r: spec["parameters"] for r, spec in plan["models"].items()}
    if JOINT.exists():
        data["physical_parameters"][existing.JOINT_ROLE] = prior.pinned(JOINT)["model"]["parameters"]
    for role, details in data["results"].items():
        raw, _ = paths(role, 4)
        payload = prior.READ(raw)
        all_rows = payload["rows"] + payload["filler"]
        costs = [len(row["tokens"]) + int(row["terminal"] is not None) for row in all_rows]
        details["b4"]["physical_rounds_including_filler"] = sum(max(costs[i:i + 4]) for i in range(0, len(costs), 4))
        details["b4"]["physical_delivered_tokens_including_filler"] = sum(costs)
        details["b4"]["physical_prompt_tokens_including_filler"] = details["b4"]["prompt_tokens"] + len(plan["filler"]["input_ids"])
    write_json(result, data)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "controls", "joint", "compare"))
    parser.add_argument("--no-joint", action="store_true")
    cli = parser.parse_args()
    plan = freeze()
    if cli.stage == "freeze":
        print(f"Frozen {len(plan['cases'])} residual official MBPP tasks")
    elif cli.stage == "controls":
        score(plan, plan["models"])
    elif cli.stage == "joint":
        score(plan, {existing.JOINT_ROLE: admit_joint(plan)})
    else:
        print(summarize(plan, cli.no_joint))

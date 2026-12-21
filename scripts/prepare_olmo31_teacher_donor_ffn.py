"""Bridge sealed native donor replays to the last-FFN fitter."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from scripts import eval_olmo31_native_math_holdout as holdout
from scripts import fit_olmo31_teacher_donor_ffn as fit
from scripts import olmo31_teacher_donor_native_branch as native
from scripts.ifeval_run import sha, verify, write_json


PREPARED = fit.WORK / "donor_fit_cases.json"
COMPARISON = native.REPORT / "comparison.json"
BRANCH_SHA = "7b941de4658a79ff703b6ad242165acada942628c82c05eafc2d75ea0b079118"
COMPARISON_SHA = "e57e0364b8228402532aeb845c63d1958f56a42e85b022fc3f6c4ee827a6dce1"
READ = native.READ


def verified_dose(plan, group, dose, pins):
    stem = f"{group}_{dose:02}"
    receipt_path = native.REPORT / f"{stem}.json"
    receipt = READ(receipt_path)
    verify(native.LOCK, receipt["protocol_sha256"])
    raw_path = Path(receipt["raw"])
    if raw_path != native.WORK / f"{stem}.json" or raw_path.stat().st_mode & 0o777 != 0o600:
        raise ValueError("Wrong private native dose payload")
    verify(raw_path, receipt["raw_sha256"])
    raw = READ(raw_path)
    verify(native.LOCK, raw["protocol_sha256"])
    if (raw["group"], raw["shape"], raw["dose"]) != (group, native.geometry(plan, group), dose):
        raise ValueError("Frozen native dose differs from its replay geometry or ordinal")
    if [row["id"] for row in raw["rows"]] != [lane["id"] for lane in plan["lanes"][group]]:
        raise ValueError("Native dose lanes differ from the protocol")
    if [row["id"] for row in receipt["records"]] != [row["id"] for row in raw["rows"]]:
        raise ValueError("Public dose route is inconsistent with its private payload")
    if dose == 0 and (not raw["repeated_native_match"] or any(row["interventions"] for row in raw["rows"])):
        raise ValueError("Native baseline is missing paired exact replay or contains forced actions")
    pins.update({str(receipt_path): sha(receipt_path), str(raw_path): receipt["raw_sha256"]})
    return raw["rows"]


def strict_recruit(base, witness, row, dose):
    if any(witness[k] != base[k] for k in ("id", "case", "historical_control", "source_group")):
        raise ValueError("A witness changed the baseline input, role or verifier")
    edits = witness["interventions"]
    passed = witness["verdicts"] == ["pass"] * native.REPEATS
    partial = witness["assisted_prefix_verdicts"]
    qualify = bool(
        edits and "pass" not in base["verdicts"] and passed and witness["finish"] == "eos"
        and partial is not None and len(partial) == native.REPEATS and "pass" not in partial
        and len(witness["tokens"]) > edits[-1]["step"] + 1
    )
    if qualify != witness["accepted_strict"]:
        raise ValueError("A native strict admission disagrees with its raw execution evidence")
    reference = row["reference_tokens"]
    steps = [edit["step"] for edit in edits]
    if len(steps) > dose or sorted(set(steps)) != steps:
        raise ValueError("An actual native action violates its dose or step order")
    for edit in edits:
        t = edit["step"]
        if (not row["first_edit"] <= t < len(reference) or edit["selected"] == edit["native"] or
                edit["selected"] in native.BANNED or witness["tokens"][:t+1] != reference[:t+1] or
                edit["selected"] != reference[t]):
            raise ValueError("A native action does not match its full teacher history")
    return qualify


def source_evidence():
    method = fit.freeze()
    verify(native.LOCK, BRANCH_SHA)
    verify(COMPARISON, COMPARISON_SHA)
    plan, source_rows = native.source_plan()
    if plan["parent"] != method["parent"] or plan["batch"] != method["batch"] or plan["stops"] != method["stops"]:
        raise ValueError("The native recipient checkpoint or B8 geometry differs from the fitter")
    comparison = READ(COMPARISON)
    verify(native.LOCK, comparison["protocol_sha256"])
    selected_path = Path(comparison["accepted_bundle"])
    if selected_path != native.WORK / "accepted.json" or selected_path.stat().st_mode & 0o777 != 0o600:
        raise ValueError("Selected witness bundle moved outside the private protocol")
    verify(selected_path, comparison["accepted_sha256"])
    sealed = READ(selected_path)
    verify(native.LOCK, sealed["protocol_sha256"])
    accepted = sealed["accepted"]
    pins = {str(native.LOCK): BRANCH_SHA, str(COMPARISON): COMPARISON_SHA,
            str(fit.LOCK): sha(fit.LOCK), str(selected_path): comparison["accepted_sha256"],
            str(native.source.BODY): plan["private_source_sha256"], **plan["sha256_by_path"]}
    groups, baseline, winners = [], {}, set()
    for group in native.GROUPS:
        original = verified_dose(plan, group, 0, pins)
        by_dose = {dose: verified_dose(plan, group, dose, pins) for dose in plan["doses"]}
        examples = []
        for lane, (base, row) in enumerate(zip(original, source_rows[group], strict=True)):
            case = row["case"]
            case_id = case["id"]
            if base["case"] != case or base["id"] != case_id:
                raise ValueError("Exact archived prompt and verifier are required in every lane")
            choices = [(dose, records[lane]) for dose, records in by_dose.items()
                       if strict_recruit(base, records[lane], row, dose)]
            selected = base
            if choices:
                dose, selected = min(choices, key=lambda x: (len(x[1]["interventions"]),
                                                             x[1]["interventions"][-1]["step"], x[0]))
                expected = {"case": case, "group": group, "geometry": native.geometry(plan, group),
                            "lane": lane, "dose": dose, "natural": base, "witness": selected}
                if accepted.get(case_id) != expected or comparison["requests"][case_id]["selected_dose"] != dose:
                    raise ValueError("Selected donor does not match the frozen minimum-dose rule")
                winners.add(case_id)
            baseline[case_id] = base
            examples.append({"id": case_id, "input_ids": case["input_ids"],
                             **{key: selected[key] for key in ("tokens", "finish", "interventions")}})
        groups.append({"name": group, "shape": plan["groups"][group], "examples": examples})
    if len(baseline) != 12 or len(winners) != comparison["accepted_strict"] or winners != accepted.keys():
        raise ValueError("Donor counts or accepted request set changed")
    return method, plan, source_rows, baseline, {"recipient": plan["parent"], "pins": pins, "groups": groups}


def prepare():
    _method, _plan, _source_rows, _baseline, payload = source_evidence()
    with (fit.WORK / "prepare.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if PREPARED.exists():
            if PREPARED.stat().st_mode & 0o777 != 0o600 or READ(PREPARED) != payload:
                raise ValueError("Prepared evidence may not be overwritten")
        else:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=fit.WORK, delete=False) as fd:
                temporary = Path(fd.name)
                json.dump(payload, fd, indent=2, ensure_ascii=False)
                fd.write("\n")
            temporary.replace(PREPARED)
    n = sum(len(group["examples"]) for group in payload["groups"])
    k = sum(len(e["interventions"]) for group in payload["groups"] for e in group["examples"])
    print(PREPARED, sha(PREPARED), "requests", n, "edits", k, flush=True)
    return payload


def register_development(role):
    if role not in fit.ARMS:
        raise ValueError("Unknown fixed development role")
    method, plan, _, _, prepared = source_evidence()
    if PREPARED.stat().st_mode & 0o777 != 0o600 or READ(PREPARED) != prepared:
        raise ValueError("The construction input does not match the verified native bridge")
    construction_path = fit.REPORT / f"{role}.json"
    build = READ(construction_path)
    verify(fit.LOCK, build["method_sha256"])
    verify(PREPARED, build["private_source_sha256"])
    if not build["static_candidate"] or build["role"] != role:
        raise ValueError("The declared arm does not have a qualifying BF16 construction")
    verify(build["weight"], build["weight_sha256"])
    receipt_path = fit.REPORT / f"{role}_development_checkpoints.json"
    receipt = READ(receipt_path)
    verify(fit.LOCK, receipt["method_sha256"])
    verify(construction_path, receipt["construction_sha256"])
    if set(receipt["models"]) != {role}:
        raise ValueError("The physical export is not for the requested exact role")
    raw_spec = receipt["models"][role]
    if raw_spec["changed_keys"] != [method["matrix"]]:
        raise ValueError("This development arm must change only the frozen FFN matrix")
    spec = holdout.model_record(raw_spec)
    if spec["parameters"] != plan["parent"]["parameters"]:
        raise ValueError("Cannot enroll a differently sized physical model")
    for name in ("config.json", "tokenizer.json", "generation_config.json"):
        if spec["metadata"][name] != plan["parent"]["metadata"][name]:
            raise ValueError("A candidate modified the frozen native tokenizer or generation metadata")
    for name, digest in spec["shards"].items():
        verify(Path(spec["path"]) / name, digest)
    record = {
        "role": role, "model": spec, "method_sha256": sha(fit.LOCK),
        "construction_sha256": receipt["construction_sha256"], "checkpoint_receipt": str(receipt_path),
        "checkpoint_receipt_sha256": sha(receipt_path), "branch_protocol_sha256": BRANCH_SHA,
        "branch_comparison_sha256": COMPARISON_SHA, "prepared_sha256": sha(PREPARED),
        "evaluator_sha256": sha(Path(__file__)),
        "admission": {"min_genuine_new_strict": method["source_accepts_lower_bound"],
                      "max_baseline_strict_losses": 0, "requests": 12, "interventions": 0},
    }
    path = fit.REPORT / f"{role}_development_model.json"
    with (fit.WORK / f"{role}_development_register.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.exists() and READ(path) != record:
            raise ValueError("The physical development registration changed")
        if not path.exists():
            write_json(path, record)
    print(path, sha(path), flush=True)
    return record


def summarize(registry, baseline, observed, selected):
    if [row["id"] for row in observed] != list(baseline):
        raise ValueError("Development scores do not cover exactly the twelve frozen donor lanes")
    packets, new, other, lost = {}, [], [], []
    for row in observed:
        case_id = row["id"]
        base = baseline[case_id]
        if base["case"] != row["case"] or row["interventions"]:
            raise ValueError("A purported unforced development case changed the input or intervention")
        verdicts = row["verdicts"]
        if len(verdicts) != native.REPEATS or row["executed"] != (verdicts == ["pass"] * native.REPEATS):
            raise ValueError("The score does not preserve the registered isolated assertion repeats")
        if row["strict"] != (row["executed"] and row["finish"] == "eos"):
            raise ValueError("The candidate strict score disagrees with execution and natural EOS")
        if row["strict"] and not base["strict"]:
            (new if "pass" not in base["verdicts"] else other).append(case_id)
        if base["strict"] and not row["strict"]:
            lost.append(case_id)
        packets[case_id] = {
            "source_group": row["source_group"], "baseline_finish": base["finish"],
            "finish": row["finish"], "baseline_verdicts": base["verdicts"], "verdicts": verdicts,
            "baseline_strict": base["strict"], "strict": row["strict"],
            "selected_for_fit_actions": case_id in selected,
            "exact_original_tokens_and_finish": (base["tokens"], base["finish"]) == (row["tokens"], row["finish"]),
        }
    return {
        "baseline_execution": sum(k["executed"] for k in baseline.values()),
        "candidate_execution": sum(k["executed"] for k in observed),
        "baseline_strict": sum(k["strict"] for k in baseline.values()),
        "candidate_strict": sum(k["strict"] for k in observed),
        "genuine_new_strict": new, "other_new_strict": other, "baseline_strict_losses": lost,
        "admitted": (len(new) >= registry["admission"]["min_genuine_new_strict"] and
                     len(lost) <= registry["admission"]["max_baseline_strict_losses"]),
        "requests": packets,
    }


@torch.inference_mode()
def score_development(role, gpu):
    registry = register_development(role)
    reg_path = fit.REPORT / f"{role}_development_model.json"
    out = fit.REPORT / f"{role}_source.json"
    _, plan, groups, baseline, prepared = source_evidence()
    selected = {row["id"] for group in prepared["groups"] for row in group["examples"] if row["interventions"]}
    with (fit.WORK / f"{role}_development_score.lease").open("a") as role_lock:
        fcntl.flock(role_lock, fcntl.LOCK_EX)
        if out.exists():
            prior = READ(out)
            verify(reg_path, prior["registration_sha256"])
            verify(prior["private_raw"], prior["private_raw_sha256"])
            if prior["construction_sha256"] != registry["construction_sha256"]:
                raise ValueError("The stored development score belongs to another BF16 construction")
            stored = READ(prior["private_raw"])
            if summarize(registry, baseline, stored["rows"], selected) != {
                key: prior[key] for key in summarize(registry, baseline, stored["rows"], selected)
            }:
                raise ValueError("The public development score disagrees with its private observations")
            print(out, sha(out), "admitted", prior["admitted"], flush=True)
            return prior
        observed = []
        torch.backends.cuda.matmul.allow_tf32 = False
        with (fit.WORK.parent / f"cuda{gpu}.lease").open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            model, tok = native.load_model(plan, gpu, registry["model"])
            for group in native.GROUPS:
                decoder = native.branch.construct_decoder(model, native.geometry(plan, group))
                paths = native.paths(decoder, plan, group, groups[group], tok, 0)
                observed.extend(native.scores(plan, group, tok, groups[group], paths))
                del decoder
        path = fit.WORK / f"{role}_source_raw.json"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=fit.WORK, delete=False) as fd:
            temporary = Path(fd.name)
            raw = {"registration_sha256": sha(reg_path), "rows": observed}
            json.dump(raw, fd, indent=2, ensure_ascii=False)
            fd.write("\n")
        temporary.replace(path)
        result = {
            "role": role, "method_sha256": registry["method_sha256"], "registration_sha256": sha(reg_path),
            "construction_sha256": registry["construction_sha256"], "branch_protocol_sha256": BRANCH_SHA,
            "checkpoint_receipt_sha256": registry["checkpoint_receipt_sha256"],
            "private_raw": str(path), "private_raw_sha256": sha(path),
            **summarize(registry, baseline, observed, selected),
        }
        write_json(out, result)
        print(out, sha(out), result["candidate_strict"], "strict; genuine",
              result["genuine_new_strict"], "admitted", result["admitted"], flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    enroll = sub.add_parser("register-development")
    score = sub.add_parser("score-development")
    for cmd in (enroll, score):
        cmd.add_argument("--role", required=True, choices=fit.ARMS)
    score.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "register-development":
        register_development(args.role)
    else:
        score_development(args.role, args.gpu)


if __name__ == "__main__":
    main()

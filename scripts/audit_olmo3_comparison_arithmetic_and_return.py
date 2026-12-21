"""Test local executable repairs from the exact revealed native cache, with explicit foils."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_graft_semantic_releases as local
from scripts import eval_olmo3_local_comparison_transfer as panel
from scripts import report_olmo3_local_comparison_asserted as audited
from scripts.ifeval_run import sha, verify, write_json


prior, existing = panel.prior, panel.candidate
REPORT = existing.REPORT / "arithmetic_and_return"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"
PRODUCT = "comparison-transfer-product_gap_total"
OUTGOING = "comparison-transfer-bucket_outgoing_counts-forward"
SQUARE = "comparison-transfer-cross_bucket_square_score-ordered"


def revisions(key, text):
    if key.startswith(PRODUCT):
        return {
            "repair": local.exact_swap(text, (("% period == marker:", "% period == marker % period:"),)),
            "algebra": local.exact_swap(text, (("(a_val * b_val) % period == marker:",
                                               "(a_val * b_val - marker) % period == 0:"),)),
            "foil": local.exact_swap(text, (("% period == marker:", "% period == marker // period:"),)),
        }
    if key == SQUARE:
        return {
            "repair": local.exact_swap(text, (("for j in range(i + 1, n_groups):",
                                               "for j in range(n_groups):\n            if i == j:\n                continue"),)),
            "foil": local.exact_swap(text, (("for j in range(i + 1, n_groups):", "for j in range(i, n_groups):"),)),
        }
    start, marker, tail = text.partition("    result = []\n")
    _, end, suffix = tail.partition("    return result")
    if not marker or not end or not suffix.startswith("\n"):
        return {}
    right = ("    for i in range(len(groups)):\n"
             "        result.append(sum(counts.get((i, j), 0) for j in range(i + 1, len(groups))))\n")
    wrong = ("    for i in range(len(groups)):\n"
             "        result.append(sum(counts.get((j, i), 0) for j in range(i)))\n")
    return {"repair": start + marker + right + end + suffix, "foil": start + marker + wrong + end + suffix}


def freeze(gpu):
    if LOCK.exists():
        lock = prior.pinned(LOCK)
        if lock["gpu"] != gpu:
            raise ValueError("Use the same native GPU for each branch")
        return lock
    eval_plan = panel.freeze()
    if eval_plan["gpu"] != gpu:
        raise ValueError("The revealed source arms were generated on the registered GPU")
    verified = prior.pinned(audited.RESULT)
    cases = prior.READ(audited.CORRECTED)
    cases_by_id = {row["id"]: row for row in cases}
    models = {panel.BASE: eval_plan["models"][panel.BASE], existing.ROLE: prior.READ(existing.MODEL)}
    tokenizer = Tokenizer.from_file(str(Path(models[panel.BASE]["path"]) / "tokenizer.json"))
    plan = {"pins": {str(path): sha(path) for path in (Path(__file__), Path(local.__file__), panel.LOCK, panel.JOIN,
                audited.RESULT, audited.CORRECTED, existing.MODEL, existing.FREE)},
            "gpu": gpu, "models": models, "cap": 256, "stops": eval_plan["stops"], "max_rank": 8,
            "max_gap": 3.0, "doses": [1, 2, 4], "entries": [], "skipped": [],
            "scope": "Only four known failures from the already revealed, assertion-rescored cohort. Validate "
                     "closed corrected and incorrect continuations by real assertions before running. Native "
                     "role and exact source batch; release immediately at budget, first rank/gap failure, or "
                     "natural EOS. No prospective test prompts or outcomes. Incorrect code is only a local foil."}
    for role, selected in ((panel.BASE, [f"{PRODUCT}-forward", f"{PRODUCT}-ordered", SQUARE]),
                           (existing.ROLE, [OUTGOING])):
        for shape in eval_plan["shapes"]:
            name = f"{role}_b{shape}.json"
            receipt, raw = panel.REPORT / name, panel.WORK / name
            evidence = prior.READ(receipt)
            verify(raw, evidence["raw_sha256"])
            verify(panel.LOCK if role == panel.BASE else panel.JOIN, evidence["registration_sha256"])
            plan["pins"][str(receipt)] = sha(receipt)
            predictions = {row["id"]: row for row in prior.READ(raw)["rows"]}
            rescored = {row["id"]: row for row in verified["per_case"][role][f"B{shape}"]}
            for key in selected:
                case, old = cases_by_id[key], predictions[key]
                if rescored[key]["strict"] or old["terminal"] not in plan["stops"]:
                    raise ValueError("A targeted source must have been a verified natural execution failure")
                text = tokenizer.decode(old["tokens"], skip_special_tokens=False)
                variants = revisions(key, text)
                mutable = set(prior.pinned(existing.REQUIREMENTS)["editable"])
                words = {}
                for tag, value in variants.items():
                    if value is None:
                        continue
                    target = local.encode_continuation(tokenizer, old["tokens"], value, old["terminal"])
                    passed = prior.OLD.score(case, tokenizer, case["input_ids"], target, set(plan["stops"]))["strict"]
                    if passed != (tag != "foil"):
                        continue
                    words[tag] = target
                    for kind, a, b, c, d in SequenceMatcher(None, old["tokens"], target[:-1], autojunk=False).get_opcodes():
                        if kind != "equal":
                            mutable.update(old["tokens"][a:b])
                            mutable.update(target[c:d])
                if not {"repair", "foil"} <= words.keys():
                    plan["skipped"].append({"id": key, "shape": shape, "reason": "no full executable local pair"})
                    continue
                batch, lane = local.bridge.group(cases, key)
                plan["entries"].append({"id": key, "batch": batch, "lane": lane, "role": role, "shape": shape,
                                        "mutable": sorted(mutable), "tokens": local.bridge.tokens(old), "targets": words})
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    finished = []
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in plan["models"]:
            net, tokenizer = prior.model(plan, role, device)
            for case in (row for row in plan["entries"] if row["role"] == role):
                native = local.bridge.generate(net, tokenizer, plan, case, case["shape"], all_lanes=True)
                if native["tokens"] != case["tokens"]:
                    raise ValueError("The exact original native program does not repeat")
                alternatives = {}
                for tag, candidate in case["targets"].items():
                    prefix, suffix = local.bridge.compatible_segments(case["tokens"], candidate, tokenizer)
                    trials = []
                    for budget in plan["doses"]:
                        settings = plan | {"mutable": case["mutable"]}
                        observed = local.bridge.generate(net, tokenizer, settings, case, case["shape"],
                                                         bridge=(prefix, suffix, budget, None))
                        trials.append(observed | {"budget": budget})
                        if observed["strict"] or len(observed["forced_steps"]) < budget:
                            break
                    alternatives[tag] = trials
                finished.append({"id": case["id"], "role": role, "shape": case["shape"], "native": native,
                                 "alternatives": alternatives})
                print(case["id"], case["shape"],
                      {name: [(len(x["forced_steps"]), x["strict"], x["blocker"]) for x in trials]
                       for name, trials in alternatives.items()}, flush=True)
            del net
            torch.cuda.empty_cache()
    report = {"pins": {str(LOCK): sha(LOCK)}, "results": finished, "skipped": plan["skipped"]}
    write_json(OUTCOME, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=panel.GPU)
    args = parser.parse_args()
    plan = freeze(args.gpu)
    print("registered", [(r["id"], r["shape"], list(r["targets"])) for r in plan["entries"]],
          "skips", plan["skipped"], flush=True)
    run(plan)

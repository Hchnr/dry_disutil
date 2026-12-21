"""Verify free native decoding and score a separately authored program cohort."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import olmo3_native_margin_fit as repair
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


ARCHIVE = prior.REPORT
REGISTRATION = repair.REPORT / "fresh_registration.json"
FREE = repair.REPORT / "archived_free_b4.json"
LAYOUT = repair.REPORT / "layout_audit.json"
ROLES = (prior.PARENT, prior.MIDPOINT, prior.FITTED, repair.ROLE)
FAMILIES = ("carry", "residue")
STRATA = ("paraphrase", "substantive")


class LayoutReplay(prior.Replay):
    def __init__(self, *args):
        super().__init__(*args)
        self.audit = []

    def capture(self, module, args, result):
        super().capture(module, args, result)
        hidden = args[0]
        stride = torch.empty_strided(hidden.shape, hidden.stride(), dtype=hidden.dtype, device=hidden.device)
        variants = {"same_view": hidden.detach(), "ordinary_clone": hidden.clone(), "copy_with_original_stride": stride.copy_(hidden)}
        expected_top = result.argmax(dim=-1)
        metrics = {}
        for name, value in variants.items():
            observed = module.forward(value)
            difference = (observed.float() - result.float()).abs()
            metrics[name] = {"stride": list(value.stride()), "changed_logits": int(difference.count_nonzero()),
                             "max_abs": float(difference.max()), "changed_greedy": int((observed.argmax(dim=-1) != expected_top).sum())}
        self.audit.append({"offset": self.offset, "input_shape": list(hidden.shape), "stride": list(hidden.stride()),
                           "logits": result.numel(), "variants": metrics})


def audit_layout(previous, device):
    if LAYOUT.exists():
        return prior.pinned(LAYOUT)
    repair.REPORT.mkdir(parents=True, exist_ok=True)
    net, _ = prior.model(previous, prior.CHILD, device)
    ids = torch.tensor(previous["edited"], device=device)
    results = []
    with patch.object(prior, "Replay", LayoutReplay):
        for batch in previous["calibration"]:
            rows = [r | {"target": r["target"][:6] + r["target"][-1:]} for r in batch["rows"]]
            replay, width = prior.replay_batch(net, previous, rows, ids)
            results.append({"cohort": batch["cohort"], "batch_size": len(rows), "prefill_width": width,
                            "ids": [row["id"] for row in rows], "positions": replay.audit})
            print("stride A/A", len(rows), width, replay.audit[0], flush=True)
    previous_attempt = ARCHIVE / "native_margin" / "protocol.json"
    sources = [Path(__file__), prior.LOCK, Path(prior.__file__)]
    if previous_attempt.exists():
        sources.append(previous_attempt)
    output = {"pins": {str(path): sha(path) for path in sources}, "gpu": device.index,
              "scope": "Archived input batches and six subsequent token boundaries. The final forced EOS is a probe bound.",
              "same_weights_and_values": True, "batches": results}
    write_json(LAYOUT, output)
    return output


def models(previous):
    return previous["models"] | {role: prior.READ(parent / f"{role}.json") for role, parent in
                                 ((prior.MIDPOINT, ARCHIVE), (prior.FITTED, ARCHIVE), (repair.ROLE, repair.REPORT))}


def verify_free(previous, device):
    if FREE.exists():
        data = prior.pinned(FREE)
        if data["gpu"] != device.index:
            raise ValueError("Free replay must be paired on the registered fit GPU")
        return data
    checked = prior.pinned(repair.VERIFIED)
    if not checked["reload_b4_pass"] or checked["gpu"] != device.index:
        raise ValueError("Free verification requires the complete same-GPU reloaded margin pass")
    source = prior.cross.freeze()
    available = {row["id"]: row for cohort in prior.COHORTS for row in
                 (source["old_repairs"] if cohort == "old_repairs" else source["sets"][cohort])}
    batches = [batch["rows"] for batch in previous["calibration"]]
    sizes = [len(batch) for batch in batches]
    if any(size != previous["batch"] for size in sizes[:-1]):
        raise ValueError("Flattening would change the original B4 grouping")
    records = [entry for batch in batches for entry in batch]
    cases = [available[entry["id"]] for entry in records]
    if any(q["input_ids"] != r["input_ids"] for q, r in zip(cases, records, strict=True)):
        raise ValueError("Archived prompt IDs no longer match")
    net, tok = prior.model(previous | {"models": models(previous)}, repair.ROLE, device)
    outputs = prior.OLD.generate(net, tok, cases, previous)
    recovered = []
    for row, target in zip(outputs, records, strict=True):
        if row["id"] != target["id"]:
            raise ValueError("Native decoding changed registered case order")
        if target["kind"] == "filler":
            continue
        emitted = row["tokens"] + ([row["terminal"]] if row["terminal"] is not None else [])
        recovered.append({"id": row["id"], "kind": target["kind"], "strict": row["strict"],
                          "correct": row["correct"], "finish": row["finish"], "emitted_tokens": len(emitted),
                          "exact_archived_actions": emitted == target["target"]})
    preserved = [row for row in recovered if row["kind"] == "preserve"]
    if len(preserved) != 17:
        raise ValueError("Unexpected protected-path count")
    raw = repair.WORK / "archived_free_b4.json"
    write_json(raw, {"gpu": device.index, "rows": outputs})
    sources = (Path(__file__), repair.VERIFIED, repair.REPORT / f"{repair.ROLE}.json", prior.LOCK)
    result = {"pins": {str(path): sha(path) for path in sources}, "gpu": device.index, "cases_generated": len(outputs),
              "raw_sha256": sha(raw), "all_successes_retained": all(row["strict"] for row in preserved),
              "paths": recovered, "protected": len(preserved), "protected_strict": sum(row["strict"] for row in preserved),
              "exact_original_paths": sum(row["exact_archived_actions"] for row in recovered)}
    write_json(FREE, result)
    print("archived free", {k: result[k] for k in ("protected_strict", "exact_original_paths", "all_successes_retained")}, flush=True)
    return result


def register(previous, gpu):
    if REGISTRATION.exists():
        data = prior.pinned(REGISTRATION)
        if data["gpu"] != gpu:
            raise ValueError("Fresh arms must run on the same registered GPU")
        return data
    free = prior.pinned(FREE)
    if not free["all_successes_retained"]:
        raise ValueError("Free archive protection failed and the independent cohort remains unopened")
    prior.pinned(repair.VERIFIED)
    from scripts import olmo3_native_margin_holdout as fixture

    archive = prior.cross.freeze()
    last = prior.pinned(ARCHIVE / "holdout_registration.json")
    known = [q for cohort in prior.COHORTS for q in
             (archive["old_repairs"] if cohort == "old_repairs" else archive["sets"][cohort])] + last["cases"]
    seen_ids = {q["id"] for q in known}
    seen_functions = {q["function"] for q in known}
    seen_prompts = {q["prompt"] for q in known}
    tok_path = Path(previous["models"][prior.PARENT]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    cases = []
    for row in fixture.HOLDOUT:
        prompt = prior.OLD.prior.code_prompt(row)
        if row["id"] in seen_ids or row["function"] in seen_functions or prompt in seen_prompts:
            raise ValueError(f"Fresh case overlaps a registered case: {row['id']}")
        outcome, reason = prior.CORE.panel.program_score(row, row["reference"])
        if not outcome or len(set(row["tests"])) < 6:
            raise ValueError(f"New reference failed production assertions for {row['id']}: {reason}")
        case = {key: row[key] for key in ("id", "function", "family", "stratum", "heading", "tests")}
        cases.append(case | {"prompt": prompt, "input_ids": tokenizer.encode(prompt, add_special_tokens=False).ids})
        seen_ids.add(row["id"])
        seen_functions.add(row["function"])
        seen_prompts.add(prompt)
    expected = Counter({(family, stratum): 5 for family in FAMILIES for stratum in STRATA})
    expected["retention", "control"] = 12
    if Counter((q["family"], q["stratum"]) for q in cases) != expected:
        raise ValueError("Unexpected fresh target or unrelated retention count")
    sources = (Path(__file__), Path(prior.__file__), Path(fixture.__file__), prior.LOCK, repair.FIT, repair.VERIFIED, FREE,
               ARCHIVE / f"{prior.MIDPOINT}.json", ARCHIVE / f"{prior.FITTED}.json", repair.REPORT / f"{repair.ROLE}.json")
    data = {"pins": {str(path): sha(path) for path in sources}, "roles": list(ROLES), "gpu": gpu, "cases": cases,
            "batch": previous["batch"], "cap": previous["cap"],
            "outcomes": "Strict isolated pass AND natural EOS. Also EOS, delivered tokens including EOS, "
                        "fixed-B4 decode rounds, first closed fence and repeated suffix at cap. "
                        "Report paired bootstrap by group against approximate, midpoint and parent."}
    write_json(REGISTRATION, data)
    return data


def evaluate(previous, device):
    # Register against the original report paths before redirecting the shared scorer.
    registered = register(previous, device.index)
    plan = previous | {"models": models(previous)}
    with patch.multiple(prior, REPORT=repair.REPORT, WORK=repair.WORK, REGISTRATION=REGISTRATION,
                        register=lambda *_args: registered):
        prior.score(plan, "fresh", device)


def summarize():
    plan = prior.pinned(REGISTRATION)
    rows_by_role = {}
    sources = [REGISTRATION]
    for role in plan["roles"]:
        path = repair.WORK / f"fresh_{role}.json"
        receipt = repair.REPORT / path.name
        meta = prior.READ(receipt)
        verify(path, meta["raw_sha256"])
        verify(REGISTRATION, meta["source_sha256"])
        if meta["role"] != role or meta["gpu"] != plan["gpu"]:
            raise ValueError("Fresh arm does not match its registered model or device")
        rows_by_role[role] = prior.READ(path)["rows"]
        if [r["id"] for r in rows_by_role[role]] != [q["id"] for q in plan["cases"]]:
            raise ValueError("Fresh outcomes are out of registered item order")
        sources.append(receipt)
    groups = {"all": [q["id"] for q in plan["cases"]]}
    for family in (*FAMILIES, "retention"):
        groups[family] = [q["id"] for q in plan["cases"] if q["family"] == family]
        if family in FAMILIES:
            for stratum in STRATA:
                groups[f"{family}/{stratum}"] = [q["id"] for q in plan["cases"]
                                                  if (q["family"], q["stratum"]) == (family, stratum)]
    result = {"pins": {str(path): sha(path) for path in sources}, "gpu": plan["gpu"], "groups": {}, "cases": {}}
    for label, ids in groups.items():
        group = {role: [r for r in rows if r["id"] in ids] for role, rows in rows_by_role.items()}
        result["groups"][label] = {"counts": {role: prior.totals(rows) for role, rows in group.items()},
                                     "native_vs": {role: prior.paired(group[role], group[repair.ROLE]) for role in ROLES[:-1]}}
    for role, rows in rows_by_role.items():
        costs = [r["actual_generated_tokens"] for r in rows]
        result["groups"]["all"]["counts"][role]["fixed_b4_decode_rounds"] = sum(
            max(costs[i:i + plan["batch"]]) for i in range(0, len(costs), plan["batch"]))
        result["cases"][role] = [{key: row[key] for key in ("id", "family", "stratum", "strict", "correct", "finish",
                                                            "actual_generated_tokens", "closed_fence", "cap_repeated_motif")}
                                  for row in rows]
    write_json(repair.REPORT / "paired_fresh.json", result)
    print("all fresh pairs", result["groups"]["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("layout", "free", "fresh", "summarize"))
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize()
        return
    previous = prior.freeze()
    with prior.gpu_lease(args.gpu) as device:
        if args.stage == "layout":
            audit_layout(previous, device)
        elif args.stage == "free":
            verify_free(previous, device)
        else:
            evaluate(previous, device)


if __name__ == "__main__":
    main()

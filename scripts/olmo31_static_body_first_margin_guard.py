"""Restore the least costly wide Q/K route that protects composed arithmetic openings."""

import argparse
import fcntl
import gc
import hashlib
import itertools
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import olmo31_static_body_sensitive_compact as source
from scripts import report_olmo31_static_body_sensitive_compact as release
from scripts.ifeval_run import sha, verify, write_json


READ, GROUPS, overlay = source.READ, source.GROUPS, source.overlay
held = source.held
REPORT = source.REPORT / "first_margin_guard"
WORK = source.WORK / REPORT.name
ROLE = "math_forward_static_first_margin_guard"
OUT, LOCK, PATHS = WORK / ROLE, REPORT / "protocol.json", WORK / "fresh_trajectories.json"


def freeze():
    if LOCK.exists():
        result = READ(LOCK)
        for file, h in result["pins"].items():
            verify(Path(file), h)
        return result
    old = source.freeze()
    evidence = source.REPORT / "selection.json"
    screened = READ(evidence)
    verify(source.LOCK, screened["protocol_sha256"])
    if screened["selected"] is not None or (source.REPORT / "physical_audit.json").exists():
        raise ValueError("Expected the first prompt-margin qualification miss")
    source_lock = source.held.LOCK
    held = READ(source.held.ROWS)
    old_public = READ(source_lock)
    old_archive = READ(source.held.source.CASES)
    used = {r["id"] for parts in old["development"].values() for v in parts.values() for r in v}
    used |= {r["id"] for r in held[GROUPS[0]]} | {r["id"] for r in old_archive[GROUPS[0]]} | set(old_public["excluded"])
    corpus = Path("data/diagnostics/gsm8k.jsonl")
    rows = [r for l in corpus.read_text().splitlines() for r in (json.loads(l),)
            if r["id"] not in used and not source.held.source.EXCLUDED.search(r["question"])]
    rows.sort(key=lambda q: hashlib.sha256(("olmo31-fresh-guard-generalization-v1/" + q["id"]).encode()).digest())
    tok = Tokenizer.from_file(str(Path(old["dense_static"]["path"]) / "tokenizer.json"))
    data = {}
    for group in GROUPS:
        cases = []
        for q in rows[:8]:
            text = ("Solve the following math problem step by step. Give the exact final value on a separate "
                    "line headed Answer:.\n\n" + q["question"] + "\n") if group == GROUPS[0] else (
                        q["question"] + "\n\nShow the calculations needed to solve this problem. On the last line "
                        "write Answer: followed by the exact final number.\n")
            cases.append({"id": q["id"], "input_ids": tok.encode(text, add_special_tokens=False).ids})
        data[group] = cases
    support = screened["prespecified_grid"]["1.65"]["layers"]
    files = (Path(__file__), source.LOCK, source.REPORT / "selection.json", source.REPORT / "development_capture.json",
             source.PATHS, source.REPORT / "independent_gates.json", corpus)
    p = old | {"pins": old["pins"] | {str(k): sha(k) for k in files}, "development": {"fresh_guard": data},
               "starting_layers": support, "first_refits": ["layer_fit", "combination_fit"],
               "second_qualification": ["fresh_guard"],
               "scope": "The original 1.65% budget composition failed at an opening on separate development histories. "
                        "Use its fixed joint support and enumerate single wide Q/K layer restorations. The development "
                        "archives are allowed to localize the opening mismatch. Require all native B8 prefill first-choice "
                        "tokens and all teacher-forced same-shape openings on original two partitions. Choose the most "
                        "physical single restoration meeting both, then check the original continuation bounds on eight "
                        "new IDs from both views. If no single intervention qualifies, compare paired restorations with "
                        "the same first-position constraints. No restoration may reduce the physical effect below 1%. "
                        "Only restoration-count at equal physical savings may break a tie. If the largest qualifying "
                        "combination fails fresh development, stop without opening old independent 48."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def native_inputs(plan, splits):
    blocks = []
    for key, pane in splits.items():
        for group, rows in pane.items():
            if len(rows) != 8:
                raise ValueError("The native first-position audit expects eight retained physical lanes")
            blocks.append((key, group, [r["id"] for r in rows], [r["input_ids"] for r in rows]))
    return blocks


def first_checks(dec, blocks):
    out = []
    for _, _, _, d in blocks:
        out.append(dec.prefill(d, list(range(8))).float())
    return out


def track_first(a, b, blocks):
    changed = []
    for before, after, (part, group, ids, _) in zip(a, b, blocks, strict=True):
        choices, y = before.argmax(-1), after.argmax(-1)
        for j in (choices != y).nonzero().flatten().tolist():
            changed.append({"partition": part, "view": group, "case": ids[j], "expected": int(choices[j]), "output": int(y[j]),
                            "old_gap_between_two_choices": float(before[j, choices[j]] - before[j, y[j]]),
                            "new_gap_between_two_choices": float(after[j, choices[j]] - after[j, y[j]])})
    return changed


def numerical_opening(ref, alt, cases):
    return sum(int(torch.count_nonzero(a.argmax(-1)[h == 0] != b.argmax(-1)[h == 0]))
               for a, b, (_, _, _, _, h) in zip(ref, alt, cases, strict=True))


@torch.inference_mode()
def select(plan, device):
    earlier = READ(source.PATHS)
    fresh = READ(PATHS)
    s = READ(REPORT / "development_capture.json")
    verify(LOCK, s["protocol_sha256"])
    verify(PATHS, s["raw_sha256"])
    net = source.dense(plan, device)
    bank = source.banks(plan, device)
    native = native_inputs(plan, earlier)
    fresh_native = native_inputs(plan, fresh)
    maximum = (max(len(seq) for _, _, _, inp in native + fresh_native for seq in inp) + 63) // 64 * 64
    with decoder_layer_rope():
        dec = FixedShapeDecoder(net, batch=8, max_prompt=maximum, context=maximum + 320)
    baseline = first_checks(dec, native)
    sample = [q for panel in earlier.values() for q in source.inputs(panel, device)]
    staged = source.logs(net, sample)
    starting = plan["starting_layers"]
    protected = {}
    total = plan["dense_static"]["parameters"]
    selected = None
    for removed in (0, 1, 2):
        candidates = []
        for restore in itertools.combinations(starting, removed):
            layers = [i for i in starting if i not in restore]
            cut = source.remove_count(bank, layers)
            if 100 * cut < total:
                continue
            with source.install(net, bank, layers):
                flags = track_first(baseline, first_checks(dec, native), native)
                # The recorded SDPA trajectory differs from production decode shape; both must be preserved.
                replay = numerical_opening(staged, source.logs(net, sample), sample) if not flags or removed == 0 else None
            label = ",".join(map(str, restore)) if restore else "unchanged_failed_composition"
            protected[label] = {"wide_restored": list(restore), "layers": layers, "saved_parameters": cut,
                                "native_prefill_flips": flags, "teacher_forced_opening_flips": replay}
            if removed > 0 and not flags and replay == 0:
                candidates.append(protected[label])
            print("composed opening restoration", label, len(flags), replay, cut, flush=True)
        if candidates:
            selected = max(candidates, key=lambda x: x["saved_parameters"])
            break
    if selected is not None:
        gold_open = first_checks(dec, fresh_native)
        complete = source.inputs(fresh["fresh_guard"], device)
        gold = source.logs(net, complete)
        with source.install(net, bank, selected["layers"]):
            altered = first_checks(dec, fresh_native)
            record = source.compare(gold, source.logs(net, complete), complete)
        flags = track_first(gold_open, altered, fresh_native)
        qualified = (not flags and record["first_token_flips"] == 0 and record["token_flips"] <= .02 * record["positions"]
                     and record["mean_kl"] <= .002 and record["mean_choice_worst_document"] <= .025)
        selected = selected | {"fresh_prefill_flips": flags, "fresh_teacher_forced": record,
                               "fresh_passes": qualified, "parameters_removed": selected["saved_parameters"]}
    winner = selected if selected and selected["fresh_passes"] else None
    write_json(REPORT / "selection.json", {"protocol_sha256": sha(LOCK), "fresh_trajectories_sha256": sha(PATHS),
               "restorations": protected, "fresh_tested": selected, "selected": winner})
    if winner:
        cold = {i: {s: (w.cpu(), g.cpu(), opt) for s, (w, g, opt) in bank[i].items()} for i in winner["layers"]}
        del net, bank, dec
        gc.collect()
        torch.cuda.empty_cache()
        source.export(plan, cold, winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "select", "report", *GROUPS, "code", "signature"))
    parser.add_argument("--device", type=int, choices=(4, 5), default=5)
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "report":
        with patch.multiple(release, REPORT=REPORT, GATE=REPORT / "independent_gates.json", trial=sys.modules[__name__]):
            release.report(plan)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        lease = overlay.author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.device}.lease"
        with lease.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "capture":
                with patch.multiple(source, REPORT=REPORT, PATHS=PATHS, LOCK=LOCK):
                    source.capture(plan, device)
            elif args.stage == "select":
                actual_export = source.export
                def alternate_export(p, bank, winner):
                    with patch.multiple(source, REPORT=REPORT, LOCK=LOCK, WORK=WORK, OUT=OUT):
                        actual_export(p, bank, winner)
                with patch.object(source, "export", alternate_export):
                    select(plan, device)
            else:
                with patch.multiple(source, REPORT=REPORT, LOCK=LOCK, WORK=WORK, OUT=OUT, ROLE=ROLE):
                    source.evaluate(plan, device, args.stage)

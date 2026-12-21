"""Post hoc aggregate arithmetic transitions and verified changed readout rows."""

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from safetensors import safe_open

from scripts import eval_olmo31_arithmetic_transfer_holdout as second
from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts.ifeval_run import sha, write_json

READOUT = Path("reports/delta_geometry/olmo31_verified_stub_branch/readout")
REPORT = READOUT / "competition_guard"
OUT = REPORT / "math_comparison_diagnostic.json"
BASE = "role_readout_fit_compact"
PROGRAM = "program_body_compact"
WEIGHTED = "program_competition_guard_compact"
EUCLIDEAN = "program_expanded_euclidean_compact"
ROLES = (BASE, PROGRAM, WEIGHTED, EUCLIDEAN)
AUDITS = {
    PROGRAM: READOUT / "compact" / "physical_audit.json",
    WEIGHTED: REPORT / "program_competition_guard" / "physical_audit.json",
    EUCLIDEAN: REPORT / "program_expanded_euclidean" / "physical_audit.json",
}
HEAD = "lm_head.weight"


def collect(panel):
    p = panel.freeze()
    bank = native.read(panel.ROWS)
    ids = [q["id"] for q in bank[native.GROUPS[0]]]
    if len(ids) != 36 or len(set(ids)) != 36 or any([q["id"] for q in bank[g]] != ids for g in native.GROUPS):
        raise ValueError("Expected both phrasings of the same 36 frozen tasks")
    observed, models, pins = {}, {}, {str(panel.LOCK): sha(panel.LOCK)}
    with patch.multiple(native, REPORT=panel.REPORT, WORK=panel.WORK, LOCK=panel.LOCK, ROWS=panel.ROWS):
        for role in ROLES:
            models[role], registered = native.model_for(p, role)
            if role not in p["models"]:
                reg = panel.REPORT / role / "model.json"
                pins[str(reg)] = registered
            observed[role] = {}
            for group in native.GROUPS:
                for start in range(0, len(ids), p["batch"]):
                    expected = ids[start : start + p["batch"]]
                    batch = native.read_result(role, group, start, registered, expected)
                    path, _ = native.packet_paths(role, group, start)
                    pins[str(path)] = sha(path)
                    for q in batch:
                        if q["strict"] != (q["correct"] and q["finish"] == "eos"):
                            raise ValueError("A recorded strict label changed")
                        observed[role][group, q["id"]] = q
    families = {q["id"]: q["family"] for q in bank[native.GROUPS[0]]}
    return p, observed, families, models, pins


def head_file(spec):
    if list(spec["shards"]) != ["model.safetensors"]:
        raise ValueError("This diagnostic expects the immutable single-file compact models")
    return Path(spec["path"]) / "model.safetensors"


def byteview(tensor):
    if tensor.dtype != torch.bfloat16:
        raise ValueError("The readout no longer has native BF16 storage")
    return tensor.view(torch.uint8).contiguous().numpy().tobytes()


def row_digests(models):
    """The physical audits prove a common base and no writes outside registered rows."""
    pins = {}
    audit = {role: native.read(path) for role, path in AUDITS.items()}
    parent_heads = {d["matched_full_pre_overlay_head_sha256"] for d in audit.values()}
    if len(parent_heads) != 1 or len({m["metadata"]["config.json"] for m in models.values()}) != 1:
        raise ValueError("The four models do not share the audited compact topology and parent head")
    inspected = set.union(*({q["row"] for q in d["exact_changed_rows"]} for d in audit.values()))
    digests = {}
    with safe_open(head_file(models[BASE]), framework="pt", device="cpu") as reader:
        view = reader.get_slice(HEAD)
        shape = view.get_shape()
        head_hash = hashlib.sha256()
        for start in range(0, shape[0], 1024):
            head_hash.update(byteview(view[start : start + 1024]))
        if head_hash.hexdigest() not in parent_heads:
            raise ValueError("Loaded reference head failed the audited pre-overlay SHA")
        digests[BASE] = {i: hashlib.sha256(byteview(view[i : i + 1])).hexdigest() for i in inspected}
    for role, d in audit.items():
        spec = models[role]
        path = AUDITS[role]
        if (
            d["changed_tensor"] != HEAD
            or d["checkpoint"] != spec["path"]
            or d["model_sha256"] != spec["shards"]["model.safetensors"]
            or d["physical_parameters"] != spec["parameters"]
        ):
            raise ValueError("Physical audit does not match the evaluated artifact")
        pins[str(path)] = sha(path)
        declared = {q["row"]: q for q in d["exact_changed_rows"]}
        with safe_open(head_file(spec), framework="pt", device="cpu") as reader:
            view = reader.get_slice(HEAD)
            if view.get_shape() != shape:
                raise ValueError("A compact runtime changed the output-head layout")
            digests[role] = {i: hashlib.sha256(byteview(view[i : i + 1])).hexdigest() for i in inspected}
        for i in inspected:
            old, new = digests[BASE][i], digests[role][i]
            if i in declared:
                q = declared[i]
                if (old, new, old != new) != (
                    q["source_bf16_sha256"],
                    q["written_bf16_sha256"],
                    q["changed"],
                ):
                    raise ValueError("A BF16 output row no longer matches the physical audit")
            elif old != new:
                raise ValueError("Unexpected BF16 delta on another variant's editable row")
    deltas = {
        (a, b): {i for i in inspected if digests[a][i] != digests[b][i]} for a, b in combinations(ROLES, 2)
    }
    return deltas, pins, head_hash.hexdigest()


def first_decision(a, b, stops):
    old, new = a["tokens"], b["tokens"]
    for i, (left, right) in enumerate(zip(old, new, strict=False)):
        if left != right:
            return i, (left,), (right,), "two_content_tokens"
    if len(old) != len(new):
        i = min(len(old), len(new))
        if (len(old) == i and a["finish"] != "eos") or (len(new) == i and b["finish"] != "eos"):
            return i, (), (), "unrecorded_stop"
        return i, tuple(old[i : i + 1]) or stops, tuple(new[i : i + 1]) or stops, "eos_against_content"
    if a["finish"] != b["finish"]:
        return len(old), (), (), "unrecorded_stop"
    return None


def aggregate(observed, keys, deltas, stops):
    counts = {r: sum(observed[r][k]["strict"] for k in keys) for r in ROLES}
    recovery = {}
    for role in ROLES[2:]:
        table = Counter()
        for key in keys:
            a, p, g = (observed[r][key]["strict"] for r in (BASE, PROGRAM, role))
            if a and not p:
                table["old_losses"] += 1
                table["old_losses_recovered"] += g
            elif a and p:
                table["formerly_preserved"] += 1
                table["formerly_preserved_now_lost"] += not g
            elif p:
                table["old_gains"] += 1
                table["old_gains_retained"] += g
            else:
                table["formerly_both_failing"] += 1
                table["newly_passing_from_both_failing"] += g
        recovery[role] = dict(table)
    comparisons = {}
    for (left, right), edited in deltas.items():
        stats = {name: Counter() for name in ("changed_strict", "unchanged_strict", "all")}
        offsets = []
        for key in keys:
            a, b = observed[left][key], observed[right][key]
            gain, loss = b["strict"] > a["strict"], b["strict"] < a["strict"]
            bucket = stats["changed_strict" if gain or loss else "unchanged_strict"]
            first = first_decision(a, b, stops)
            for table in (bucket, stats["all"]):
                table["pairs"] += 1
                table["gains"] += gain
                table["losses"] += loss
                if first is None:
                    table["identical_tokens_and_stop"] += 1
                    continue
                pos, old, new, kind = first
                table["diverged"] += 1
                table[kind] += 1
                table["any_operand_on_changed_row"] += bool(edited.intersection((*old, *new)))
            if first is not None:
                offsets.append(pos)
        comparisons[f"{right}_vs_{left}"] = {
            "changed_head_rows": len(edited),
            "first_offset_0based_median": median(offsets) if offsets else None,
            **{name: dict(values) for name, values in stats.items()},
        }
    return {"wordings": len(keys), "strict": counts, "recovery": recovery, "comparisons": comparisons}


def main():
    packages = {"fourth": collect(fourth), "older_second": collect(second)}
    models = packages["fourth"][3]
    if models != packages["older_second"][3]:
        raise ValueError("The two panels must compare the same physical weights")
    deltas, audit_pins, parent_head = row_digests(models)
    report = {
        "script_sha256": sha(Path(__file__)),
        "physical_audit_pins": audit_pins,
        "base_head_sha256": parent_head,
        "panels": {},
        "scope": "Post hoc evaluation. Pair strict labels by underlying task and wording and retain the frozen scores. "
        "A recovered loss was strict under original fit and failed under the old program. A newly lost "
        "preservation was strict under both earlier arms and failed under the new candidate. "
        "First-divergence output operands use exact pairwise BF16-changed rows with zero-based generated "
        "offsets. On a proper prefix ending in EOS, the evaluator archives the stop reason and excludes "
        "the actual EOS id, so all possible EOS IDs are considered. No candidate selection or fitting.",
    }
    for name, (protocol, observed, families, _, pins) in packages.items():
        stops = tuple(protocol["stops"])
        if any(rows.intersection(stops) for rows in deltas.values()):
            raise ValueError("An edited stop row would make an archived EOS-only decision ambiguous")
        keys = list(observed[BASE])
        panel = {"pins": pins, "all": aggregate(observed, keys, deltas, stops)}
        panel["by_wording"] = {
            g: aggregate(observed, [key for key in keys if key[0] == g], deltas, stops) for g in native.GROUPS
        }
        panel["by_stratum"] = {
            label: aggregate(
                observed, [key for key in keys if families[key[1]] in spec["families"]], deltas, stops
            )
            for label, spec in protocol.get("strata", {}).items()
        }
        report["panels"][name] = panel
    write_json(OUT, report)
    print(
        json.dumps(
            {
                k: {"strict": v["all"]["strict"], "recovery": v["all"]["recovery"]}
                for k, v in report["panels"].items()
            }
        ),
        flush=True,
    )
    print(str(OUT), sha(OUT), flush=True)


if __name__ == "__main__":
    main()

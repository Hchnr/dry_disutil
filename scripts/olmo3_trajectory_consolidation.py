"""Consolidate twelve BF16 readout rows against archived native completions."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import fit_olmo3_cross_prompt_action_transfer as shared
from scripts import fit_olmo3_cross_prompt_radius_audit as radius
from scripts import olmo3_cross_prompt_action_transfer as cross
from scripts import olmo3_execution_panel_fit as solver
from scripts.ifeval_run import sha, verify, write_json


OLD = cross.old
CORE = OLD.prior.CORE
READ = cross.READ
REPORT = cross.REPORT / "trajectory_consolidation"
WORK = cross.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
REGISTRATION = REPORT / "holdout_registration.json"
HEAD = OLD.prior.READOUT
COHORTS = ("holdout", "support", "old_repairs")
PARENT, CHILD, MIDPOINT, FITTED = cross.PRIOR, "family_guarded", "midpoint", "consolidated"
CLOSED_FENCE = re.compile(r"(?ms)^```[^\n]*\n.*?^```[ \t]*(?:\n|\Z)")


def pinned(path):
    data = READ(path)
    for entry, digest in data["pins"].items():
        verify(Path(entry), digest)
    return data


def historical_rows(role, cohort):
    receipt = radius.REPORT / f"{role}_{cohort}.json"
    raw = radius.WORK / receipt.name
    meta = READ(receipt)
    verify(raw, meta["raw_sha256"])
    result = READ(raw)
    for key in ("role", "subset", "gpu", "protocol_sha256"):
        if result[key] != meta[key]:
            raise ValueError(f"Inconsistent archived rollout metadata in {raw}")
    if result["role"] != role or result["subset"] != cohort:
        raise ValueError(f"Wrong archived rollout in {raw}")
    return result["rows"], (receipt, raw)


def completion(row, stops):
    if row["finish"] != "eos" or row["terminal"] not in stops or set(row["tokens"]) & set(stops):
        raise ValueError(f"Expected an intact native EOS trajectory for {row['id']}")
    return row["tokens"] + [row["terminal"]]


def freeze():
    if LOCK.exists():
        return pinned(LOCK)
    source = cross.freeze()
    child_receipt = radius.REPORT / f"{CHILD}.json"
    child = READ(child_receipt)
    edited = child["changed_readout_rows"]
    if len(edited) != 12 or edited != sorted(set(edited)):
        raise ValueError("Expected the existing twelve sorted editable rows")
    pins = [Path(__file__), cross.LOCK, radius.LOCK, child_receipt, Path(solver.__file__),
            Path(shared.__file__), Path(OLD.__file__)]
    batches = []
    for cohort in COHORTS:
        cases = source["old_repairs"] if cohort == "old_repairs" else source["sets"][cohort]
        parent, parent_pins = historical_rows(PARENT, cohort)
        child_rows, child_pins = historical_rows(CHILD, cohort)
        pins.extend((*parent_pins, *child_pins))
        roles = []
        for case, before, after in zip(cases, parent, child_rows, strict=True):
            if not case["id"] == before["id"] == after["id"]:
                raise ValueError("Archived rollout order differs from the frozen native batch")
            role, path = "filler", before
            if after["strict"]:
                role, path = "preserve", after
            elif cohort == "holdout" and before["finish"] == "eos" and (
                    before["strict"] or after["finish"] != "eos" or
                    len(after["tokens"]) >= max(2 * len(before["tokens"]), len(before["tokens"]) + 96)):
                role = "restore_correct" if before["strict"] else "restore_shorter"
            roles.append({"id": case["id"], "input_ids": case["input_ids"], "kind": role,
                          "target": completion(path, source["stops"])})
        for start in range(0, len(roles), source["batch"]):
            batch = roles[start:start + source["batch"]]
            if any(row["kind"] != "filler" for row in batch):
                batches.append({"cohort": cohort, "rows": batch})
    result = {"pins": {str(p): sha(p) for p in pins}, "models": {PARENT: source["models"][PARENT], CHILD: child},
              "edited": edited, "batch": source["batch"], "cap": source["cap"], "stops": source["stops"],
              "calibration": batches, "settings": {"max_rounds": 32, "row_relative_limit": 0.20},
              "midpoint_fraction_toward_child": 0.5, "new_teacher_rollouts": 0,
              "selection": "Archive only. Keep every child strict pass. On the exposed earlier holdout, "
              "restore a parent's EOS path for each child loss, cap, or wrong output growing by both 2x and 96 tokens. "
              "Keep original left padding and batch geometry. Ignore sibling fillers in fitting.",
              "test": "Fresh author programs opened only after writing both physical candidates or recording fit failure. "
              "Evaluate strict native EOS, correctness, and full generated token cost on a single GPU."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, result)
    return result


def model(plan, role, device):
    spec = plan["models"].get(role)
    if spec is None:
        spec = READ(REPORT / f"{role}.json")
    net = OLD.oracle.parent.open_model(spec, device)
    if net.dtype != torch.bfloat16 or net.config._attn_implementation != "sdpa":
        raise ValueError(f"Unexpected native precision or attention implementation for {role}")
    return net, Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))


class Replay(LogitsProcessor):
    """Record pre-intervention scores while following fixed native EOS trajectories."""

    def __init__(self, prompt, rows, edited, pad):
        self.prompt = prompt
        self.rows = rows
        self.edited = edited
        self.edit_ids = set(edited.tolist())
        self.pad = pad
        self.width = prompt.shape[-1]
        self.offset = 0
        self.hidden = None
        self.frames = []
        self.immutable_conflicts = []
        self.seen = Counter()
        self.events = Counter()
        self.ended = set()
        self.schedule = torch.tensor([r["target"] + [pad] * (max(len(s["target"]) for s in rows)
                                                            - len(r["target"])) for r in rows], device=prompt.device)

    def capture(self, _module, args, _result):
        self.hidden = args[0][:, -1, :].detach()

    def __call__(self, input_ids, scores):
        step = self.offset
        if self.hidden is None or input_ids.shape[1] != self.width + step:
            raise ValueError("Native replay lost its LM-head state or prefix position")
        if step == 0 and not torch.equal(input_ids, self.prompt):
            raise ValueError("Native replay received different padding or prompt IDs")
        if step and not torch.equal(input_ids[:, -1], self.schedule[:, step - 1]):
            raise ValueError("Native replay diverged from the archived token prefix")
        wanted = self.schedule[:, step:step + 1]
        selected = [i for i, row in enumerate(self.rows)
                    if row["kind"] != "filler" and step < len(row["target"])]
        if selected:
            seen = scores[selected].float()
            labels = wanted[selected]
            native_score, native_top = seen.max(1)
            mutable_scores = seen.index_select(1, self.edited)
            target_score = seen.gather(1, labels).squeeze(1)
            seen[:, self.edited] = -torch.inf
            immutable_score, immutable_top = seen.max(1)
            masked_native = scores[selected].float()
            masked_native.scatter_(1, labels, -torch.inf)
            gap = target_score - masked_native.max(1).values
            metrics = torch.stack([native_top, immutable_top, immutable_score, gap, native_score - target_score], 1).cpu()
            hidden = self.hidden[selected].cpu()
            moved = mutable_scores.cpu()
            for j, index in enumerate(selected):
                row = self.rows[index]
                desired = row["target"][step]
                top, fixed, fixed_score, margin, native_gap = metrics[j].tolist()
                top, fixed = int(top), int(fixed)
                kind = row["kind"]
                self.seen[kind] += 1
                if step == len(row["target"]) - 1:
                    self.ended.add(row["id"])
                    self.events[f"{kind}_terminal_native_top"] += int(top == desired)
                if desired != top:
                    self.events[f"{kind}_native_mismatch"] += 1
                    self.events[f"{kind}_native_mismatch_on_edit_row"] += int(top in self.edit_ids or desired in self.edit_ids)
                if desired not in self.edit_ids and fixed != desired:
                    self.immutable_conflicts.append({"id": row["id"], "offset": step, "desired": desired,
                                                     "best_immutable": fixed, "native_gap": native_gap})
                    continue
                floor = min(0.125, max(0.0, margin)) if top == desired else 0.125
                category = "guard" if kind == "preserve" else "witness" if top == desired else "fork"
                self.frames.append(solver.Frame(row["id"], category, step, desired, hidden[j], moved[j],
                                                fixed, fixed_score, top, floor))
        self.offset += 1
        self.hidden = None
        return torch.full_like(scores, -torch.inf).scatter_(1, wanted, 0.0)


@torch.inference_mode()
def replay_batch(net, plan, rows, ids):
    pad = net.config.pad_token_id
    inputs = [r["input_ids"] for r in rows]
    width = max(map(len, inputs))
    prompt = torch.tensor([[pad] * (width - len(ids)) + ids for ids in inputs], device=net.device)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in inputs], device=net.device)
    replay = Replay(prompt, rows, ids, pad)
    cap = max(len(row["target"]) for row in rows)
    settings = GenerationConfig(max_new_tokens=cap, do_sample=False, pad_token_id=pad,
                                eos_token_id=sorted(plan["stops"]), use_cache=True)
    hook = net.lm_head.register_forward_hook(replay.capture)
    try:
        with olmo_layer_rope(net):
            output = net.generate(input_ids=prompt, attention_mask=mask, generation_config=settings,
                                  logits_processor=[replay])
    finally:
        hook.remove()
    if not torch.equal(output[:, width:], replay.schedule) or replay.offset != cap:
        raise ValueError("Native replay failed to reproduce all requested token and EOS actions")
    return replay, width


def head_rows(spec, edited):
    with safe_open(Path(spec["path"]) / "model.safetensors", framework="pt", device="cpu") as file:
        head = file.get_slice(HEAD)
        return torch.cat([head[i:i + 1, :] for i in edited])


def publish(plan, role, rows, metadata):
    anchor = plan["models"][CHILD]
    source = Path(anchor["path"])
    receipt = REPORT / f"{role}.json"
    if receipt.exists():
        result = READ(receipt)
        verify(LOCK, result["protocol_sha256"])
        for name, digest in result["files"].items():
            verify(Path(result["path"]) / name, digest)
        if not torch.equal(head_rows(result, plan["edited"]), rows):
            raise ValueError(f"Previously published {role} contains different weights")
    else:
        physical = load_file(source / "model.safetensors")
        physical[HEAD].index_copy_(0, torch.tensor(plan["edited"]), rows)
        ancestors = [load_file(source / file) for file in CORE.AUX]
        with patch.multiple(CORE, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            CORE.record_package(role, physical, ancestors, READ(source / "config.json"), READ(source / "mapping.json"),
                                source, metadata, {"compressed_parameters": anchor["parameters"]})
    current = head_rows(anchor, plan["edited"])
    changed = [i for i, old, new in zip(plan["edited"], current, rows, strict=True) if not torch.equal(old, new)]
    if not changed:
        raise ValueError(f"{role} would duplicate the guard child")
    audit = shared.physical_audit(anchor, READ(receipt), changed)
    print(role, audit, flush=True)
    return audit


def fit(plan, device):
    receipt = REPORT / "fit.json"
    if receipt.exists():
        return pinned(receipt)
    count = Counter(row["kind"] for batch in plan["calibration"] for row in batch["rows"])
    print("frozen archived paths", dict(count), flush=True)
    edited = torch.tensor(plan["edited"], device=device)
    parent = head_rows(plan["models"][PARENT], plan["edited"])
    current = head_rows(plan["models"][CHILD], plan["edited"])
    midpoint = parent.float().lerp(current.float(), plan["midpoint_fraction_toward_child"]).bfloat16()
    midpoint_audit = publish(plan, MIDPOINT, midpoint, {"midpoint_fraction_toward_child": 0.5})
    net, _ = model(plan, CHILD, device)
    anchor = net.lm_head.weight.detach().index_select(0, edited)
    if not torch.equal(anchor.cpu(), current):
        raise ValueError("Native readout rows differ from the physical BF16 rows")
    frames, conflicts, details = [], [], []
    for batch in plan["calibration"]:
        replay, width = replay_batch(net, plan, batch["rows"], edited)
        expected = [row for row in batch["rows"] if row["kind"] != "filler"]
        if replay.ended != {row["id"] for row in expected}:
            raise ValueError("A selected trajectory omitted the natural terminal action")
        frames.extend(replay.frames)
        conflicts.extend(replay.immutable_conflicts)
        entry = {"cohort": batch["cohort"], "ids": [row["id"] for row in batch["rows"]],
                 "positions": dict(replay.seen), "events": dict(replay.events),
                 "prompt_tokens": sum(len(row["input_ids"]) for row in batch["rows"]),
                 "replayed_tokens": sum(len(row["target"]) for row in batch["rows"]),
                 "native_forward_calls": replay.offset, "bf16_forward_slots": len(batch["rows"]) * (width + replay.offset - 1)}
        details.append(entry)
        print(entry, flush=True)
    del net
    result = {"paths": dict(count), "frame_count": len(frames), "immutable_conflicts": conflicts,
              "replay": details, "midpoint_physical_audit": midpoint_audit, "published": [MIDPOINT],
              "budget": {key: sum(d[key] for d in details) for key in ("prompt_tokens", "replayed_tokens",
                                                                      "native_forward_calls", "bf16_forward_slots")}}
    try:
        values, convergence = solver.fit_frames(frames, anchor, edited, plan["settings"])
    except ValueError as exc:
        result["fit_failure"] = str(exc)
        print("frozen fit rejected", exc, flush=True)
    else:
        budget = result["budget"]
        audit = publish(plan, FITTED, values, {"text_tokens": budget["prompt_tokens"] + budget["replayed_tokens"],
                                               "model_forwards": budget["native_forward_calls"],
                                               "construction_budget": budget, "new_teacher_rollouts": 0})
        result.update(convergence=convergence, consolidated_physical_audit=audit, published=[MIDPOINT, FITTED])
    pins = [LOCK] + [REPORT / f"{role}.json" for role in result["published"]]
    result["pins"] = {str(p): sha(p) for p in pins}
    write_json(receipt, result)
    return result


def register(plan, gpu):
    if REGISTRATION.exists():
        data = pinned(REGISTRATION)
        if data["gpu"] != gpu:
            raise ValueError("Fresh paired evaluation must use the registered common GPU")
        return data
    fit_path = REPORT / "fit.json"
    finished = pinned(fit_path)
    from scripts import olmo3_completion_trajectory_holdout as fixture

    earlier = cross.freeze()
    cohort = [*earlier["sets"]["holdout"], *earlier["sets"]["support"], *earlier["old_repairs"]]
    known_ids = {row["id"] for row in cohort}
    functions = {row["function"] for row in cohort}
    tokenize = Tokenizer.from_file(str(Path(plan["models"][PARENT]["path"]) / "tokenizer.json"))
    cases = []
    for row in fixture.HOLDOUT:
        if row["id"] in known_ids or row["function"] in functions:
            raise ValueError("Fresh and archived calibration cases overlap")
        outcome, detail = CORE.panel.program_score(row, row["reference"])
        if not outcome or len(set(row["tests"])) != 6:
            raise ValueError(f"Fresh reference failed isolated assertions for {row['id']}: {detail}")
        prompt = OLD.prior.code_prompt(row)
        case = {key: row[key] for key in ("id", "function", "family", "stratum", "heading", "tests")}
        cases.append(case | {"prompt": prompt, "input_ids": tokenize.encode(prompt, add_special_tokens=False).ids})
        known_ids.add(row["id"])
        functions.add(row["function"])
    counts = Counter((q["family"], q["stratum"]) for q in cases)
    for family in ("carry", "residue"):
        for stratum in ("paraphrase", "substantive"):
            if counts[family, stratum] != 4:
                raise ValueError("Fresh cohort should contain four cases per registered target stratum")
    if len(cases) != 24 or sum(q["family"] not in ("carry", "residue") for q in cases) != 8:
        raise ValueError("Unexpected fresh target or control cohort size")
    source = [LOCK, fit_path, Path(fixture.__file__)] + [REPORT / f"{r}.json" for r in finished["published"]]
    result = {"pins": {str(p): sha(p) for p in source}, "roles": [PARENT, CHILD, *finished["published"]],
              "cases": cases, "gpu": gpu, "tests_per_program": 6, "compared_before_opening_outcomes": True}
    write_json(REGISTRATION, result)
    return result


def repeat_suffix(tokens):
    """Return the shortest token motif repeated consecutively at the output tail."""
    for end in range(len(tokens), max(0, len(tokens) - 16), -1):
        for size in range(1, min(32, end // 4) + 1):
            motif = tokens[end - size:end]
            if tokens[end - 4 * size:end] == motif * 4:
                return motif
    return []


def score(plan, scope, device):
    if scope == "fresh":
        registered = register(plan, device.index)
        cases, roles = registered["cases"], registered["roles"]
        source = REGISTRATION
    else:
        fitted = pinned(REPORT / "fit.json")
        prior = cross.freeze()
        cases = prior["old_repairs"] if scope == "old_repairs" else prior["sets"][scope]
        roles = [PARENT, CHILD, *fitted["published"]]
        source = REPORT / "fit.json"
    for role in roles:
        path = WORK / f"{scope}_{role}.json"
        receipt = REPORT / path.name
        if receipt.exists():
            meta = READ(receipt)
            verify(path, meta["raw_sha256"])
            verify(source, meta["source_sha256"])
            if meta["gpu"] != device.index:
                raise ValueError(f"Mismatching paired device for {receipt}")
            continue
        net, tok = model(plan, role, device)
        rows = OLD.generate(net, tok, cases, plan)
        for row, case in zip(rows, cases, strict=True):
            if row["id"] != case["id"]:
                raise ValueError("Native rollout order changed")
            text = tok.decode(row["tokens"], skip_special_tokens=False)
            motif = repeat_suffix(row["tokens"]) if row["finish"] != "eos" else []
            row.update(family=case.get("family", "old_repair"), stratum=case.get("stratum", "old_repair"),
                       actual_generated_tokens=len(row["tokens"]) + int(row["terminal"] is not None),
                       closed_fence=bool(CLOSED_FENCE.search(text)),
                       cap_repeated_motif=tok.decode(motif, skip_special_tokens=False) if motif else None)
        del net
        meta = {"role": role, "scope": scope, "gpu": device.index, "source_sha256": sha(source)}
        write_json(path, meta | {"rows": rows})
        counts = totals(rows)
        write_json(receipt, meta | {"raw_sha256": sha(path), "counts": counts})
        print(scope, role, counts, flush=True)


def totals(rows):
    return {"n": len(rows), "strict": sum(row["strict"] for row in rows),
            "correct": sum(row["correct"] for row in rows), "eos": sum(row["finish"] == "eos" for row in rows),
            "new_tokens_including_eos": sum(row["actual_generated_tokens"] for row in rows),
            "closed_fence": sum(row["closed_fence"] for row in rows),
            "cap_before_closure": sum(row["finish"] != "eos" and not row["closed_fence"] for row in rows),
            "cap_with_repeated_suffix": sum(row["cap_repeated_motif"] is not None for row in rows)}


def paired(before, after):
    if [x["id"] for x in before] != [x["id"] for x in after]:
        raise ValueError("Paired comparison requires the same frozen case order")
    difference = np.asarray([int(y["strict"]) - int(x["strict"]) for x, y in zip(before, after, strict=True)])
    cost = np.asarray([y["actual_generated_tokens"] - x["actual_generated_tokens"]
                       for x, y in zip(before, after, strict=True)])
    indexes = np.random.default_rng(20261220).integers(0, len(before), size=(10000, len(before)))
    return {"strict_delta_points": 100 * float(difference.mean()),
            "strict_delta_ci": (100 * np.percentile(difference[indexes].mean(1), [2.5, 97.5])).tolist(),
            "mean_token_delta": float(cost.mean()),
            "mean_token_delta_ci": np.percentile(cost[indexes].mean(1), [2.5, 97.5]).tolist(),
            "strict_wins": [x["id"] for x, d in zip(after, difference, strict=True) if d > 0],
            "strict_losses": [x["id"] for x, d in zip(after, difference, strict=True) if d < 0]}


def compare(scope):
    roles = [PARENT, CHILD, *pinned(REPORT / "fit.json")["published"]]
    all_rows = {}
    pins = {}
    gpus = set()
    for role in roles:
        path = WORK / f"{scope}_{role}.json"
        receipt = REPORT / path.name
        meta = READ(receipt)
        verify(path, meta["raw_sha256"])
        record = READ(path)
        gpus.add(record["gpu"])
        all_rows[role] = record["rows"]
        pins[str(receipt)] = sha(receipt)
    if len(gpus) != 1:
        raise ValueError("Different GPU conditions across a paired outcome")
    subset = {"all": lambda row: True}
    for family in sorted({row["family"] for row in all_rows[PARENT]}):
        subset[family] = lambda row, family=family: row["family"] == family
    for family, stratum in sorted({(row["family"], row["stratum"]) for row in all_rows[PARENT]}):
        if family in ("carry", "residue"):
            subset[f"{family}/{stratum}"] = (lambda row, family=family, stratum=stratum:
                                             (row["family"], row["stratum"]) == (family, stratum))
    result = {"pins": pins, "gpu": gpus.pop(), "groups": {}, "cases": {}}
    for label, keep in subset.items():
        group = {role: [row for row in rows if keep(row)] for role, rows in all_rows.items()}
        result["groups"][label] = {"counts": {role: totals(rows) for role, rows in group.items()},
                                     "paired": {f"{role}_vs_{ref}": paired(group[ref], group[role])
                                                for role in roles[1:] for ref in (PARENT, CHILD, MIDPOINT)
                                                if roles.index(ref) < roles.index(role)}}
    for role, rows in all_rows.items():
        result["cases"][role] = [{k: row[k] for k in ("id", "strict", "correct", "finish", "actual_generated_tokens",
                                                      "closed_fence", "cap_repeated_motif")} for row in rows]
    write_json(REPORT / f"paired_{scope}.json", result)
    print(scope, result["groups"]["all"], flush=True)


@contextmanager
def gpu_lease(gpu):
    with (CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        yield torch.device(f"cuda:{gpu}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "fresh", *COHORTS, "compare"))
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--scope", choices=("fresh", *COHORTS), default="fresh")
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(Counter(row["kind"] for batch in plan["calibration"] for row in batch["rows"]))
    elif args.stage == "compare":
        compare(args.scope)
    else:
        with gpu_lease(args.gpu) as device:
            if args.stage == "fit":
                fit(plan, device)
            else:
                score(plan, args.stage, device)


if __name__ == "__main__":
    main()

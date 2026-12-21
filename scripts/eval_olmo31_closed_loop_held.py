"""Paired native comparison on the archived complement of prefix development."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_ffn_tie_replication as official
from scripts import olmo31_fit_code_prefix_closed_loop as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "official_guard_disjoint"
WORK = fit.WORK / "official_guard_disjoint"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
EDITS = ("writeback", "reverse")
TEACHERS = {"math31": "math31", "code31": "code"}
ROLES = (*EDITS, *TEACHERS)


def freeze():
    training, parent = fit.freeze(), official.freeze()
    if LOCK.exists():
        p = official.READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        verify(ROWS, p["cases_sha256"])
        return p
    cases = official.READ(official.CASES)
    direct = set(training["official_development_exclusions"])
    guard_plan = fit.full.freeze()
    guards = fit.full.panels(guard_plan)
    guarded = {qid for registry in guards.values() for qid in registry}
    excluded = direct | guarded
    math_order = sorted(
        (r["id"] for r in cases["math_canonical"] if r["id"] not in excluded),
        key=lambda k: official.order("closed-loop-code-complement-v1", k),
    )
    chosen = set(math_order[:32])
    rows, shape = {}, {}
    for group, items in cases.items():
        width = (max(len(q["input_ids"]) for q in items)+63)//64*64
        cap = parent["limits"][group]
        shape[group] = {"prompt_width": width, "cap": cap, "context": (width+cap+127)//128*128}
        rows[group] = [q for q in items if (q["id"] in chosen if group.startswith("math") else q["id"] not in excluded)]
    for primary, alternate in (("math_canonical", "math_reordered"), ("code_completion", "code_closed")):
        primary_ids = [r["id"] for r in rows[primary]]
        alternate_ids = [r["id"] for r in rows[alternate]]
        if primary_ids != alternate_ids or set(primary_ids) & excluded or len(primary_ids) != len(set(primary_ids)):
            raise ValueError("Evaluation formats must pair unique IDs outside every construction role")
    if len(rows["math_canonical"]) != 32 or len(rows["code_completion"]) < 30:
        raise ValueError("Insufficient unique official questions outside construction")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    official.linear.controls.panel.probe.safety.reserved.write_private(ROWS, rows)
    superseded = fit.REPORT / "official_complement" / "protocol.json"
    pins = (Path(__file__), fit.LOCK, official.LOCK, official.CASES, fit.full.LOCK,
            fit.full.REPLAY.LOCK, fit.full.REPLAY.ROWS, superseded)
    p = {"pins": {str(q): sha(q) for q in pins},
         "cases_sha256": sha(ROWS), "shape": shape, "stops": parent["stops"], "batch": parent["batch"],
         "parameters": parent["parameters"], "teacher_models": {
             r: parent["sources"][key] for r, key in TEACHERS.items()
         }, "exclusions": {"direct_development_ids": sorted(direct), "inherited_guard_ids": sorted(guarded)},
         "counts": {k: len(v) for k, v in rows.items()}, "draws": 30000, "seed": 419603,
         "scope": "Supersedes the initial unrun complement, which omitted exclusions for inherited guards. "
                  "Use every eligible reviewed official code ID and 32 hash-ordered arithmetic IDs, each in "
                  "both original formats. Exclude the source code IDs and all inherited prefix guards at the "
                  "underlying question level. These are previously used archives with no inputs to this fit. "
                  "Run both untouched teachers, the selected writeback and matched reverse afresh in identical "
                  "packets under the same BF16 native decoder."}
    write_json(LOCK, p)
    print("sealed", {k: len(v) for k,v in rows.items()}, sha(LOCK), flush=True)
    return p


def packet(model, tok, items, plan, group):
    s = plan["shape"][group]
    witness = official.BASE.common.WitnessTokenizer(tok)
    b = plan["batch"]
    stop = generation.early_stop if group == "code_completion" else lambda *_: False
    jobs = []
    with decoder_layer_rope(), ThreadPoolExecutor(8) as pool:
        native = FixedShapeDecoder(model, batch=b, physical_batch=b, context=s["context"], max_prompt=s["prompt_width"])
        queue = [(q, q["input_ids"], s["cap"]) for q in items]
        for q, text, count, finish in native.generate(queue, plan["stops"], witness, stop):
            ids = list(witness.ids)
            if len(ids) != count or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Native output tokens disagree")
            jobs.append((q["id"], ids, finish, pool.submit(official.judge, group, q, text)))
    result = []
    for qid, ids, finish, job in jobs:
        score = job.result()
        result.append({"id": qid, "tokens": ids, "finish": finish,
                       "strict": score["correct"] and finish == "eos", **score})
    if {r["id"] for r in result} != {r["id"] for r in items}:
        raise ValueError("Incomplete fixed-shape packet")
    return result


@torch.inference_mode()
def run(plan, role, device):
    build = official.READ(fit.BUILD)
    verify(fit.LOCK, build["protocol_sha256"])
    if not build["checkpoints"]:
        raise ValueError("No writeback met the frozen source admission")
    spec = build["checkpoints"][role]["model"] if role in EDITS else plan["teacher_models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = official.BASE.common.load_model(root, device)
    if sum(q.numel() for q in model.parameters()) != plan["parameters"]:
        raise ValueError("Wrong physical model budget")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    report = REPORT / role
    store = WORK / role
    report.mkdir(exist_ok=True)
    store.mkdir(exist_ok=True, mode=0o700)
    for group, rows in official.READ(ROWS).items():
        for i in range(0, len(rows), plan["batch"]):
            path = report / f"{group}_{i:02d}.json"
            if path.exists():
                r = official.READ(path)
                verify(LOCK, r["protocol_sha256"])
                verify(Path(r["raw"]), r["sha256"])
                if r["model"] != spec:
                    raise ValueError("Reused packet from another physical checkpoint")
                continue
            block = rows[i:i+plan["batch"]]
            result = packet(model, tok, block, plan, group)
            raw = store / path.name
            official.linear.controls.panel.probe.safety.reserved.write_private(raw, result)
            write_json(path, {"protocol_sha256": sha(LOCK), "model": spec, "raw": str(raw), "sha256": sha(raw)})
            key = "strict" if group.startswith("math") else "correct"
            print(role, group, i, sum(q[key] for q in result), len(result), flush=True)


def score(plan):
    build = official.READ(fit.BUILD)
    verify(fit.LOCK, build["protocol_sha256"])
    if not build["checkpoints"]:
        raise ValueError("No writeback met the frozen source admission")
    rows = official.READ(ROWS)
    groups = {group: {} for group in rows}
    evidence = {}
    for group, cases in rows.items():
        metric = "strict" if group.startswith("math") else "correct"
        for role in ROLES:
            spec = build["checkpoints"][role]["model"] if role in EDITS else plan["teacher_models"][role]
            result = {}
            for i in range(0, len(cases), plan["batch"]):
                path = REPORT / role / f"{group}_{i:02d}.json"
                receipt = official.READ(path)
                verify(LOCK, receipt["protocol_sha256"])
                verify(Path(receipt["raw"]), receipt["sha256"])
                if receipt["model"] != spec:
                    raise ValueError("Held score was produced by an unexpected artifact")
                evidence[str(path)] = sha(path)
                result.update((q["id"], q[metric]) for q in official.READ(receipt["raw"]))
            if set(result) != {q["id"] for q in cases}:
                raise ValueError("Incomplete held role")
            groups[group][role] = result
    rng = np.random.default_rng(plan["seed"])
    average, draws = {}, {}
    for modes in (("math_canonical", "math_reordered"), ("code_completion", "code_closed")):
        ids = [q["id"] for q in rows[modes[0]]]
        indexes = rng.integers(0, len(ids), (plan["draws"], len(ids)))
        for role in groups[modes[0]]:
            vector = np.mean([[groups[g][role][q] for q in ids] for g in modes], axis=0)
            average[role] = average.get(role, 0.) + 50*vector.mean()
            draws[role] = draws.get(role, 0.) + 50*vector[indexes].mean(1)
    z = np.maximum(draws["math31"], draws["code31"])
    strongest = max(average[r] for r in ("math31", "code31"))
    comparisons = {r: {"difference": average["writeback"]-x,
                       "ci": np.quantile(draws["writeback"]-y, [.025, .975]).tolist()}
                   for r,x,y in (("strongest", strongest, z), ("reverse", average["reverse"], draws["reverse"]))}
    result = {"protocol_sha256": sha(LOCK), "evidence": evidence, "by_group": {
        g: {r: sum(t.values()) for r,t in scores.items()} for g,scores in groups.items()},
        "combined": average, "comparisons": comparisons}
    write_json(REPORT / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "report":
            score(p)
        else:
            with (official.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(p, action, device)

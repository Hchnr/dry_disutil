"""Record the pre/post-normalization last-FFN path on frozen source histories."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import compile_olmo31_sorting_signature_paths as previous
from scripts.ifeval_run import sha, write_json


suite, study, guard = previous.suite, previous.study, previous.guard
REPORT = suite.REPORT / "ffn_margin_writeback"
WORK = suite.WORK / "ffn_margin_writeback"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "capture.json"
HOLDOUT = (
    ("hinge_choice_indices", "(abs(values[i] + i), -values[i], -i)", "values[i] > threshold + i"),
    ("modular_credit_indices", "((values[i] - threshold) % 9, i % 4, -i)", "abs(values[i] * 2 + i) > threshold"),
    ("skewed_border_indices", "(i % 5, abs(values[i] - threshold), -i)", "values[i] + i % 2 <= threshold"),
    ("quarter_wave_indices", "(-abs(values[i] - 2 * threshold), -values[i], i)", "values[i] != threshold - i"),
    ("cross_lane_indices", "((i + values[i] * 2) % 5, -i)", "(values[i] + threshold + i) % 3 != 1"),
    ("grandchild_visit_indices", "(i // 3, -i % 3, values[i], -i)", "values[i] ** 2 >= threshold + i"),
    ("mirrored_residual_indices", "(abs(values[i] + threshold - i), i % 4, -i)", "values[i] - i > -threshold"),
    ("downward_center_indices", "(-((values[i] - threshold) % 5), -i)", "i - values[i] <= abs(threshold)"),
    ("backshift_energy_indices", "(i % 7, -(values[i] - i) ** 2, i)", "values[i] + i % 3 != threshold"),
    ("phased_pair_indices", "((values[i] * i - threshold) % 6, i % 2, -i)", "values[i] * 3 >= threshold - i"),
    ("narrow_stride_indices", "(abs(2 * i - threshold), -values[i], i)", "abs(values[i] + i) != abs(threshold)"),
    ("ring_deviation_indices", "(abs(values[i] - threshold) % 3, -i % 4, -i)", "values[i] - 2 * i < threshold"),
)


def author_cases(tokenizers):
    rng = random.Random(202612201233)
    cases = []
    for name, key, predicate in HOLDOUT:
        heading = f"def {name}(values, threshold):"
        use = f"[i for i in sorted(range(len(values)), key=lambda i: {key}) if {predicate}]"
        env = {}
        exec(compile(f"{heading}\n    return {use}\n", "<locked-author-fixture>", "exec"), env)
        oracle = env[name]
        examples = [([], 0), ([0], 0)]
        for _ in range(1200):
            values = [rng.randint(-9, 9) for _ in range(rng.randint(5, 13))]
            t = rng.randint(-8, 7)
            original = oracle(values, t)
            if original != sorted(original) and (values, t) not in examples:
                examples.append((values, t))
            if len(examples) == 12:
                break
        if len(examples) != 12:
            raise ValueError(f"Insufficient distinguishing examples for {name}")
        for mode in ("index", "visit"):
            expect = [sorted(oracle(values, t)) if mode == "index" else oracle(values, t) for values, t in examples]
            assertions = [f"assert {name}({values!r}, {t}) == {v!r}"
                          for (values, t), v in zip(examples, expect, strict=True)]
            case = suite.signature({"id": f"ffn-new-{name}-{mode}", "function": name, "heading": heading,
                                    "family": name, "mode": mode, "tests": assertions}, key, predicate, tokenizers)
            right = f"sorted({use})" if mode == "index" else use
            wrong = use if mode == "index" else f"sorted({use})"
            for expression, should_pass in ((right, True), (wrong, False)):
                if bool(guard.generation.score(case, f"    return {expression}\n")["correct"]) != should_pass:
                    raise ValueError(f"Author reference and foil must differ on {case['id']}")
            cases.append(case)
    rng.shuffle(cases)
    return cases


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan, native = study.freeze(), suite.freeze()
    tokenizers = [Tokenizer.from_file(str(Path(plan["models"][role]["path"]) / "tokenizer.json"))
                  for role in study.ROLES]
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    held = WORK / "author_holdout.json"
    new = author_cases(tokenizers)
    prior = {q["id"] for split in ("source", "held") for q in study.READ(Path(native[split]))}
    if prior & {q["id"] for q in new}:
        raise ValueError("The new signature holdout is not independent")
    write_json(held, new)
    refs = (Path(__file__), study.LOCK, suite.LOCK, previous.LOCK, guard.LOCK, held)
    record = {"pins": {str(p): sha(p) for p in refs}, "holdout": str(held), "probe_top": 6,
              "batch_shapes": [4, 1], "held_count": len(new), "held_assertions": sum(len(q["tests"]) for q in new),
              "scope": "Train-only fixed fusion cache replay, before new author evaluation. The existing "
                       "LM head is frozen. Edit the last FFN down projection through native norm and head "
                       "score constraints, with normal checkpoint inference. Two shapes and independent "
                       "natural EOS code scoring."}
    write_json(LOCK, record)
    return record


class Follow(LogitsProcessor):
    def __init__(self, width, rows, device):
        self.width = width
        self.rows = [torch.tensor(row, device=device) if row else None for row in rows]

    def __call__(self, input_ids, logits):
        step = input_ids.shape[1] - self.width
        for lane, row in enumerate(self.rows):
            if row is not None and step < len(row):
                target = row[step]
                value = logits[lane, target].clone()
                logits[lane].fill_(-torch.inf)
                logits[lane, target] = value
        return logits


class Capture:
    def __init__(self, model, tokens, top):
        self.features = {}
        self.records = []
        self.tokens, self.top = tokens, top
        block = model.model.layers[-1]
        self.handles = [block.mlp.register_forward_pre_hook(self.residual),
                        block.mlp.down_proj.register_forward_hook(self.down),
                        model.lm_head.register_forward_hook(self.head)]

    def residual(self, _, args):
        self.features["skip"] = args[0][:, -1, :]

    def down(self, _, args, value):
        self.features["swiglu"] = args[0][:, -1, :]
        self.features["down"] = value[:, -1, :]

    def head(self, _, args, value):
        row = value[:, -1, :]
        step = len(self.records)
        labels = torch.tensor([seq[step] if step < len(seq) else 0 for seq in self.tokens], device=row.device)
        scores, rivals = row.topk(self.top, dim=-1)
        self.records.append({key: data.detach().clone() for key, data in self.features.items()} |
                            {"head": args[0][:, -1, :].detach().clone(), "rivals": rivals,
                             "scores": scores.float(), "desired_score": row.gather(1, labels[:, None])[:, 0].float(),
                             "native": row.argmax(1)})

    def finish(self):
        for handle in self.handles:
            handle.remove()
        return {key: torch.stack([rec[key] for rec in self.records], dim=1).cpu()
                for key in self.records[0]}


@torch.inference_mode()
def run_group(model, cohort, wanted, stops, top):
    pad = model.config.pad_token_id
    encoded = [q["input_ids"] for q in cohort]
    width = max(map(len, encoded))
    inputs = torch.tensor([[pad] * (width - len(x)) + x for x in encoded], device=model.device)
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in encoded], device=model.device)
    trace = Capture(model, wanted, top)
    config = GenerationConfig(max_new_tokens=max(map(len, wanted)), do_sample=False, pad_token_id=pad,
                              eos_token_id=stops, use_cache=True)
    try:
        result = model.generate(input_ids=inputs, attention_mask=mask, generation_config=config,
                                logits_processor=[Follow(width, wanted, model.device)]).tolist()
    except BaseException:
        for handle in trace.handles:
            handle.remove()
        raise
    fields = trace.finish()
    for lane, seq in enumerate(wanted):
        if seq and result[lane][width:width + len(seq)] != seq:
            raise ValueError("The tracked native cache did not follow its archived program")
    return [{key: data[lane, :len(seq)].contiguous() for key, data in fields.items()} if seq else None
            for lane, seq in enumerate(wanted)]


def tracks(plan):
    rules = freeze()
    design = study.leases.pinned(previous.LOCK)
    guards = guard.cases(guard.freeze(), "fit")
    guard_receipt = guard.REPORT / "fit_activations.json"
    guard_rows = study.leases.pinned(guard_receipt)["rows"]
    source = study.READ(Path(suite.freeze()["source"]))
    stages = [("mbpp", 4, guards, {r["id"]: r for r in guard_rows})]
    refs = [LOCK, previous.LOCK, guard_receipt]
    for shape in design["batch_shapes"]:
        receipt = suite.REPORT / f"fixed_masked_source_b{shape}.json"
        rows = study.leases.pinned(receipt)["rows"]
        refs.append(receipt)
        stages.append((f"native_{shape}", shape, source, {r["id"]: r for r in rows if r["strict"]}))
        stages.append((f"causal_{shape}", shape, source, {r["id"]: r for r in design["paths"][str(shape)]}))
    original = previous.balanced
    order = study.cases(plan, "source")
    old_rows, _, old_refs, qualified = original.source_winners(plan)
    refs.extend(old_refs)
    for shape in design["batch_shapes"]:
        _, evidence = original.original.evidence.archive("fixed_masked", shape)
        paths = {}
        for q in order:
            if q["id"] not in qualified and q["mode"] != "visit":
                continue
            desired = rules.get("sort_token", suite.freeze()["token"]) if q["id"] in qualified else evidence[q["id"]]["top"][0]
            paths[q["id"]] = {"id": q["id"], "tokens": [desired], "step": 0 if q["id"] in qualified else None}
        stages.append((f"with_code_{shape}", shape, order, paths))
    return stages, refs, old_rows


def write_archive(results, traces, refs, gpu):
    payload = {}
    for name, rows in results.items():
        joined = torch.cat(rows)
        if joined.dtype == torch.bfloat16:
            joined = joined.view(torch.int16)
        payload[name] = joined.numpy()
    design = study.leases.pinned(previous.LOCK)
    (native, marks, desired, positives), inputs = previous.observed_rows(design)
    refs.extend(inputs)
    original = previous.balanced.source_winners(study.freeze())[1]
    old_h = np.stack([row[0] for row in original])
    old_t = np.array([row[1] for row in original])
    old_w = np.array([row[2] for row in original])
    old_positive = np.array([row[3] for row in original])
    total = len(native)
    tracker = np.concatenate([np.asarray(x["tokens"], dtype=np.int64) for x in traces])
    if not np.array_equal(tracker, np.concatenate((desired, old_t))):
        raise ValueError("Capture row metadata is out of order")
    archived_head = previous.as_float(payload["head"])
    expected_head = np.vstack((native, old_h))
    match = np.all(archived_head == expected_head, axis=1)
    win = np.concatenate((marks[:, 0].astype(np.int64), old_w))
    if not np.all(match) or not np.array_equal(win, payload["native"]):
        raise ValueError(f"Native A/A changed the archived state at {int((~match).sum())} rows or its winner")
    payload["desired"] = tracker
    payload["source_change"] = np.concatenate((positives, old_positive))
    path = WORK / "features.npz"
    np.savez(path, **payload)
    data = {"pins": {str(p): sha(p) for p in (*refs, path)}, "archive": str(path),
            "tracks": [{"id": x["id"], "label": x["label"], "positions": len(x["tokens"])} for x in traces],
            "positions": len(tracker), "signature_archive_positions": total, "head_AA_exact": int(match.sum()),
            "source_change_positions": int(payload["source_change"].sum()), "gpu": gpu}
    write_json(OUT, data)
    print("captured exact native states", data["positions"], "proposed changes", data["source_change_positions"],
          flush=True)


def capture(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    plan = study.freeze()
    settings = freeze()
    stages, refs, _ = tracks(plan)
    features = {name: [] for name in ("swiglu", "down", "skip", "head", "rivals", "scores", "desired_score", "native")}
    trace = []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plan, "fixed_masked", device)
        with olmo_layer_rope(model):
            for label, shape, cohort, selected in stages:
                rows = {}
                for start in range(0, len(cohort), shape):
                    block = cohort[start:start + shape]
                    wanted = [selected[q["id"]]["tokens"] if q["id"] in selected else [] for q in block]
                    if not any(wanted):
                        continue
                    replay = run_group(model, block, wanted, plan["stops"], settings["probe_top"])
                    rows.update({q["id"]: row for q, row in zip(block, replay, strict=True) if row is not None})
                    print(label, start + len(block), "/", len(cohort), flush=True)
                for i, detail in selected.items():
                    for name, value in rows[i].items():
                        features[name].append(value)
                    trace.append({"label": label, "id": i, "tokens": detail["tokens"]})
    write_archive(features, trace, refs, gpu)
    return study.leases.pinned(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture"), default="capture", nargs="?")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze(), flush=True)
    else:
        capture(args.gpu)

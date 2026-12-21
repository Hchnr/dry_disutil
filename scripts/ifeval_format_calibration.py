"""Edit sparse format logits using an audited synthetic calibration."""

import argparse
import gc
import json
import re
import time
import unicodedata
from contextlib import chdir
from pathlib import Path

from drydistill.generation import load_rows
from drydistill.generation import run as generate_code
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts.ifeval_anchor_layer_rope import ROOT as OLD_ROOT
from scripts.ifeval_anchor_layer_rope import aliases, pinned_runner, ref_model
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_output_layer_rope import match_bf16_energy, verify_previous
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

PLAN = Path("configs/ifeval_format_calibration.json")
LOCK = REPORTS / "ifeval_format_calibration_lock.json"
DECISION = REPORTS / "ifeval_format_calibration_decision.json"
ROOT = Path("results/ifeval_fusion/format_calibration")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_format_calibration")
HEAD = "lm_head.weight"


def words(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def audit_overlap(examples, cfg):
    archives = {
        task: [words(row["question"]) for row in load_rows(task)]
        for task in ("gsm_diag", "gsm8k", "mbpp_diag", "humaneval")
    }
    verify(cfg["dataset"]["path"], cfg["dataset"]["sha256"])
    archives["ifeval_all"] = [
        words(json.loads(line)["prompt"]) for line in Path(cfg["dataset"]["path"]).read_text().splitlines()
    ]
    rows = [
        words(example[variant] + " " + suffix)
        for example in examples
        for variant in ("format", "plain")
        for suffix in ("", example["response"])
    ]
    qgrams = {row[i : i + 8] for row in rows for i in range(len(row) - 7)}
    proofs = {}
    for label, dataset in archives.items():
        normalized = {" ".join(r) for r in dataset}
        exact = sum(" ".join(row) in normalized for row in rows)
        embedded = sum(any(f" {' '.join(row)} " in f" {other} " for other in normalized) for row in rows)
        overlap = sum(r[i : i + 8] in qgrams for r in dataset for i in range(len(r) - 7))
        if exact or embedded or overlap:
            raise ValueError(f"calibration overlap with {label}: {exact=}, {embedded=}, {overlap=}")
        proofs[label] = {
            "items": len(dataset),
            "exact_matches": exact,
            "embedded_prompts": embedded,
            "eightgrams": overlap,
        }
    return proofs


def prepare(plan):
    cfg = read_json(DIRECT_CONFIG)
    runner = pinned_runner()
    overlap = audit_overlap(plan["examples"], cfg)
    prompts = [
        {"key": f"{e['id']}/{side}", "prompt": e[side]}
        for e in plan["examples"]
        for side in ("format", "plain")
    ]
    tokenizer, rows = runner.prompts(prompts, cfg["tokenizer"], cfg["generation"])
    vocab = set(plan["extra_ids"])
    for piece in plan["format_pieces"]:
        vocab.update(tokenizer.encode(piece, add_special_tokens=False).ids)
    scenarios = []
    for e, offset in zip(plan["examples"], range(0, len(rows), 2), strict=True):
        response = tokenizer.encode(e["response"], add_special_tokens=False).ids
        scenarios.append(
            {
                "id": e["id"],
                "group": e["group"],
                "response_tokens": len(response),
                "states": [
                    {"input_ids": ids + response, "start_at": len(ids) - 1}
                    for _, ids, _ in rows[offset : offset + 2]
                ],
            }
        )
    tokens = 2 * sum(len(v["input_ids"]) for row in scenarios for v in row["states"])
    if tokens > plan["total_teacher_forward_tokens_max"]:
        raise ValueError(f"calibration exceeds its forward-token budget: {tokens}")
    return {
        "overlap": overlap,
        "token_count_total": tokens,
        "scenarios": scenarios,
        "target_token_ids": sorted(vocab),
    }


def prepare_workspace():
    (ROOT / "artifacts/f").mkdir(parents=True, exist_ok=True)
    for k in ("configs", "data"):
        link, src = ROOT / k, Path(k).resolve()
        if not link.is_symlink():
            link.symlink_to(src, target_is_directory=True)
        if link.resolve() != src:
            raise ValueError(f"unexpected artifact link {link}")


def freeze(plan):
    verify_previous(plan)
    if LOCK.exists():
        raise FileExistsError(LOCK)
    prepare_workspace()
    calibration = prepare(plan)
    output_hashes = {}
    for name in aliases(plan):
        for record in (
            OLD_ROOT / "results/generation" / name / "diag.jsonl",
            OLD_ROOT / "ifeval" / name / "rows.jsonl",
        ):
            output_hashes[str(record)] = sha(record)
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "reference_output_sha256": output_hashes,
            **calibration,
        },
    )
    print("total teacher input tokens", calibration["token_count_total"], flush=True)


def verify_lock(plan):
    verify_previous(plan)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    for path, digest in lock["reference_output_sha256"].items():
        verify(path, digest)
    return lock


def measure_pair(model_name, scenarios, token_ids, device):
    import torch
    from transformers import AutoModelForCausalLM

    checkpoint = ref_model(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        attn_implementation="sdpa",
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
    ).eval()
    outputs = []
    total = 0
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in scenarios:
            paired = []
            for state in row["states"]:
                ids = torch.tensor([state["input_ids"]], device=device)
                hidden = model.model(ids, use_cache=False).last_hidden_state[0, state["start_at"] :]
                logits = model.lm_head(hidden).float()
                selected = logits[:, token_ids] - logits.mean(dim=-1, keepdim=True)
                paired.append((hidden.float().cpu(), selected.cpu()))
                total += ids.numel()
            outputs.append(paired)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs, total


def anchored_ridge(active, neutral, target, relative_ridge, relative_threshold):
    import torch

    _, singular, vectors = torch.linalg.svd(neutral, full_matrices=False)
    keep = vectors[singular > singular.max() * relative_threshold]
    anchored = active - (active @ keep.T) @ keep
    gram = anchored @ anchored.T
    ridge = relative_ridge * gram.diag().mean()
    if ridge <= 0:
        raise ValueError("calibration supplies no direction outside the neutral span")
    solution = torch.linalg.solve(
        gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=gram.device), target
    )
    return solution.T @ anchored, keep.shape[0], float(ridge)


def fit(plan, lock, device):
    import torch

    train, probe = {}, {}
    code, code_total = measure_pair(plan["anchor"], lock["scenarios"], lock["target_token_ids"], device)
    instruction, instruction_total = measure_pair(
        plan["donor"], lock["scenarios"], lock["target_token_ids"], device
    )
    exact = code_total + instruction_total
    if exact != lock["token_count_total"] or exact > plan["total_teacher_forward_tokens_max"]:
        raise RuntimeError("real calibration budget differs from precommitted token count")
    print("teacher input tokens", {"code": code_total, "if": instruction_total}, flush=True)
    for scenario, c, i in zip(lock["scenarios"], code, instruction, strict=True):
        rows = train if scenario["group"] == "fit" else probe
        hf, lf = c[0]
        hn, ln = c[1]
        goal = (i[0][1] - i[1][1]) - (lf - ln)
        for name, value in (("format", hf), ("neutral", hn), ("target", goal)):
            rows.setdefault(name, []).append(value)
    fit_state = {name: torch.cat(t).double() for name, t in train.items()}
    probe_state = {name: torch.cat(t).double() for name, t in probe.items()}
    target = fit_state["target"]
    updates = {}
    rank, strength = None, None
    for name, signal in zip(plan["candidates"], (target, target.roll(len(target) // 2, dims=0)), strict=True):
        update, rank, strength = anchored_ridge(
            fit_state["format"],
            fit_state["neutral"],
            signal,
            plan["relative_ridge"],
            plan["guard_singular_relative_threshold"],
        )
        updates[name] = update.float()
    return updates, fit_state, probe_state, rank, strength


def residual_stats(actual, states):
    contrast = (states["format"] - states["neutral"]) @ actual.double().T
    neutral = states["neutral"] @ actual.double().T
    target = states["target"]
    return {
        "states": int(target.shape[0]),
        "target_rms": float(target.square().mean().sqrt()),
        "residual_rms": float((contrast - target).square().mean().sqrt()),
        "neutral_logit_delta_rms": float(neutral.square().mean().sqrt()),
    }


def write_artifacts(plan, code, new_rows, row_ids, table):
    from safetensors import safe_open

    from drydistill.fusion_export import Weights, _serialize, finalize

    sources = {
        "code": code.provenance(),
        "if": Weights(ref_model(plan["donor"])).provenance(),
    }
    for name, rows in new_rows.items():
        folder = ARTIFACTS / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "fusion.json").is_file():
            raise FileExistsError(folder)
        record = {
            "method": name,
            "sources": sources,
            "selection_rule_sha256": sha(PLAN),
            "calibration_plan_sha256": sha(LOCK),
            "settings": {"target_token_ids": row_ids.tolist(), **table[name]},
            "sample_tokens": table[name]["used_teacher_tokens"],
            "gradient_steps": 0,
            "changed_tensors": [HEAD],
            "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for shard in sorted(set(code.mapping.values())):
            keys = [k for k, value in code.mapping.items() if value == shard]
            with safe_open(code.path / shard, framework="pt", device="cpu") as store:
                if HEAD in keys:
                    block = {key: store.get_tensor(key) for key in keys}
                    head = block[HEAD].clone()
                    head[row_ids] = rows
                    block[HEAD] = head
                    _serialize(folder, shard, block, record)
                else:
                    link = folder / shard
                    if not link.is_symlink():
                        link.symlink_to((code.path / shard).resolve())
                    record["shards"][shard] = sources["code"]["weights"][shard]
                    for key in keys:
                        tensor = store.get_tensor(key)
                        record["index"]["weight_map"][key] = shard
                        record["index"]["metadata"]["total_parameters"] += tensor.numel()
                        record["index"]["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
        finalize(name, code, folder, {"results": str(REPORTS)}, record)
        print("sealed", name, flush=True)


def calibrate(plan, device):
    import torch

    from drydistill.fusion_export import Weights

    lock = verify_lock(plan)
    torch.set_num_threads(4)
    start = time.perf_counter()
    updates, train, probe, rank, ridge = fit(plan, lock, device)
    code = Weights(ref_model(plan["anchor"]))
    row_ids = torch.tensor(lock["target_token_ids"])
    selected = code.tensor(HEAD, "cpu")[row_ids]
    anchor = selected.float()
    cap = plan["bf16_budget_cap"]
    norm = min(
        float(((anchor + cap * update).to(selected.dtype).float() - anchor).square().sum(dtype=torch.float64))
        for update in updates.values()
    )
    if norm <= 0:
        raise ValueError("quantization removes every calibrated output-row update")
    table, rows = {}, {}
    for i, (name, update) in enumerate(updates.items()):
        row, steps = match_bf16_energy(
            anchor,
            update,
            selected.dtype,
            cap,
            norm,
            plan["binary_steps"],
            plan["bootstrap_seed"] + i,
        )
        actual = row.float() - anchor
        measured = float(actual.square().sum(dtype=torch.float64))
        if abs(measured / norm - 1) > plan["bf16_budget_relative_tolerance"]:
            raise ValueError("output row edits exceed their matched BF16 budget tolerance")
        rows[name] = row
        table[name] = {
            "used_teacher_tokens": lock["token_count_total"],
            "teacher_forward_calls": 2 * sum(len(e["states"]) for e in lock["scenarios"]),
            "neutral_rank": rank,
            "ridge": ridge,
            "bf16_edit_squared_norm": measured,
            "bf16_target_squared_norm": norm,
            "changed_entries": int(actual.ne(0).sum()),
            "fit": residual_stats(actual, train),
            "probe": residual_stats(actual, probe),
            **steps,
        }
    write_json(REPORTS / "ifeval_format_calibration_fit.json", table)
    write_artifacts(plan, code, rows, row_ids, table)
    print("calibration and export seconds", time.perf_counter() - start, flush=True)


def collect(plan, name, device):
    verify_lock(plan)
    if name not in plan["candidates"]:
        raise ValueError(f"unregistered calibrated candidate: {name}")
    residual = ARTIFACTS / name
    verify(PLAN, read_json(residual / "fusion.json")["selection_rule_sha256"])
    link = ROOT / "artifacts/f" / name
    if not link.is_symlink():
        link.symlink_to(residual, target_is_directory=True)
    if link.resolve() != residual.resolve():
        raise ValueError(f"unexpected artifact path {link}")
    runner = pinned_runner()
    cfg = read_json(DIRECT_CONFIG)
    rows, split = runner.dataset_split(cfg["dataset"])
    with decoder_layer_rope():
        with chdir(ROOT):
            generate_code(name, "diag", device, 24)
        runner.run(name, device, rows, split, cfg, DIRECT_CONFIG, ROOT / "ifeval", artifact=residual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "calibrate", "run"))
    p.add_argument("model", nargs="?")
    p.add_argument("--device", default="cuda:5")
    args = p.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    elif args.action == "calibrate":
        calibrate(plan, args.device)
    else:
        collect(plan, args.model, args.device)


if __name__ == "__main__":
    main()

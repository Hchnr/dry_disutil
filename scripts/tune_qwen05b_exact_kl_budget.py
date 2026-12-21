"""Try exact full-vocabulary KL trust steps around a dose-matched local repair."""

import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path

import fit_qwen05b_whole_model_secants as locked
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

REPORT = locked.REPORT / "exact_kl_budget"
OUT = locked.OUT / "exact_kl_budget"
TRAIN = Path("data/query_folded_kl_training")
ASSESS = (
    ("data/pg19", "wiki_pg19_test"),
    ("data/query_c4_host_holdout", "wiki_c4_confirmation"),
)
MAX_WINDOW, SCORED = 512, 96
MIN_GAIN = 0.00005
DELTA = 0.10
STEPS = 2


def freeze():
    frozen_parent = locked.REPORT / "protocol.json"
    parent_result = locked.REPORT / "result.json"
    correction = locked.REPORT / "construction.json"
    parent, scores, repairs = (json.loads(path.read_text()) for path in (frozen_parent, parent_result, correction))
    if scores["protocol_sha256"] != sha256(frozen_parent):
        raise ValueError("The earlier evaluation receipt is inconsistent")
    center = repairs["physical_edits"]["matched_local"]
    if sha256(locked.OUT / "matched_local/model.safetensors") != center["weight_sha256"]:
        raise ValueError("The original matched local center changed")
    tokenizer = Tokenizer.from_file(str(locked.SOURCE / "tokenizer.json"))
    manifest = json.loads((TRAIN / "manifest.json").read_text())
    corpus = TRAIN / "training.jsonl"
    if sha256(corpus) != manifest["corpus_sha256"]:
        raise ValueError("Full-vocabulary calibration text changed")
    examples = {row["id"]: row["text"] for row in read_jsonl(corpus)}
    by_domain, info = {}, {}
    for domain in ("wiki", "web"):
        ids = [row["id"] for row in manifest["fit"] if row["domain"] == domain]
        encoded = [tokenizer.encode(examples[k], add_special_tokens=False).ids[:MAX_WINDOW] for k in ids]
        if any(len(row) != MAX_WINDOW for row in encoded):
            raise ValueError("The fixed calibration rows must all contain the complete context")
        tokens = torch.tensor(encoded, dtype=torch.long)
        by_domain[domain] = tokens
        info[domain] = {"documents": ids, "tokens": tokens.numel(),
                        "positions_per_document": SCORED, "tokens_sha256":
                        hashlib.sha256(tokens.numpy().astype("<i8").tobytes()).hexdigest()}
    REPORT.mkdir(exist_ok=True)
    protocol = {
        "source_protocol_sha256": sha256(frozen_parent), "source_result_sha256": sha256(parent_result),
        "source_construction_sha256": sha256(correction), "code_sha256": sha256(Path(__file__)),
        "same_budget_center": center,
        "calibration": {"source_sha256": manifest["corpus_sha256"], "domains": info},
        "heldout": {task: {"sha256": sha256(Path(folder) / f"{task}.jsonl"), "limit": None}
                    for folder, task in ASSESS},
        "selection": "For each of two fixed rounds, test plus/minus 0.10 in leading or remaining directions "
                     "shared by four adjacent layers. Keep rounded physical dose fixed; accept a move only "
                     "when exact full-vocabulary teacher KL decreases by 0.00005 in each training domain. "
                     "Tie-break by worst observed absolute improvement, then average improvement, then index.",
        "delta": DELTA, "steps": STEPS, "minimum_gain_each_domain": MIN_GAIN,
        "heldout_gate": "Require teacher-relative 95% upper <= 1.05 for quality, and upper below 1 vs "
                        "the physical local repair in each group for an improved method.",
    }
    path = REPORT / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("The trust-step experiment changed")
    if not path.exists():
        save(path, protocol)
    return center, tokenizer, by_domain


def physical_factors(weights, energy, coefficients, target):
    """Normalize in real coordinate space before committing the BF16 lookup."""
    scaled = coefficients * (target / (coefficients.square() @ energy)).sqrt()
    # A 0.3% window comfortably covers the rounding variation of this model.
    measured = locked.write_edit(weights, scaled)
    if abs(measured / target - 1) > 0.003:
        scaled *= (target / measured) ** 0.5
        measured = locked.write_edit(weights, scaled)
    if abs(measured / target - 1) > 0.003:
        raise ValueError("Could not match the actual squared BF16 dose")
    return scaled, measured


def full_distribution(model, ids):
    last = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -SCORED:]
    return model.get_output_embeddings()(last).float()


def kl_by_domain(model, inputs, targets):
    outputs = []
    for domain, tokens in inputs.items():
        p, teacher_logp = targets[domain]
        logits = full_distribution(model, tokens)
        delta = teacher_logp - logits.log_softmax(-1)
        outputs.append(float((p * delta).sum(-1).mean()))
    return outputs


@torch.inference_mode()
def run(device):
    center, tokenizer, domains = freeze()
    _, _, prior_ids = locked.freeze()
    fit_rows = {k: v.to(device) for k, v in domains.items()}
    teacher = load_checkpoint(locked.SOURCE, device)
    student = load_checkpoint(locked.ANCHOR, device)
    weights, _ = locked.recover_directions(teacher, student, prior_ids[:4].to(device))
    targets = {}
    for domain, tokens in fit_rows.items():
        logp = full_distribution(teacher, tokens).log_softmax(-1)
        targets[domain] = (logp.exp(), logp)
    half = torch.tensor(center["coefficients"], device=device)
    measured = locked.write_edit(weights, half)
    if abs(measured / center["dose_bf16"] - 1) > 0.0001:
        raise ValueError("The reference local update did not rematerialize")
    # Require tensor-level equality with the inherited physical repair, not only the same dose.
    reference = load_checkpoint(locked.OUT / "matched_local", device)
    if any(not torch.equal(weight, layer.mlp.down_proj.weight)
           for (weight, *_), layer in zip(weights, reference.model.layers, strict=True)):
        raise ValueError("The rematerialized repair is not the frozen BF16 center")
    del reference, teacher
    energy = torch.tensor([float(part.square().sum()) for _, _, *parts in weights for part in parts], device=device)
    initial = kl_by_domain(student, fit_rows, targets)
    best_losses, best_coords = initial, half
    steps, evaluations = [], 0
    for iteration in range(STEPS):
        eligible, scored = [], []
        for block in range(6):
            for component in (0, 1):
                for sign in (-1, 1):
                    coords = best_coords.clone()
                    coords[8 * block + component:8 * (block + 1):2] += sign * DELTA
                    if float(coords.min()) <= 0:
                        raise ValueError("The local trust region admitted a negative coefficient")
                    coords, dose = physical_factors(weights, energy, coords, measured)
                    losses = kl_by_domain(student, fit_rows, targets)
                    evaluations += 1
                    gains = [old - candidate for old, candidate in zip(best_losses, losses, strict=True)]
                    record = {"layers": [4 * block + 1, 4 * block + 4], "component": component,
                              "sign": sign, "bf16_dose": dose, "kl": losses, "gains": gains}
                    scored.append(record)
                    if min(gains) >= MIN_GAIN:
                        eligible.append((min(gains), sum(gains), -len(scored), coords.clone(), record))
        if not eligible:
            steps.append({"tested": scored, "accepted": None})
            break
        _, _, _, best_coords, winner = max(eligible, key=lambda item: item[:3])
        best_losses = winner["kl"]
        steps.append({"tested": scored, "accepted": winner})
        print("Accepted true KL move", iteration + 1, winner, flush=True)
    dose = locked.write_edit(weights, best_coords)
    replayed = kl_by_domain(student, fit_rows, targets)
    if replayed != best_losses:
        raise ValueError("Replaying the selected coordinates changed exact KL")
    edited = (best_coords != half).any().item()
    save(REPORT / "construction.json", {"full_kl_center": initial, "full_kl_final": replayed,
                                        "actual_bf16_dose": dose, "tested": evaluations,
                                        "teacher_forwards": len(targets),
                                        "student_full_logit_forwards": len(targets) * (evaluations + 2),
                                        "new_unique_calibration_tokens": sum(x.numel() for x in domains.values()),
                                        "reused_basis_tokens": int(prior_ids[:4].numel()), "backward_steps": 0,
                                        "steps": steps, "candidate_selected": bool(edited)})
    if not edited:
        print("No sign and group passed the full-vocabulary two-domain training criterion", flush=True)
        return
    import shutil

    from safetensors.torch import save_file
    OUT.mkdir(parents=True, exist_ok=True)
    for path in locked.ANCHOR.iterdir():
        if path.name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                         "vocab.json", "merges.txt"):
            shutil.copyfile(path, OUT / path.name)
    state = {k: v.cpu().contiguous() for k, v in student.state_dict().items() if k != "lm_head.weight"}
    count = sum(v.numel() for v in state.values())
    if count != locked.ANCHOR_PARAMETERS:
        raise ValueError("The repaired student no longer shares the frozen parameter count")
    save_file(state, OUT / "model.safetensors", metadata={"format": "pt"})
    mapping = {"parameters": count, "weight_sha256": sha256(OUT / "model.safetensors"),
               "protocol_sha256": sha256(REPORT / "protocol.json"), "actual_bf16_dose": dose,
               "coefficients": best_coords.tolist()}
    save(OUT / "mapping.json", mapping)
    del student, weights, targets, state
    gc.collect()
    torch.cuda.empty_cache()
    prepared = {task: task_inputs(Path(folder), task, tokenizer, {"context_length": 2048},
                                  {"tokens_per_batch": 8192}, None) for folder, task in ASSESS}
    rows = {task: {} for task in prepared}
    for role, path in (("teacher", locked.SOURCE), ("anchor", locked.ANCHOR),
                       ("matched_local", locked.OUT / "matched_local"), ("exact_kl", OUT)):
        net = load_checkpoint(path, device)
        if role != "teacher" and sum(p.numel() for p in net.parameters()) != count:
            raise ValueError("Reloading a matched arm changed its parameter budget")
        for task, batches in prepared.items():
            rows[task][role] = score_task(net, batches, 2048, True)
            save(REPORT / f"{task}_{role}.json", rows[task][role])
            print("Independent comparison", role, task, len(rows[task][role]), flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    paired = {
        task: {control: locked.paired(scores["exact_kl"], scores[control])
               for control in ("teacher", "anchor", "matched_local")} |
              {"matched_local_vs_teacher": locked.paired(scores["matched_local"], scores["teacher"])}
        for task, scores in rows.items()
    }
    results = {
        "paired": paired,
        "improved_method": all(result["matched_local"]["ci95"][1] < 1 for result in paired.values()),
        "teacher_quality": all(result["teacher"]["ci95"][1] <= 1.05 for result in paired.values()),
        "protocol_sha256": sha256(REPORT / "protocol.json"),
    }
    save(REPORT / "result.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (locked.OUT.parent / f"cuda{args.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)

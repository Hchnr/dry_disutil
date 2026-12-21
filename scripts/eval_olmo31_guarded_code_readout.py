"""Fold a guarded low-rank code-state transport into one existing BF16 output head."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_fusion_independent_domains as prior
from scripts import math_code_revision_diagnostic as diag
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer
from scripts.query_layered_frontier import write_student

REPORT = prior.PARENT / "guarded_code_readout"
LOCK = REPORT / "protocol.json"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_guarded_code_readout")
ART = WORK / "checkpoint"
RAW = Path("results/ifeval_fusion/olmo31_guarded_code_readout")
RECEIPT, PROBE = REPORT / "checkpoint.json", REPORT / "shadow.json"
MBPP = Path("data/diagnostics/mbpp_author_full.jsonl")
MBPP_SHA = "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"
CODE_TRAIN = REPORTS / "olmo31_execution_delta_restore/extended/protocol.json"
MATH = Path("data/diagnostics/hendrycks_math_train_21a5633")
MATH_SHA = {
    "algebra": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
    "number_theory": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
}
SALT = "drydistill/olmo31-guarded-code-readout-v1"
ROLES = ("fixed_masked", "code31")
HEAD = "lm_head.weight"
RANK, GAIN, RIDGE = 8, 0.5, 0.25
LIMIT, POSITIONS = 384, 16


def checked():
    lock = prior.read(LOCK)
    for name, fingerprint in lock["sources"].items():
        verify(Path(name), fingerprint)
    return lock


def training_candidates():
    verify(MBPP, MBPP_SHA)
    registered = {case["row"]["id"] for case in prior.read(CODE_TRAIN)["train"]}
    code = []
    for row in prior.jsonl(MBPP):
        key = f"mbpp-author-train-{row['task_id']}"
        if (
            key in registered
            and 601 <= row["task_id"] <= 974
            and not row["test_setup_code"].strip()
            and len(row["test_list"]) == 3
        ):
            code.append(
                {
                    "id": key,
                    "question": row["text"],
                    "reference": row["code"],
                    "tests": row["test_list"],
                }
            )
    math_rows = []
    for subject, digest in MATH_SHA.items():
        path = MATH / f"{subject}.parquet"
        verify(path, digest)
        for index, row in enumerate(pq.read_table(path, columns=["problem", "solution"]).to_pylist()):
            math_rows.append(
                {
                    "id": f"math-train-{subject}-{index:04d}",
                    "question": row["problem"],
                    "reference": row["solution"],
                }
            )
    return {"code": code, "math": math_rows}


def freeze():
    if LOCK.exists():
        return checked()
    previous = prior.checked()
    past = prior.history()
    past[prior.LOCK] = [
        record["row"]["question"] for cohort in previous["cohorts"].values() for record in cohort
    ]
    seen = {diag.words(q) for questions in past.values() for q in questions}
    grams = set().union(*(diag.grams(words) for words in seen))
    official_code = Path("data/diagnostics/humaneval.jsonl")
    code_seen = {diag.words(row["question"]) for row in prior.jsonl(official_code)}
    code_seen.update(diag.words(case["row"]["question"]) for case in previous["cohorts"]["code"])
    code_grams = set().union(*(diag.grams(words) for words in code_seen))
    settings = prior.read(diag.LOCK)["archived_code_settings"]["config"]
    tok = Tokenizer.from_file(previous["tokenizer"])
    models = {role: prior.checkpoint_sources()[role] for role in ROLES}
    other = Tokenizer.from_file(str(Path(models["code31"]["path"]) / "tokenizer.json"))
    rejected, cases = Counter(), {}
    for domain, choices in training_candidates().items():
        selected = []
        used, shingles = (code_seen, code_grams) if domain == "code" else (seen, grams)
        for row in sorted(choices, key=lambda x: sha256(f"{SALT}/{domain}/{x['id']}".encode()).digest()):
            question = row["question"].strip()
            words = diag.words(question)
            pieces = diag.grams(words)
            if words in used or pieces & shingles:
                rejected[f"{domain}_project_overlap"] += 1
                continue
            if domain == "code":
                prefix = "\n".join(f"# {line}" for line in question.splitlines()) + "\n"
            else:
                prefix, _ = prompt({"task": "gsm_diag", "question": question}, settings)
            text = prefix + row["reference"]
            encoded = tok.encode(text, add_special_tokens=False)
            if encoded.ids != other.encode(text, add_special_tokens=False).ids:
                rejected[f"{domain}_tokenizer_difference"] += 1
                continue
            if len(encoded.ids) > LIMIT or set(encoded.ids) & set(previous["reserved_aliases"]):
                rejected[f"{domain}_length_or_alias"] += 1
                continue
            possible = [i - 1 for i, (a, _) in enumerate(encoded.offsets) if a >= len(prefix) and i > 0]
            if len(possible) < 8:
                rejected[f"{domain}_short_reference"] += 1
                continue
            if domain == "code" and check(row["reference"], row["tests"]) != "pass":
                rejected["code_reference_ineligible"] += 1
                continue
            positions = [
                possible[j]
                for j in np.linspace(0, len(possible) - 1, min(len(possible), POSITIONS), dtype=int)
            ]
            selected.append(
                {
                    "id": row["id"],
                    "question": question,
                    "domain": domain,
                    "input": encoded.ids,
                    "positions": positions,
                    "subset": "fit" if len(selected) < 16 else "shadow",
                }
            )
            used.add(words)
            shingles.update(pieces)
            if len(selected) == 24:
                break
        if len(selected) != 24:
            raise ValueError(f"Only {len(selected)} clean cases in {domain}: {rejected}")
        cases[domain] = selected
    paths = {
        Path(__file__),
        MBPP,
        CODE_TRAIN,
        official_code,
        prior.LOCK,
        prior.REPORT / "scores.json",
        *past,
        *(MATH / f"{name}.parquet" for name in MATH_SHA),
        diag.LOCK,
        Path(prior.__file__),
        Path("src/drydistill/olmo_rope.py"),
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("scripts/query_layered_frontier.py"),
        *(Path(m["receipt"]) for m in models.values()),
        *(
            Path(m["path"]) / filename
            for m in models.values()
            for filename in ("config.json", "tokenizer.json")
        ),
    }
    plan = {
        "sources": {str(path): sha(path) for path in sorted(paths)},
        "cases": cases,
        "models": models,
        "rejected": rejected,
        "training_source": "Frozen MBPP author construction pool disjoint from evaluated LBPP and HumanEval, plus held-out MATH author train",
        "rank": RANK,
        "gain": GAIN,
        "ridge": RIDGE,
        "max_context": LIMIT,
        "positions_per_case_cap": POSITIONS,
        "procedure": "Fit a rank-eight final-state displacement from frozen fused to Code on author continuations. "
        "Project regression inputs off the complete observed math-state span. Fold only into existing output weights.",
        "shadow_gate": "Code KL to Code teacher must decrease at least 0.5 percent, code gold NLL may rise at most "
        "0.005 nat and math gold NLL may rise at most 0.005 nat versus the identical original head.",
        "admission": "After shadow gate, execute LBPP under exact existing protocol and compare pairwise; "
        "existing score table known, no LBPP text or output used for fitting.",
        "previous_locks_sha256": sha(prior.LOCK),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("frozen", sha(LOCK), {k: len(v) for k, v in cases.items()}, rejected, flush=True)
    return plan


@torch.inference_mode()
def capture(role, device):
    p = checked()
    spec = p["models"][role]
    folder = Path(spec["path"])
    for filename, fingerprint in spec["shards"].items():
        verify(folder / filename, fingerprint)
    path = WORK / f"{role}_features.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model = load_checkpoint(folder, device)
    if model.get_input_embeddings().weight.data_ptr() == model.lm_head.weight.data_ptr():
        raise ValueError("Readout is tied to the embedding")
    if sum(t.numel() for t in model.parameters()) != prior.PARAMETERS:
        raise ValueError("Unexpected physical model size")
    result, targets = {}, {}
    costs = Counter()
    with olmo_layer_rope(model):
        for domain, cases in p["cases"].items():
            if role == "code31" and domain != "code":
                continue
            for case in cases:
                ids = torch.tensor(case["input"], device=device).unsqueeze(0)
                states = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
                pos = torch.tensor(case["positions"], device=device)
                result[case["id"]] = states[pos].cpu()
                targets[case["id"]] = ids[0, pos + 1].cpu()
                costs[f"{domain}_forward_tokens"] += ids.numel()
                costs[f"{domain}_forwards"] += 1
    pending = path.with_suffix(".pending")
    torch.save(
        {
            "protocol_sha256": sha(LOCK),
            "role": role,
            "costs": dict(costs),
            "states": result,
            "targets": targets,
        },
        pending,
    )
    pending.replace(path)
    print(role, costs, sha(path), flush=True)


def residual_factors(anchor, expert, math):
    """Return input/output factors of the ridge map without constructing its square matrix."""
    _, singular, vectors = torch.linalg.svd(torch.nn.functional.normalize(math, dim=1), full_matrices=False)
    guard = vectors[singular > singular[0] * 1e-5]
    projected = anchor - (anchor @ guard.T) @ guard
    left, spectrum, output = torch.linalg.svd(expert - anchor, full_matrices=False)
    kernel = projected @ projected.T
    regularizer = kernel.diag().mean() * RIDGE
    coeff = torch.linalg.solve(
        kernel + torch.eye(len(kernel), device=kernel.device) * regularizer, left[:, :RANK] * spectrum[:RANK]
    )
    return projected.T @ coeff, output[:RANK], guard


def stack(payload, cases, domain, subset, key):
    return torch.cat([payload[key][c["id"]] for c in cases[domain] if c["subset"] == subset])


def logit_metrics(states, reference_states, labels, original, modified):
    before = torch.nn.functional.linear(states, original).float().log_softmax(-1)
    after = torch.nn.functional.linear(states, modified).float().log_softmax(-1)
    reference = torch.nn.functional.linear(reference_states, original).float().log_softmax(-1)
    probability = reference.exp()
    return {
        "positions": len(states),
        "anchor_kl": float((probability * (reference - before)).sum(-1).mean()),
        "candidate_kl": float((probability * (reference - after)).sum(-1).mean()),
        "anchor_nll": float(-before.gather(1, labels[:, None]).mean()),
        "candidate_nll": float(-after.gather(1, labels[:, None]).mean()),
        "anchor_teacher_top1": int((before.argmax(-1) == reference.argmax(-1)).sum()),
        "candidate_teacher_top1": int((after.argmax(-1) == reference.argmax(-1)).sum()),
    }


@torch.inference_mode()
def build(device):
    plan = checked()
    if PROBE.exists():
        raise FileExistsError(PROBE)
    inputs = {role: WORK / f"{role}_features.pt" for role in ROLES}
    captured = {
        role: torch.load(path, map_location="cpu", weights_only=True) for role, path in inputs.items()
    }
    for role, obj in captured.items():
        verify(LOCK, obj["protocol_sha256"])
        if obj["role"] != role:
            raise ValueError("Swapped capture identity")
        for case in (
            c
            for domain in plan["cases"].values()
            for c in domain
            if role == "fixed_masked" or c["domain"] == "code"
        ):
            expected = torch.tensor([case["input"][i + 1] for i in case["positions"]])
            if not torch.equal(obj["targets"][case["id"]], expected):
                raise ValueError("Capture answer positions differ")
    anchor, teacher = [captured[role] for role in ROLES]
    cases = plan["cases"]
    ppath = Path(plan["models"]["fixed_masked"]["path"])
    verify(ppath / "model.safetensors", plan["models"]["fixed_masked"]["shards"]["model.safetensors"])
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    a, b, g = (
        stack(records, cases, domain, "fit", "states").to(device).float()
        for records, domain in ((anchor, "code"), (teacher, "code"), (anchor, "math"))
    )
    u, v, guard = residual_factors(a, b, g)
    guard_overlap = float((guard @ u).norm() / u.norm())
    if guard_overlap > 1e-4:
        raise ValueError("The fitted map interferes with the declared math-state protections before rounding")
    with safe_open(ppath / "model.safetensors", framework="pt", device="cpu") as handle:
        original = handle.get_tensor(HEAD).to(device)
        modified = torch.empty_like(original)
        nonzero = 0
        energy = 0.0
        for lo in range(0, len(original), 2048):
            before = original[lo : lo + 2048].float()
            after = (before + GAIN * ((before @ v.T) @ u.T)).bfloat16()
            modified[lo : lo + len(after)] = after
            delta = after.float() - before
            nonzero += int(delta.count_nonzero())
            energy += float(delta.square().sum(dtype=torch.float64))
        if nonzero == 0:
            raise ValueError("Guarded update has no realized BF16 change")
        stats = {}
        for domain, ref in (("code", teacher), ("math", anchor)):
            states = stack(anchor, cases, domain, "shadow", "states").to(device)
            reference = stack(ref, cases, domain, "shadow", "states").to(device)
            labels = stack(anchor, cases, domain, "shadow", "targets").to(device)
            stats[domain] = logit_metrics(states, reference, labels, original, modified)
        code, math = stats["code"], stats["math"]
        gate = (
            code["candidate_kl"] <= code["anchor_kl"] * 0.995
            and code["candidate_nll"] - code["anchor_nll"] <= 0.005
            and math["candidate_nll"] - math["anchor_nll"] <= 0.005
        )
        proof = {
            "protocol_sha256": sha(LOCK),
            "captures": {role: sha(path) for role, path in inputs.items()},
            "training_costs": {role: obj["costs"] for role, obj in captured.items()},
            "shadow": stats,
            "guard_rank": len(guard),
            "relative_guard_overlap": guard_overlap,
            "realized_coordinates": nonzero,
            "realized_bf16_squared_displacement": energy,
            "gate_passed": bool(gate),
        }
        write_json(PROBE, proof)
        print(json.dumps(proof, indent=2), flush=True)
        if not gate:
            return
        names = tuple(handle.keys())
        state = {name: handle.get_tensor(name) for name in names if name != HEAD}
        state[HEAD] = modified.cpu()
        parameters = sum(t.numel() for t in state.values())
        if parameters != prior.PARAMETERS:
            raise ValueError("Unexpected physical shape after folding")
        weights = write_student(state, prior.read(ppath / "config.json"), ppath, ART)
    write_json(
        RECEIPT,
        {
            "protocol_sha256": sha(LOCK),
            "shadow_sha256": sha(PROBE),
            "path": str(ART),
            "weights_sha256": weights,
            "parameters": parameters,
            "modified_tensors": [HEAD],
            "config_sha256": sha(ART / "config.json"),
            "tokenizer_sha256": sha(ART / "tokenizer.json"),
        },
    )


@torch.inference_mode()
def code_test(device):
    checked()
    result = prior.read(RECEIPT)
    verify(LOCK, result["protocol_sha256"])
    verify(PROBE, result["shadow_sha256"])
    verify(ART / "model.safetensors", result["weights_sha256"])
    archive = prior.checked()
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(ART, device)
    if sum(t.numel() for t in model.parameters()) != result["parameters"]:
        raise ValueError("Native reload has incorrect parameter count")
    tok = Tokenizer.from_file(archive["tokenizer"])
    witness = WitnessTokenizer(tok)
    jobs = [(case["row"], case["input"], archive["caps"]["code"]) for case in archive["cohorts"]["code"]]
    rows = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=archive["batch"], context=archive["context"])
        preflight = decoder.verify(jobs[0][1][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native LBPP preflight failed")
        for case, text, _, finish in decoder.generate(jobs, archive["stops"], witness, lambda _c, _t: False):
            source = case["prompt"] + prior.CODE_SUFFIX.split(text, maxsplit=1)[0]
            verdict = check(source, case["tests"])
            rows.append(
                {
                    "id": case["id"],
                    "verdict": verdict,
                    "finish": finish,
                    "text": text,
                    "ids": list(witness.ids),
                }
            )
            if not len(rows) % 16:
                print("LBPP", len(rows), len(jobs), flush=True)
    if Counter(row["id"] for row in rows) != Counter(c[0]["id"] for c in jobs):
        raise ValueError("Incomplete LBPP execution results")
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "lbpp.json"
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "checkpoint_sha256": sha(RECEIPT),
            "preflight": preflight,
            "rows": rows,
        },
    )
    result_rows = {row["id"]: int(row["verdict"] == "pass") for row in rows}
    old = prior.read(prior.REPORT / "scores.json")
    reference = {
        role: {row["id"]: row["primary"] for row in old["per_item"][role]["code"]} for role in prior.ROLES
    }
    order = [c[0]["id"] for c in jobs]
    arrays = np.array(
        [
            [r[i] for i in order]
            for r in (result_rows, reference["fixed_masked"], reference["code31"], reference["math31"])
        ],
        dtype=float,
    )
    point, margin = bootstrap({"code": arrays}, 10_000, 20261219)
    comparison = {}
    for index, role in enumerate(prior.ROLES, 1):
        comparison[role] = {
            "points": float(point["code"][0] - point["code"][index]),
            "interval95": np.quantile(margin["code"][0] - margin["code"][index], [0.025, 0.975]).tolist(),
        }
    summary = {
        "protocol_sha256": sha(LOCK),
        "previous_scores_sha256": sha(prior.REPORT / "scores.json"),
        "count": len(order),
        "correct": arrays.sum(1).astype(int).tolist(),
        "role_order": ["readout", *prior.ROLES],
        "raw_sha256": sha(path),
        "paired": comparison,
    }
    write_json(REPORT / "lbpp_scores.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "capture", "build", "code"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "capture":
        if args.role is None:
            parser.error("capture requires --role")
        capture(args.role, args.device)
    else:
        {"build": build, "code": code_test}[args.stage](args.device)

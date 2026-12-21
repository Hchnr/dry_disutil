"""Measure an exact same-mask Q/K denominator oracle on disjoint training text."""

import argparse
import ast
import hashlib
import json
import re
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection
from scripts import eval_olmo31_uniform_protected_qk as protected
from scripts.ifeval_run import sha, verify, write_json

REPORT = protected.REPORT / "denominator_oracle"
LOCK = REPORT / "protocol.json"
RAW = protected.RAW / "denominator_oracle" / "detail.json"
DATA = Path("data/diagnostics")
MATH = DATA / "gsm8k_author_train.jsonl"
CODE = DATA / "mbpp_author_full.jsonl"
TRAIN = {
    MATH: "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    CODE: "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
}
LBPP = DATA / "lbpp_python_054f32b.parquet"
LENGTH, TRAIN_EXAMPLES, VERIFY_EXAMPLES, BATCH = 128, 8, 4, 4
SEED = "drydistill/olmo31-protected-qk/exact-denominator-v1"
read = protected.read


def jsonl(file):
    return [json.loads(line) for line in file.read_text().splitlines() if line]


def fields(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("question", "problem", "prompt", "instruction") and isinstance(value, str):
                yield value
            elif isinstance(value, (list, dict)):
                yield from fields(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from fields(value)


def signatures(question):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", question).casefold())
    return " ".join(words), " ".join("<number>" if w.isdecimal() else w for w in words)


def history():
    references = {
        file: list(fields(jsonl(file)))
        for file in (DATA / "gsm8k.jsonl", DATA / "humaneval.jsonl", DATA / "math500_prm800k_7ecc794.jsonl")
    }
    if LBPP.exists():
        references[LBPP] = list(fields(pq.read_table(LBPP).to_pylist()))
    references[CODE] = [r["text"] for r in jsonl(CODE) if r["task_id"] <= 600]
    for folder in (Path("configs"), Path("reports/delta_geometry")):
        for file in sorted(folder.rglob("*.json")):
            if REPORT in file.parents or not any(
                x in file.stem for x in ("lock", "protocol", "plan", "selection")
            ):
                continue
            prompts = list(fields(read(file)))
            if prompts:
                references[file] = prompts
    return references


def examples(tokenizer, observed):
    math = [
        (
            f"gsm8k-author-train-{i}",
            r["question"],
            "Problem: " + r["question"] + "\nSolution:\n",
            r["answer"].replace("#### ", "Answer: "),
        )
        for i, r in enumerate(jsonl(MATH))
    ]
    code = []
    for row in jsonl(CODE):
        if not 601 <= row["task_id"] <= 974:
            continue
        text = row["code"].replace("\r\n", "\n")
        try:
            ast.parse(text)
        except SyntaxError:
            continue
        question = row["text"]
        header = "\n".join("# " + line for line in question.splitlines()) + "\n\n"
        code.append((f"mbpp-author-train-{row['task_id']}", question, header, text))
    output = {"calibration": {}, "verification": {}}
    for domain, rows in (("math", math), ("code", code)):
        cases = []
        for uid, question, prompt, body in sorted(
            rows, key=lambda r: hashlib.sha256(f"{SEED}/{r[0]}".encode()).digest()
        ):
            markers = signatures(question)
            if any(x in observed for x in markers):
                continue
            a = tokenizer.encode(prompt, add_special_tokens=False).ids
            b = tokenizer.encode(body, add_special_tokens=False).ids
            if not 1 <= len(a) <= LENGTH - 40 or len(a) + len(b) < LENGTH:
                continue
            ids = (a + b)[:LENGTH]
            cases.append(
                {
                    "id": uid,
                    "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                    "ids": ids,
                    "prompt_tokens": len(a),
                    "reference_tokens": LENGTH - len(a),
                }
            )
            observed.update(markers)
            if len(cases) == TRAIN_EXAMPLES + VERIFY_EXAMPLES:
                break
        if len(cases) != TRAIN_EXAMPLES + VERIFY_EXAMPLES:
            raise ValueError(f"Not enough fresh {domain} training examples: {len(cases)}")
        output["calibration"][domain], output["verification"][domain] = (
            cases[:TRAIN_EXAMPLES],
            cases[TRAIN_EXAMPLES:],
        )
    return output


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for path, digest in plan["sources"].items():
            verify(Path(path), digest)
        return plan
    if RAW.exists():
        raise ValueError("Observed oracle outputs before the diagnostic was frozen")
    for path, expected in TRAIN.items():
        verify(path, expected)
    receipt = read(protected.BUILD)
    parent_receipt = protected.existing.uniform.receipt(protected.CANDIDATE)
    parent = read(parent_receipt)
    dense, compact = Path(parent["path"]), Path(receipt["path"])
    if (
        parent["weights_sha256"] != receipt["fused_source_sha256"]
        or not parent["weights_sha256"].startswith("e62b0e443ae7")
        or not receipt["weights_sha256"].startswith("d97b9eacac91")
    ):
        raise ValueError("Expected exact formal fused parent and exact compact child")
    verify(dense / "tokenizer.json", receipt["tokenizer_sha256"])
    verify(compact / "tokenizer.json", receipt["tokenizer_sha256"])
    references = history()
    observed = {tag for questions in references.values() for q in questions for tag in signatures(q)}
    cohorts = examples(Tokenizer.from_file(str(dense / "tokenizer.json")), observed)
    files = {
        Path(__file__),
        MATH,
        CODE,
        protected.BUILD,
        protected.DESIGN,
        parent_receipt,
        *references,
        dense / "config.json",
        dense / "tokenizer.json",
        compact / "config.json",
        compact / "tokenizer.json",
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/width_search.py"),
        Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/olmo_rope.py"),
    }
    plan = {
        "source_weights": {
            "dense": {
                "path": str(dense),
                "sha256": parent["weights_sha256"],
                "parameters": parent["parameters"],
            },
            "compact": {
                "path": str(compact),
                "sha256": receipt["weights_sha256"],
                "parameters": receipt["parameters"],
            },
        },
        "cohorts": cohorts,
        "sequence_length": LENGTH,
        "batch": BATCH,
        "seed": SEED,
        "calibration_input_tokens": 2 * TRAIN_EXAMPLES * LENGTH,
        "verification_input_tokens": 2 * VERIFY_EXAMPLES * LENGTH,
        "target_tokens": {
            s: {d: sum(c["reference_tokens"] for c in cases) for d, cases in domains.items()}
            for s, domains in cohorts.items()
        },
        "target_tokens_definition": "First 128 tokens of each original supervised training example; prompts and "
        "reference continuations encoded separately and concatenated. For outcome scores "
        "only the reference suffix is scored. All sequences independently attended.",
        "scoping": "No backward, fitting, generation, weight writes, formal examples, or MATH/LBPP fixtures. "
        "Two disjoint frozen splits drawn from official GSM8K and MBPP training only. No exact normalized "
        "or whole-question number-masked matches to recorded prior prompts or between the two splits.",
        "gate": {
            "verification_code_pooled_kl_relative_reduction_min": 0.20,
            "verification_math_pooled_kl_relative_increase_max": 0.05,
        },
        "readouts": "Mean dense-parent-to-student categorical KL over scored reference tokens, with ground-truth "
        "NLL separately. Per-layer native O project error relative to the dense layer on identical "
        "dense residual inputs, O and activations frozen. Track exact and approximate denominator "
        "energy errors per Q/K projection. Run full compact both ways to account for upstream drift.",
        "oracle": "Use actual same-checkpoint deleted BF16 rows on current input and sum their squared BF16 "
        "projections in FP32. Keep compact active BF16 outputs and gains unchanged, zero the fake energy "
        "slot, use unchanged 4096 RMS divisor and eps. Added reference weight read only, no export.",
        "sources": {str(f): sha(f) for f in sorted(files)},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("oracle lock", sha(LOCK), plan["target_tokens"], flush=True)
    return plan


class DenominatorOracle:
    def __init__(self, teacher, student):
        self.state = {}
        self.mode = "native"
        self.handles = []
        for i, (a, b) in enumerate(zip(teacher.model.layers, student.model.layers, strict=True)):
            for kind in ("q", "k"):
                dense = getattr(a.self_attn, f"{kind}_proj")
                compact = getattr(b.self_attn, f"{kind}_proj")
                norm = getattr(b.self_attn, f"{kind}_norm")
                if not isinstance(compact, CompactProjection) or norm.weight[compact.energy_slot] != 0:
                    raise ValueError("Expected a kernel-inactive energy slot and the exact compact support")
                mask = torch.ones(compact.out_features, device=compact.keep.device, dtype=torch.bool)
                mask[compact.keep] = False
                if not torch.equal(compact.weight[: len(compact.keep)], dense.weight[compact.keep]):
                    raise ValueError("Dense source and compact retained projection disagree")
                key = i, kind
                self.handles.append(
                    compact.register_forward_hook(self.project(key, dense.weight[mask].detach()))
                )
                self.handles.append(norm.register_forward_hook(self.normalize(key)))

    def project(self, key, dropped):
        def hook(module, args, output):
            if self.mode == "native":
                return
            (hidden,) = args
            true = F.linear(hidden, dropped).float().square().sum(-1)
            fp = output.float()
            approximate = fp[..., module.energy_slot].square()
            fp[..., module.energy_slot] = 0
            variance = (fp.square().sum(-1) + true) / module.out_features
            self.state[key] = (
                fp,
                variance,
                (approximate - true) / (variance.clamp_min(1e-8) * module.out_features),
            )
            return

        return hook

    def normalize(self, key):
        def hook(module, args, output):
            if self.mode != "oracle":
                return None
            fp, variance, err = self.state[key]
            self.state[key] = err
            scale = (variance.unsqueeze(-1) + module.variance_epsilon).rsqrt()
            return (module.weight * (fp * scale)).to(output.dtype)

        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


@contextmanager
def local_pairs(teacher, student, oracle, positions, records):
    handles = []

    def compare(layer, compact_attention):
        def hook(_, args, kwargs, output):
            try:
                oracle.mode = "native"
                plain = compact_attention(*args, **kwargs)[0]
                oracle.mode = "oracle"
                corrected = compact_attention(*args, **kwargs)[0]
            finally:
                oracle.mode = "native"
            expected = output[0].float()
            energy = expected.square().sum(-1).clamp_min(1e-8)
            ratio = lambda x: (x.float() - expected).square().sum(-1) / energy
            statistics = (
                ratio(plain),
                ratio(corrected),
                oracle.state.pop((layer, "q")).abs(),
                oracle.state.pop((layer, "k")).abs(),
            )
            records[layer] = [x[positions].cpu().tolist() for x in statistics]

        return hook

    try:
        for layer, (a, b) in enumerate(zip(teacher.model.layers, student.model.layers, strict=True)):
            handles.append(a.self_attn.register_forward_hook(compare(layer, b.self_attn), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def token_metrics(reference, student, targets):
    logp = reference.float().log_softmax(-1)
    mine = student.float().log_softmax(-1)
    index = targets[:, None]
    return {
        "kl": (logp.exp() * (logp - mine)).sum(-1).clamp_min(0).cpu().tolist(),
        "nll": (-mine.gather(1, index).squeeze(1)).cpu().tolist(),
        "reference_nll": (-logp.gather(1, index).squeeze(1)).cpu().tolist(),
        "teacher_top1": (logp.argmax(1) == mine.argmax(1)).cpu().tolist(),
        "gold_top1": (mine.argmax(1) == targets).cpu().tolist(),
    }


@torch.inference_mode()
def run(device):
    p = freeze()
    if RAW.exists():
        verify(LOCK, read(RAW)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    models = {}
    for name, m in p["source_weights"].items():
        path = Path(m["path"])
        verify(path / "model.safetensors", m["sha256"])
        models[name] = load_checkpoint(path, device)
        if sum(w.numel() for w in models[name].parameters()) != m["parameters"]:
            raise ValueError("The loaded model does not match the locked physical checkpoint")
    teacher, student = models.values()
    oracle = DenominatorOracle(teacher, student)
    start = monotonic()
    rows = []
    try:
        for split, domains in p["cohorts"].items():
            for domain, cases in domains.items():
                for offset in range(0, len(cases), p["batch"]):
                    batch = cases[offset : offset + p["batch"]]
                    ids = torch.tensor([x["ids"] for x in batch], device=device)
                    pos = torch.arange(ids.shape[1], device=device)[None, :].expand_as(ids)
                    prompt = torch.tensor([c["prompt_tokens"] for c in batch], device=device)[:, None]
                    target = (pos >= prompt - 1) & (pos < ids.shape[1] - 1)
                    token_targets = ids[:, 1:][target[:, :-1]]
                    layer = {}
                    with olmo_layer_rope(teacher), local_pairs(teacher, student, oracle, target, layer):
                        full = teacher(ids, use_cache=False).logits[target]
                    with olmo_layer_rope(student):
                        base = student(ids, use_cache=False).logits[target]
                        oracle.mode = "oracle"
                        corrected = student(ids, use_cache=False).logits[target]
                    oracle.mode = "native"
                    oracle.state.clear()
                    measures = {
                        "native": token_metrics(full, base, token_targets),
                        "oracle": token_metrics(full, corrected, token_targets),
                    }
                    rows.append(
                        {
                            "split": split,
                            "domain": domain,
                            "cases": [c["id"] for c in batch],
                            "position_counts": [c["reference_tokens"] for c in batch],
                            "method": measures,
                            "layers": layer,
                        }
                    )
                    print(
                        split,
                        domain,
                        offset + len(batch),
                        len(cases),
                        round(monotonic() - start, 2),
                        flush=True,
                    )
    finally:
        oracle.close()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        RAW,
        {
            "protocol_sha256": sha(LOCK),
            "device": device,
            "wall_seconds": monotonic() - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "model_forwards": {k: len(rows) for k in ("dense", "compact_native", "compact_oracle")},
            "additional_local_attention_calls": 2 * 32 * len(rows),
            "rows": rows,
        },
    )
    report()


def report():
    p = freeze()
    raw = read(RAW)
    verify(LOCK, raw["protocol_sha256"])
    by_split = {}
    for split, domains in p["cohorts"].items():
        result = {}
        for domain, cases in domains.items():
            batches = [b for b in raw["rows"] if b["split"] == split and b["domain"] == domain]
            if [i for b in batches for i in b["cases"]] != [c["id"] for c in cases]:
                raise ValueError("Raw diagnostics do not match frozen case order")
            n = p["target_tokens"][split][domain]
            metrics = {}
            for method in ("native", "oracle"):
                for k in ("kl", "nll", "reference_nll", "teacher_top1", "gold_top1"):
                    values = [x for b in batches for x in b["method"][method][k]]
                    if len(values) != n or not np.isfinite(values).all():
                        raise ValueError("Wrong number of finite paired target values")
                    metrics.setdefault(method, {})[k] = float(np.mean(values))
            keys = (
                "native_o_relative_mse",
                "oracle_o_relative_mse",
                "q_denominator_energy_error_abs",
                "k_denominator_energy_error_abs",
            )
            layers = []
            for i in range(32):
                stats = {}
                for j, k in enumerate(keys):
                    v = [x for b in batches for x in b["layers"][str(i)][j]]
                    if len(v) != n or not np.isfinite(v).all():
                        raise ValueError("Wrong number of finite layerwise target values")
                    stats[k] = float(np.mean(v))
                layers.append({"layer": i + 1, **stats})
            result[domain] = {
                "target_tokens": n,
                "method": metrics,
                "layers": layers,
                "kl_relative_change": metrics["oracle"]["kl"] / metrics["native"]["kl"] - 1,
            }
        by_split[split] = result
    q = by_split["verification"]
    admitted = (
        -q["code"]["kl_relative_change"] >= p["gate"]["verification_code_pooled_kl_relative_reduction_min"]
        and q["math"]["kl_relative_change"] <= p["gate"]["verification_math_pooled_kl_relative_increase_max"]
    )
    summary = {
        "protocol_sha256": sha(LOCK),
        "raw_sha256": sha(RAW),
        "gate_met": admitted,
        "results": by_split,
        **{
            k: raw[k]
            for k in (
                "device",
                "wall_seconds",
                "peak_allocated_gib",
                "model_forwards",
                "additional_local_attention_calls",
            )
        },
    }
    write_json(REPORT / "scores.json", summary)
    print(
        "oracle verification gate", admitted, {k: v["kl_relative_change"] for k, v in q.items()}, flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.stage == "run":
        run(args.device)
    else:
        {"freeze": freeze, "report": report}[args.stage]()

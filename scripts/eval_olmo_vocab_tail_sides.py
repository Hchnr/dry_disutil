"""Compare matched input-only and output-only factors for the same OLMo token tail."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_anchored_ffn import host, old_c4_hosts_and_texts
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import paired_accuracy, paired_ppl
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail

TEMP = Path("/tmp/dry_disutil_20261218")
REPORTS = Path("reports/query_compact")
ROOT = REPORTS / "olmo3_vocab_tail_sides"
WORK = TEMP / "olmo3_vocab_tail_sides"
TEACHER = Path("data/models/olmo-base")
ANCHOR = TEMP / "query_layered_frontier/tail_transport5098"
MASK = TEMP / "olmo3_bpe_visibility/context_envelope/mapping.json"
MASK_PLAN = REPORTS / "olmo3_bpe_context_envelope/plan.json"
RAW = TEMP / "qwen15b_vocab_causal_paths/validation07.gz"
ROLES = ("teacher", "anchor", "input", "head")
TENSORS = {"input": "model.embed_tokens.weight", "head": "lm_head.weight"}
FORMAL = ("wiki_test", "piqa", "arc_easy", "hellaswag")
SEED, RANK, SIZE, WIDTH = 2026121939, 512, 100278, 4096
FRESH, WINDOW, CHUNK, BATCH = 96, 1536, 1536, 8192
PARAMETERS = 7_298_011_136


def read(path):
    return json.loads(path.read_text())


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen source changed: {path}")
    else:
        save(path, value)
    return read(path)


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Changed {path}")


def selection(tokenizer):
    hosts, bodies, refs = old_c4_hosts_and_texts()
    exclusions = ((REPORTS / "qwen15b_rank512_causal_vocab/plan.json", ("documents",)),
                  (REPORTS / "qwen15b_rank512_target_pca/plan.json", ("fresh_c4_shard07", "records")),
                  (REPORTS / "qwen15b_rank512_web_exchange/plan.json", ("new_web", "train_records")),
                  (REPORTS / "qwen15b_rank512_web_exchange/plan.json", ("new_web", "blind_records")))
    for path, keys in exclusions:
        part = read(path)
        for key in keys:
            part = part[key]
        hosts.update(row["host"] for row in part)
        bodies.update(row.get("text_sha256") or row.get("source_text_sha256") for row in part)
        refs[str(path)] = sha256(path)
    previous = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf-8") as stream:
        source = list(enumerate(json.loads(line) for line in stream))
    source.sort(key=lambda row: hashlib.sha256(f"olmo3-asymmetric-tail-c4-20261219/{row[0]}".encode()).digest())
    records = []
    for index, row in source:
        domain = host(row)
        digest = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or digest in bodies:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        hosts.add(domain)
        bodies.add(digest)
        records.append({"id": f"olmo-tail-c4-validation07-{index:06d}", "host": domain, "text_sha256": digest, "ids": ids})
        if len(records) == FRESH:
            break
    if len(records) != FRESH:
        raise ValueError("Insufficient independent C4 document support")
    return {"records": records, "previous_hosts": previous, "raw_sha256": sha256(RAW)}, refs


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    tokenizer_file = ANCHOR / "tokenizer.json"
    reference = read(ANCHOR / "mapping.json")
    vocabulary = read(MASK)
    selected = sorted(vocabulary["removed_teacher_ids"])
    if len(selected) != 21248 or len(set(selected)) != len(selected) or not 0 <= min(selected) <= max(selected) < SIZE:
        raise ValueError("Expected the earlier published 21,248-row exposure mask")
    if sha256(tokenizer_file) != sha256(TEACHER / "tokenizer.json"):
        raise ValueError("Expected the same original tokenizer on both source models")
    fresh, references = selection(Tokenizer.from_file(str(tokenizer_file)))
    language = {"pg19": {"dir": "data/pg19", "task": "wiki_pg19_test", "context": 2048},
                "c4": {"dir": "data/query_frontier_confirmation", "task": "wiki_c4_confirmation", "context": 2048}}
    datasets = [Path(spec["dir"]) / f"{spec['task']}.jsonl" for spec in language.values()]
    datasets += [Path("data/eval") / f"{task}.jsonl" for task in FORMAL]
    source = [MASK, MASK_PLAN, ANCHOR / "config.json", ANCHOR / "mapping.json", tokenizer_file,
              TEACHER / "source.json", TEACHER / "tokenizer.json", Path(__file__),
              Path("src/drydistill/olmo_vocab_tail.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
              Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"), *datasets]
    savings = len(selected) * WIDTH - (len(selected) + WIDTH) * RANK
    protocol = {
        "baseline": str(ANCHOR), "source_weights_sha256": reference["model_sha256"],
        "parameters": {"teacher": PARAMETERS, "anchor": reference["parameters"],
                       "input": reference["parameters"] - savings, "head": reference["parameters"] - savings},
        "selected_ids": selected, "rank": RANK, "fresh": fresh, "language": language, "formal": list(FORMAL),
        "settings": {"batch": BATCH, "logits_chunk": CHUNK, "bootstrap": 10_000, "seed": SEED},
        "rules": {"construction": "Same raw BF16 Frobenius-optimal truncated PCA separately on the selected "
                                  "input or head matrix in an otherwise fixed untied checkpoint. No fresh samples, "
                                  "teacher forward or backward. Rank/IDs fixed before any scores. The row mask "
                                  "comes from the published context-envelope experiment and inherits its data cost.",
                  "primary": "paired fresh C4 plus both previously used language-reference cohorts at upper <=2% "
                             "against the full teacher. Qualifying arm(s) receive the original utility gate.",
                  "original": {"wiki_upper": 5, "macro_lower_pp": -1, "each_lower_pp": -3}},
        "checksums": references | {str(path): sha256(path) for path in source},
    }
    return seal(ROOT / "plan.json", protocol)


def protocol():
    plan = read(ROOT / "plan.json")
    for path, expected in plan["checksums"].items():
        verify(Path(path), expected)
    return plan


@torch.inference_mode()
def build(role, device):
    start = monotonic()
    plan = protocol()
    literal = ANCHOR / "model.safetensors"
    verify(literal, plan["source_weights_sha256"])
    state = load_file(literal)
    name = TENSORS[role]
    reference = state[name]
    if reference.shape != (SIZE, WIDTH) or reference.dtype != torch.bfloat16:
        raise ValueError("Changed untied vocabulary tensor")
    selected = torch.tensor(plan["selected_ids"])
    dense = torch.ones(SIZE, dtype=torch.bool)
    dense[selected] = False
    kept = dense.nonzero().flatten()
    x = reference.index_select(0, selected).to(device=device, dtype=torch.float32)
    eigenvalues, direction = torch.linalg.eigh(x.T @ x)
    axes = direction[:, -RANK:].contiguous()
    coefficients = x @ axes
    reconstruction = coefficients @ axes.T
    order = torch.empty(SIZE, dtype=torch.long)
    order[kept] = torch.arange(len(kept))
    order[selected] = torch.arange(len(selected)) + len(kept)
    prefix = name.removesuffix(".weight")
    state.update({name: reference.index_select(0, kept),
                  prefix + ".basis": axes.T.contiguous().to(dtype=torch.bfloat16, device="cpu"),
                  prefix + ".coefficients": coefficients.to(dtype=torch.bfloat16, device="cpu")})
    count = sum(tensor.numel() for tensor in state.values())
    if count != plan["parameters"][role]:
        raise ValueError("Changed the frozen physical budget")
    target = WORK / role
    target.mkdir(exist_ok=True, parents=True)
    for file in ANCHOR.iterdir():
        if file.suffix in (".txt", ".json") and file.name != "mapping.json":
            copyfile(file, target / file.name)
    save(target / "mapping.json", {"factor_side": role, "logical_rows": order.tolist(), "parameters": count,
                                   "plan_sha256": sha256(ROOT / "plan.json")})
    pending = target / "weights.partial"
    save_file(state, pending, metadata={"format": "pt"})
    pending.replace(target / "model.safetensors")
    with safe_open(target / "model.safetensors", framework="pt") as exported, safe_open(literal, framework="pt") as original:
        unchanged = set(original.keys()) - {name}
        expected = unchanged | {name, prefix + ".basis", prefix + ".coefficients"}
        if set(exported.keys()) != expected or any(
            not torch.equal(exported.get_tensor(k), original.get_tensor(k)) for k in unchanged
        ) or not torch.equal(exported.get_tensor(name), state[name]):
            raise ValueError("An exact weight changed in storage")
    del state, reference
    model = load_vocab_tail(target, device)
    mixed = plan["fresh"]["records"][0]["ids"][:12] + [int(selected[0]), int(selected[-1])]
    ids = torch.tensor([mixed], device=device)
    with olmo_layer_rope(model):
        first = model(input_ids=ids, logits_to_keep=1, use_cache=True)
    if first.logits.shape != (1, 1, SIZE) or not torch.isfinite(first.logits).all():
        raise ValueError("The native mixed-token forward could not recover the original logical vocabulary")
    save(ROOT / f"{role}.json", {"parameters": count, "plan_sha256": sha256(ROOT / "plan.json"),
         "weight_sha256": sha256(target / "model.safetensors"), "mapping_sha256": sha256(target / "mapping.json"),
         "selected_matrix_relative_squared_error": float((x - reconstruction).square().sum() / x.square().sum()),
         "spectral_energy_retained": float(eigenvalues[-RANK:].sum() / eigenvalues.sum()),
         "unchanged_source_tensors": len(expected) - 3, "seconds": monotonic() - start,
         "tokenizer_sha256": sha256(target / "tokenizer.json")})
    print(role, count, "constructed and verified", flush=True)


def make_inputs(plan, tokenizer, subset):
    if subset == "formal":
        return {task: list(batches(sequences(Path("data/eval"), task, tokenizer, 2048), BATCH)) for task in FORMAL}
    result = {key: list(batches(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]), BATCH))
              for key, spec in plan["language"].items()}
    result["fresh_c4"] = list(batches(
        (window for r in plan["fresh"]["records"] for window in wiki_windows(r["id"], r["ids"], WINDOW)), BATCH))
    return result


@torch.inference_mode()
def run(role, device, subset):
    plan = protocol()
    if subset == "formal" and role not in ("teacher", *read(ROOT / "decision.json")["qualified"]):
        raise ValueError("This entity did not pass the frozen strict language gate")
    path = {"teacher": TEACHER, "anchor": ANCHOR}.get(role, WORK / role)
    if role in TENSORS:
        proof = read(ROOT / f"{role}.json")
        verify(path / "model.safetensors", proof["weight_sha256"])
        verify(path / "mapping.json", proof["mapping_sha256"])
        verify(ROOT / "plan.json", proof["plan_sha256"])
        model = load_vocab_tail(path, device)
    else:
        if role == "anchor":
            verify(path / "model.safetensors", plan["source_weights_sha256"])
        model = load_checkpoint(path, device)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"][role]:
        raise ValueError("The measured model differs from the frozen physical budget")
    start = monotonic()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    records = {}
    with olmo_layer_rope(model):
        for cohort, prepared in make_inputs(plan, tokenizer, subset).items():
            records[cohort] = score_task(model, prepared, CHUNK, True)
            print(role, cohort, len(records[cohort]), flush=True)
    save(WORK / f"{subset}_{role}.json", {"plan_sha256": sha256(ROOT / "plan.json"), "records": records,
                                               "params": plan["parameters"][role], "seconds": monotonic() - start})


def result_row(cohort, role, reference, a, b, rng, plan):
    a, b = sorted(a, key=lambda x: x["id"]), sorted(b, key=lambda x: x["id"])
    if [r["id"] for r in a] != [r["id"] for r in b] or any(x["tokens"] != y["tokens"] for x, y in zip(a, b, strict=True)):
        raise ValueError("The measured inputs are not paired")
    n = plan["settings"]["bootstrap"]
    if "correct" in a[0]:
        draws = paired_accuracy([r["correct"] for r in a], [r["correct"] for r in b], n, rng)
        point = 100 * np.mean([x["correct"] - y["correct"] for x, y in zip(a, b, strict=True)])
        unit = "accuracy_pp"
    else:
        draws = 100 * (paired_ppl(a, b, n, rng) - 1)
        point = 100 * np.expm1(sum(x["nll"] - y["nll"] for x, y in zip(a, b, strict=True))
                                / sum(x["tokens"] for x in b))
        unit = "ppl_relative_percent"
    lo, hi = np.quantile(draws, [.025, .975])
    return {"cohort": cohort, "role": role, "reference": reference, "documents": len(a), "unit": unit,
            "change": float(point), "lower": float(lo), "upper": float(hi)}, draws


def report(subset):
    plan = protocol()
    roles = ROLES if subset == "language" else ("teacher", *read(ROOT / "decision.json")["qualified"])
    sources = {r: WORK / f"{subset}_{r}.json" for r in roles}
    raw = {}
    for role, path in sources.items():
        obj = read(path)
        verify(ROOT / "plan.json", obj["plan_sha256"])
        raw[role] = obj["records"]
    pairs = (("input", "teacher"), ("head", "teacher"), ("anchor", "teacher"), ("input", "anchor"),
             ("head", "anchor"), ("input", "head")) if subset == "language" else tuple((r, "teacher") for r in roles[1:])
    summary, records = [], []
    for role, ref in pairs:
        rng = np.random.default_rng(SEED)
        tasks = raw["teacher"]
        if subset == "language":
            strata = set(plan["selected_ids"])
            counts = {r["id"]: sum(k in strata for k in r["ids"]) for r in plan["fresh"]["records"]}
            tasks = dict(tasks) | {"fresh_c4_hit": None, "fresh_c4_no_hit": None}
        vectors = []
        for cohort in tasks:
            if cohort.startswith(("fresh_c4_hit", "fresh_c4_no_hit")):
                a, b = ([r for r in raw[name]["fresh_c4"] if bool(counts[r["id"]]) == (cohort == "fresh_c4_hit")]
                        for name in (role, ref))
                if not a:
                    continue
            else:
                a, b = (raw[x][cohort] for x in (role, ref))
            row, draws = result_row(cohort, role, ref, a, b, rng, plan)
            summary.append(row)
            if subset == "formal" and cohort in FORMAL[1:]:
                vectors.append((row["change"], draws))
        if vectors:
            lo, hi = np.quantile(np.mean([v[1] for v in vectors], axis=0), [.025, .975])
            summary.append({"cohort": "macro", "role": role, "reference": ref, "documents": 14256, "unit": "accuracy_pp",
                            "change": float(np.mean([v[0] for v in vectors])), "lower": float(lo), "upper": float(hi)})
    for role, cohorts in raw.items():
        records.extend({"cohort": c, "role": role, **row} for c, data in cohorts.items() for row in data)
    for name, rows in ((f"{subset}_summary.csv", summary), (f"{subset}_paired.csv", records)):
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (ROOT / name).open("w", newline="") as stream:
            csv.DictWriter(stream, fieldnames=keys).writeheader()
            csv.DictWriter(stream, fieldnames=keys).writerows(rows)
    if subset == "language":
        bounds = {role: {r["cohort"]: r["upper"] for r in summary if r["role"] == role and r["reference"] == "teacher"
                         and r["cohort"] in ("pg19", "c4", "fresh_c4")} for role in TENSORS}
        decision = {"qualified": [role for role, upper in bounds.items() if max(upper.values()) <= 2], "upper": bounds}
    else:
        decision = {role: all(r["upper"] <= 5 if r["cohort"] == "wiki_test"
                              else r["lower"] >= (-1 if r["cohort"] == "macro" else -3)
                              for r in summary if r["role"] == role) for role in roles[1:]}
    save(ROOT / ("decision.json" if subset == "language" else "formal_decision.json"),
         {"plan_sha256": sha256(ROOT / "plan.json"), "raw_sha256": {r: sha256(path) for r, path in sources.items()},
          **decision})
    print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "run", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--subset", choices=("language", "formal"), default="language")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build" and args.role in TENSORS:
        build(args.role, args.device)
    elif args.action == "run" and args.role:
        run(args.role, args.device, args.subset)
    elif args.action == "report":
        report(args.subset)
    else:
        parser.error("requested action needs a valid model role")

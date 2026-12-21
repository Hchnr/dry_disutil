"""Test whether a closed-form code readout can preserve a math fusion's gains."""

import argparse
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import prompt, score
from scripts import math_counterfactual_protocol as engine
from scripts import math_directional_terminal as encoding
from scripts import math_revision_trajectory_protocol as prior
from scripts.eval_math_code_external import check
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_revision_trajectory_protocol import fields, grams, lines, normalized, words

NAME = "math_fusion_code_readout"
FOLDER = REPORTS / NAME
LOCK = FOLDER / "protocol.json"
FIT = FOLDER / "fit.json"
WORK = Path("results/ifeval_fusion") / NAME
ART = Path("/tmp/dry_disutil_20261218")
MODELS = {
    "anchor": ART / "math_delta_path/directional/fusion.json",
    "code": Path("data/models/olmo-code/source.json"),
    "math": Path("data/models/olmo-math31/source.json"),
    "protected": ART / NAME / "protected/fusion.json",
    "unprotected": ART / NAME / "unprotected/fusion.json",
}
BASES = ("anchor", "code", "math")
STAGES = {"trace": (18, 64), "development": (48, 40), "reserve": (96, 64)}
KEY = "lm_head.weight"
PARAMETERS = 7_298_011_136


def freeze():
    if LOCK.exists():
        out = read_json(LOCK)
        for path, digest in out["sources"].items():
            verify(Path(path), digest)
        return out
    original = prior.freeze()
    cfg = original["settings"]
    tokenizer = Tokenizer.from_file(cfg["tokenizer"])
    checklists = [*original["excluded_sources"], prior.LOCK]
    sid = set()
    shingles = set()
    for item in checklists:
        path = Path(item)
        if path.suffix not in (".json", ".jsonl"):
            continue
        qs = fields(lines(path) if path.suffix == ".jsonl" else read_json(path))
        for q in qs:
            sid.add(normalized(q))
            shingles.update(grams(words(q)))
    for cohort in original["cohorts"].values():
        for row in cohort:
            q = row["row"]["question"]
            sid.add(normalized(q))
            shingles.update(grams(words(q)))
    for q in prior.pa.ipc.open_stream(prior.pa.memory_map(str(prior.gsm1k.SOURCE))).read_all()["question"].to_pylist():
        sid.add(normalized(q))
        shingles.update(grams(words(q)))

    number, programs = [], []
    for i, sample in enumerate(lines(prior.TRAIN_MATH)):
        _, marker, answer = sample["answer"].rpartition("####")
        try:
            value = Decimal(answer.strip().replace(",", ""))
        except InvalidOperation:
            continue
        if marker and value.is_finite():
            number.append({"id": f"readout-train-{i}", "task": "gsm_diag", "question": sample["question"],
                           "answer": str(value)})
    for row in lines(prior.MBPP):
        tests = row["test_list"]
        if not row["test_setup_code"].strip() and len(tests) >= 2:
            programs.append({"id": f"mbpp-author-{row['task_id']}", "task": "mbpp_diag", "question": row["text"],
                             "reference": row["code"], "tests": tests, "number": row["task_id"]})

    def sample(pool, stage, count):
        def rank(row):
            return hashlib.sha256(f"code-readout-v1/{stage}/{row['id']}".encode()).digest()

        rows = []
        for row in sorted(pool, key=rank):
            shape, parts = normalized(row["question"]), grams(words(row["question"]))
            if not shape or shape in sid or parts & shingles:
                continue
            if "reference" in row and check(row["reference"], row["tests"]) != "pass":
                continue
            row = {k: v for k, v in row.items() if k not in {"reference", "number"}}
            text, limit = prompt(row, cfg)
            rows.append({"row": row, "input": tokenizer.encode(text, add_special_tokens=False).ids, "limit": limit})
            sid.add(shape)
            shingles.update(parts)
            if len(rows) == count:
                return rows
        raise ValueError(f"{stage} needs {count} examples, found {len(rows)}")

    cohorts = {}
    code_intervals = {stage: (601, 974) for stage in STAGES}
    for stage, (math, code) in STAGES.items():
        lo, hi = code_intervals[stage]
        cohorts[stage] = sample(number, stage, math) + sample(
            [r for r in programs if lo <= r["number"] <= hi], stage, code
        )
    paths = [Path(__file__), prior.LOCK, prior.TRAIN_MATH, prior.MBPP, Path(engine.__file__), Path(encoding.__file__),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/generation.py"),
             Path("src/drydistill/code_test.py"), Path(cfg["tokenizer"]), *(MODELS[r] for r in BASES)]
    out = {
        "sources": {str(p): sha(p) for p in paths}, "cohorts": cohorts, "settings": cfg,
        "excluded": [str(path) for path in checklists],
        "code_id_intervals": code_intervals,
        "split": "Repartition the authors' MBPP train IDs before model output, with disjoint trace, development "
                 "and reserve prompts. The official MBPP validation/test pools were used by older studies. "
                 "Original formal GSM8K and HumanEval are excluded.",
        "pairs": "Frozen trace, Code executes and the fused anchor fails, no new program authorship",
        "fit": "Up to 12 donor traces, first and up to two later positive-gap code decisions. "
               "Unembedding only, pairwise Gram ridge 0.01, keep correct math and code anchor states invariant. "
               "Same code positions without guards and equal realized BF16 energy as a control.",
        "admission": "Both development and reserve use natural generation. At least one code gain over anchor "
                     "with no loss of either math count, raw/execution macro strictly above both complete teachers.",
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, out)
    return out


def checkpoint(role, plan):
    path = MODELS[role]
    data = read_json(path)
    if role in BASES:
        verify(path, plan["sources"][str(path)])
    else:
        verify(LOCK, data["lock_sha256"])
    if "shards" in data:
        shards = data["shards"] | data["extra_files"]
    else:
        shards = {e["path"]: e["lfs"]["oid"] for e in data["entries"] if e["path"].endswith(".safetensors")}
    for name, digest in shards.items():
        verify(path.parent / name, digest)
    return load_model(path.parent, torch.device("cuda", torch.cuda.current_device()))


def generated(stage, role):
    path = WORK / f"{stage}_{role}.json"
    data = read_json(path)
    verify(LOCK, data["protocol_sha256"])
    verify(MODELS[role], data["checkpoint_sha256"])
    return data


@torch.inference_mode()
def run(stage, role, device):
    plan = freeze()
    path = WORK / f"{stage}_{role}.json"
    if path.exists():
        return generated(stage, role)
    torch.cuda.set_device(device)
    model = checkpoint(role, plan)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Different physical parameter count")
    cfg = plan["settings"]
    tok = Tokenizer.from_file(cfg["tokenizer"])
    records = plan["cohorts"][stage]
    if stage == "trace" and role == "code":
        records = [x for x in records if x["row"]["task"] == "mbpp_diag"]
    rows, preflight = engine.generate(model, records, tok, cfg)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(path, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(MODELS[role]),
                      "input_positions": sum(len(r["input"]) for r in records),
                      "generated_positions": sum(r["total_new"] for r in rows),
                      "rows": rows, "preflight": preflight})
    print(stage, role, len(rows), sum(x["correct"] for x in rows), sha(path), flush=True)


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@torch.inference_mode()
def collect(model, cohort, anchor, donor):
    pairs, protections, positions = [], [], {"code": 0, "math": 0}
    donor_paths = 0
    for sample in cohort:
        row = sample["row"]
        prompt_ids = sample["input"]
        start = len(prompt_ids)
        base = anchor[row["id"]]
        if base["correct"]:
            tokens = prompt_ids + base["generated"]
            every = sorted({start - 1, len(tokens) - 1, *range(start, len(tokens), max(1, (len(tokens) - start) // 20))})
            (states, _), = encoding.encode_states(model, [(tokens, every)])
            protections.append(states)
            positions["math" if row["task"] == "gsm_diag" else "code"] += len(tokens)
        other = donor.get(row["id"])
        if base["correct"] or other is None or not other["correct"] or donor_paths >= 12:
            continue
        continuation = other["generated"]
        if not score(row, other["text"])["correct"]:
            raise ValueError("Frozen donor must still pass")
        divergence = first_difference(base["generated"], continuation)
        if divergence >= len(continuation):
            continue
        indexes = range(divergence, len(continuation))
        tokens = prompt_ids + continuation
        (states, logits), = encoding.encode_states(model, [(tokens, [start + i - 1 for i in indexes])])
        positions["code"] += len(tokens)
        vals, tops = logits.max(dim=-1)
        goods = torch.tensor(continuation[divergence:], device=states.device)
        gaps = vals - logits.gather(1, goods[:, None]).squeeze(1)
        eligible = torch.where((gaps >= 0.0625) & (gaps <= 3) & (tops != goods))[0].tolist()
        if not eligible or eligible[0] != 0:
            continue
        donor_paths += 1
        later = sorted(eligible[1:], key=lambda i: (float(gaps[i]), i))[:2]
        for i in [0, *later]:
            pairs.append((row["id"], divergence + i, states[i], int(goods[i]), int(tops[i]), float(gaps[i])))
    return pairs, torch.cat(protections), positions


def solve(features, token_incidence, targets, guard):
    if guard is not None:
        _, values, bases = torch.linalg.svd(torch.nn.functional.normalize(guard, dim=-1), full_matrices=False)
        bases = bases[values > values[0] * 1e-4]
        projected = features - (features @ bases.T) @ bases
        rank = len(bases)
    else:
        projected, rank = features, 0
    gram = (projected @ projected.T) * (token_incidence @ token_incidence.T)
    ridge = gram.diag().mean() * 0.01
    weights = torch.linalg.solve(gram + torch.eye(len(gram), device=gram.device) * ridge, targets)
    return (token_incidence * weights[:, None]).T @ projected, rank


def dose(before, update, target=None):
    def at(scale):
        new = (before.float() + scale * update).to(before.dtype)
        return new, float((new.float() - before.float()).square().sum())

    if target is None:
        ratio = 0.02 * before.float().norm(dim=1) / update.norm(dim=1).clamp_min(1e-30)
        scale = min(1.0, float(ratio.min()))
        return at(scale), scale
    low, high = 0.0, 1.0
    while at(high)[1] < target:
        high *= 2
        if high > 128:
            raise ValueError("Matched control cannot reach target BF16 energy")
    for _ in range(30):
        mid = (low + high) / 2
        if at(mid)[1] < target:
            low = mid
        else:
            high = mid
    scale = min((low, high), key=lambda x: abs(at(x)[1] - target))
    return at(scale), scale


def export(role, indexes, rows):
    path = MODELS[role]
    if path.exists():
        verify(LOCK, read_json(path)["lock_sha256"])
        return
    source = Weights(MODELS["anchor"].parent)
    target = path.parent
    target.mkdir(parents=True, exist_ok=True)
    manifests = WORK / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    record = {"method": role, "lock_sha256": sha(LOCK), "fit_sha256": sha(FIT), "shards": {},
              "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    for shard in sorted(set(source.mapping.values())):
        with safe_open(source.path / shard, framework="pt", device="cpu") as file:
            keys = file.keys()
            data = {k: file.get_tensor(k) for k in keys}
            if KEY in data:
                data[KEY] = data[KEY].clone()
                data[KEY][indexes] = rows
                shared = None
            else:
                shared = (source.path / shard, read_json(MODELS["anchor"])["shards"][shard])
            _serialize(target, shard, data, record, shared)
    finalize(role, source, target, {"results": str(manifests)}, record)
    if read_json(path)["total_parameters"] != PARAMETERS:
        raise ValueError("Export did not preserve the physical budget")


@torch.inference_mode()
def fit(device):
    plan = freeze()
    probes = {name: generated("trace", name) for name in ("anchor", "code")}
    clean = {name: {x["id"]: x for x in part["rows"]} for name, part in probes.items()}
    torch.cuda.set_device(device)
    model = checkpoint("anchor", plan)
    if model.get_input_embeddings().weight.data_ptr() == model.lm_head.weight.data_ptr():
        raise ValueError("Output editing requires untied weights")
    pairs, guard, positions = collect(model, plan["cohorts"]["trace"], clean["anchor"], clean["code"])
    cases = sorted({p[0] for p in pairs})
    details = {"protocol_sha256": sha(LOCK), "trace_checks": {r: sha(WORK / f"trace_{r}.json") for r in probes},
               "eligible_donor_paths": len(cases), "protected_states": len(guard), "replay_positions": positions}
    if len(cases) < 4:
        write_json(FIT, details | {"feasible": False})
        print("Only", len(cases), "eligible independently executed donor traces", flush=True)
        return
    tokens = sorted({token for p in pairs for token in p[3:5]})
    h = torch.stack([p[2] for p in pairs])
    incidence = torch.zeros(len(pairs), len(tokens), device=model.device)
    for i, (_, _, _, good, bad, _) in enumerate(pairs):
        incidence[i, tokens.index(good)] = 1
        incidence[i, tokens.index(bad)] = -1
    gaps = torch.tensor([p[5] for p in pairs], device=model.device)
    targets = (gaps + 0.25).clamp_max(2.0)
    before = model.lm_head.weight[tokens]
    rank_guard, rank = solve(h, incidence, targets, guard)
    free, _ = solve(h, incidence, targets, None)
    (new, energy), scale = dose(before, rank_guard)
    (control, control_energy), cscale = dose(before, free, energy)
    if energy <= 0 or abs(control_energy / energy - 1) > 0.005:
        raise ValueError("Cannot produce a nonzero equal-energy BF16 comparison")
    fact = details | {"feasible": True, "guard_rank": rank, "tokens": tokens,
                      "targets": [{"id": x[0], "position": x[1], "winner": x[3], "rival": x[4], "gap": x[5]}
                                  for x in pairs], "arms": {}}
    for role, realized, e, s in (("protected", new, energy, scale), ("unprotected", control, control_energy, cscale)):
        delta = realized.float() - before.float()
        realized_margin = ((h @ delta.T) * incidence).sum(dim=1) - gaps
        fact["arms"][role] = {"energy": e, "scale": s, "positive_margins": int((realized_margin > 0).sum()),
                              "margins": realized_margin.tolist(),
                              "protected_max": float((guard @ delta.T).abs().max()),
                              "protected_rms": float((guard @ delta.T).square().mean().sqrt()),
                              "changed_coordinates": int(delta.count_nonzero())}
    write_json(FIT, fact)
    export("protected", tokens, new.cpu())
    export("unprotected", tokens, control.cpu())
    print("fit", len(cases), len(pairs), sha(FIT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", *STAGES))
    parser.add_argument("role", nargs="?", choices=tuple(MODELS))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK), flush=True)
    elif args.action == "fit":
        fit(args.device)
    elif args.role is None:
        parser.error("Evaluation requires a model role")
    else:
        run(args.action, args.role, args.device)

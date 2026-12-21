"""Low-data TF-OPD with the two official OLMo 3.1 teachers."""

import argparse
import ast
import json
import re
import time
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.code_test import check
from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import load_rows, prompt
from drydistill.generation_report import bootstrap
from scripts import eval_math_code_external as source_math
from scripts import math_code_revision_diagnostic as diag
from scripts import math_counterfactual_protocol as counter
from scripts import math_delta_path_protocol as prior
from scripts import tf_opd_capture as capture
from scripts import tf_opd_export as export
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json


REPORT = REPORTS / "tf_opd_code31_reference"
WORK = Path("results/ifeval_fusion/tf_opd_code31_reference")
CACHE = Path("/tmp/dry_disutil_20261218/tf_opd_code31_reference")
PLAN = REPORT / "plan.json"
FIT = REPORT / "fit.json"
TEACHERS = {key: Path("data/models") / model for key, model in
            (("code", "olmo-code31"), ("math31", "olmo-math31"), ("base", "olmo-base"))}
REVISIONS = {"code": "1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90",
             "math31": "364820b002fc8e81d11a81c7fc9dd6b49c83cd05",
             "base": "a81bae42db3975be1671e27b9c9a56da1a9f980f"}
ROLES = ("code", "math31", "tf_opd", "half")
GSM1K = Path("data/diagnostics/gsm1k_scale_bc09569.arrow")
SVAMP = Path("data/diagnostics/svamp.json")
SALT = "drydistill/tf-opd-code31/v1"


def official_weights():
    result = {}
    for role, path in TEACHERS.items():
        model = Weights(path)
        if model.source["revision"] != REVISIONS[role] or len(model.source["weights"]) != 3:
            raise ValueError(f"Changed official source for {role}")
        result[role] = model.source["weights"]
    return result


def row_fields(item):
    if isinstance(item, dict):
        for key, value in item.items():
            if key in ("question", "problem", "prompt") and isinstance(value, str):
                yield value
            elif isinstance(value, (list, dict)):
                yield from row_fields(value)
    elif isinstance(item, list):
        for value in item:
            yield from row_fields(value)


def banned_rows():
    paths = [Path(f"data/diagnostics/{n}.jsonl") for n in ("gsm8k", "gsm_diag", "humaneval", "mbpp_diag", "gsmhardv2")]
    blacklist = []
    for path in paths:
        for line in path.read_text().splitlines():
            data = json.loads(line)
            blacklist.append(data.get("question", data.get("input")))
    with pa.memory_map(str(GSM1K)) as handle:
        blacklist.extend(pa.ipc.open_stream(handle).read_all()["question"].to_pylist())
    paths.append(GSM1K)
    for path in sorted(REPORTS.glob("*lock.json")):
        items = list(row_fields(read_json(path)))
        if items:
            blacklist.extend(items)
            paths.append(path)
    branch = Path("configs/math_branch_transfer.json")
    config = read_json(branch)
    blacklist.extend(item[0] for key in ("fit", "assessment") for item in config[key])
    paths.append(branch)
    return blacklist, paths


def rank(label, item):
    return sha256(f"{SALT}/{label}/{item['id']}".encode()).digest()


def take(label, pool, count, blocked, check_ref=False):
    words = {diag.words(x) for x in blocked if x}
    grams = set().union(*(diag.grams(s) for s in words))
    signatures = {tuple("<number>" if v.isdecimal() else v for v in seq) for seq in words}
    selected = []
    for row in sorted(pool, key=lambda item: rank(label, item)):
        seq = diag.words(row["question"])
        shape = tuple("<number>" if v.isdecimal() else v for v in seq)
        pieces = diag.grams(seq)
        if seq in words or shape in signatures or pieces & grams:
            continue
        if check_ref and check(row["reference"], row["tests"]) != "pass":
            continue
        selected.append({k: v for k, v in row.items() if k != "reference"})
        words.add(seq)
        signatures.add(shape)
        grams.update(pieces)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(selected)} novel {label} questions available")


def train_rows():
    for idx, line in enumerate(prior.TRAIN.read_text().splitlines()):
        item = json.loads(line)
        gold = item["answer"].rsplit("####", 1)[-1].strip().replace(",", "")
        question = item["question"]
        if item["answer"].count("<<") in (2, 3) and len(diag.words(question)) <= 90 and gold.isdecimal():
            yield {"id": f"gsm8k-author-train-{idx:04d}", "task": "gsm_diag", "question": question, "answer": gold}


def mbpp_rows(start, stop, split):
    for line in source_math.old_mbpp.CORPUS.read_text().splitlines():
        item = json.loads(line)
        n = item["task_id"]
        if start <= n <= stop and not item["test_setup_code"].strip() and len(item["test_list"]) == 3:
            yield {"id": f"mbpp-author-{split}-{n}", "task": "mbpp_diag", "question": item["text"].strip(),
                   "tests": item["test_list"], "reference": item["code"]}


def svamp_rows():
    for item in read_json(SVAMP):
        value, _ = source_math.expression(ast.parse(item["Equation"].strip(), mode="eval").body)
        if value == Fraction(str(item["Answer"])):
            yield {"id": f"tfopd31-svamp-{item['ID']}", "task": "gsm_diag",
                   "question": f"{item['Body']} {item['Question']}", "answer": str(item["Answer"])}


def fixed(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen artifact differs at {path}")
    else:
        write_json(path, value)


def verified_plan():
    plan = read_json(PLAN)
    for file, digest in plan["checksums"].items():
        verify(Path(file), digest)
    return plan


def freeze():
    if PLAN.is_file():
        return verified_plan()
    verify(prior.TRAIN, prior.TRAIN_SHA)
    verify(source_math.old_mbpp.CORPUS, source_math.old_mbpp.DATA_SHA256)
    svamp_config = Path("configs/math_phase_svamp.json")
    verify(SVAMP, read_json(svamp_config)["source_files"]["SVAMP.json"][1])
    blocked, files = banned_rows()
    reserved_math = [f"{x['Body']} {x['Question']}" for x in read_json(SVAMP)]
    fit_math = take("train-math", train_rows(), 16, blocked + reserved_math)
    fit_code = take("train-code", mbpp_rows(601, 974, "train"), 16, blocked + reserved_math, check_ref=True)
    fit_texts = [r["question"] for r in fit_math + fit_code]
    dev_math = take("dev-svamp", svamp_rows(), 48, blocked + fit_texts)
    dev_code = take("dev-mbpp", mbpp_rows(511, 600, "validation"), 32, blocked + fit_texts, check_ref=True)
    model_paths = [p / "source.json" for p in TEACHERS.values()]
    tokenizer_file = TEACHERS["code"] / "tokenizer.json"
    math_tokenizer_file = TEACHERS["math31"] / "tokenizer.json"
    settings = read_json(diag.LOCK)["archived_code_settings"]["config"] | {"tokenizer": str(tokenizer_file)}
    tokenizers = [Tokenizer.from_file(str(p)) for p in (tokenizer_file, math_tokenizer_file)]
    vocab = [{v: k for k, v in t.get_vocab().items()} for t in tokenizers]
    if len(vocab[0]) != 100_278 or vocab[0].keys() != vocab[1].keys():
        raise ValueError("Different vocabulary coordinate systems")
    aliases = {i for i in vocab[0] if vocab[0][i] != vocab[1][i]}
    if len(aliases) != 11 or set(settings["stops"]) & aliases:
        raise ValueError("Unexpected Code/Math tokenizer aliases")

    def pack(rows):
        items = []
        for row in rows:
            text, limit = prompt(row, settings)
            a, b = [t.encode(text, add_special_tokens=False).ids for t in tokenizers]
            if a != b or aliases & set(a):
                raise ValueError("Ambiguous token IDs in a fixed prompt")
            items.append({"row": row, "input": a, "limit": limit})
        return items

    paths = [*files, *model_paths, tokenizer_file, math_tokenizer_file, prior.LOCK, diag.LOCK,
             prior.TRAIN, SVAMP, svamp_config, source_math.old_mbpp.CORPUS, Path(__file__), Path(capture.__file__),
             Path(export.__file__), Path(counter.__file__), Path("src/drydistill/regmean_dual.py"),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/generation.py"),
             Path("src/drydistill/code_test.py")]
    plan = {"weights": official_weights(), "revisions": REVISIONS, "settings": settings, "alpha": 0.9,
            "teacher_weights": [1, 1], "fit_rule": "One rollout per fixed question, first six eligible in hash order, minimum four per domain. Math correct and EOS. Code non-truncated, then independently execute the exact token-aligned native program prefix against all tests. Keep only recorded tokens. No heldout use in construction.",
            "qualification": "Higher raw and completed math than Code3.1, code pass count at least Code3.1, macro above both teachers and direct half on the frozen development cohort.",
            "reserved_aliases": sorted(aliases), "pool": {"math31": pack(fit_math), "code": pack(fit_code)},
            "development": pack(dev_math + dev_code), "minimum_retained": 4, "maximum_retained": 6,
            "checksums": {str(file): sha(file) for file in paths}}
    REPORT.mkdir(exist_ok=True, parents=True)
    fixed(PLAN, plan)
    return plan


def role_folder(role):
    return TEACHERS[role] if role in TEACHERS else CACHE / role


def load_model(role, device):
    folder = role_folder(role)
    plan = verified_plan()
    expected = plan["weights"][role] if role in TEACHERS else read_json(folder / "fusion.json")["shards"]
    for leaf, digest in expected.items():
        verify(folder / leaf, digest)
    torch.cuda.set_device(device)
    model, info = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa", device_map={"": device}, output_loading_info=True)
    if (any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or sum(w.numel() for w in model.parameters()) != export.TOTAL):
        raise ValueError(f"Native load changed the matching physical model {role}")
    return model.eval()


def receipt(role):
    return role_folder(role) / ("source.json" if role in TEACHERS else "fusion.json")


@torch.inference_mode()
def run(role, device, stage):
    plan = verified_plan()
    cases = plan["pool"][role] if stage == "trace" else plan["development"]
    WORK.mkdir(exist_ok=True, parents=True)
    path = WORK / f"{stage}_{role}.json"
    if path.exists():
        raise FileExistsError(path)
    tokenizer = Tokenizer.from_file(plan["settings"]["tokenizer"])
    model = load_model(role, device)
    start = time.perf_counter()
    rows, verify_model = counter.generate(model, cases, tokenizer, plan["settings"])
    if not all(verify_model["top1"]):
        raise ValueError("Native preflight failed")
    write_json(path, {"plan_sha256": sha(PLAN), "checkpoint_sha256": sha(receipt(role)), "rows": rows,
                     "preflight": verify_model, "device": device, "wall_seconds": time.perf_counter() - start})
    print(stage, role, len(rows), Counter((r["correct"], r["finish"]) for r in rows), sha(path), flush=True)


def paired_rows(role, stage, cases):
    path = WORK / f"{stage}_{role}.json"
    evidence = read_json(path)
    verify(PLAN, evidence["plan_sha256"])
    verify(receipt(role), evidence["checkpoint_sha256"])
    rows = {r["id"]: r for r in evidence["rows"]}
    if len(rows) != len(evidence["rows"]) or set(rows) != {r["row"]["id"] for r in cases}:
        raise ValueError("Missing or repeated frozen input")
    return rows, path


def verified_code_completion(row, tests, tokenizer):
    visible = re.split(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)", row["text"], maxsplit=1)[0]
    prefix = row["generated"]
    if visible != row["text"]:
        for k in range(len(prefix), 0, -1):
            if visible.startswith(tokenizer.decode(prefix[:k], skip_special_tokens=False)):
                prefix = prefix[:k]
                break
        else:
            return ()
    return prefix if check(tokenizer.decode(prefix, skip_special_tokens=False), tests) == "pass" else ()


def freeze_fit():
    plan = verified_plan()
    retained, counters, sources = {}, {}, {}
    tok = Tokenizer.from_file(plan["settings"]["tokenizer"])
    for role, cases in plan["pool"].items():
        records, path = paired_rows(role, "trace", cases)
        sources[str(path)] = sha(path)
        chosen = []
        for case in cases:
            row = records[case["row"]["id"]]
            ends = row["finish"] == "eos" if role == "math31" else row["finish"] != "length"
            if (row["correct"] and ends and row["generated"] and not (set(plan["reserved_aliases"]) & set(row["generated"]))):
                completion = row["generated"] if role == "math31" else verified_code_completion(row, case["row"]["tests"], tok)
                if completion:
                    chosen.append({"row": case["row"], "input": case["input"], "completion": completion,
                                   "finish": row["finish"], "native_emitted_tokens": len(row["generated"])})
        retained[role] = chosen[:plan["maximum_retained"]]
        attempt_prompt = sum(len(x["input"]) for x in cases)
        attempt_new = sum(len(x["generated"]) for x in records.values())
        counters[role] = {"attempted": len(cases), "prompt_tokens": attempt_prompt, "emitted_tokens": attempt_new,
                          "native_eos_events": sum(x["finish"] == "eos" for x in records.values()),
                          "verified_eligible": len(chosen), "retained": len(retained[role]),
                          "fit_tokens": sum(len(x["input"]) + len(x["completion"]) for x in retained[role])}
    data = {"inputs": retained, "weights": plan["weights"], "counts": counters, "alpha": plan["alpha"],
            "checksums": plan["checksums"] | sources | {str(PLAN): sha(PLAN)}}
    fixed(FIT, data)
    print(counters, sha(FIT), flush=True)
    if any(x["retained"] < plan["minimum_retained"] for x in counters.values()):
        raise ValueError("Too few verified trajectories under the preregistered cap")
    return data


def bind():
    freeze_fit()
    capture.CACHE, capture.LOCK, capture.TEACHER_DIRS = CACHE, FIT, TEACHERS
    capture.phase = SimpleNamespace(load=load_model)
    export.CACHE, export.LOCK, export.TEACHER_DIRS = CACHE, FIT, TEACHERS
    export.REPORT, export.FOLDER = REPORT, CACHE / "tf_opd"


def join():
    bind()
    original = export.finalize
    fit = read_json(FIT)

    def set_cost(_kind, source, folder, cfg, data):
        data.pop("holdout_lock_sha256")
        data.update(full_current_input_tokens=sum(row["fit_tokens"] for row in fit["counts"].values()),
                    generated_new_tokens=sum(row["emitted_tokens"] for row in fit["counts"].values()),
                    replay_counts=fit["counts"], proposal_sha256=sha(PLAN), exporter_adapter_sha256=sha(__file__))
        original("tf_opd", source, folder, cfg, data)

    export.finalize = set_cost
    export.join()


@torch.inference_mode()
def half():
    plan = verified_plan()
    c, m = (Weights(TEACHERS[n]) for n in ("code", "math31"))
    if c.keys != m.keys:
        raise ValueError("Direct half requires equal parameter coordinates")
    for role in ("code", "math31"):
        for leaf, digest in plan["weights"][role].items():
            verify(TEACHERS[role] / leaf, digest)
    folder = role_folder("half")
    folder.mkdir(exist_ok=True, parents=True)
    if receipt("half").exists():
        raise FileExistsError(receipt("half"))
    record = {"index": export.shell_index(), "shards": {}, "method": "parameter midpoint, one BF16 rounding",
              "plan_sha256": sha(PLAN), "source_weights": plan["weights"], "fit_tokens": 0}
    for shard in sorted(set(c.mapping.values())):
        result = {}
        for key in (n for n in c.keys if c.mapping[n] == shard):
            a, b = c.tensor(key, "cpu"), m.tensor(key, "cpu")
            result[key] = ((a.float() + b.float()) * 0.5).bfloat16()
        _serialize(folder, shard, result, record)
    finalize("half", c, folder, {"results": REPORT}, record)


def score():
    plan = verified_plan()
    cases = plan["development"]
    metrics = {}
    evidence = {role: paired_rows(role, "develop", cases) for role in ROLES}
    for endpoint in ("raw", "completed"):
        datasets = {}
        for task, group in (("gsm_diag", "math"), ("mbpp_diag", "code")):
            ids = [x["row"]["id"] for x in cases if x["row"]["task"] == task]
            datasets[group] = np.asarray([[r[i]["correct"] and
               (group == "code" or endpoint == "raw" or r[i]["finish"] != "length") for i in ids]
               for r, _ in evidence.values()], dtype=np.float64)
        point, draws = bootstrap(datasets, 10_000, 20261219)
        diffs = {name: {metric: {"difference_pp": float(pt[2] - pt[idx]),
                  "paired_95_pp": np.quantile(draws[metric][2] - draws[metric][idx], [.025, .975]).tolist()}
                  for metric, pt in point.items()} for idx, name in ((0, "code"), (1, "math31"), (3, "half"))}
        metrics[endpoint] = {"counts": {k: dict(zip(ROLES, m.sum(1).astype(int).tolist(), strict=True))
                                        for k, m in datasets.items()},
                            "percent": {k: dict(zip(ROLES, x.tolist(), strict=True)) for k, x in point.items()},
                            "tf_opd_vs": diffs,
                            "tf_opd_macro_vs_best_teacher_95_pp": np.quantile(draws["specialty"][2] -
                               draws["specialty"][:2].max(0), [.025, .975]).tolist()}
    gate = (all(metrics[k]["counts"]["math"]["tf_opd"] > metrics[k]["counts"]["math"]["code"] for k in metrics)
            and metrics["raw"]["counts"]["code"]["tf_opd"] >= metrics["raw"]["counts"]["code"]["code"]
            and metrics["raw"]["percent"]["specialty"]["tf_opd"] > max(metrics["raw"]["percent"]["specialty"][n]
                                                                    for n in ("code", "math31", "half")))
    record = {"plan_sha256": sha(PLAN), "fit_sha256": sha(FIT),
              "source_evaluations": {k: sha(p) for k, (_, p) in evidence.items()},
              "candidate_passes_development_rule": gate, "scores": metrics}
    fixed(REPORT / "scores.json", record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "trace", "fit", "capture", "part", "join", "half", "develop", "score"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--part", type=int, choices=(0, 1))
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    args = parser.parse_args()
    torch.set_num_threads(6)
    if args.action == "freeze":
        value = freeze()
        print(sha(PLAN), {k: [x["row"]["id"] for x in v] for k, v in value["pool"].items()},
              len(value["development"]), flush=True)
    elif args.action in ("trace", "develop"):
        if args.role is None or (args.action == "trace" and args.role not in ROLES[:2]):
            parser.error("choose a valid role for this evaluation")
        run(args.role, args.device, args.action)
    elif args.action == "fit":
        freeze_fit()
    elif args.action == "capture":
        if args.role not in ROLES[:2]:
            parser.error("capture requires a teacher role")
        bind()
        capture.capture(args.role, args.device)
    elif args.action == "part":
        if args.part is None:
            parser.error("part requires a partition number")
        bind()
        export.solve_part(args.part, args.device)
    elif args.action == "join":
        join()
    elif args.action == "half":
        half()
    else:
        score()

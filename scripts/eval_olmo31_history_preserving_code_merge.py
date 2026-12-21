"""Measure a physical history-preserving merge on fresh executable code and math."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import build_olmo31_history_preserving_code_merge as fit
from scripts import prepare_olmo31_branch_supervision_expansion as selection
from scripts import recover_olmo31_answer_boundary_preflight as preflight
from scripts.ifeval_run import sha, verify, write_json

LOCK = fit.REPORT / "evaluation_protocol.json"
OUT = fit.REPORT / "scores.json"
SALT = "drydistill/global-history-projection-independent-v1"
COUNTS = {"math": 72, "code": 96}
BASELINES = ("fusion", "code", "math")
ROLES = BASELINES + fit.ROLES
DOMAINS = tuple(COUNTS)
read = fit.read


def ordered(rows, domain, field):
    return sorted(rows, key=lambda row: sha256(f"{SALT}/{domain}/{row[field]}".encode()).digest())


def choose_code(history, blocked, tokenizer):
    author = selection.original
    registered = [selection.read(path) for path in (selection.PRIOR, selection.REPORT / "cohorts.json")]
    URLs = {selection.url_key(r["source"]["problem_url"])
            for source in registered for rows in source.values() if isinstance(rows, list) for r in rows}
    seen = {word_ids for texts in history.values() for question in texts
            for word_ids in author.aliases(question) if len(word_ids) >= 5}
    shapes = {author.shape(x) for x in seen}
    words = set().union(*(author.grams(seq) for seq in seen))
    pool = []
    for row in ordered(author.jsonl(author.SRC), "code", "id"):
        key = int(row["id"])
        if (key in blocked or row["difficulty"] != "introductory" or selection.url_key(row["url"]) in URLs
                or author.SECURITY.search(row["question"])):
            continue
        if any(author.equivalent_known(v, seen, shapes, words) for v in author.aliases(row["question"])):
            continue
        pool.append(row)
    local, local_shapes, local_words, local_URLs = set(), set(), set(), set()
    chosen = []
    with ThreadPoolExecutor(max_workers=6) as work:
        for offset in range(0, len(pool), 24):
            matched = work.map(lambda row: author.case_from(row, tokenizer), pool[offset : offset + 24])
            for candidate, _ in matched:
                if candidate is None:
                    continue
                url = selection.url_key(candidate["source"]["problem_url"])
                tokens = author.normalized(candidate["question"])
                if url in local_URLs or author.equivalent_known(tokens, local, local_shapes, local_words):
                    continue
                chosen.append(candidate)
                local.add(tokens)
                local_shapes.add(author.shape(tokens))
                local_words.update(author.grams(tokens))
                local_URLs.add(url)
                if len(chosen) == COUNTS["code"]:
                    return chosen
    raise ValueError(f"Only {len(chosen)} independent executable introductions were available")


def choose_math(history, tokenizer, settings):
    old = fit.math.archived
    rational = fit.math.rational
    forms = {old.normalized(text) for texts in history.values() for text in texts}
    grams = set().union(*(old.grams(old.words(text)) for texts in history.values() for text in texts))
    options = []
    for i, row in enumerate(old.lines(old.TRAIN_MATH)):
        analysis, marker, answer = row["answer"].rpartition("####")
        if marker and analysis.count("<<") >= 4 and rational.rational(answer) is not None:
            options.append({"id": f"gsm8k-public-train-{i}", "question": row["question"],
                            "answer": answer.strip().replace(",", ""), "task": "gsm8k"})
    items = []
    for row in ordered(options, "math", "id"):
        form, pieces = old.normalized(row["question"]), old.grams(old.words(row["question"]))
        if form in forms or grams & pieces:
            continue
        text, limit = prompt(row, settings)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) + limit > 896:
            continue
        items.append(row | {"input": ids, "cap": limit})
        forms.add(form)
        grams.update(pieces)
        if len(items) == COUNTS["math"]:
            return items
    raise ValueError(f"Only {len(items)} independent authors' math examples were available")


def freeze():
    p, locked_fit = fit.freeze()
    if LOCK.exists():
        protocol = read(LOCK)
        for filename, digest in protocol["sources"].items():
            verify(Path(filename), digest)
        return protocol
    author = selection.original
    verify(author.SRC, author.SOURCE_SHA)
    historical, registered = selection.prior_sources()
    expansion = selection.REPORT / "cohorts.json"
    for registered_path in (selection.PRIOR, expansion):
        catalog = read(registered_path)
        exact = [case for rows in catalog.values() if isinstance(rows, list) for case in rows]
        registered[registered_path] = {item["source"]["source_id"] for item in exact}
        historical[registered_path] = [item["question"] for item in exact]
    for subset in ("gsm8k", "gsm_diag", "gsmhardv2"):
        source = Path("data/diagnostics") / f"{subset}.jsonl"
        key = "input" if subset == "gsmhardv2" else "question"
        historical[source] = [row[key] for row in fit.math.archived.lines(source)]
    controls = fit.math.rational.independent.checkpoint_sources()
    models = p["models"] | {"math": controls["math31"] | {"parameters": fit.fitter.bands.forks.trial.PARAMETERS}}
    tokenizers = {role: Path(v["path"]) / "tokenizer.json" for role, v in models.items()}
    tok = Tokenizer.from_file(str(tokenizers["fusion"]))
    code = choose_code(historical, set().union(*registered.values()), tok)
    settings = read(fit.math.original.FORMAL)["settings"]["config"]
    math = choose_math(historical, tok, settings)
    all_test_text = [prompt(row, settings)[0] for row in math] + [row["prompt"] for row in code]
    for role, tokpath in tokenizers.items():
        other = Tokenizer.from_file(str(tokpath))
        if any(other.encode(text, add_special_tokens=False).ids != tok.encode(text, add_special_tokens=False).ids
               for text in all_test_text):
            raise ValueError(f"Old/native token ID disagreement in one frozen {role} prompt")
    code = [case | {"input": tok.encode(case["prompt"], add_special_tokens=False).ids,
                    "cap": p["new_tokens"]} for case in code]
    if any(len(case["input"]) + case["cap"] > 896 for case in code):
        raise ValueError("Code input exceeds fixed decoder context")
    sources = (
        Path(__file__), fit.LOCK, Path(author.__file__), Path(selection.__file__), Path(preflight.__file__),
        fit.math.archived.TRAIN_MATH, author.SRC, expansion, selection.PRIOR, fit.math.original.FORMAL,
        *(tokenizers.values()), *historical.keys(),
    )
    material = {
        "sources": {str(path): sha(path) for path in sources}, "models": models,
        "tokenizers": {role: str(path) for role, path in tokenizers.items()}, "batch": 16, "context": 896,
        "stops": settings["stops"], "test": {"code": code, "math": math},
        "smoke_inputs": [r["input"][:48] for r in locked_fit["guard_math"][:3]],
        "analysis": {"paired_resamples": 10000, "seed": 20261219,
                     "require_strict_macro_ci95_low_positive_over_both_teachers": True,
                     "require_candidate_point_at_least_fusion_on_each_domain": True},
        "scope": "Author training examples held out from prior project experiments and this construction. "
                 "Exact problem identity, normalized number template, and passage similarity checks. "
                 "Math uses four or more reference calculations. Code uses originally runnable APPS "
                 "author tests; no exploit/security pass tasks allowed by original source filter. "
                 "The test distribution and physical source cannot be reselected with these outcomes.",
    }
    write_json(LOCK, material)
    print("independent matched cohorts frozen", sha(LOCK), {name: len(rows) for name, rows in material["test"].items()},
          flush=True)
    return material


def specification(plan, role):
    if role in BASELINES:
        return plan["models"][role], plan["tokenizers"][role]
    manifest = read(fit.EXPORT)
    verify(fit.LOCK, manifest["protocol_sha256"])
    return manifest["models"][role], plan["tokenizers"]["fusion"]


def mark(domain, item, text, finish):
    if domain == "code":
        raw = fit.fitter.bands.forks.trial.previous.verdict(item, text) == "pass"
        return {"correct": raw, "strict": raw}
    raw = bool(score(item, text)["correct"])
    explicit = fit.math.rational.final_rational(text) == fit.math.rational.rational(item["answer"])
    return {"correct": raw, "strict": raw and finish == "eos", "explicit_strict": explicit and finish == "eos"}


def native_probe(dec, prompts, role):
    trials = []
    for prompt_ids in prompts:
        receipt = dec.verify(prompt_ids)
        if all(receipt["top1"]):
            trials.append(receipt)
            return trials
        detail = preflight.disagreement(dec, prompt_ids)
        if any(max(row["flash_gap"], row["sdpa_gap"]) > .125 for row in detail):
            raise ValueError(f"{role}: stock and Flash diverge beyond the prespecified near-tie band")
        trials.append(receipt | {"near_tie": detail})
    raise ValueError(f"{role} disagreed on all three fixed non-scoring canaries")


def log_path(role, domain):
    return fit.WORK / f"independent_{domain}_{role}.json"


def records(protocol, role, domain):
    spec, _ = specification(protocol, role)
    raw = read(log_path(role, domain))
    verify(LOCK, raw["protocol_sha256"])
    expected = Counter(row["id"] for row in protocol["test"][domain])
    if raw["model"] != spec or raw["role"] != role or raw["domain"] != domain or (
        Counter(row["id"] for row in raw["rows"]) != expected
    ):
        raise ValueError(f"Incorrect checkpoint or coverage for {role}/{domain}")
    return raw["rows"]


@torch.inference_mode()
def run(role, device):
    p = freeze()
    spec, tokenizer = specification(p, role)
    trial = fit.fitter.bands.forks.trial
    plan = {"models": {role: spec}, "tokenizer": tokenizer, "files": {tokenizer: p["sources"][tokenizer]}}
    model = trial.model_for(plan, role, device)
    tok = Tokenizer.from_file(tokenizer)
    for domain in DOMAINS:
        out = log_path(role, domain)
        if out.exists():
            records(p, role, domain)
            continue
        entries = [(r, r["input"], r["cap"]) for r in p["test"][domain]]
        rows = []
        with decoder_layer_rope():
            dec = Decoder(model, batch=p["batch"], context=p["context"])
            smoke = native_probe(dec, p["smoke_inputs"], role)
            witness = fit.math.WitnessTokenizer(tok)
            for item, text, count, finish in dec.generate(entries, p["stops"], witness, lambda *_: False):
                ids = list(witness.ids)
                if (len(ids) != count or (finish == "length") != (count == item["cap"])
                        or set(ids) & set(p["stops"])):
                    raise ValueError("Missing native witness or inconsistent generation boundary")
                rows.append(dict(id=item["id"], tokens=ids, text=text, finish=finish) | mark(domain, item, text, finish))
                if len(rows) % 24 == 0:
                    print(role, domain, len(rows), len(entries), flush=True)
        write_json(out, dict(protocol_sha256=sha(LOCK), role=role, domain=domain, model=spec, preflight=smoke, rows=rows))
        records(p, role, domain)
        print(role, domain, {key: sum(x[key] for x in rows) for key in ("correct", "strict")}, flush=True)


def report():
    p = freeze()
    rows = {domain: {role: {r["id"]: r for r in records(p, role, domain)} for role in ROLES} for domain in DOMAINS}
    pair = {}
    for metric in ("correct", "strict"):
        matrix = {domain: np.array([[rows[domain][role][case["id"]][metric]
                                    for case in p["test"][domain]] for role in ROLES], dtype=float)
                  for domain in DOMAINS}
        means, draws = bootstrap(matrix, p["analysis"]["paired_resamples"], p["analysis"]["seed"])
        data = {}
        for domain, point in means.items():
            best = np.maximum(draws[domain][1], draws[domain][2])
            stat = {}
            for index, role in enumerate(ROLES):
                def against(ref_point, ref_draws):
                    return {"difference_pp": float(point[index] - ref_point), "paired95_pp": np.quantile(
                        draws[domain][index] - ref_draws, (.025, .975)).tolist()}
                stat[role] = {"percent": float(point[index]),
                              "vs_best_teacher": against(max(point[1:3]), best),
                              "vs_original_fusion": against(point[0], draws[domain][0]),
                              "vs_same_dose_control": against(point[4], draws[domain][4])}
            data[domain] = stat
        pair[metric] = data
    report = {"protocol_sha256": sha(LOCK), "cases": COUNTS, "statistics": pair,
              "artifact_sha256": {role: {domain: sha(log_path(role, domain)) for domain in DOMAINS} for role in ROLES}}
    value = pair["strict"]["specialty"]["history_preserving"]["vs_best_teacher"]["paired95_pp"]
    preserves = all(pair["strict"][d]["history_preserving"]["vs_original_fusion"]["difference_pp"] >= 0
                    for d in DOMAINS)
    report["independent_strict_gate"] = value[0] > 0 and preserves
    write_json(OUT, report)
    for domain, info in pair["strict"].items():
        print(domain, {role: items["percent"] for role, items in info.items()}, flush=True)
    print("new independent strict gate", report["independent_strict_gate"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    runner = stages.add_parser("run")
    runner.add_argument("role", choices=ROLES)
    runner.add_argument("device")
    stages.add_parser("report")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(args.role, args.device)
    else:
        report()

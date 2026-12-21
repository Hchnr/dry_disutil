"""Repeat the frozen rank-128 conditional fit with broader disjoint C4 train exposure."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import gc
import gzip
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from prepare_c4_host_holdout import C4, C4_SECOND, hostname, previous_hosts
import olmo32b_rank128_conditional_tail as conditional


base, shared, first = conditional.base, conditional.shared, conditional.first
REPORT = conditional.REPORT.with_name("rank128_c4_train_tail")
OUT = conditional.OUT.with_name(REPORT.name)
ROLE = "rank128_stratified_c4_tail"
ROLES = (ROLE,)
SOURCE = Path("/tmp/dry_disutil_20261218/qwen05_moment_confirmation_corpora/c4-train.00000-of-01024.json.gz")
SOURCE_SHA256 = "8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9"
REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
SCAN_DOCUMENTS, DOCUMENT_CHARACTERS, CONTEXT = 16384, 16384, 64
FREQUENT, DIVERSE, REPEATS, CANDIDATES_PER_ID, PREFIX_BUDGET = 128, 64, 64, 8, 16384
SALT = "olmo32b-rank128-c4-train-tail-v1"
WORD = re.compile(r"\w+", re.UNICODE)
DEV, CONFIRM, FRESH, RESERVE = map(Path, ("data/compression_cross_domain", "data/query_frontier_confirmation",
                                          "data/query_c4_host_holdout", "data/olmo3_reserved_c4_hosts"))
DEDUP_TEXTS = (
    DEV / "wiki_c4_validation.jsonl",
    CONFIRM / "wiki_c4_confirmation.jsonl",
    FRESH / "wiki_c4_confirmation.jsonl",
    RESERVE / "wiki_c4_confirmation.jsonl",
    Path("data/pg19/wiki_pg19_validation.jsonl"),
    Path("data/pg19/wiki_pg19_test.jsonl"),
    Path("data/pg19_long/wiki_pg19_test.jsonl"),
    *(Path("results/olmo32b_diagonal_general_quality/inputs") / f"{name}.jsonl"
      for name in ("wiki_test", "piqa", "arc_easy", "hellaswag")),
)
DEDUP_META = (FRESH / "provenance.json", RESERVE / "provenance.json", DEV / "manifest.json",
              CONFIRM / "manifest.json", DEV / "cache" / C4.filename, CONFIRM / "cache" / C4_SECOND.filename)


def freeze(devices):
    outcome_path = conditional.REPORT / "outcome.json"
    earlier_path = conditional.REPORT / "protocol.json"
    earlier = base.read(earlier_path)
    old = base.read(outcome_path)
    if old != {"selected": None, "independent_pass": False, "original_utility": None, "finished": True}:
        raise ValueError("This sequential extension expects the documented rank-128 near miss")
    if shared.sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("C4 train bytes do not match the pre-existing, pinned source receipt")
    refs = (Path(__file__), Path(conditional.__file__), earlier_path, outcome_path,
            conditional.REPORT / "construction.json", conditional.REPORT / "physical_axis_audit.json",
            conditional.CONTROL / conditional.prior.MANIFEST, conditional.CONTROL / first.LAYOUT,
            conditional.CONTROL / "tokenizer.json", conditional.CONTROL / first.INDEX,
            shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
            first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", *DEDUP_TEXTS, *DEDUP_META)
    plan = {
        "devices": list(map(str, devices)), "roles_in_admission_order": list(ROLES),
        "source": str(SOURCE), "source_sha256": {str(path): shared.sha256(path) for path in refs},
        "c4_train_sha256": SOURCE_SHA256, "c4_revision": REVISION, "c4_split": "en/train",
        "physical_parameters": conditional.PARAMETERS, "rank": 128,
        "output_fit": earlier["output_fit"], "teacher_output_tail": earlier["teacher_output_tail"],
        "scan_documents": SCAN_DOCUMENTS, "max_source_characters_tokenized_per_doc": DOCUMENT_CHARACTERS,
        "max_context_tokens": CONTEXT, "max_new_prefix_tokens": PREFIX_BUDGET,
        "frequency_priority_target_ids": FREQUENT, "hash_priority_additional_target_ids": DIVERSE,
        "additional_distinct_host_examples": REPEATS, "candidate_hosts_per_target_list": CANDIDATES_PER_ID,
        "training_sampling": "Count distinct eligible C4 train hosts for each frozen output-tail ID in the first "
                             "16,384 source records. Search their first 16,384 characters. Nominate up to one "
                             "first occurrence per ID per host, retain the first eight hosts per ID, then reserve "
                             "one window per eligible ID from the 128 most frequent distinct-host IDs and 64 "
                             "seed-hash-ranked other IDs. Spend up to 64 remaining windows on the most frequent "
                             "of these IDs using a different host. At most one selected window per source document.",
        "document_overlap_rule": "Restore all archived C4 evaluation host metadata from provenance or frozen "
                                 "validation shard line indices. Ignore training records from those canonical hosts. "
                                 "Before selecting a candidate source document require disjointness by full "
                                 "normalized document SHA-256 and normalized 12-word shingle fingerprints "
                                 "against each language evaluation document and original utility prompt/choices. "
                                 "Exclude duplicate source documents and hosts within each target. No evaluation "
                                 "text is tokenized and no target labels, target IDs or logits are used by C4 selection.",
        "fit_rule": "Use the identical rank-128 conditional ridge, natural sample weight, sample clipping and "
                    "existing FIT-only 2x probability-mass ceiling from the previous frozen experiment. "
                    "Replace the earlier WikiText-2 natural windows with the selected C4 train windows. "
                    "Fit exactly one native candidate, retaining the same rank, stored BF16 basis, layout, "
                    "exact rows and anchor gains. No other knobs or budget changes.",
        "admission": "This is one sequential experiment following the earlier development near miss. Compare "
                     "with the old nested and conditional results, but apply the exact same original native "
                     "generation and three development gates. Open independent panels only if the new candidate "
                     "passes all gates, then original full utility only upon all three independent passes.",
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The sealed broader C4 rank-128 protocol changed")
    else:
        shared.save(lock, plan)
    return plan


def canonical(text):
    return unicodedata.normalize("NFKC", text).casefold()


def words_hashes(text):
    words = WORD.findall(canonical(text))
    for index in range(len(words) - 11):
        yield hashlib.blake2b(" ".join(words[index:index + 12]).encode(), digest_size=8).digest()


def evaluation_overlap_registry():
    a, _ = previous_hosts(DEV, "wiki_c4_validation", C4)
    b, _ = previous_hosts(CONFIRM, "wiki_c4_confirmation", C4_SECOND)
    hosts = {h.lower().rstrip(".") for h in a | b}
    for folder in (FRESH, RESERVE):
        hosts.update(row["canonical_hostname"].lower().rstrip(".") for row in base.read(folder / "provenance.json"))
    fresh = base.read(first.accepted.GLOBAL / "protocol.json")["fresh"]["records"]
    if not {record["host"] for record in fresh} <= hosts:
        raise ValueError("An original fresh C4 host is missing from the lexical audit registry")
    digests, shingles, counts = set(), set(), {}
    for path in DEDUP_TEXTS:
        rows = list(read_jsonl(path))
        counts[str(path)] = len(rows)
        for row in rows:
            text_parts = [row["text"]] if "text" in row else [row["prompt"], *row["choices"]]
            for text in text_parts:
                digests.add(hashlib.sha256(canonical(text).encode()).hexdigest())
                shingles.update(words_hashes(text))
    return hosts, digests, shingles, counts


def collect_c4(tokenizer, tail, registry):
    reserved_hosts, reserved_digests, reserved_shingles, counts = registry
    by_word = defaultdict(list)
    sightings = defaultdict(set)
    rejected = Counter()
    accepted_hashes = set()
    scanned_tokens = 0
    with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            if idx == SCAN_DOCUMENTS:
                break
            row = json.loads(line)
            host = hostname(row["url"]).lower().rstrip(".")
            if not host or host in reserved_hosts:
                rejected["evaluation_hostname"] += 1
                continue
            text = row["text"]
            ids = tokenizer.encode(text[:DOCUMENT_CHARACTERS], add_special_tokens=False).ids
            scanned_tokens += len(ids)
            candidates = {}
            for pos, word in enumerate(ids):
                if pos >= CONTEXT and word in tail and host not in sightings[word]:
                    candidates.setdefault(word, pos)
            if not candidates:
                continue
            digest = hashlib.sha256(canonical(text).encode()).hexdigest()
            if digest in reserved_digests or digest in accepted_hashes:
                rejected["normalized_document_hash"] += 1
                continue
            if any(key in reserved_shingles for key in words_hashes(text)):
                rejected["normalized_12_word_overlap"] += 1
                continue
            accepted_hashes.add(digest)
            for word, pos in candidates.items():
                sightings[word].add(host)
                if len(by_word[word]) < CANDIDATES_PER_ID:
                    by_word[word].append({"document": f"official-c4-en-train-00000/{idx}", "host": host,
                                          "normalized_document_sha256": digest, "position": pos, "target": word,
                                          "ids": ids[pos - CONTEXT:pos]})
    ranked = sorted(by_word, key=lambda word: (-len(sightings[word]), word))
    diversity = sorted(ranked[FREQUENT:], key=lambda word: hashlib.sha256(f"{SALT}/{word}".encode()).digest())
    ids = ranked[:FREQUENT] + diversity[:DIVERSE]
    picked, seen_docs, seen_hosts = [], set(), defaultdict(set)
    for target_list in (ids, sorted(ids, key=lambda word: (-len(sightings[word]), word))[:REPEATS]):
        for word in target_list:
            for window in by_word[word]:
                if window["document"] not in seen_docs and window["host"] not in seen_hosts[word]:
                    picked.append(window)
                    seen_docs.add(window["document"])
                    seen_hosts[word].add(window["host"])
                    break
    total = sum(len(window["ids"]) for window in picked)
    if not picked or total > PREFIX_BUDGET or any(window["host"] in reserved_hosts for window in picked):
        raise ValueError("Training candidate list escaped the fixed provenance or prefix budget")
    return picked, {"training_scan_documents": SCAN_DOCUMENTS, "training_scan_tokens_cpu_only": scanned_tokens,
                    "evaluation_source_documents": counts, "excluded_evaluation_hosts": len(reserved_hosts),
                    "evaluation_document_sha256_count": len(reserved_digests), "evaluation_shingles": len(reserved_shingles),
                    "training_documents_rejected": dict(rejected), "training_distinct_candidate_tail_ids": len(ranked),
                    "selected_new_windows": len(picked), "selected_new_targets": len({w["target"] for w in picked}),
                    "selected_new_hosts": len({w["host"] for w in picked}), "selected_new_prefix_tokens": total}


def prepare(plan):
    path = REPORT / "natural_fit_windows.json"
    provenance = REPORT / "natural_fit_provenance.json"
    if not path.exists():
        tokenizer = Tokenizer.from_file(str(conditional.CONTROL / "tokenizer.json"))
        windows, witnesses = collect_c4(tokenizer, set(plan["teacher_output_tail"]), evaluation_overlap_registry())
        shared.save(path, windows)
        shared.save(provenance, witnesses | {"windows_sha256": shared.sha256(path),
                                             "protocol_sha256": shared.sha256(REPORT / "protocol.json")})
    witnesses = base.read(provenance)
    if (witnesses["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
            or witnesses["windows_sha256"] != shared.sha256(path)):
        raise ValueError("The sealed training selection changed")
    print("Frozen C4 train coverage", witnesses, flush=True)
    return path


def build(model, plan):
    start = perf_counter()
    parent = model.lm_head
    tail = plan["teacher_output_tail"]
    if (parent.basis.shape != (128, conditional.prior.WIDTH)
            or parent.logical_rows.argsort()[-conditional.prior.TAIL:].tolist() != tail):
        raise ValueError("The archived rank-128 body or output tail changed")
    natural_path = REPORT / "natural_fit_windows.json"
    windows = base.read(natural_path)
    states, gold = first.capture(model, plan["output_fit"])
    dense = conditional.prior.previous.teacher_output(parent.weight.device)
    _, normalizers = first.posterior(states, dense)
    truth = dense[tail]
    del dense
    fit = conditional.fit_data(parent, states, truth, normalizers)
    natural = conditional.capture_natural(model, parent, tail, truth, windows, fit[2], fit[1])
    coef, bias, detail = conditional.guard(parent, states, normalizers, fit, conditional.solve(parent, fit, natural))
    values = conditional.prior.evaluator.fields(parent, parent.basis.detach(), coef, bias)
    cpu = {key: value.cpu().contiguous() for key, value in values.items()}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    with patch.multiple(conditional.prior.previous, OUT=OUT, PARAMETERS={ROLE: conditional.PARAMETERS}):
        receipt = conditional.prior.previous.export_or_check(conditional.CONTROL, ROLE, cpu, widths) | detail
    tail_tensor = torch.tensor(tail, device=parent.weight.device)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "roles": {ROLE: receipt},
        "natural_fit_windows_sha256": shared.sha256(natural_path),
        "natural_fit_windows": len(windows), "natural_fit_distinct_targets": len({w["target"] for w in windows}),
        "natural_fit_total_prefix_tokens": sum(len(w["ids"]) for w in windows),
        "archived_fit_positions": {d: len(x) for d, x in states.items()},
        "archived_fit_natural_tail_targets": {d: int(torch.isin(ids, tail_tensor).sum()) for d, ids in gold.items()},
        "seconds": perf_counter() - start,
    })
    print(ROLE, "native package built", receipt, flush=True)


@torch.inference_mode()
def run(plan, devices):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(conditional.CONTROL / "tokenizer.json"))
    model = conditional.anchors.load(conditional.CONTROL, devices)
    scoring = base.read(shared.REPORT / "protocol.json")
    held = {}
    with shared.olmo_layer_rope(model):
        path = REPORT / "construction.json"
        if not path.exists():
            build(model, plan)
        construction = base.read(path)
        receipt = construction["roles"][ROLE]
        if (construction["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or receipt["manifest_sha256"] != shared.sha256(OUT / ROLE / conditional.prior.MANIFEST)):
            raise ValueError("The frozen physical C4 condition changed")
        admission = REPORT / ROLE / "admission.json"
        with patch.multiple(conditional.prior.previous, OUT=OUT, PARAMETERS={ROLE: conditional.PARAMETERS}):
            if not admission.exists():
                with conditional.prior.previous.installed(model, ROLE, receipt), patch.object(conditional.prior.evaluator, "REPORT", REPORT):
                    conditional.prior.evaluator.native_development(model, ROLE, tokenizer, scoring)
            chosen = ROLE if base.read(admission)["admitted"] else None
            selection = REPORT / "selection.json"
            seal = {"role": chosen, "admission_order": list(ROLES), "receipt_hashes": {ROLE: shared.sha256(admission)}}
            if selection.exists() and base.read(selection) != seal:
                raise ValueError("Frozen C4 condition eligibility changed")
            if not selection.exists():
                shared.save(selection, seal)
            if chosen:
                where = REPORT / chosen / "holdout.json"
                if not where.exists():
                    with conditional.prior.previous.installed(model, ROLE, receipt), patch.object(shared, "REPORT", REPORT):
                        shared.save(where, shared.evaluate(model, tokenizer, scoring, ROLE, "holdout"))
                held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    guards = {"nested128": conditional.CONTROL_REPORT,
              **{r: conditional.REPORT / r for r in conditional.ROLES}}
    paired = {}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        paired[task] = {name: shared.compare(folder / rel, REPORT / ROLE / rel) for name, folder in guards.items()}
    shared.save(REPORT / "paired_development.json", paired)
    passed = len(held) == 3 and all(value["passes_2pct"] for value in held.values())
    utility = None
    if passed:
        with patch.multiple(conditional.prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            conditional.prior.evaluator.prior.reference.utility([ROLE], devices)
        utility = base.read(REPORT / ROLE / "original_utility/quality_gate_decisions.json")[ROLE]["qualification"]
    shared.save(outcome, {"selected": chosen, "independent_pass": passed, "original_utility": utility, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    args = parser.parse_args()
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    prepare(plan)
    if args.stage == "run":
        with ExitStack() as scope:
            for gpu in (5, 6):
                lease = scope.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)

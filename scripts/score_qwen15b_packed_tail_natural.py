"""Fresh paired natural tail exposure for the fixed Qwen packed residual checkpoint."""

import argparse
import gc
import hashlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from compression_nll import load_checkpoint
import confirm_qwen15b_basis_anchored_context as utility
from export_qwen15b_packed_tail_residual import ARM, BASE, PREVIOUS, REPORT, WORK
from report_query_frontier import relative, save as csv_save
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import EXCHANGE, REPORT as SPLIT, TEACHER, known_lines, normalize, old_training
from score_qwen15b_vocab_subspace import model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_packed_tail_residual import restore_packed_tail


OUT = REPORT / "fresh_natural_tail"
SALT = "qwen15b-packed-teacher-residual-fresh-natural-tail-v1"
LANGS = {"ru": "en-ru", "zh": "en-zh", "ar": "ar-en"}
EXPOSED = 48
UNEXPOSED = 24
MAX_GROUPS = 128


def historical_opus(tokenizer):
    strings, refs = known_lines(old_training(read(EXCHANGE / "plan.json"), tokenizer), tokenizer)
    indexes, added = defaultdict(set), []
    for study in sorted(WORK.parent.glob("qwen15b*")):
        if study == WORK:
            continue
        for file in sorted(study.rglob("*.json")):
            pair = next((name for name in LANGS.values() if name in file.name), None)
            if pair is None or not any("opus" in x or x == "public" for x in file.parts):
                continue
            rows = read(file).get("rows", [])
            if not rows or "translation" not in rows[0].get("row", {}):
                continue
            for row in rows:
                indexes[pair].add(row["row_idx"])
                strings.update(normalize(value) for value in row["row"]["translation"].values())
            added.append(file)
    return strings, indexes, {str(path): sha256(path) for path in (*refs, *added)}


def choose_opus(tokenizer, mapping):
    manifest = WORK / "public/manifest.json"
    data = {x["pair"]: x for x in read(manifest)["files"]}
    previous_texts, previous_indexes, refs = historical_opus(tokenizer)
    used, notes, tasks = set(), {}, {}
    approximate = [r >= mapping["physical_size"] for r in mapping["tail_to_prototype"]]
    for lang, pair in LANGS.items():
        location = Path(data[pair]["file"])
        if sha256(location) != data[pair]["sha256"]:
            raise ValueError("The full official training parquet differs from release LFS digest")
        file = pq.ParquetFile(location)
        lengths = [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        order = sorted(range(file.num_row_groups), key=lambda j: hashlib.sha256(f"{SALT}/{pair}/{j}".encode()).digest())
        sampled = defaultdict(list)
        descriptions = defaultdict(list)
        counts = {"exposed": EXPOSED, "unexposed": UNEXPOSED} if lang != "ar" else {"ordinary": EXPOSED}
        scanned, hits, total = 0, 0, 0
        for group in order[:MAX_GROUPS]:
            rows = file.read_row_group(group, columns=["translation"]).column(0).to_pylist()
            requests = []
            for first in range(0, len(rows) - 3, 4):
                row_ids = tuple(offsets[group] + first + i for i in range(4))
                text = tuple(x[lang].strip() for x in rows[first:first + 4])
                normalized = tuple(normalize(x) for x in text)
                if (any(i in previous_indexes[pair] for i in row_ids) or any(t in previous_texts or t in used or len(t) < 8 for t in normalized)
                        or len(set(normalized)) != 4):
                    continue
                requests.append((row_ids, text, normalized))
            tokenized = tokenizer.encode_batch(["\n".join(x[1]) for x in requests], add_special_tokens=False)
            scanned += len(rows)
            for (row_ids, _, normalized), item in zip(requests, tokenized, strict=True):
                seq = item.ids[:512]
                if len(seq) < 40 or any(t in used for t in normalized):
                    continue
                tail_targets = sum(approximate[t] for t in seq[1:])
                total += len(seq) - 1
                hits += tail_targets
                mode = "ordinary" if lang == "ar" else "exposed" if tail_targets else "unexposed"
                if mode == "unexposed" and any(approximate[t] for t in seq[:-1]):
                    continue
                if len(sampled[mode]) >= counts[mode]:
                    continue
                key = f"packed-{lang}-{mode}-{row_ids[0]}"
                sampled[mode].append((key, seq))
                descriptions[mode].append({"id": key, "source_row_ids": row_ids, "token_sha256": token_hash(seq),
                               "true_targets": len(seq) - 1, "approximate_target_hits": tail_targets,
                               "normalized_text_sha256": [hashlib.sha256(t.encode()).hexdigest() for t in normalized]})
                used.update(normalized)
            if all(len(sampled[key]) == value for key, value in counts.items()):
                break
        for mode, expected in counts.items():
            results = sampled[mode]
            if len(results) != expected:
                raise ValueError(f"{lang}/{mode} exhausted predeclared source: {len(results)} / {expected}, scanned {scanned}")
            cohort = f"{lang}_{mode}"
            tasks[cohort] = results
            notes[cohort] = {"pair": pair, "publication": data[pair], "source_rows_scanned": scanned, "scan_positions": total,
                             "scan_approximate_target_hits": hits, "documents": descriptions[mode]}
    if used & previous_texts:
        raise ValueError("Normalization overlap with existing data")
    return tasks, {"official_manifest": str(manifest), "manifest_sha256": sha256(manifest), "historical_normalized_texts": len(previous_texts),
                   "historical_raw_witness_files": refs, "normalized_overlap": 0, "raw_row_id_overlap_by_pair": 0,
                   "cohorts": notes}


def prepare():
    candidate = read(REPORT / "construction.json")
    original = read(REPORT / "plan.json")
    anchor = original["base"]
    tokenizer = Tokenizer.from_file(str(Path(anchor["path"]) / "tokenizer.json"))
    mapping = read(Path(anchor["path"]) / "mapping.json")
    cases, opus = choose_opus(tokenizer, mapping)
    previous = read(SPLIT / "plan.json")
    known = utility.old_c4_hosts_and_texts
    archived = sorted({*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                       *SPLIT.parent.glob("qwen15b_*/strict_confirmation/protocol.json")})
    def exclusions():
        hosts, texts, prior = known()
        for p in archived:
            records = read(p).get("new_c4", {}).get("records", [])
            hosts.update(r["host"] for r in records)
            texts.update(r["text_sha256"] for r in records)
            if records:
                prior[str(p)] = sha256(p)
        return hosts,texts,prior
    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=exclusions):
        cases["c4_ordinary"], c4 = utility.c4_data(tokenizer, previous)
    refs = (Path(__file__), REPORT / "plan.json", REPORT / "construction.json", REPORT / "static_audit.json",
            PREVIOUS / "construction.json", PREVIOUS / "natural_confirmation/protocol.json",
            Path("src/drydistill/qwen_packed_tail_residual.py"), Path(utility.__file__))
    preregistration = {"source_sha256": {str(f): sha256(f) for f in refs}, "new_opus": opus, "new_c4": c4,
                       "candidate": candidate, "anchor": anchor, "teacher": original["teacher"],
                       "primary": "Fresh independently sourced natural RU and ZH, four sentences per document; require ≥1 real "
                                  "next-token target mapped to the fixed approximate vocabulary. Select from teacher/model-independent "
                                  "fixed source order, the unchanged integer membership test only, never previously scored token IDs. "
                                  "Combined exposed document PPL paired upper <0 against identical-budget anchor; both language points <0. "
                                  "Preserve AR and C4 with paired upper ≤+0.25%. Compare original teacher separately.",
                       "conditioning": "Point and paired document confidence intervals for NLL of real next tokens only. Full softmax "
                                       "denominator; separate real rare-hit NLL and unexposed controls. No selection after outcomes.",
                       "historical_data": "Not used to fit or score this fresh protocol."}
    return preregistration, cases, mapping


@torch.inference_mode()
def score(model, cases, mapping, device):
    result = []
    membership = torch.tensor(mapping["tail_to_prototype"], device=device) >= mapping["physical_size"]
    for name, ids in cases:
        tokens = torch.tensor(ids, device=device)
        hidden = model.model(input_ids=tokens[None], use_cache=False).last_hidden_state[0, :-1]
        values = []
        for h, want in zip(hidden.split(256), tokens[1:].split(256), strict=True):
            logits = model.lm_head(h).float()
            values.append(cross_entropy(logits, want, reduction="none"))
        actual = torch.cat(values)
        low = membership[tokens[1:]]
        result.append({"id": name, "tokens": actual.numel(), "nll": float(actual.sum()),
                       "rare_tokens": int(low.sum()), "rare_nll": float(actual[low].sum())})
    return result


def run(args):
    OUT.mkdir(exist_ok=True)
    plan, cases, mapping = prepare()
    lock = OUT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Frozen paired naturals or model receipt changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    observations = {}
    for role, entity in ((TEACHER, plan["teacher"]), (BASE, plan["anchor"]), (ARM, plan["candidate"])):
        path = Path(entity["path"])
        check_files(path, entity["files"])
        if role == TEACHER:
            model = load_checkpoint(path, args.device)
        else:
            if role == BASE:
                install_link(WORK / BASE, path)
            model = model_for(args, role)
            if role == ARM:
                model = restore_packed_tail(model)
            if sum(weights.numel() for weights in model.parameters()) != plan["candidate"]["parameters"]:
                raise ValueError("Native float parameter budget changed")
        comparisons = {}
        for cohort, docs in cases.items():
            comparisons[cohort] = score(model, docs, mapping, args.device)
            print("Packed-tail natural native BF16", role, cohort, len(comparisons[cohort]),
                  sum(r["rare_tokens"] for r in comparisons[cohort]), flush=True)
        observations[role] = comparisons
        del model
        gc.collect()
    summary, raw = [], []
    for cohort, current in observations[ARM].items():
        for k, row in enumerate(current):
            for role in (TEACHER, BASE):
                other = observations[role][cohort][k]
                if tuple(row[f] for f in ("id", "tokens", "rare_tokens")) != tuple(other[f] for f in ("id", "tokens", "rare_tokens")):
                    raise ValueError("Natural texts or rare targets changed across actual score tables")
            raw.append({"cohort": cohort, **row, **{f"{role}_nll": observations[role][cohort][k]["nll"] for role in (TEACHER, BASE)},
                        **{f"{role}_rare_nll": observations[role][cohort][k]["rare_nll"] for role in (TEACHER, BASE)}})
    csv_save(OUT / "per_document.csv", raw)
    for cohort in (*cases, "pooled_exposed"):
        group = [r for r in raw if r["cohort"] == cohort or (cohort == "pooled_exposed" and r["cohort"].endswith("_exposed"))]
        for scope in ("natural_full", "true_rare_targets"):
            prefix = "" if scope == "natural_full" else "rare_"
            data = [r for r in group if r[prefix + "tokens"]]
            if not data:
                continue
            for control in (TEACHER, BASE):
                def normalized(key):
                    return [{"id": r["id"], "tokens": r[prefix + "tokens"], "nll": r[key]} for r in data]
                _, val, lo, hi = relative(normalized(prefix + "nll"), normalized(f"{control}_{prefix}nll"))
                summary.append({"cohort": cohort, "view": scope, "reference": control, "documents": len(data),
                                "targets": sum(r[prefix + "tokens"] for r in data),"relative_pct": val,"lower_pct": lo,"upper_pct": hi})
    csv_save(OUT / "summary.csv", summary)
    natural = {r["cohort"]:r for r in summary if r["view"] == "natural_full" and r["reference"] == BASE}
    gates = {"pooled_exposed_beats_same_budget": natural["pooled_exposed"]["upper_pct"] < 0,
             "each_exposed_language_improves_point": max(natural[x]["relative_pct"] for x in ("ru_exposed", "zh_exposed")) < 0,
             "arabic_and_c4_natural_guard_upper_pct_at_most_quarter": max(natural[x]["upper_pct"] for x in ("ar_ordinary", "c4_ordinary")) <= .25}
    save(OUT / "decision.json", {**gates, "admitted_for_follow_up": all(gates.values()), "protocol_sha256": sha256(lock),
                                 "summary_sha256": sha256(OUT / "summary.csv")})
    print("Fresh actual-tail gates", gates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), work=WORK, device="cuda:7"))

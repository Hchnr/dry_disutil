"""Assess newly demoted exact rows and the unchanged legacy tail on new text."""

import argparse
import gzip
import hashlib
import json
import gc
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

import diagnose_qwen15b_ffn_chinese_vocabulary as factorial
import export_qwen15b_vocab_exact_demote as experiment
from report_query_frontier import relative, save as save_csv
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import normalize
from score_qwen15b_vocab_subspace import read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT, DEVICE = experiment.REPORT, experiment.DEVICE
OUT = REPORT / "fresh_capacity_screen"
LANGS = {"zh": "en-zh", "ru": "en-ru", "en": "en-ru"}
SALT = "qwen15b-exact-row-demotion-1024-unseen-v1"
SCOPE = {"new": 48, "old": 48, "clean": 24}
LIMIT = 384
ORIGINAL = factorial.narrow.prior.screen


def registration():
    build = read(REPORT / "construction.json")
    old = read(REPORT / "plan.json")
    qualified = old["qualified_anchor"]
    refs = (*[Path(p) for p in old["source_sha256"]], Path(__file__), REPORT / "plan.json", REPORT / "construction.json",
            experiment.anchor.REPORT / "qualification_receipt.json", Path(factorial.__file__))
    return {"source_sha256": {str(p): sha256(p) for p in refs}, "candidate": build, "qualified_anchor": qualified,
            "teacher": old["teacher"], "anchor": old["anchor"], "source_kind": "full official pinned OPUS-100 train",
            "source_group_cap_per_language": LIMIT, "ordered_languages": LANGS, "per_language_max_documents": SCOPE,
            "selection": "Stable hash priority of source row groups, no scores. Groups contain four original lines. "
                         "New groups require a true newly demoted target. Old groups require a legacy tail target "
                         "and no newly demoted input or target. Clean groups have neither kind anywhere. "
                         "Disjoint original publication rows and normalized lines across groups, all training "
                         "and known tests. Scores use true full vocabulary and actual BF16 native artifacts.",
            "gate": "Require at least 48 genuine new-target documents and 64 targets pooled, new full documents "
                    "paired PPL upper ≤+0.5% versus the quality-verified 3.080678% source, separate new language "
                    "cohorts if ≥12 docs also ≤+0.5%, old Chinese and Russian full documents each 48 with upper "
                    "≤+0.5%, ordinary disjoint C4 ≤+0.25%. Candidate cannot enter old800 unless all pass.",
            "fixed_parameter_and_output_budget": old["parameters"]}


def lock_rule(p):
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "preregistered_screen.json"
    if path.exists() and read(path) != p:
        raise ValueError("The frozen natural vocabulary gate changed")
    if not path.exists():
        save(path, p)


def old_masks(plan):
    physical = read(Path(plan["candidate"]["path"]) / "mapping.json")
    source = read(Path(plan["qualified_anchor"]["path"]) / "mapping.json")
    a = np.array(source["tail_to_prototype"]) >= source["physical_size"]
    b = np.array(physical["tail_to_prototype"]) >= physical["physical_size"]
    if not np.all(b[a]) or int((b & ~a).sum()) != experiment.MOVED:
        raise ValueError("The actual physical vocabulary changed its promised exact/near layout")
    return a, b & ~a


def fresh_tokens(rule, tokenizer, a, b):
    manifest = factorial.RAW_POOL / "public/manifest.json"
    files = {x["pair"]:x for x in read(manifest)["files"]}
    prior_text, prior_indices, refs = factorial.earlier_opus(tokenizer)
    extra_ids, extra_texts, witness = experiment.anchor.last_factorial_exclusions()
    prior_indices["en-zh"].update(extra_ids)
    prior_text.update(extra_texts)
    refs[str(witness)] = sha256(witness)
    used_texts = set()
    metadata, cases = {}, {}
    for lang, pair in LANGS.items():
        note = files[pair]
        path = Path(note["file"])
        if sha256(path) != note["sha256"]:
            raise ValueError("Original pinned OPUS publication changed")
        corpus = pq.ParquetFile(path)
        offsets = [0]
        for j in range(corpus.num_row_groups):
            offsets.append(offsets[-1]+corpus.metadata.row_group(j).num_rows)
        order = sorted(range(corpus.num_row_groups),
                       key=lambda j: hashlib.sha256(f"{SALT}/{lang}/{j}".encode()).digest())
        tables = defaultdict(list)
        records = defaultdict(list)
        used_ids = prior_indices[pair]
        for no, group in enumerate(order[:LIMIT], 1):
            rows = corpus.read_row_group(group, columns=["translation"]).column(0).to_pylist()
            pending = []
            for start in range(0, len(rows) - 3, 4):
                ids = [offsets[group] + start + i for i in range(4)]
                words = [x[lang].strip() for x in rows[start:start+4]]
                normalized = [normalize(x) for x in words]
                if (any(i in used_ids for i in ids) or len(set(normalized)) < 4
                        or any(len(x) < 8 or x in prior_text or x in used_texts for x in normalized)):
                    continue
                pending.append((ids, "\n".join(words), normalized))
            encoded = tokenizer.encode_batch([x[1] for x in pending], add_special_tokens=False)
            for (idx, _, text), unit in zip(pending, encoded, strict=True):
                ids = unit.ids[:512]
                if len(ids) < 40 or any(i in used_ids for i in idx) or any(w in used_texts for w in text):
                    continue
                low = np.asarray(ids)
                new = int(b[low[1:]].sum())
                old = int(a[low[1:]].sum())
                if new:
                    role = "new"
                elif old and not b[low].any():
                    role = "old"
                elif not a[low].any() and not b[low].any():
                    role = "clean"
                else:
                    continue
                if len(tables[role]) >= SCOPE[role]:
                    continue
                item = f"demote-{lang}-{role}-{idx[0]}"
                tables[role].append((item, ids))
                records[role].append({"id": item, "rows": idx, "token_sha256": token_hash(ids), "targets": len(ids)-1,
                                      "new_target_hits": new, "old_target_hits": old,
                                      "normalized_text_sha256": [hashlib.sha256(x.encode()).hexdigest() for x in text]})
                used_ids.update(idx)
                used_texts.update(text)
            if all(len(tables[k]) == v for k,v in SCOPE.items()):
                break
        for role in SCOPE:
            key = f"{lang}_{role}"
            if tables[role]:
                cases[key] = tables[role]
            metadata[key] = {"pair": pair, "publication": note, "groups_examined": no, "documents": records[role]}
        print("Frozen newly demoted and legacy target matches", lang, no, {k:len(tables[k]) for k in SCOPE}, flush=True)
    return cases, {"official_manifest": str(manifest), "manifest_sha256": sha256(manifest),
                   "previous_source_sha256": refs, "cohorts": metadata, "verified_normalized_old_overlap": len(used_texts & prior_text)}


def fresh_c4(tokenizer):
    util = ORIGINAL.utility
    catalogs = sorted(ORIGINAL.SPLIT.parent.glob("qwen15b_*/**/protocol.json"))
    old = util.old_c4_hosts_and_texts

    def exclude():
        hosts, words, refs = old()
        for p in catalogs:
            for r in read(p).get("new_c4", {}).get("records", []):
                hosts.add(r["host"])
                words.add(r["text_sha256"])
            refs[str(p)] = sha256(p)
        return hosts, words, refs

    with patch.multiple(util, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=64, old_c4_hosts_and_texts=exclude):
        return util.c4_data(tokenizer, read(ORIGINAL.SPLIT / "plan.json"))


def freeze(rule):
    lock = OUT / "protocol.json"
    if lock.exists():
        return restore(read(lock), rule)
    tokenizer = Tokenizer.from_file(str(Path(rule["candidate"]["path"]) / "tokenizer.json"))
    a, b = old_masks(rule)
    cases, source = fresh_tokens(rule, tokenizer, a, b)
    c4, note = fresh_c4(tokenizer)
    cases["c4_ordinary"] = c4
    plan = {**rule, "opus": source, "new_c4": note, "base_screen_sha256": sha256(OUT / "preregistered_screen.json")}
    save(lock, plan)
    return plan, cases


def restore(plan, rule):
    if any(plan[k] != value for k, value in rule.items()):
        raise ValueError("The locked cohort does not match the current prospective gate")
    tokenizer = Tokenizer.from_file(str(Path(plan["candidate"]["path"]) / "tokenizer.json"))
    cases, saved = {}, {}
    for key, cohort in plan["opus"]["cohorts"].items():
        pub = cohort["publication"]
        lang = key.split("_", 1)[0]
        path = pub["file"]
        if path not in saved:
            if sha256(path) != pub["sha256"]:
                raise ValueError("Pinned OPUS source changed")
            corpus = pq.ParquetFile(path)
            offsets = [0]
            for j in range(corpus.num_row_groups):
                offsets.append(offsets[-1] + corpus.metadata.row_group(j).num_rows)
            saved[path] = corpus, offsets, {}
        file, offsets, groups = saved[path]
        ready = []
        for row in cohort["documents"]:
            lines = []
            for which in row["rows"]:
                j = np.searchsorted(offsets, which, side="right") - 1
                if j not in groups:
                    groups[j] = file.read_row_group(j, columns=["translation"]).column(0).to_pylist()
                lines.append(groups[j][which - offsets[j]][lang].strip())
            ids = tokenizer.encode("\n".join(lines), add_special_tokens=False).ids[:512]
            if token_hash(ids) != row["token_sha256"]:
                raise ValueError("New actual exposure tokens no longer replay exactly")
            ready.append((row["id"], ids))
        if ready:
            cases[key] = ready
    c4 = plan["new_c4"]
    if sha256(c4["path"]) != c4["sha256"]:
        raise ValueError("Disjoint C4 source changed")
    lookup = {int(x["id"].rsplit("-",1)[-1]): x for x in c4["records"]}
    ready = {}
    with gzip.open(c4["path"], "rt", encoding="utf8") as f:
        for j, line in enumerate(f):
            if j in lookup:
                row = lookup[j]
                ids = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids[:2048]
                if token_hash(ids) != row["token_sha256"]:
                    raise ValueError("New C4 tokens no longer replay")
                ready[row["id"]] = ids
    cases["c4_ordinary"] = [(x["id"], ready[x["id"]]) for x in c4["records"]]
    return plan, cases


def ratio(rows, ref):
    def shape(key):
        return [{"id": v["id"], "tokens": v["tokens"], "nll": v[key]} for v in rows]
    return relative(shape("candidate"), shape(ref))[1:]


@torch.inference_mode()
def run(plan, cases):
    for r in (plan["candidate"], plan["qualified_anchor"], plan["teacher"]):
        check_files(Path(r["path"]), r["files"])
    inputs = factorial.packed_history.inputs(cases)
    models = {"candidate": lambda:experiment.native(DEVICE), "qualified": lambda:experiment.anchor.native(DEVICE),
              "teacher":lambda:load_checkpoint(Path(plan["teacher"]["path"]), DEVICE)}
    results = {}
    for name, load in models.items():
        model = load()
        if name=="candidate":
            print("Actual demotion candidate loaded", sum(p.numel() for p in model.parameters()),flush=True)
        results[name] = factorial.score_all(model, inputs)
        del model
        gc.collect()
        print("Fresh blind vocabulary arms", name, {k:len(v) for k,v in results[name].items()},flush=True)
    a, b = old_masks(plan)
    accum, full = defaultdict(list), []
    for group, docs in cases.items():
        for key, ids in docs:
            arr = np.asarray(ids)
            splits = {"all": np.ones(len(arr)-1, dtype=bool), "new_target": b[arr[1:]], "old_target": a[arr[1:]],
                      "exact_after_new_input": ~(a[arr[1:]] | b[arr[1:]]) & np.maximum.accumulate(b[arr[:-1]])}
            for name, mask in splits.items():
                if not mask.any():
                    continue
                row = {"cohort": group, "scope": name, "id": key, "tokens": int(mask.sum()),
                       "new_target_hits": int(b[arr[1:]].sum()), "old_target_hits": int(a[arr[1:]].sum()),
                       **{role: float(q[group][key][mask].sum()) for role,q in results.items()}}
                full.append(row)
                accum[group, name].append(row)
                if group.endswith("_new"):
                    accum["pooled_new", name].append(row)
    summary, qualified = [], {}
    for (group, scope), rows in sorted(accum.items()):
        if len(rows) < 2:
            continue
        for role in ("qualified", "teacher"):
            p, lo, hi = ratio(rows, role)
            summary.append({"cohort": group, "scope": scope, "control": role, "documents": len(rows),
                            "positions": sum(r["tokens"] for r in rows), "relative_pct": p, "lower": lo, "upper": hi})
            if role=="qualified" and scope=="all":
                qualified[group] = (len(rows),hi)
    new = accum["pooled_new","all"]
    coverage = len(new)>=48 and sum(r["new_target_hits"] for r in new)>=64
    conditions = {"new_target_coverage": coverage, "pooled_new_upper": qualified.get("pooled_new",(0,np.inf))[1]<=.5,
                  "c4": qualified["c4_ordinary"][1]<=.25}
    for lang in LANGS:
        if qualified.get(f"{lang}_new",(0,np.inf))[0] >= 12:
            conditions[f"{lang}_new"] = qualified[f"{lang}_new"][1]<=.5
    for lang in ("ru","zh"):
        n, bound = qualified.get(f"{lang}_old",(0,np.inf))
        conditions[f"{lang}_old"] = n == 48 and bound <= .5
    save_csv(OUT / "per_document.csv",full)
    save_csv(OUT / "summary.csv",summary)
    decision = {"passed_to_old_strict":all(conditions.values()),"conditions":conditions,
                "new_target_documents":len(new),"new_target_count":sum(r["new_target_hits"] for r in new),
                "protocol_sha256":sha256(OUT/"protocol.json"),"summary_sha256":sha256(OUT/"summary.csv")}
    save(OUT/"decision.json",decision)
    print("Independent exact-row demotion decision",decision,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    rule=registration()
    lock_rule(rule)
    plan,cases=freeze(rule)
    if action=="run":
        run(plan,cases)

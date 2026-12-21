"""Intervene on vocabulary input/output only in two already-opened hard cohorts."""

import csv
from pathlib import Path
from types import SimpleNamespace

import torch
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from score_qwen15b_rank512_causal_vocab import FullVocabularyOutput
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_posterior_row_trust import ARM, REPORT, WORK, base, model_for, read, sha256
from score_qwen15b_split_tail_directions import previous_eval
from tokenizers import Tokenizer

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows


OUT = REPORT / "historical_role_attribution"
STRICT = REPORT / "strict_confirmation"
ARMS = {"native": (False, False), "exact_input": (True, False), "exact_head": (False, True), "both_exact": (True, True)}


def inputs(tokenizer):
    first = read(base.FIRST / "plan.json")
    older, _, _ = previous_eval(first["fresh_languages"], tokenizer, False)
    previous = read(base.PREVIOUS / "plan.json")
    later = read(base.ALLOCATION / "plan.json")
    manifest = Path(later["fresh_language"]["official_manifest"])
    raw = base.archived_lines(manifest, "independent_evaluation", True)
    ar = []
    for row in previous["fresh_language"]["languages"]["ar"]["rows"]:
        ids = tokenizer.encode("\n".join(raw[base.PAIRS["ar"]][i]["ar"].strip() for i in row["source_rows"]),
                               add_special_tokens=False).ids[:512]
        if base.token_hash(ids) != row["token_sha256"]:
            raise ValueError("Historical Arabic IDs differ")
        ar.append((row["name"], ids))
    return {"new_ru": older["ru"], "split_ar": ar}


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    record = read(REPORT / "construction.json")
    strict = read(STRICT / "decision.json")
    if (strict["construction_sha256"] != sha256(REPORT / "construction.json")
            or strict["summary_sha256"] != sha256(STRICT / "summary.csv")):
        raise ValueError("Exact natural failures or checkpoint differ")
    source = read(REPORT / "plan.json")
    path, teacher = Path(record["path"]), Path(source["teacher"])
    check_files(path, record["files"])
    check_files(teacher, source["teacher_files"])
    settings = read(STRICT / "protocol.json")["settings"]
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    docs = inputs(tokenizer)
    lock = {"scope": "Four transient vocabulary roles only, on already-opened historical Arabic and Russian, no candidate selection",
            "strict_protocol_sha256": sha256(STRICT / "protocol.json"), "native_raw_sha256": sha256(STRICT / "per_document.csv"),
            "construction_sha256": sha256(REPORT / "construction.json"), "teacher_files": source["teacher_files"],
            "token_streams": {k: {name: base.token_hash(ids) for name, ids in value} for k, value in docs.items()},
            "arms": {r: list(c) for r, c in ARMS.items()}, "script_sha256": sha256(__file__)}
    frozen = OUT / "protocol.json"
    if frozen.exists() and read(frozen) != lock:
        raise ValueError("Historical diagnostic changed")
    if not frozen.exists():
        save(frozen, lock)
    with (STRICT / "per_document.csv").open() as stream:
        archived = {(r["cohort"], r["id"]): r for r in csv.DictReader(stream) if r["cohort"] in docs}
    net = model_for(SimpleNamespace(device="cuda:7", work=WORK), ARM)
    stock_input, stock_head = net.get_input_embeddings(), net.lm_head
    with safe_open(teacher / "model.safetensors", framework="pt") as file:
        exact = file.get_tensor(base.EMBED).to("cuda:7")
    assert exact.shape == (base.SIZE, base.WIDTH) and exact.dtype == torch.bfloat16
    restore_input = torch.nn.Embedding.from_pretrained(exact, freeze=True)
    restore_head = FullVocabularyOutput(restore_input.weight)
    threshold = stock_head.weight.size(0)
    aliases = stock_head.logical_rows.cpu().tolist()
    summary, raw = [], []
    for name, group in docs.items():
        items = list(batches([block for key, ids in group for block in wiki_windows(key, ids, 512)], settings["tokens_per_batch"]))
        outcomes = {}
        for role, (x, y) in ARMS.items():
            net.set_input_embeddings(restore_input if x else stock_input)
            net.set_output_embeddings(restore_head if y else stock_head)
            rows = score_task(net, items, settings["logits_chunk"], True)
            outcomes[role] = {r["id"]: r for r in rows}
            print(name, role, len(rows), flush=True)
        copies = []
        for key, ids in group:
            observed = outcomes["native"][key]
            old = archived[name, key]
            if observed["tokens"] != int(old["tokens"]) or abs(observed["nll"] - float(old["candidate_nll"])) > .01:
                raise ValueError("Native control differs from the archived strict checkpoint")
            copies.append({"cohort": name, "id": key, "tokens": observed["tokens"], "teacher_nll": float(old["teacher_nll"]),
                           "approx_input_hits": sum(aliases[i] >= threshold for i in ids[:-1]),
                           "approx_target_hits": sum(aliases[i] >= threshold for i in ids[1:]),
                           **{f"{r}_nll": outcomes[r][key]["nll"] for r in ARMS}})
        raw.extend(copies)
        for subset, pool in (("all", copies), ("unexposed", [r for r in copies if not (r["approx_input_hits"] or r["approx_target_hits"])]),
                             ("exposed", [r for r in copies if r["approx_input_hits"] or r["approx_target_hits"]])):
            def make(role):
                return [{"id": r["id"], "tokens": r["tokens"], "nll": r[f"{role}_nll"]} for r in pool]
            for role in ARMS:
                for ref in (("teacher",) if role == "native" else ("native", "teacher")):
                    _, delta, lo, hi = relative(make(role), make(ref))
                    summary.append({"cohort": name, "group": subset, "role": role, "reference": ref, "documents": len(pool),
                                    "relative_ppl_pct": delta, "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", raw)
    save(OUT / "completion.json", {"protocol_sha256": sha256(frozen), "summary_sha256": sha256(OUT / "summary.csv"),
                                   "no_approx_input_native_parity": all(r["native_nll"] == r["exact_input_nll"]
                                                                      for r in raw if not r["approx_input_hits"])})


if __name__ == "__main__":
    main()

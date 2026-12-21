"""Factorially restore input and output vocabulary paths on an unused C4 shard."""

import argparse
import gzip
import json
import math
import os
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path

import torch
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from score_qwen15b_anchored_ffn import REPORT as ANCHOR, REVISION, host, old_c4_hosts_and_texts
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows
from score_qwen15b_rank512_subspace import ARM as NATIVE, REPORT as RANK512
from score_qwen15b_rank512_web_exchange import REPORT as EXCHANGE
from score_qwen15b_vocab_subspace import EMBED, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch import nn
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = RANK512.parent / "qwen15b_rank512_causal_vocab"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_vocab_causal_paths")
SOURCE_HASH = "0bf87534c7050091c60466df50f174c3147d052ec7dc645da9574c902445beaf"
SHARD = "validation07.gz"
CASES, LENGTH = 96, 2048
INPUT, HEAD, BOTH = "exact_input_only", "exact_head_only", "exact_both"
ARMS = (NATIVE, INPUT, HEAD, BOTH)
CONTRASTS = ((INPUT, NATIVE), (HEAD, NATIVE), (BOTH, NATIVE), (BOTH, INPUT), (BOTH, HEAD))


def freeze(args):
    base, info = (read(RANK512 / f) for f in ("plan.json", "construction.json"))
    previous = read(EXCHANGE / "plan.json")
    archive = read(ANCHOR / "plan.json")["c4_new"]
    model = Path(base["work"]) / NATIVE
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    path = args.work / SHARD
    if sha256(path) != SOURCE_HASH or info["parameters"] != 1505051648:
        raise ValueError("Changed unopened C4 shard07 or the exact fitted rank512 entity")
    blocked, known, refs = old_c4_hosts_and_texts()
    for item in (*archive["train"], *archive["blind_validation"],
                 *base["factorial_inputs"]["data"]["blind_c4"]["docs"],
                 *previous["new_web"]["train_records"], *previous["new_web"]["blind_records"]):
        blocked.add(item["host"])
        known.add(item.get("text_sha256") or item["source_text_sha256"])
    locks = len(blocked)
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = [(i, json.loads(line)) for i, line in enumerate(file)]
    rows.sort(key=lambda row: digest(f"qwen-rank512-causal-shard07-v1/{row[0]}".encode()).digest())
    recipe, tokens = [], []
    for i, item in rows:
        hostname = host(item)
        signature = digest(item["text"].strip().encode()).hexdigest()
        if not hostname or hostname in blocked or signature in known:
            continue
        ids = tokenizer.encode(item["text"], add_special_tokens=False).ids[:LENGTH]
        if len(ids) < 1024:
            continue
        name = f"c4-val-causal-07-{i:06d}"
        recipe.append({"id": name, "host": hostname, "text_sha256": signature, "token_sha256": token_hash(ids),
                       "tokens": len(ids)-1})
        tokens.append((name, ids))
        blocked.add(hostname)
        known.add(signature)
        if len(tokens) == CASES:
            break
    if len(tokens) != CASES:
        raise ValueError("Could not select the full count of unseen hosts")
    return {"device": args.device, "runtime": str(args.work), "source_c4": str(path), "source_sha256": SOURCE_HASH,
            "source_url": f"https://huggingface.co/datasets/allenai/c4/resolve/{REVISION}/en/c4-validation.00007-of-00008.json.gz",
            "excluded_history_hosts_before_selection": locks, "sources_of_exclusions": refs, "documents": recipe,
            "physical_rank512_stock": str(model), "stock_files": info["files"][NATIVE], "teacher_source": base["source"],
            "teacher_checkpoint_files": base["source_sha256"], "settings": SETTINGS,
            "designer_scope": "Purely transient four-arm causal interventions, no fitted or proposed deployment",
            "arm_semantics": {NATIVE: ["rank512 input", "rank512 output"], INPUT: ["teacher input", "rank512 output"],
                              HEAD: ["rank512 input", "teacher output"], BOTH: ["teacher input", "teacher output"]},
            "context_limit": LENGTH, "interaction": "change in total NLL for both restorations minus changes for each alone",
            "workspace": ":4096:8", "deterministic_torch": True,
            "references": {str(p): sha256(p) for p in (RANK512 / "construction.json", RANK512 / "plan.json",
                           EXCHANGE / "plan.json", ANCHOR / "plan.json", Path(__file__),
                           Path("src/drydistill/eval_score.py"))}}, tokens


class FullVocabularyOutput(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, hidden):
        return linear(hidden, self.weight)


def role_summary(outcomes, groups):
    rows = []
    for name, selectors in groups.items():
        if len(selectors) < 2:
            continue
        data = {key: [values[i] for i in selectors] for key, values in outcomes.items()}
        comparisons = [(a, b, data[a], data[b]) for a, b in CONTRASTS]
        sum_a = [{**x, "nll": x["nll"] + y["nll"]} for x, y in zip(data[BOTH],data[NATIVE],strict=True)]
        sum_b = [{**x, "nll": x["nll"] + y["nll"]} for x, y in zip(data[INPUT],data[HEAD],strict=True)]
        comparisons.append(("interaction", "additive_in_nll", sum_a, sum_b))
        for candidate, baseline, a, b in comparisons:
            check_rows(a, b)
            _, change, lo, hi = relative(a, b)
            rows.append({"group": name, "candidate": candidate, "reference": baseline, "documents": len(a),
                         "target_tokens": sum(x["tokens"] for x in a), "relative_ppl_percent": change,
                         "ppl_ci95_lower": lo, "ppl_ci95_upper": hi, "delta_nll_per_token": math.log1p(change/100),
                         "delta_nll_ci95_lower": math.log1p(lo/100), "delta_nll_ci95_upper": math.log1p(hi/100)})
    return rows


@torch.inference_mode()
def run(args, plan, windows):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["workspace"]:
        raise ValueError("Changed the same deterministic BF16 execution contract across arms")
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(torch.device(args.device))
    stock, teacher = (Path(plan[key]) for key in ("physical_rank512_stock", "teacher_source"))
    for root, files in ((stock, plan["stock_files"]), (teacher, plan["teacher_checkpoint_files"])):
        if any(hash_weight(root / name) != h for name,h in files.items()):
            raise ValueError("Changed exact teacher weights or fixed 37-FFN stock")
    local = args.work / NATIVE
    if not local.exists():
        local.symlink_to(stock.resolve(), target_is_directory=True)
    if local.resolve() != stock.resolve():
        raise ValueError("The native reference must point to the original stock physical file")
    model = model_for(args, NATIVE)
    original_input, original_head = model.get_input_embeddings(), model.lm_head
    with safe_open(teacher / "model.safetensors", framework="pt", device="cpu") as raw:
        data = raw.get_tensor(EMBED)
    if data.shape != (151936, 1536) or data.dtype != torch.bfloat16:
        raise ValueError("The restored module must use the complete original BF16 teacher vocabulary")
    original_exact = nn.Embedding.from_pretrained(data.to(args.device), freeze=True)
    exact_head = FullVocabularyOutput(original_exact.weight)
    if len(model.model.layers) != 28 or any(layer.mlp.down_proj.in_features != 8896 for layer in model.model.layers):
        raise ValueError("Restoration must intervene only on the rank512 vocabulary paths")
    prepared = list(batches([window for key, ids in windows for window in wiki_windows(key, ids, LENGTH)],
                            plan["settings"]["tokens_per_batch"]))
    loaded = {}
    for arm in ARMS:
        model.set_input_embeddings(original_exact if arm in (INPUT, BOTH) else original_input)
        model.set_output_embeddings(exact_head if arm in (HEAD, BOTH) else original_head)
        role = args.work / f"{arm}.json"
        if role.exists():
            content = read(role)
            if content["plan_sha256"] != sha256(args.report / "plan.json"):
                raise ValueError("A cached arm used a different frozen intervention")
            values = content["rows"]
        else:
            values = score_task(model, prepared, plan["settings"]["logits_chunk"], True)
            save(role, {"rows": values, "plan_sha256": sha256(args.report / "plan.json")})
        if len(values) != CASES:
            raise ValueError("Partial evidence from a causal arm")
        loaded[arm] = values
        print("C4 causal vocabulary", arm, len(values), flush=True)
    mapping = read(stock / "mapping.json")
    cutoff = mapping["physical_size"]
    touched = [physical >= cutoff for physical in mapping["tail_to_prototype"]]
    sequences = dict(windows)
    groups, per_doc = defaultdict(list), []
    for name in ARMS[1:]:
        check_rows(loaded[NATIVE], loaded[name])
    for i, row in enumerate(loaded[NATIVE]):
        ids = sequences[row["id"]]
        low_input, low_target = sum(touched[k] for k in ids[:-1]), sum(touched[k] for k in ids[1:])
        groups["all"].append(i)
        groups["has_input_hit" if low_input else "no_input_hit"].append(i)
        if low_target:
            groups["has_target_hit"].append(i)
        if not (low_input or low_target):
            groups["no_input_or_target_hit"].append(i)
        per_doc.append({"id": row["id"], "tokens": row["tokens"], "input_hits": low_input, "target_hits": low_target,
                        **{f"{name}_nll": loaded[name][i]["nll"] for name in ARMS}})
    csv_save(args.report / "summary.csv", role_summary(loaded, groups))
    csv_save(args.report / "per_document.csv", per_doc)
    save(args.report / "audit.json", {"summary_sha256": sha256(args.report / "summary.csv"), "scope": "inference-only",
         "zero_input_hit_native_equals_exact_input_count": sum(loaded[NATIVE][i]["nll"] == loaded[INPUT][i]["nll"]
                                                              for i in groups["no_input_hit"]),
         "zero_input_hit_documents": len(groups["no_input_hit"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    options = parser.parse_args()
    options.report.mkdir(parents=True, exist_ok=True)
    options.work.mkdir(parents=True, exist_ok=True)
    preregistered, inputs = freeze(options)
    frozen = options.report / "plan.json"
    if frozen.exists() and read(frozen) != preregistered:
        raise ValueError("Changed the prespecified pure input/output diagnosis")
    if not frozen.exists():
        save(frozen, preregistered)
    if options.action == "run":
        run(options, preregistered, inputs)

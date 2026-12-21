"""Build a physically smaller OLMo vocabulary and compare scores per raw byte."""

import argparse
import gc
import heapq
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    swiglu_marginals,
)
from query_layered_frontier import write_student
from report_query_frontier import save
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature

REPORT = Path("reports/query_compact/olmo3_bpe_weight_trim")
ARMS = ("tail", "weight")
VOCAB_TENSORS = ("model.embed_tokens.weight", "lm_head.weight")


def cut_leaves(model, protected, first_rank, count, priorities):
    """Remove low-priority merge outputs while preserving every retained dependency."""
    merges = [tuple(pair) for pair in model["merges"]]
    if any(len(pair) != 2 for pair in merges):
        raise ValueError("Expected an explicit pair for each BPE merge")
    vocab = model["vocab"]
    rules = defaultdict(list)
    uses = Counter(part for pair in merges for part in pair)
    for rank, pair in enumerate(merges):
        output = "".join(pair)
        if output not in vocab or any(part not in vocab for part in pair):
            raise ValueError("A BPE rule is inconsistent with its vocabulary")
        rules[output].append(rank)
    eligible = {token for token, ranks in rules.items() if ranks[0] >= first_rank and token not in protected}
    heap = []

    def enqueue(token):
        if token in eligible and uses[token] == 0:
            heapq.heappush(heap, (priorities[token], vocab[token], token))

    for token in eligible:
        enqueue(token)
    removed, drop_ranks = [], set()
    while heap and len(removed) < count:
        _, _, token = heapq.heappop(heap)
        removed.append(token)
        for i in rules[token]:
            drop_ranks.add(i)
            for part in merges[i]:
                uses[part] -= 1
                enqueue(part)
    if len(removed) != count:
        raise ValueError("Not enough dependency-safe merges in the eligible pool")
    retained = [list(pair) for i, pair in enumerate(merges) if i not in drop_ranks]
    return removed, retained


def remapped_tokenizer(tokenizer, config, metadata, removed, merges):
    """Rewrite every vocabulary-indexed table without changing surviving token strings."""
    model = tokenizer["model"]
    if (model["type"] != "BPE" or tokenizer["post_processor"] is not None
            or tokenizer["padding"] is not None or tokenizer["truncation"] is not None
            or model.get("continuing_subword_prefix") or model.get("end_of_word_suffix")
            or config["tie_word_embeddings"]):
        raise ValueError("Expected the original untied, byte-level OLMo tokenizer")
    old_vocab = model["vocab"]
    removed = set(removed)
    keep = {token: i for token, i in old_vocab.items() if token not in removed}
    ordered = sorted(keep, key=keep.get)
    old_ids = [keep[token] for token in ordered]
    ids = {old: new for new, old in enumerate(old_ids)}
    vocab = {token: ids[i] for token, i in keep.items()}
    updated = {**tokenizer, "model": {**model, "vocab": vocab, "merges": merges},
               "added_tokens": [{**row, "id": ids[row["id"]]} for row in tokenizer["added_tokens"]]}
    config = {**config, "vocab_size": len(vocab)}
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if config.get(name) is not None:
            config[name] = ids[config[name]]
    metadata = {**metadata, "added_tokens_decoder": {
        str(ids[int(i)]): item for i, item in metadata["added_tokens_decoder"].items()}}
    return updated, config, metadata, old_ids


def expected_logit_mass(net, plan):
    """Approximate log E[exp(w·h)] under the weight-propagated final marginal state."""
    body = embedding_marginals(net.model.embed_tokens.weight, 8192)
    nodes, weights = quadrature(body.mean.device, order=24)
    for layer in net.model.layers:
        inputs = attention_marginals(body, layer, plan["self_mass"], plan["other_positions"])
        gate, up, down = (part.weight.float() for part in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moment = swiglu_marginals(gate, up, inputs, nodes, weights)
        _, body = ffn_marginals(inputs, gate, up, down, moment, layer.post_feedforward_layernorm)
    gain = body.rms_gain(net.model.norm)
    mean, var = gain * body.mean, gain.square() * body.variance
    logits = torch.cat([rows.float() @ mean + .5 * (rows.float().square() @ var)
                        for rows in net.lm_head.weight.split(8192)])
    if not torch.isfinite(logits).all().item():
        raise ValueError("Nonfinite head mass prior")
    return logits.cpu().tolist()


def source_plan(path):
    plan = json.loads(path.read_text())
    for file, digest in plan["checksums"].items():
        observed = sha256(file)
        if observed == digest:
            continue
        correction = path.parent / "scorer_correction.json"
        if Path(file).resolve() == Path(__file__).resolve() and correction.exists():
            lock = json.loads(correction.read_text())
            if (lock["frozen_plan_sha256"], lock["original_script_sha256"], lock["corrected_script_sha256"]) == (
                sha256(path), digest, observed
            ):
                continue
        raise ValueError(f"Changed protocol input: {file}")
    return plan


@torch.inference_mode()
def export(args):
    plan = source_plan(args.plan)
    source = Path(plan["teacher"])
    outputs = {name: Path(plan["candidates"][name]) for name in ARMS}
    if any(target.exists() for target in outputs.values()):
        raise ValueError("Use new output directories")
    cfg = json.loads((source / "config.json").read_text())
    std = json.loads((source / "tokenizer_config.json").read_text())
    tok = json.loads((source / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    if (cfg["model_type"] != "olmo3" or cfg["num_attention_heads"] != cfg["num_key_value_heads"]
            or len(vocab) != cfg["vocab_size"] or set(vocab.values()) != set(range(cfg["vocab_size"]))):
        raise ValueError("The model and vocabulary must use the original contiguous OLMo 3 layout")
    protected = {row["content"] for row in tok["added_tokens"]}
    start = time.perf_counter()
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(source, args.device)
    began = time.perf_counter()
    mass = expected_logit_mass(net, plan)
    measured = time.perf_counter() - began
    del net
    gc.collect()
    torch.cuda.empty_cache()
    state = read_weights(source)
    baseline = sum(t.numel() for t in state.values())
    records = []
    choices = {"tail": {t: -i for t, i in vocab.items()}, "weight": {t: mass[i] for t, i in vocab.items()}}
    for arm, priorities in choices.items():
        removed, merges = cut_leaves(tok["model"], protected, plan["first_rank"], plan["removed"], priorities)
        updated, config, metadata, old_ids = remapped_tokenizer(tok, cfg, std, removed, merges)
        # Parse the new graph before writing weights. The alternate JSON also supplies the slow tokenizer assets.
        Tokenizer.from_str(json.dumps(updated, ensure_ascii=False))
        reindexed = dict(state)
        gather = torch.tensor(old_ids)
        for key in VOCAB_TENSORS:
            reindexed[key] = state[key].index_select(0, gather)
        parameters = sum(t.numel() for t in reindexed.values())
        if parameters != baseline - 2 * cfg["hidden_size"] * plan["removed"]:
            raise ValueError("Wrong physical vocabulary size")
        target = outputs[arm]
        fingerprint = write_student(reindexed, config, source, target)
        dump(target / "tokenizer.json", updated)
        dump(target / "vocab.json", updated["model"]["vocab"])
        dump(target / "tokenizer_config.json", metadata)
        (target / "merges.txt").write_text("#version: 0.2\n" + "".join(" ".join(row) + "\n" for row in merges))
        hf = AutoTokenizer.from_pretrained(target, local_files_only=True)
        if (hf.eos_token_id, hf.pad_token_id, len(hf)) != (config["eos_token_id"], config["pad_token_id"], len(old_ids)):
            raise ValueError("Native tokenizer failed remapping validation")
        record = {"plan_sha256": sha256(args.plan), "model_sha256": fingerprint,
                  "tokenizer_sha256": sha256(target / "tokenizer.json"), "student_to_teacher_ids": old_ids,
                  "removed_teacher_ids": [vocab[token] for token in removed], "removed_rules": len(tok["model"]["merges"]) - len(merges),
                  "parameters": parameters, "original_parameters": baseline, "arm": arm,
                  "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
                  "mass_estimation_seconds": measured, "cumulative_construction_seconds": time.perf_counter() - start}
        dump(target / "mapping.json", record)
        records.append({key: value for key, value in record.items() if key != "student_to_teacher_ids"})
        print(arm, parameters, fingerprint, flush=True)
    dump(args.plan.parent / "construction.json", records)


def normalized_inputs(path, byte_limit):
    out = {}
    for row in read_jsonl(path):
        snippet = row["text"].encode("utf8")[:byte_limit].decode("utf8", errors="ignore")
        if not snippet or row["id"] in out:
            raise ValueError(f"Empty or repeated evaluation document: {row['id']}")
        out[row["id"]] = snippet
    return out


def compare(current, reference):
    for left, right in zip(current, reference, strict=True):
        if (left["id"], left["bytes"]) != (right["id"], right["bytes"]):
            raise ValueError("Unpaired raw UTF-8 documents")
    normalizer = sum(row["bytes"] for row in current) * math.log(2)
    bits = sum(row["nll"] for row in current) / normalizer
    ref = sum(row["nll"] for row in reference) / normalizer
    rng = np.random.default_rng(20261218)
    index = rng.integers(0, len(current), size=(10_000, len(current)))
    u, v = [np.array([row["nll"] for row in side]) for side in (current, reference)]
    low, high = interval(100 * (u[index].sum(1) / v[index].sum(1) - 1))
    return bits, 100 * (bits / ref - 1), low, high


@torch.inference_mode()
def evaluate(args):
    plan = source_plan(args.plan)
    stage = args.action
    if stage == "holdout":
        decision = json.loads((args.plan.parent / "development_decision.json").read_text())
        if not decision["admitted"] or (decision["plan_sha256"], decision["scorer_sha256"]) != (
            sha256(args.plan), sha256(__file__)
        ):
            raise ValueError("The primary tokenizer candidate did not pass development under this protocol")
    candidates = ARMS if stage == "development" else ("weight",)
    checkpoints = {"teacher": plan["teacher"], **{name: plan["candidates"][name] for name in candidates}}
    result = {name: {} for name in checkpoints}
    to_tokens = {name: {} for name in checkpoints}
    for name, folder in checkpoints.items():
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text())
        mapping = {} if name == "teacher" else json.loads((folder / "mapping.json").read_text())
        if name != "teacher" and (mapping["plan_sha256"] != sha256(args.plan)
                                  or mapping["tokenizer_sha256"] != sha256(folder / "tokenizer.json")
                                  or mapping["model_sha256"] != sha256(folder / "model.safetensors")):
            raise ValueError("The vocabulary candidate changed after construction")
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        model = load_checkpoint(folder, args.device)
        for cohort, file in plan[stage].items():
            texts = normalized_inputs(file, plan["byte_limit"])
            ids = {example: tok.encode(text, add_special_tokens=False).ids for example, text in texts.items()}
            if any(not x or len(x) + 1 > plan["context"] for x in ids.values()):
                raise ValueError("Fixed UTF-8 evaluation span outside the common context")
            if any(tok.decode(ids[example], skip_special_tokens=False) != text for example, text in texts.items()):
                raise ValueError("Tokenizer does not roundtrip the raw UTF-8 evaluation span")
            seq = [next(wiki_windows(example, [config["eos_token_id"], *tokens], plan["context"]))
                   for example, tokens in ids.items()]
            prepared = list(batches(seq, plan["tokens_per_batch"]))
            with olmo_layer_rope(model, enabled=True):
                scored = score_task(model, prepared, 4096, True)
            if len(scored) != len(texts) or sum(row["tokens"] for row in scored) != sum(map(len, ids.values())):
                raise ValueError("Incomplete scoring of the common UTF-8 evaluation spans")
            to_tokens[name][cohort] = ids
            result[name][cohort] = [{**row, "bytes": len(texts[row["id"]].encode("utf8"))} for row in scored]
            print(stage, name, cohort, len(scored), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    rows, documents = [], []
    for cohort in plan[stage]:
        for arm in candidates:
            checkpoint = Path(checkpoints[arm])
            mapping = json.loads((checkpoint / "mapping.json").read_text())
            index = mapping["student_to_teacher_ids"]
            before, after = result["teacher"][cohort], result[arm][cohort]
            changed = sum(to_tokens["teacher"][cohort][row["id"]] != [index[i] for i in to_tokens[arm][cohort][row["id"]]]
                          for row in after)
            bits, delta, low, high = compare(after, before)
            rows.append({"cohort": cohort, "name": arm, "reference": "teacher", "bits_per_byte": bits,
                         "reference_bits_per_byte": bits / (1 + delta / 100), "change_percent": delta,
                         "lower": low, "upper": high, "documents": len(after), "changed_tokenization": changed,
                         "tokens": sum(row["tokens"] for row in after), "reference_tokens": sum(row["tokens"] for row in before)})
            documents.extend({"cohort": cohort, "name": arm, **row} for row in after)
        documents.extend({"cohort": cohort, "name": "teacher", **row} for row in result["teacher"][cohort])
        if stage == "development":
            bits, delta, low, high = compare(result["weight"][cohort], result["tail"][cohort])
            examples = result["weight"][cohort]
            rows.append({"cohort": cohort, "name": "weight", "reference": "tail", "bits_per_byte": bits,
                         "reference_bits_per_byte": bits / (1 + delta / 100), "change_percent": delta,
                         "lower": low, "upper": high, "documents": len(examples), "changed_tokenization": "",
                         "tokens": sum(row["tokens"] for row in examples),
                         "reference_tokens": sum(row["tokens"] for row in result["tail"][cohort])})
    save(args.plan.parent / f"{stage}.csv", rows)
    save(args.plan.parent / f"{stage}_per_document.csv", documents)
    admitted = all(row["upper"] <= 2 and row["changed_tokenization"] > 0
                   for row in rows if row["name"] == "weight" and row["reference"] == "teacher")
    dump(args.plan.parent / f"{stage}_decision.json", {"admitted": admitted, "plan_sha256": sha256(args.plan),
                                                       "scorer_sha256": sha256(__file__)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "development", "holdout"))
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    (export if args.action == "export" else evaluate)(args)

"""Choose one teacher FFN channel exchange per layer with a worst-domain residual criterion."""

import argparse
import gc
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear, silu

from fetch_qwen15b_row_trust_opus import HEADERS, REPO, REVISION
from score_qwen15b_ffn_layer2_factorial import BALANCED, REPORT as FACTORIAL
from score_qwen15b_late_ffn_exchange import ANCHOR, REPORT as LATE, late_weights
from score_qwen15b_posterior_row_trust import ARM as BASE, REPORT as PRIOR, WORK as PRIOR_WORK, base
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import EXCHANGE, old_training
from score_qwen15b_vocab_subspace import model_for, read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = PRIOR.parent / "qwen15b_ffn_symmetric_exchange"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_ffn_symmetric_exchange")
ARM = "same_width_symmetric_ffn_exchange"
PAIRS = {"en": "en-zh", "ar": "ar-en", "ru": "en-ru", "hi": "en-hi", "ja": "en-ja", "zh": "en-zh"}
DOMAINS = (*PAIRS.keys(), "web")
OFFSETS = {"fit": 24000, "probe": 30000}
MAX_LENGTH = 128


def fetch_source():
    cache = WORK / "official_opus"
    cache.mkdir(parents=True, exist_ok=True)
    root = json.loads(urlopen(Request("https://huggingface.co/api/datasets/" + REPO, headers=HEADERS), timeout=15).read())
    if root["sha"] != REVISION:
        raise ValueError("Wrong public archive revision")

    def get_one(task):
        role, pair = task
        start = OFFSETS[role]
        url = "https://datasets-server.huggingface.co/rows?" + urlencode({"dataset": REPO, "config": pair,
                    "split": "train", "offset": start, "length": 48})
        path = cache / f"{role}-{pair}-{start}.json"
        if not path.exists():
            data = urlopen(Request(url, headers=HEADERS), timeout=20).read()
            path.write_bytes(data)
        values = read(path)["rows"]
        if [r["row_idx"] for r in values] != list(range(start, start + 48)):
            raise ValueError(f"Unexpected OPUS100 raw training file {path}")
        return role, pair, {"path": str(path), "sha256": sha256(path), "url": url}, [r["row"]["translation"] for r in values]

    with ThreadPoolExecutor(max_workers=10) as pool:
        all_rows = list(pool.map(get_one, [(role, pair) for role in OFFSETS for pair in sorted(set(PAIRS.values()))]))
    return {(role, pair): rows for role, pair, _, rows in all_rows}, {f"{role}/{pair}": info for role, pair, info, _ in all_rows}


def masks():
    stored = read(ANCHOR / "construction.json")["masks"]
    lineage = read(FACTORIAL / "plan.json")
    if lineage["models"]["other_layers"] != {"stock": "anchored", "layer2": "balanced"}:
        raise ValueError("Wrong prior physical layer 2 lineage")
    stored[1] = read(BALANCED / "construction.json")["masks"]["balanced_response"][1]
    recovered = read(LATE / "fit_audit.json")["recovered_per_physical_layer"]
    return [sorted(set(old).difference(recovered.get(str(i + 1), []))) for i, old in enumerate(stored)]


def inputs():
    prior, old = read(PRIOR / "construction.json"), read(PRIOR / "plan.json")
    teacher = Path(old["teacher"])
    tok = Tokenizer.from_file(str(Path(prior["path"]) / "tokenizer.json"))
    sources, references = fetch_source()
    words = {r["normalized_sha256"] for group in old["documents"].values() for r in group}
    obs, docs = {}, {}
    for role in ("fit", "probe"):
        for language, pair in PAIRS.items():
            group, rows, hashes = [], [], []
            for text in sources[role, pair]:
                key = digest(base.normalize(text[language]).encode()).hexdigest()
                if key in words or len(base.normalize(text[language])) < 8:
                    continue
                words.add(key)
                group.append(text[language].strip())
                hashes.append(key)
                if len(group) < 4:
                    continue
                ids = tok.encode("\n".join(group), add_special_tokens=False).ids[:MAX_LENGTH]
                if len(ids) >= 32:
                    rows.append(ids)
                    docs.setdefault(f"{role}_{language}", []).append({"sha256": token_hash(ids), "positions": len(ids),
                                                                    "source_normalized_sha256": hashes})
                group, hashes = [], []
                if len(rows) == (4 if role == "fit" else 2):
                    break
            if len(rows) != (4 if role == "fit" else 2):
                raise ValueError(f"Insufficient independent training-only rows for {role} {language}")
            obs[role, language] = rows
    web = old_training(read(EXCHANGE / "plan.json"), tok)["web"]
    for role, rows in (("fit", web[:2]), ("probe", web[2:4])):
        obs[role, "web"] = [row[:MAX_LENGTH] for row in rows]
        docs[f"{role}_web"] = [{"sha256": token_hash(row), "positions": len(row)} for row in obs[role, "web"]]
    source_hashes = {str(p): sha256(p) for p in (Path(__file__), PRIOR / "construction.json", PRIOR / "plan.json",
                     PRIOR / "strict_confirmation/protocol.json", PRIOR / "strict_confirmation/decision.json",
                     REPORT / "original_backbone_audit.json", ANCHOR / "construction.json", BALANCED / "construction.json",
                     FACTORIAL / "plan.json", LATE / "fit_audit.json",
                     EXCHANGE / "plan.json")}
    plan = {"anchor": prior, "teacher": str(teacher), "teacher_files": old["teacher_files"], "old_missing": masks(),
            "train_source_revision": REVISION, "references": references, "references_sha256": source_hashes, "documents": docs,
            "training_only_disjoint": True, "output_vocabulary_sha256": prior["files"]["vocabulary.safetensors"],
            "rule": "On actual BF16 anchor MLP inputs, trace the true teacher SwiGLU states. Use cross terms between "
                    "the omitted output r and candidate teacher-channel outputs. For one incoming omitted and one outgoing "
                    "retained channel, calculate exactly the projected local energy change in float32 for all pairs. "
                    "Normalize within each language or Web by the current missing-output energy. Minimize maximal domain "
                    "relative deterioration with ascending physical-row tie breaking. Swap only when all domains improve; "
                    "at most one pair each layer, preserve original per-layer widths and all vocabulary bytes.",
            "probe_admission": {"required_swaps": 1, "every_domain_average_relative_deterioration_max_pct": 0,
                                "macro_average_relative_deterioration_max_pct": -.5},
            "pending_formal": "Full independent natural C4 and six languages and frozen historical deficits when proxy admits"}
    return plan, obs


def trace(model, contexts, device):
    traces = {}
    for name, docs in contexts.items():
        hidden = [[] for _ in model.model.layers]
        def track(index):
            def hook(_module, args):
                hidden[index].append(args[0][0, :-1].detach().contiguous())
            return hook
        with ExitStack() as stack:
            for index, layer in enumerate(model.model.layers):
                stack.enter_context(layer.mlp.register_forward_pre_hook(track(index)))
            for row in docs:
                model.model(input_ids=torch.tensor(row, device=device)[None], use_cache=False)
        traces[name] = [torch.cat(group) for group in hidden]
    return traces


def pair_proxy(hidden, gate, up, down, missing, kept):
    activation = (silu(linear(hidden, gate)) * linear(hidden, up)).float()
    omitted = activation[:, missing]
    retained = activation[:, kept]
    dm, dk = down[:, missing], down[:, kept]
    old_gram = (omitted.T @ omitted) * (dm.T @ dm) / len(hidden)
    cross = (omitted.T @ retained) * (dm.T @ dk) / len(hidden)
    base_miss = old_gram.sum()
    old_part = old_gram.diagonal() - 2 * old_gram.sum(0)
    new_part = retained.square().mean(0) * dk.square().sum(0) + 2 * cross.sum(0)
    delta = old_part[:, None] + new_part[None] - 2 * cross
    return delta / base_miss.clamp_min(1e-20)


@torch.inference_mode()
def run(args, plan, contexts):
    anchor, teacher = Path(plan["anchor"]["path"]), Path(plan["teacher"])
    check_files(anchor, plan["anchor"]["files"])
    check_files(teacher, plan["teacher_files"])
    with safe_open(anchor / "model.safetensors", framework="pt") as physical, safe_open(teacher / "model.safetensors", framework="pt") as dense:
        for i, omitted in enumerate(plan["old_missing"]):
            removed = set(omitted)
            for axis, key in zip((0, 0, 1), late_weights(i), strict=True):
                teacher_value = dense.get_tensor(key)
                index = torch.tensor([j for j in range(teacher_value.shape[axis]) if j not in removed])
                if not physical.get_tensor(key).view(torch.int16).equal(teacher_value.index_select(axis, index).view(torch.int16)):
                    raise ValueError(f"Historical support does not match the actual teacher-indexed tensor {key}")
    install_link(WORK / BASE, anchor)
    model = model_for(args, BASE)
    traces = trace(model, contexts, args.device)
    del model
    gc.collect()
    active, measurements = [], {}
    with safe_open(teacher / "model.safetensors", framework="pt") as file:
        for i, original in enumerate(plan["old_missing"]):
            if not original:
                continue
            gate, up, down = [file.get_tensor(key).to(args.device) for key in late_weights(i)]
            down = down.float()
            all_channels = torch.arange(gate.size(0), device=args.device)
            missing = torch.tensor(original, device=args.device)
            mask = torch.ones_like(all_channels, dtype=torch.bool)
            mask[missing] = False
            kept = all_channels[mask]
            fit = torch.stack([pair_proxy(traces["fit", name][i], gate, up, down, missing, kept) for name in DOMAINS])
            value = fit.amax(0)
            index = int(value.argmin())
            incoming, outgoing = divmod(index, len(kept))
            if float(value[incoming, outgoing]) >= 0:
                print("FFN symmetric no proposed improvement", i + 1, flush=True)
                continue
            audit = {name: 100 * float(pair_proxy(traces["probe", name][i], gate, up, down, missing, kept)[incoming, outgoing])
                     for name in DOMAINS}
            active.append({"layer_index": i, "add": int(missing[incoming]), "remove": int(kept[outgoing]),
                           "fit_relative_pct": {k: float(p[incoming, outgoing]) * 100 for k, p in zip(DOMAINS, fit, strict=True)},
                           "probe_relative_pct": audit})
            print("FFN symmetric proposed", i + 1, active[-1], flush=True)
    means = {name: sum(row["probe_relative_pct"][name] for row in active) / max(1, len(active)) for name in DOMAINS}
    macro = sum(means.values()) / len(means)
    advance = bool(active) and macro <= -.5 and max(means.values()) <= 0
    receipt = {"layers": active, "probe_average_by_domain_pct": means, "probe_macro_pct": macro, "advance": advance,
               "plan_sha256": sha256(REPORT / "plan.json")}
    save(REPORT / "training_probe.json", receipt)
    print("FFN held-out training domain decision", receipt, flush=True)
    if not advance:
        return
    del traces
    gc.collect()
    body = load_file(anchor / "model.safetensors")
    changed = []
    with safe_open(teacher / "model.safetensors", framework="pt") as dense:
        for info in active:
            i = info["layer_index"]
            missing = set(plan["old_missing"][i])
            new_missing = (missing - {info["add"]}) | {info["remove"]}
            for j, name in enumerate(late_weights(i)):
                axis = 1 if j == 2 else 0
                original = dense.get_tensor(name)
                width = original.shape[axis]
                old_kept = torch.tensor([k for k in range(width) if k not in missing])
                new_kept = torch.tensor([k for k in range(width) if k not in new_missing])
                if not body[name].view(torch.int16).equal(original.index_select(axis, old_kept).view(torch.int16)):
                    raise ValueError(f"Did not recover exact physical old row order for {name}")
                body[name] = original.index_select(axis, new_kept).contiguous()
                changed.append(name)
    path = WORK / ARM
    path.mkdir(exist_ok=True)
    for file in (*base.ASSETS, "config.json"):
        shutil.copyfile(anchor / file, path / file)
    install_link(path / "vocabulary.safetensors", anchor / "vocabulary.safetensors")
    save_file(body, path / "model.safetensors", metadata={"format": "pt"})
    save(path / "mapping.json", {**read(anchor / "mapping.json"), "teacher_matched_ffn_channel_swaps": active,
                                 "model_sha256": sha256(path / "model.safetensors")})
    native = model_for(args, ARM)
    widths = [layer.mlp.gate_proj.out_features for layer in native.model.layers]
    count = sum(parameter.numel() for parameter in native.parameters())
    prompt = torch.tensor(contexts["fit", "en"][0], device=args.device)[None]
    logits = native(input_ids=prompt, use_cache=True, logits_to_keep=1).logits
    if (widths != read(anchor / "config.json")["intermediate_sizes"] or count != plan["anchor"]["parameters"]
            or logits.shape != (1, 1, base.SIZE) or not logits.isfinite().all() or native.dtype != torch.bfloat16):
        raise ValueError("Physical candidate did not preserve widths, budgets, vocabulary, or BF16")
    save(REPORT / "construction.json", {"path": str(path), "parameters": count, "bf16_widths": widths, "changed_body": changed,
         "plan_sha256": receipt["plan_sha256"], "training_probe_sha256": sha256(REPORT / "training_probe.json"),
         "files": {f: sha256(path / f) for f in (*base.FILES, "vocabulary.safetensors")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    opts = SimpleNamespace(**vars(parser.parse_args()), work=WORK, device="cuda:7")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    recipe, contexts = inputs()
    frozen = REPORT / "plan.json"
    if frozen.exists() and read(frozen) != recipe:
        raise ValueError("Changed same-width FFN preregistration")
    if not frozen.exists():
        save(frozen, recipe)
    if opts.action == "run":
        torch.set_float32_matmul_precision("highest")
        run(opts, recipe, contexts)

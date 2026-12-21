"""Relocate the same number of Code 3.1 FFN mask changes across depth."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from safetensors import safe_open

from drydistill.generation import FORMAL, early_stop, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.query_compact import read_weights
from scripts import eval_olmo31_topology_formal as previous
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = transfer.REPORT / "depth"
LOCK = REPORT / "protocol.json"
ART = transfer.ART / "depth"
RUN = transfer.WORK / "depth"
ANCHOR, RESCORE = "code31_transfer", "code31_rescore"
ROLE_NAMES = ("early_changes", "matched_late_changes", "all_late_changes")
HASH_SALT = "olmo-code31-ffn-depth-position-control-v1"


def take(values, k, layer, direction):
    """Select fixed channel subsets without consulting model scores or data."""
    return set(sorted(values, key=lambda i: hashlib.sha256(
        f"{HASH_SALT}/{layer}/{direction}/{i}".encode()).digest())[:k])


def masks_at_depth(anchor, rescored):
    layers = len(anchor)
    midpoint = layers // 2
    change = [len(set(a) - set(b)) for a, b in zip(anchor, rescored, strict=True)]
    masks = {name: [] for name in ROLE_NAMES}
    for i, (before, after) in enumerate(zip(anchor, rescored, strict=True)):
        before, after = set(before), set(after)
        if len(before) != len(after) or len(before) != 128:
            raise ValueError("Expected both frozen masks to remove 128 channels per layer")
        early = i < midpoint
        masks["early_changes"].append(sorted(after if early else before))
        masks["all_late_changes"].append(sorted(before if early else after))
        mirror = change[layers - 1 - i]
        if not early and mirror > change[i]:
            raise ValueError(f"Layer {i} cannot match the number of mirrored exchanges")
        if early:
            masks["matched_late_changes"].append(sorted(before))
        else:
            restored = take(before - after, mirror, i, "restore")
            removed = take(after - before, mirror, i, "remove")
            masks["matched_late_changes"].append(sorted((before - restored) | removed))
    return masks


def freeze():
    registered = read_json(previous.LOCK)
    original_scores = read_json(previous.REPORT / "scores.json")
    verify(previous.LOCK, original_scores["protocol_sha256"])
    parents = {name: read_json(transfer.receipt(name)) for name in (ANCHOR, RESCORE)}
    for name in parents:
        verify(transfer.receipt(name), registered["candidates"][name]["receipt_sha256"])
    if parents[ANCHOR]["config_sha256"] != parents[RESCORE]["config_sha256"]:
        raise ValueError("The source pruning masks must share the full physical configuration")
    anchor, rescored = (parents[role]["ffn_indices"] for role in (ANCHOR, RESCORE))
    candidates = masks_at_depth(anchor, rescored)
    changes = {role: [len(set(old) - set(new)) for old, new in zip(anchor, masks, strict=True)]
               for role, masks in candidates.items()}
    if sum(changes["early_changes"]) != sum(changes["matched_late_changes"]):
        raise ValueError("Matched placements have different numbers of exchanges")
    controls = {}
    for name in (ANCHOR, RESCORE):
        path = previous.RUN / f"{name}.json"
        verify(path, original_scores["students"][name]["rows_sha256"])
        controls[name] = {"path": str(path), "sha256": sha(path)}
    files = (Path(__file__), Path(previous.__file__), Path(transfer.__file__), previous.LOCK,
             previous.REPORT / "scores.json", transfer.RECEIPTS["code31"], transfer.receipt(ANCHOR),
             transfer.receipt(RESCORE), Path("scripts/compression_nll.py"), Path("src/drydistill/olmo_rope.py"))
    protocol = {"sources": {str(p): sha(p) for p in files}, "prior_results": controls,
                "dense_control": registered["controls"]["code31"],
                "settings": registered["settings"], "expected_ids": registered["expected_ids"],
                "prompt_sha256": registered["prompt_sha256"], "bootstrap": registered["bootstrap"],
                "parameters": registered["parameters"], "anchor_masks": anchor, "candidate_masks": candidates,
                "changes_by_layer": changes, "hash_salt": HASH_SALT,
                "primary": "Early versus mirrored late equal-count exchanges for completed GSM8K. "
                           "Report original numeric and HumanEval execution and the full-half factorial too.",
                "scope": "Follow-up prompted by prior formal aggregate differences. No per-item output or weights "
                         "used to choose the mirrored subset. No incoming text, model forward or backward for export."}
    return transfer.budget.energy.previous.seal(LOCK, protocol)


def verify_registered_files(locked):
    for path, digest in locked["sources"].items():
        verify(Path(path), digest)
    cfg = locked["settings"]
    verify(Path(cfg["config"]["tokenizer"]), cfg["tokenizer_hash"])
    manifest = Path("data/diagnostics/manifest.json")
    verify(manifest, cfg["input_hash"])
    for task in FORMAL:
        file = f"{task}.jsonl"
        verify(manifest.parent / file, read_json(manifest)[file])
    for filename, digest in cfg["scorer_hashes"].items():
        verify(Path("src/drydistill") / filename, digest)


@torch.inference_mode()
def export():
    protocol = freeze()
    verify_registered_files(protocol)
    transfer.verify_source("code31", transfer.freeze())
    prior = read_json(transfer.receipt(ANCHOR))
    parent = transfer.ART / ANCHOR
    compact = parent / "model.safetensors"
    verify(compact, prior["weight_sha256"])
    for name in ("config", "tokenizer"):
        verify(parent / f"{name}.json", prior[f"{name}_sha256"])
    config = read_json(parent / "config.json")
    anchor = read_weights(parent)
    dense = read_weights(transfer.SOURCE["code31"])
    width = read_json(transfer.SOURCE["code31"] / "config.json")["intermediate_size"]
    for role, masks in protocol["candidate_masks"].items():
        receipt = REPORT / f"{role}.json"
        target = ART / role
        if receipt.exists():
            old = read_json(receipt)
            verify(LOCK, old["protocol_sha256"])
            verify(target / "model.safetensors", old["weight_sha256"])
            continue
        selected = anchor.copy()
        changed = []
        for i, keep_cut in enumerate(masks):
            if set(keep_cut) == set(protocol["anchor_masks"][i]):
                continue
            keep = torch.ones(width, dtype=torch.bool)
            keep[keep_cut] = False
            for proj in ("gate", "up", "down"):
                name = f"model.layers.{i}.mlp.{proj}_proj.weight"
                value = dense[name]
                selected[name] = (value[:, keep] if proj == "down" else value[keep]).contiguous()
                changed.append(name)
        expected = protocol["parameters"]
        if len(selected) != 355 or sum(t.numel() for t in selected.values()) != expected:
            raise ValueError("The exported entity changed its parameter budget")
        digest = write_student(selected, config, parent, target)
        copyfile(parent / "chat_template.jinja", target / "chat_template.jinja")
        with safe_open(target / "model.safetensors", framework="pt", device="cpu") as reopened:
            for key, expected_tensor in selected.items():
                stored = reopened.get_tensor(key)
                if not torch.equal(stored.view(torch.int16), expected_tensor.view(torch.int16)):
                    raise ValueError(f"Saved tensor differs from the frozen mapping: {key}")
        if read_json(target / "config.json") != config:
            raise ValueError("The registered configuration did not round trip")
        verify(target / "tokenizer.json", prior["tokenizer_sha256"])
        info = {"protocol_sha256": sha(LOCK), "weight_sha256": digest, "parameters": expected,
                "config_sha256": sha(target / "config.json"), "tokenizer_sha256": prior["tokenizer_sha256"],
                "path": str(target), "changed_ffn_tensors": changed, "bytewise_verified_tensors": 355,
                "bytewise_shared_tensors": len(selected) - len(changed), "model_forwards": 0,
                "new_calibration_tokens": 0, "model_backwards": 0}
        write_json(target / "depth_mapping.json", info)
        write_json(receipt, info)
        print("exported", role, digest, len(changed), flush=True)
        del selected


@torch.inference_mode()
def run(role, device):
    protocol = freeze()
    verify_registered_files(protocol)
    result = RUN / f"{role}.json"
    receipt = REPORT / f"{role}.json"
    if result.exists():
        existing = read_json(result)
        verify(LOCK, existing["protocol_sha256"])
        verify(receipt, existing["checkpoint_sha256"])
        return
    info = read_json(receipt)
    verify(LOCK, info["protocol_sha256"])
    target = ART / role
    for filename, key in (("model.safetensors", "weight"), ("config.json", "config"), ("tokenizer.json", "tokenizer")):
        verify(target / filename, info[f"{key}_sha256"])
    tok, identifier, cases = previous.prompt_batches(protocol["settings"], protocol["expected_ids"])
    if identifier != protocol["prompt_sha256"]:
        raise ValueError("The original ordering or token budgets changed")
    settings = protocol["settings"]["config"]
    torch.cuda.set_device(device)
    torch.manual_seed(settings["seed"])
    model = load_checkpoint(target, device)
    if sum(p.numel() for p in model.parameters()) != protocol["parameters"]:
        raise ValueError("The deployed model does not match the registered size")
    witness = transfer.budget.energy.engine.WitnessTokenizer(tok)
    items = [(row, ids, limit) for row, ids, limit, _ in cases]
    start = monotonic()
    with decoder_layer_rope(), ThreadPoolExecutor(max_workers=4) as judges:
        dec = Decoder(model, batch=protocol["settings"]["batch"], context=settings["cache_length"])
        preflight = dec.verify(items[0][1][:40])
        print(role, "ready", len(items), preflight, flush=True)
        pending = []
        for n, (row, text, count, finish) in enumerate(
            dec.generate(items, settings["stops"], witness, early_stop), 1
        ):
            ids = list(witness.ids)
            if len(ids) != count or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Decoded text does not match emitted tokens")
            pending.append(({"id": row["id"], "task": row["task"], "text": text, "generated": ids,
                             "total_new": count, "finish": finish}, judges.submit(score, row, text)))
            if n % 100 == 0:
                print(role, n, round(monotonic() - start, 1), flush=True)
        rows = [row | result.result() for row, result in pending]
    RUN.mkdir(parents=True, exist_ok=True)
    write_json(result, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt), "verification": preflight,
                        "seconds": monotonic() - start, "rows": rows})
    print(role, "complete", len(rows), sha(result), flush=True)


def report():
    locked = freeze()
    for path, digest in locked["dense_control"].items():
        verify(Path(path), digest)
    dense = next(Path(path) for path in locked["dense_control"] if path.endswith("formal.jsonl"))
    data = {"dense_code31": [json.loads(line) for line in dense.read_text().splitlines()]}
    for role, source in locked["prior_results"].items():
        verify(Path(source["path"]), source["sha256"])
        data[role] = read_json(source["path"])["rows"]
    evidence = {}
    for role in ROLE_NAMES:
        target = RUN / f"{role}.json"
        candidate = read_json(target)
        verify(LOCK, candidate["protocol_sha256"])
        verify(REPORT / f"{role}.json", candidate["checkpoint_sha256"])
        data[role] = candidate["rows"]
        evidence[role] = {"rows_sha256": sha(target), "verification": candidate["verification"]}
    ids = locked["expected_ids"]
    expected = {(task, i) for task in FORMAL for i in ids[task]}
    by_id = {}
    for name, rows in data.items():
        by_id[name] = {(x["task"], x["id"]): x for x in rows}
        if len(rows) != len(expected) or set(by_id[name]) != expected:
            raise ValueError(f"Different questions for {name}")
    names = tuple(by_id)
    comparisons, counts = {}, {}
    for complete in (False, True):
        results = {task: np.array([[r[task, i]["correct"]
                                   and (not complete or task != "gsm8k" or r[task, i]["finish"] != "length")
                                   for i in ids[task]] for r in by_id.values()], dtype=float) for task in FORMAL}
        key = "completed_math" if complete else "original_number"
        counts[key] = {t: dict(zip(names, map(int, x.sum(1)), strict=True)) for t, x in results.items()}
        means, draws = bootstrap(results, *locked["bootstrap"])
        contrasts = [(a, b) for a in ROLE_NAMES for b in (ANCHOR, RESCORE, "dense_code31") if a != b]
        contrasts += [("early_changes", "matched_late_changes"), ("all_late_changes", "matched_late_changes")]
        comparisons[key] = {}
        for a, b in contrasts:
            i, j = names.index(a), names.index(b)
            comparisons[key][f"{a}__{b}"] = {k: paired(v[i] - v[j], draws[k][i] - draws[k][j])
                                               for k, v in means.items()}
        i, j, k, q = [names.index(n) for n in (RESCORE, ANCHOR, "early_changes", "all_late_changes")]
        comparisons[key]["early_late_interaction"] = {
            t: paired(v[i] + v[j] - v[k] - v[q], draws[t][i] + draws[t][j] - draws[t][k] - draws[t][q])
            for t, v in means.items()
        }
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "counts": counts,
                                       "contrasts": comparisons, "candidates": evidence})
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "report", *ROLE_NAMES))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        locked = freeze()
        print(sha(LOCK), {k: sum(v) for k, v in locked["changes_by_layer"].items()})
    elif args.action == "export":
        export()
    elif args.action == "report":
        report()
    else:
        run(args.action, args.device)

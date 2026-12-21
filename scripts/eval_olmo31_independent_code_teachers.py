"""Run the original Code3.1 and Math3.1 checkpoints on the frozen independent code bank."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_independent_compact_code as source
from scripts import eval_olmo31_paired_body_blind as archived
from scripts.ifeval_run import sha, verify, write_json

REPORT = source.REPORT / "teacher_diagnostics"
WORK = source.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLES = ("code31", "math31")
OLD = ("math_forward", "role_readout_fit_compact", "role_readout_fit")
PARAMETERS = 7_298_011_136
REPEATS = 8


def frozen_models(base):
    files, models, lineage = {}, {}, {}
    cfg = base["models"]["math_forward"]["metadata"]["config.json"]
    for role in ROLES:
        receipt = archived.REPORT / role / "model.json"
        record = source.READ(receipt)
        verify(archived.LOCK, record["protocol_sha256"])
        spec = record["model"] | {"parameters": record["parameters"]}
        root = Path(spec["path"])
        origin = root / "source.json"
        provenance = source.READ(origin)
        expected_repo = ("allenai/Olmo-3.1-7B-RL-Zero-Code" if role == "code31"
                         else "allenai/Olmo-3.1-7B-RL-Zero-Math")
        if provenance["repo"] != expected_repo or len(provenance["revision"]) != 40:
            raise ValueError(f"Raw teacher provenance does not match its immutable original: {role}")
        if spec["parameters"] != PARAMETERS or spec["metadata"]["config.json"] != cfg:
            raise ValueError("The raw teacher does not have the original dense architecture")
        for name, digest in spec["metadata"].items():
            verify(root / name, digest)
        side = ("config.json", "tokenizer.json", "model.safetensors.index.json", "generation_config.json")
        members = {str(root / n): sha(root / n) for n in side}
        shard_inventory = {p.name for p in root.glob("*.safetensors")}
        if shard_inventory != set(spec["shards"]):
            raise ValueError("The physical dense inventory differs from the frozen model receipt")
        files[role] = [receipt, origin, *members]
        models[role] = spec | {"sidecars": members}
        lineage[role] = {"upstream_repo": provenance["repo"], "revision": provenance["revision"]}

    transplant = source.physical.REPORT.parents[1]
    f = transplant / "construction.json"
    portable = transplant / "portable_forward.json"
    old_lock = transplant / "protocol.json"
    trace, native, exports = (source.READ(q) for q in (f, old_lock, portable))
    verify(old_lock, trace["protocol_sha256"])
    verify(f, exports["source_construction_sha256"])
    old = base["models"]["math_forward"]
    if (str(Path(exports["path"]).resolve()) != old["path"] or
        any(exports["shards_and_sidecars"][name] != digest for name, digest in old["shards"].items()) or
        native["sources"]["math31"]["shards"] != models["math31"]["shards"] or
        native["row_key"] != "lm_head.weight" or native["row_id"] != 74694):
        raise ValueError("The archived one-row Math-forward lineage is not the comparison baseline")
    lineage["math_forward_vs_math31"] = {"tensor": native["row_key"], "row_id": native["row_id"],
        "other_shards": trace["unchanged_math_shards"], "modified_shard": trace["changed_shard"],
        "changed_shard_row_offset": trace["row_offset_in_changed_shard"],
        "outside_row_bytes_checked": trace["bytes_verified_outside_math_row_in_changed_shard"],
        "edited_coordinates": trace["row_energy"]["math_forward"]["changed_coordinates"]}
    return models, lineage, [archived.LOCK, f, portable, old_lock, *(p for seq in files.values() for p in seq)]


def compatibility(base, models):
    old = Path(base["models"]["math_forward"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(old))
    book = source.READ(source.ROWS)
    prompts = [x for rows in book.values() for x in rows]
    result = {}
    for role, spec in models.items():
        f = Path(spec["path"]) / "tokenizer.json"
        own = Tokenizer.from_file(str(f))
        result[role] = {"json_byte_equal": sha(old) == sha(f),
            "vocabulary_size": own.get_vocab_size(),
            "prompt_token_id_matches": sum(own.encode(x["prompt"], add_special_tokens=False).ids ==
                                           x["input_ids"] for x in prompts),
            "changed_string_coordinates": {str(i): {"benchmark": tok.id_to_token(i), "teacher": own.id_to_token(i)}
                     for i in range(own.get_vocab_size()) if tok.id_to_token(i) != own.id_to_token(i)},
            "stops": {str(t): own.decode([t], skip_special_tokens=False) for t in base["stops"]}}
        if (result[role]["vocabulary_size"] != tok.get_vocab_size() or
            result[role]["prompt_token_id_matches"] != len(prompts) or any(
            own.decode([t], skip_special_tokens=False) != tok.decode([t], skip_special_tokens=False)
            for t in base["stops"])):
            raise ValueError(f"Teacher does not match the frozen prompt and EOS coordinate interface: {role}")
    return result


def freeze():
    base = source.freeze()
    if LOCK.exists():
        p = source.READ(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        return p
    models, lineage, files = frozen_models(base)
    compatible = compatibility(base, models)
    names = (source.LOCK, source.ROWS, Path(__file__).resolve(), *files)
    evidence = {"pins": {str(q): sha(q) for q in names}, "roles": list(ROLES), "old_roles": list(OLD),
                "models": models, "lineage": lineage, "tokenizer": compatible, "shape": base["shape"],
                "batch": base["batch"], "stops": base["stops"], "groups": base["groups"],
                "repeat_execution": REPEATS,
                "scope": "Diagnostic full BF16 natural greedy generation on the original 36-task code bank "
                         "with unchanged prompt IDs and EOS vocabulary. Decode each output with the teacher's "
                         "official tokenizer, preserving any differing reserved markers in the strict fence "
                         "evaluation. No evaluation input enters training or model selection.",
                "analysis": "Compare original execution, EOS, single block and their strict conjunction. "
                            "For empirical robust execution, isolate and check 8 repeated executions of each "
                            "exact scorer input with any archived pass, deduplicated by task and bytes. "
                            "Require all repeated passes and no original wrong verdict among coincident "
                            "identical scorer inputs. Use paired task draws from the original code panel."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    write_json(LOCK, evidence)
    return evidence


def paths(role, view, start):
    key = f"{view}_{start:02d}.json"
    return REPORT / role / key, WORK / role / key


def read_packet(plan, role, view, start, ids):
    receipt, raw = paths(role, view, start)
    q = source.READ(receipt)
    verify(LOCK, q["protocol_sha256"])
    verify(raw, q["sha256"])
    if q["model"] != plan["models"][role] or q["raw"] != str(raw):
        raise ValueError("Diagnostic receipt changed physical teacher or path")
    data = source.READ(raw)
    if {q["id"] for q in data} != set(ids) or len(data) != len(ids):
        raise ValueError("Diagnostic packet has missing or foreign IDs")
    return data


@torch.inference_mode()
def run(plan, role, gpu):
    spec = plan["models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = source.native.official.BASE.common.load_model(root, device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS or any(
        p.dtype != torch.bfloat16 for p in model.parameters()
    ):
        raise ValueError("Raw teacher failed the cold original BF16 budget")
    (REPORT / role).mkdir(exist_ok=True)
    (WORK / role).mkdir(exist_ok=True, mode=0o700)
    book = source.READ(source.ROWS)
    specials = {int(i) for i in plan["tokenizer"][role]["changed_string_coordinates"]}
    for view, rows in book.items():
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in rows):
            raise ValueError("A checked-out teacher changed the frozen input tokens")
        for start in range(0, len(rows), plan["batch"]):
            ready = rows[start:start+plan["batch"]]
            ids = [q["id"] for q in ready]
            receipt, raw = paths(role, view, start)
            if receipt.exists():
                read_packet(plan, role, view, start, ids)
                continue
            result = source.native.packet(model, tok, ready, plan, "code_closed")
            if len(result) != len(ids) or {q["id"] for q in result} != set(ids):
                raise ValueError("The raw teacher missed a registered task")
            for q in result:
                txt = tok.decode(q["tokens"], skip_special_tokens=False)
                q["single_python_block"] = source.fmt.matching_format("fenced", txt)
                q["joint"] = q["strict"] and q["single_python_block"]
                q["teacher_only_marker_counts"] = dict(Counter(i for i in q["tokens"] if i in specials))
                last = txt.rsplit("</think>", 1)
                q["post_think_single_block"] = len(last) == 2 and source.fmt.matching_format("fenced", last[1])
            source.SAVE(raw, result)
            write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw), "sha256": sha(raw), "model": spec})
            print(role, view, f"{start+len(ready)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), plan["lineage"], plan["tokenizer"], flush=True)
    else:
        lease = source.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            run(plan, args.role, args.gpu)

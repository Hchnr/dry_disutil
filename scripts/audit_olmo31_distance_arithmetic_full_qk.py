"""Evaluate unchanged near/far arithmetic packets with full original dense Q/K restored in memory."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
import torch

from drydistill.width_search import load_variable
from scripts import audit_olmo31_tail5098_fifth_qk_restore as restoration
from scripts import eval_olmo31_distance_arithmetic_holdout as fresh
from scripts import eval_olmo31_tail5098_public_humaneval as public
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = fresh.REPORT / "full_qk_diagnostic", fresh.WORK / "full_qk_diagnostic"
LOCK = REPORT / "protocol.json"
READ, WRITE = fresh.READ, fresh.qk.factorial.write_once
NATIVE = fresh.native.native
ROLES = (fresh.ACTION, fresh.BASE, fresh.LARGER)
RESTORED = "restored_original_full_qk"


def freeze():
    if LOCK.exists():
        saved = READ(LOCK)
        for path, digest in saved["pins"].items():
            verify(path, digest)
        return saved

    protocol = fresh.freeze()
    source = public.archive.study.LOCK
    teacher_receipt = READ(source)["models"]["math31"]
    dense = fresh.native.model_record(teacher_receipt)
    action = protocol["models"][fresh.ACTION]
    if dense["metadata"]["tokenizer.json"] != action["metadata"]["tokenizer.json"]:
        raise ValueError("Original Math3.1 Q/K and action checkpoint must share the physical tokenizer")
    refs = fresh.REPORT / "comparison.json"
    records = READ(refs)
    verify(fresh.LOCK, records["protocol_sha256"])
    cases = READ(fresh.ROWS)
    geometry = {k: protocol[k] for k in ("groups", "shape", "stops", "batch", "seed", "draws")}
    if geometry["batch"] != 8 or any(
        shape != {"prompt_width": 192, "cap": 2048, "context": 2304}
        for shape in geometry["shape"].values()
    ):
        raise ValueError("Changed reference B8/192/2048 decoder")
    if len(protocol["groups"]) != 2 or any(len(cases[g]) != 48 for g in protocol["groups"]):
        raise ValueError("Require both original complete 48-case conditions")
    order = {g: [r["id"] for r in cases[g]] for g in protocol["groups"]}
    if order[protocol["groups"][0]] != order[protocol["groups"][1]]:
        raise ValueError("The original near/far task ordering no longer pairs")
    files = (Path(__file__), Path(restoration.__file__), Path(NATIVE.__file__), Path(fresh.native.__file__),
             fresh.LOCK, fresh.ROWS, refs, source, Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/query_compact.py"))
    checks = {
        Path(spec["path"]) / name: digest for spec in (dense, action)
        for name, digest in (spec["shards"] | spec["metadata"]).items()
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: verify(*item), checks.items()))
    plan = {
        "pins": {str(p): sha(p) for p in files}, "comparison_packet_pins": records["packets"],
        "action": action, "dense_original_math31": dense, "geometry": geometry,
        "packet_starts": [0, 8, 16, 24, 32, 40],
        "packet_task_id_sha256": {g: fresh.sha256("\n".join(ids).encode()).hexdigest() for g, ids in order.items()},
        "restored_layers": list(range(32)), "view": fresh.VIEWS,
        "scope": "Retrospective mechanism on the released 48 equal token-length near/far task pairs. "
        "Fully restore both dense original Math3.1 Q/K matrices and q/k normalization gains in memory on the "
        "exact 5.098% action body. Freeze all 12 original complete B8 packets; ordinary greedy native "
        "free generation, including the original text scorer and EOS. This relaxed-budget intervention "
        "does not produce a deployment checkpoint or choose any fitted amendment.",
    }
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    WRITE(LOCK, plan)
    print("Frozen full original Q/K", sha(LOCK), list(plan["view"].values()), len(plan["packet_starts"]), flush=True)
    return plan


def packet_paths(group, start):
    name = f"{group}_{start:02d}.json"
    return REPORT / name, WORK / name


def read_restored(group, start, batch):
    path, private = packet_paths(group, start)
    receipt = READ(path)
    verify(LOCK, receipt["protocol_sha256"])
    if str(private) != receipt["private_output"] or private.stat().st_mode & 0o777 != 0o600:
        raise ValueError("Restoration raw provenance requires the original locked private location")
    verify(private, receipt["raw_sha256"])
    by_id = {row["id"]: row for row in READ(private)}
    ordered = [by_id[q["id"]] for q in batch]
    if len(by_id) != len(batch):
        raise ValueError("Changed original B8 lane membership")
    return ordered, receipt


def non_qk(model):
    parts = (".q_proj.", ".k_proj.", ".q_norm.", ".k_norm.")
    return {name: id(x) for name, x in model.named_parameters() if all(p not in name for p in parts)}


@torch.inference_mode()
def run(plan, group, gpu):
    geometry = plan["geometry"]
    cases = READ(fresh.ROWS)[group]
    lease = NATIVE.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
        root = Path(plan["action"]["path"])
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in cases):
            raise ValueError("Original arithmetic prompt token ID sequence changed")
        model = load_variable(root, device)
        size = sum(x.numel() for x in model.parameters())
        if size != plan["action"]["parameters"] or model.lm_head.weight.dtype != torch.bfloat16:
            raise ValueError("The exact BF16 5.098% host did not cold load")
        untouched = non_qk(model)
        full = restoration.full_pairs(plan["dense_original_math31"], device)
        with restoration.restore(model, full, plan["restored_layers"]):
            if non_qk(model) != untouched:
                raise ValueError("Q/K restoration changed parameters outside the specified matrices and gains")
            restored_size = sum(x.numel() for x in model.parameters())
            print(group, "cold loaded", size, restored_size, flush=True)
            times = []
            for start in plan["packet_starts"]:
                path, private = packet_paths(group, start)
                batch = cases[start:start + geometry["batch"]]
                if path.exists():
                    _, old = read_restored(group, start, batch)
                    times.append(old["wall_seconds"])
                    continue
                timer = monotonic()
                result = NATIVE.packet(model, tok, batch, geometry, group)
                if (len(result) != 8 or {r["id"] for r in result} != {q["id"] for q in batch}
                        or any(r["finish"] not in ("eos", "length")
                               or (r["finish"] == "length" and len(r["tokens"]) != 2048)
                               or len(r["tokens"]) > 2048 for r in result)):
                    raise ValueError("A restored native packet changed the original roster or cap")
                fresh.native.PRIVATE_WRITE(private, result)
                wall = monotonic() - timer
                times.append(wall)
                WRITE(path, {"protocol_sha256": sha(LOCK), "private_output": str(private),
                             "raw_sha256": sha(private), "wall_seconds": wall,
                             "group": group, "packet_start": start, "lanes": 8, "gpu": gpu,
                             "physical_host_parameters": size, "diagnostic_parameters": restored_size})
                print(group, start + 8, "/48 wall", round(wall, 1),
                      "remaining", round((len(plan["packet_starts"]) - len(times)) * np.mean(times)), flush=True)


def compare(plan):
    geometry = plan["geometry"]
    cases = READ(fresh.ROWS)
    values = {r: {} for r in (*ROLES, RESTORED)}
    packet_proofs, extra = {}, {}
    primary = READ(fresh.LOCK)
    with patch.multiple(fresh.native, REPORT=fresh.REPORT, WORK=fresh.WORK, LOCK=fresh.LOCK, ROWS=fresh.ROWS):
        registration = {r: fresh.native.model_for(primary, r)[1] for r in ROLES}
        for group in geometry["groups"]:
            for role in values:
                values[role][group] = []
            for start in plan["packet_starts"]:
                batch = cases[group][start:start + 8]
                expected_ids = [r["id"] for r in batch]
                out, receipt = read_restored(group, start, batch)
                proof, _ = packet_paths(group, start)
                extra[str(proof)] = sha(proof)
                values[RESTORED][group].extend(out)
                for role in ROLES:
                    path, _ = fresh.native.packet_paths(role, group, start)
                    verify(path, plan["comparison_packet_pins"][str(path)])
                    rows = fresh.native.read_result(role, group, start, registration[role], expected_ids)
                    by_id = {r["id"]: r for r in rows}
                    packet_proofs[str(path)] = sha(path)
                    values[role][group].extend(by_id[i] for i in expected_ids)

    metrics = ("strict", "correct", "raw_correct", "natural_eos")
    groups = geometry["groups"]
    counts = {}
    for role, views in values.items():
        counts[role] = {}
        for group, rows in views.items():
            totals = Counter({m: sum(r[m] for r in rows) for m in metrics[:-1]})
            totals["natural_eos"] = sum(r["finish"] == "eos" for r in rows)
            counts[role][plan["view"][group]] = dict(totals)
    draws = np.random.default_rng(geometry["seed"]).integers(48, size=(geometry["draws"], 48))
    comparisons = {}
    for role in ROLES:
        a, b = (np.array([[r["strict"] for r in values[key][g]] for g in groups], dtype=int)
                for key in (RESTORED, role))
        delta = (a - b) * 100
        avg = delta.mean(axis=0)
        interaction = delta[1] - delta[0]
        comparisons[role] = {
            "overall_strict_delta_pp": float(avg.mean()),
            "overall_strict_ci95_pp": np.quantile(avg[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "far_minus_near_interaction_pp": float(interaction.mean()),
            "far_minus_near_interaction_ci95_pp": np.quantile(interaction[draws].mean(axis=1), [.025, .975]).tolist(),
            "by_distance": {
                plan["view"][g]: {
                    "strict_delta_pp": float(delta[i].mean()),
                    "strict_delta_ci95_pp": np.quantile(delta[i][draws].mean(axis=1), [.025, .975]).tolist(),
                    "gains": int((delta[i] > 0).sum()), "losses": int((delta[i] < 0).sum()),
                    "both_strict": int((a[i] * b[i]).sum()),
                    "same_tokens_and_finish": sum(
                        (new["tokens"], new["finish"]) == (old["tokens"], old["finish"])
                        for new, old in zip(values[RESTORED][g], values[role][g], strict=True)
                    ),
                } for i, g in enumerate(groups)
            },
        }
    out = {"protocol_sha256": sha(LOCK), "counts": counts, "restored_minus": comparisons,
           "references": packet_proofs, "restored_packets": extra,
           "timing": {str(p): READ(p)["wall_seconds"] for p in extra}}
    path = REPORT / "comparison.json"
    WRITE(path, out)
    print(path, sha(path), counts, comparisons, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "run", "compare"))
    cli.add_argument("--group", choices=tuple(fresh.VIEWS))
    cli.add_argument("--gpu", type=int, default=6)
    args = cli.parse_args()
    if args.mode == "run" and not args.group:
        cli.error("run requires --group")
    plan = freeze()
    if args.mode == "run":
        run(plan, args.group, args.gpu)
    elif args.mode == "compare":
        compare(plan)


if __name__ == "__main__":
    main()

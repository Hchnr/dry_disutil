"""Cold transfer checks after applying the two frozen model rows to compact25."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import eval_olmo31_native_math_holdout as held
from scripts import olmo31_role_readout_fit_compact as physical
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts.ifeval_run import sha, verify, write_json


READ, REPORT, WORK = physical.sparse.READ, physical.REPORT, physical.WORK
LOCK = REPORT / "public_protocol.json"
PUBLIC_PARTS = ("code", "signature")
AUTHOR_REFS = ("role_readout_fit", "compact25", held.BASE, "unprotected_sparse25")


def public_protocol():
    physical_plan = physical.freeze()
    base, benchmark, archive = overlay.public.freeze()
    old_plan = overlay.freeze()
    if base["batch"] != old_plan["public_batch"]:
        raise ValueError("Frozen dense and compact native public batch sizes differ")
    fit = physical.SOURCE.parent / "public_code"
    sources = {
        "dense_fit": (fit / "protocol.json", fit / "fit", "{part}.json",
                      {"model": physical_plan["dense_static"]["shards"]}, "sha256"),
        "compact25": (overlay.LOCK, overlay.REPORT, "public_{part}.json",
                      {"model_sha256": physical_plan["old_compact"]["model_sha256"]}, "raw_sha256"),
    }
    files = [Path(__file__), physical.LOCK, physical.REGISTER, REPORT / "physical_audit.json",
             overlay.PUBLIC_LOCK, Path(overlay.__file__)]
    for protocol, directory, pattern, digest, hash_key in sources.values():
        files.append(protocol)
        for part in PUBLIC_PARTS:
            receipt = directory / pattern.format(part=part)
            overlay.checked(protocol, receipt, hash_key, digest)
            files.append(receipt)
    plan = physical_plan | {"public_batch": base["batch"], "seed": old_plan["seed"],
                            "bootstraps": old_plan["bootstraps"]}
    lock = {"pins": {str(path): sha(path) for path in files}, "parts": PUBLIC_PARTS,
            "roles": list(sources), "batch": base["batch"],
            "scope": "Cold replay on the already frozen B8 public code panels. Pair the fitted compact physical "
                     "checkpoint with dense fit of identical readout and original compact25 of identical body."}
    with (REPORT / "public_protocol.lease").open("a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        if LOCK.exists():
            saved = READ(LOCK)
            if saved != lock | {"parts": list(PUBLIC_PARTS)}:
                raise ValueError("Frozen public transfer protocol differs")
        else:
            write_json(LOCK, lock)
    return plan, benchmark, archive, sources


def public_run(part, gpu, plan):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    lease = held.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    digest = READ(REPORT / "physical_audit.json")["model_sha256"]
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REPORT / f"public_{part}.json").is_file():
            overlay.checked(LOCK, REPORT / f"public_{part}.json", "raw_sha256", {"model_sha256": digest})
            return
        # The trusted load stage checks the materialization lock. Keep it in scope until
        # write_raw, which should emit a receipt for this public comparison's protocol.
        original_write = overlay.write_raw

        def publish(*args):
            with patch.object(overlay, "LOCK", LOCK):
                original_write(*args)

        with patch.multiple(overlay, REPORT=REPORT, WORK=WORK, DEST=physical.DEST, LOCK=physical.LOCK,
                            write_raw=publish):
            overlay.official(plan, device, part)


def public_compare(plan, benchmark, archive, sources):
    digest = READ(REPORT / "physical_audit.json")["model_sha256"]
    report, files = {k: {} for k in sources}, {}
    for part in PUBLIC_PARTS:
        new_file = REPORT / f"public_{part}.json"
        candidate = overlay.checked(LOCK, new_file, "raw_sha256", {"model_sha256": digest})
        files[str(new_file)] = sha(new_file)
        for role, (protocol, directory, pattern, model, hash_key) in sources.items():
            path = directory / pattern.format(part=part)
            ref = overlay.checked(protocol, path, hash_key, model)
            files[str(path)] = sha(path)
            for i, (group, (_, _, _, _, metric)) in enumerate(overlay.public.cases(benchmark, archive, part).items()):
                report[role][group], _, _ = overlay.pair(plan, candidate[group], ref[group], metric, plan["seed"] + i)
    write_json(REPORT / "public_transfer_comparison.json", {"protocol_sha256": sha(LOCK), "model_sha256": digest,
                                                           "receipt_sha256": files, "comparisons": report})
    print(report, flush=True)


def author_pair(candidate, references, destination):
    plan = held.freeze()
    cases = held.read(held.ROWS)
    ids = [r["id"] for r in cases[held.GROUPS[0]]]
    if any({r["id"] for r in cases[group]} != set(ids) for group in held.GROUPS):
        raise ValueError("Frozen author wordings must share underlying IDs")
    receipts, rows, scores = {}, {}, {}
    for role in (candidate, *references):
        _, digest = held.model_for(plan, role)
        rows[role] = {}
        for group in held.GROUPS:
            by_id = {}
            for start in range(0, len(ids), plan["batch"]):
                expected = [q["id"] for q in cases[group][start:start + plan["batch"]]]
                packet, _ = held.packet_paths(role, group, start)
                data = held.read_result(role, group, start, digest, expected)
                by_id.update((row["id"], row) for row in data)
                receipts[str(packet)] = sha(packet)
            rows[role][group] = by_id
        scores[role] = np.array([[rows[role][group][key]["strict"] for key in ids] for group in held.GROUPS],
                                dtype=np.int8)
    draw = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    results = {}
    for ref in references:
        target, original = scores[candidate], scores[ref]
        delta = 100 * (target - original).mean(0)
        interval = np.quantile(delta[draw].mean(1), [.025, .975]).tolist()
        results[ref] = {"paired_pp": float(delta.mean()), "ci95_pp": interval,
                        "passes_original_floor": interval[0] >= plan["noninferiority_lower_pp"],
                        "both_strict_candidate": int(target.all(0).sum()),
                        "both_strict_reference": int(original.all(0).sum()), "groups": {}}
        for i, group in enumerate(held.GROUPS):
            a, b = rows[candidate][group], rows[ref][group]
            results[ref]["groups"][group] = {
                "cases": len(ids), "candidate_strict": int(target[i].sum()),
                "reference_strict": int(original[i].sum()),
                "gains": [key for j, key in enumerate(ids) if target[i, j] > original[i, j]],
                "losses": [key for j, key in enumerate(ids) if target[i, j] < original[i, j]],
                "candidate_correct": sum(a[key]["correct"] for key in ids),
                "reference_correct": sum(b[key]["correct"] for key in ids),
                "same_tokens_and_stop": sum((a[key]["tokens"], a[key]["finish"]) ==
                                            (b[key]["tokens"], b[key]["finish"]) for key in ids)}
    write_json(destination, {"protocol_sha256": sha(held.LOCK), "candidate": candidate, "unique_questions": len(ids),
                             "receipts": receipts, "comparisons": results})
    print(results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PUBLIC_PARTS, "public_compare", "author", "matched_author"))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    if args.stage == "author":
        author_pair(physical.ROLE, AUTHOR_REFS, REPORT / "author_transfer_comparison.json")
    elif args.stage == "matched_author":
        author_pair("minimum_shared", ("collinear_shared", "unprotected_sparse25", held.BASE),
                    held.REPORT / "comparison_minimum_shared_direct.json")
    else:
        plan, benchmark, archive, sources = public_protocol()
        if args.stage == "public_compare":
            public_compare(plan, benchmark, archive, sources)
        else:
            public_run(args.stage, args.device, plan)

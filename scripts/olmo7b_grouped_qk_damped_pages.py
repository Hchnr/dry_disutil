"""Calibrate bounded doses of fixed Q/K directions on sealed older FIT pages."""

import argparse
import gzip
import hashlib
import json
import fcntl
import gc
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from olmo32b_rank128_c4_tail import canonical
import olmo7b_grouped_qk_native_pages as prior


refit, old = prior.refit, prior.old
REPORT = prior.REPORT.with_name("grouped_qk_damped_pages")
WORK = prior.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_grouped_qk_damped_pages"
DOSES = (.20, .40, .60, .80, 1.)
FIT_RANDOM = 621310
CHECK_LENGTHS = (127, 129, 191, 223, 255, 256, 63, 95, 192, 257, 319, 383, 511, 640, 767, 1024)
TRAIN_C4 = Path("/tmp/dry_disutil_20261218/qwen05_moment_confirmation_corpora/c4-train.00000-of-01024.json.gz")
TRAIN_C4_SHA256 = "8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9"
read, digest, save = prior.read, prior.digest, prior.save


def new_pages(old_exposure):
    blocked = {k: {r[k] for r in old_exposure if k in r} for k in ("id", "source_sha256", "host")}
    official = read(old.original.LOCK)
    blocked["host"].update(r["host"] for part in ("fresh_c4", "previous_c4") for r in official[part]["records"] if "host" in r)
    provenance = Path("data/query_c4_host_holdout/provenance.json")
    blocked["host"].update(r["canonical_hostname"] for r in read(provenance))
    if digest(TRAIN_C4) != TRAIN_C4_SHA256:
        raise ValueError("Expected the pinned official C4 TRAIN shard")
    catalog = {}
    for path in refit.corpus.BANK:
        d = read(path)
        for r in d.get("archive_windows", []) + [x for group in d.get("windows", {}).values() for x in group]:
            if (r["domain"] == "pg19_train" and not any(r.get(k) in v for k,v in blocked.items())
                    and len(r["ids"]) > len(catalog.get(r["id"], {}).get("ids", []))):
                catalog[r["id"]] = r
    fresh = []
    for low, high, count in ((1200, 1800, 2), (127, 512, 14)):
        i = 0
        choices = sorted((r for r in catalog.values() if low <= len(r["ids"]) <= high),
                         key=lambda r: hashlib.sha256(f"damped-pages-v1/pg/{r['id']}".encode()).digest())
        for r in choices:
            if r["source_sha256"] in blocked["source_sha256"]:
                continue
            fresh.append(r)
            blocked["source_sha256"].add(r["source_sha256"])
            i += 1
            if i == count:
                break
        if i != count:
            raise ValueError(f"Insufficient unused archived independent PG19 TRAIN pages, {i}/{count}")
    tokenizer = Tokenizer.from_file(str(old.PARENT / "tokenizer.json"))
    web = []
    with gzip.open(TRAIN_C4, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream):
            if line_number >= 32768:
                break
            key = f"official-c4-en-train-00000/{line_number}"
            order = hashlib.sha256(f"damped-pages-v1/c4/{key}".encode()).digest()
            if order[0] > 20 or key in blocked["id"]:
                continue
            item = json.loads(line)
            host = (urlsplit(item["url"]).hostname or "").lower().rstrip(".")
            if not host or host in blocked["host"]:
                continue
            text = item["text"]
            source_hash = hashlib.sha256(canonical(text).encode()).hexdigest()
            if source_hash in blocked["source_sha256"]:
                continue
            count = CHECK_LENGTHS[len(web)]
            ids = tokenizer.encode(text[:32768], add_special_tokens=False).ids
            if len(ids) <= count:
                continue
            start = int.from_bytes(order[1:5], "big") % (len(ids) - count)
            web.append({"id": key, "domain": "c4_train", "host": host, "source_sha256": source_hash,
                        "token_offset": start, "ids": ids[start:start + count + 1]})
            blocked["host"].add(host)
            blocked["source_sha256"].add(source_hash)
            if len(web) == len(CHECK_LENGTHS):
                break
    if len(web) != len(CHECK_LENGTHS):
        raise ValueError("Could not fill the new C4 TRAIN panel")
    return fresh + web, provenance


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists():
        plan = read(path)
        if any(digest(Path(p)) != h for p,h in plan["source_sha256"].items()):
            raise ValueError("Frozen damped ray input or code changed")
        return plan
    previous = prior.REPORT / "protocol.json"
    candidate = prior.REPORT / "fit_selection.json"
    base = read(previous)
    accepted = read(candidate)
    if accepted["protocol_sha256"] != digest(previous) or accepted["winner"] is None or len(accepted["winner"]) != 2:
        raise ValueError("Requires the fixed FIT-only two-group candidate")
    families = (refit.REPORT / "protocol.json", old.REPORT / "protocol.json",
                old.REPORT.with_name("value_head_response_joint") / "protocol.json",
                old.REPORT.with_name("value_head_response_single31") / "protocol.json")
    exposed = [*base["fit"], *base["check"]]
    for f in families:
        p = read(f)
        exposed.extend(p.get("fit", []) + p.get("check", []) + p.get("training_windows", []) +
                       [r for split in p.get("windows", {}).values() for r in split])
    check, provenance = new_pages(exposed)
    pins = (Path(__file__), Path(prior.__file__), Path(refit.__file__), *families, *refit.corpus.BANK,
            previous, candidate, old.original.LOCK, provenance, TRAIN_C4, old.PARENT / "tokenizer.json")
    plan = {"source_sha256": {str(f): digest(f) for f in pins}, "fit": base["fit"], "check": check,
            "parent_files": base["parent_files"], "parameters": base["parameters"], "fit_bounds": base["fit_bounds"],
            "check_bounds": base["check_bounds"], "min_c4_mean_gain": base["min_c4_mean_gain"],
            "groups": accepted["winner"], "doses": list(DOSES), "seed": FIT_RANDOM,
            "frozen_directions": {str(i): base["frozen_directions"][str(i)] for i in accepted["winner"]},
            "objective": "Use only the previously frozen FIT and chosen two directions. Move each group's existing "
                         "variance coefficients along its positive affine ray by fixed fractions. Both Q and K follow "
                         "the same layer fraction and all active projection rows, per-head widths and rank-9 tails stay "
                         "unchanged. Score every grid point with full native BF16 and matched document IDs. Require the "
                         "existing FIT gates and minimum C4 mean gain, with C4 still not worse after removing its single "
                         "best page. Rank by the worst-domain paired-bootstrap 95th percentile of mean full-vocabulary "
                         "KL, then remaining-page C4 loss, then worst document. Compare a shared-dose ray matched to "
                         "the selected physical displacement, on FIT only. Independent TRAIN repeats exactly the old "
                         "thresholds on new previously unobserved hosts/books. No scores or text from the preceding "
                         "revealed CHECK are used in FIT or to select this new confirmation. Original gates stay unchanged."}
    save(path, plan)
    return plan


def weights(model, plan, doses):
    output = {}
    for i, fraction in zip(plan["groups"], doses, strict=True):
        attn = model.model.layers[i].self_attn
        output[i] = {}
        for s in refit.SIDES:
            previous = getattr(attn, s + "_proj").weight
            direction = torch.tensor(plan["frozen_directions"][str(i)][s], device=previous.device, dtype=torch.float32)
            scale = (1 + fraction * (direction - 1)).sqrt()
            after = torch.cat((previous[:-9], (previous[-9:].float()*scale[:, None]).bfloat16())).contiguous()
            output[i][s] = after
    return output


def robust_page_score(result, plan):
    draws = np.random.default_rng(plan["seed"])
    q95 = {}
    for domain in old.DOMAINS:
        values = np.array([d["kl_nats"] for d in result["documents"].values() if d["domain"] == domain])
        ids = draws.integers(0, len(values), (4096, len(values)))
        q95[domain] = float(np.quantile(values[ids].mean(1), .95))
    web = sorted(d["nll_delta_nats"] for d in result["documents"].values() if d["domain"] == "c4_train")
    remaining = float(np.mean(web[1:]))
    return result | {"fit_guard_pass": result["full_gate_pass"] and remaining <= 0.,
                     "bootstrap_95pct_page_mean_kl": q95, "remaining_c4_mean_without_best_page": remaining}


def rank(row, dose):
    return (not row["fit_guard_pass"], max(row["bootstrap_95pct_page_mean_kl"].values()),
            row["remaining_c4_mean_without_best_page"], max(d["worst_document_nll"] for d in row["domains"].values()),
            sum(dose), dose)


@torch.inference_mode()
def scan(plan, device, part):
    path = REPORT / f"fit_grid_{part}.json"
    if path.exists():
        return
    model = old.load_paired_parent_vocab(old.PARENT, device)
    scores = {}
    with old.olmo_layer_rope(model):
        baseline, _ = old.baseline(model, plan["fit"], False)
        for left in DOSES[part::2]:
            for right in DOSES:
                pair = (left, right)
                score = robust_page_score(prior.native(model, baseline, plan, weights(model, plan, pair), plan["groups"]), plan)
                key = "/".join(str(v) for v in pair)
                scores[key] = {"doses": list(pair), "score": score}
                print("Native damping FIT", key, score["fit_guard_pass"],
                      score["remaining_c4_mean_without_best_page"], score["bootstrap_95pct_page_mean_kl"], flush=True)
    save(path, {"protocol_sha256": digest(REPORT / "protocol.json"), "grid": scores})


def displacement(net, sheets, group):
    return sum(float((w[-9:].float()-getattr(net.model.layers[i].self_attn, s+"_proj").weight[-9:].float()).double().square().sum())
               for i in group for s, w in sheets[i].items())


@torch.inference_mode()
def finish(plan, device):
    records = [REPORT / f"fit_grid_{i}.json" for i in (0, 1)]
    results = [read(p) for p in records]
    if any(x["protocol_sha256"] != digest(REPORT / "protocol.json") for x in results):
        raise ValueError("Partial FIT grid changed the protocol")
    grid = results[0]["grid"] | results[1]["grid"]
    if len(grid) != len(DOSES)**2:
        raise ValueError("Both native FIT subsets are required")
    full = [(k, r) for k,r in grid.items() if r["score"]["fit_guard_pass"]]
    if full:
        key, choice = min(full, key=lambda item: rank(item[1]["score"], item[1]["doses"]))
    else:
        key, choice = min(grid.items(), key=lambda item: (prior.priority(item[1]["score"]), *rank(item[1]["score"], item[1]["doses"])))
    model = old.load_paired_parent_vocab(old.PARENT, device)
    selected = weights(model, plan, choice["doses"])
    target = displacement(model, selected, plan["groups"])
    lo, hi = 0., 1.
    for _ in range(14):
        mid = .5*(lo+hi)
        measured = displacement(model, weights(model, plan, (mid, mid)), plan["groups"])
        if measured < target:
            lo = mid
        else:
            hi = mid
    records_control = [(d, displacement(model, weights(model, plan, (d,d)), plan["groups"])) for d in (lo,hi)]
    common, common_power = min(records_control, key=lambda x: abs(x[1]-target))
    with old.olmo_layer_rope(model):
        reference, _ = old.baseline(model, plan["fit"], False)
        control = robust_page_score(prior.native(model, reference, plan, weights(model, plan, (common,common)), plan["groups"]), plan)
    record = {"protocol_sha256": digest(REPORT / "protocol.json"), "grid_sha256": {str(x): digest(x) for x in records},
              "selected": key, "admitted_fit": bool(full), "grid_admitted": [k for k,_ in full], "winner": choice,
              "shared_control": {"fraction": common, "relative_displacement_difference": common_power / target - 1,
                                 "native": control}}
    save(REPORT / "fit_selection.json", record)
    print("Frozen damped surface", key, bool(full), "shared-dose control", common, common_power / target - 1, flush=True)
    return bool(full), prior.extract(selected, plan["groups"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "scan", "finish"))
    cli.add_argument("--device", type=int, default=4)
    cli.add_argument("--part", type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    lock_path = old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
    with lock_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "scan":
            scan(plan, device, args.part)
            return
        if (REPORT / "outcome.json").exists():
            return
        admitted, updates = finish(plan, device)
        gc.collect()
        torch.cuda.empty_cache()
        with patch.multiple(refit, REPORT=REPORT, OUT=OUT):
            path = REPORT / "physical_audit.json"
            audit = read(path) if path.exists() else refit.export(plan, updates)
            independent = admitted and refit.check(plan, device, audit)
        save(REPORT / "outcome.json", {"native_fit_pass": admitted, "archive_pass": independent,
             "parameters": old.SOURCE_PARAMS, "original_gates_open": independent})


if __name__ == "__main__":
    main()
